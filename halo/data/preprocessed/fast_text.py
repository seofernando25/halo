"""Vectorized Arrow + bulk Rust text tokenization and bitmask Best-Fit Decreasing (BFD) packing.

Preserves exact token-ID, row-order, truncation, EOS, and BFD bin-assignment parity with Halo's
row-wise Hugging Face / TRL pipeline while eliminating per-row Python/datasets overhead, redundant
multi-process Arrow copies, and intermediate disk writes.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import os
from collections import deque
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Features, LargeList, List, Value
from transformers import PreTrainedTokenizerBase

from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, _equivalence_probes

try:
    import awkward as ak
    import gigatoken
except ImportError:
    ak = None
    gigatoken = None

logger = logging.getLogger(__name__)

# Maximum flat element count supported by 32-bit Arrow ListArray offsets.
_INT32_MAX = (1 << 31) - 1


def _unwrap_hf_tokenizer(tokenizer: Any) -> Any:
    if type(tokenizer) is GigatokenTokenizerProxy:
        return object.__getattribute__(tokenizer, "_wrapped")
    return tokenizer


def _try_build_verified_gigatoken(tokenizer: Any) -> Any | None:
    """Build a gigatoken.Tokenizer and verify exact ID parity on probes; return None on any mismatch."""
    if gigatoken is None or ak is None:
        return None
    raw_tok = _unwrap_hf_tokenizer(tokenizer)
    if not isinstance(raw_tok, PreTrainedTokenizerBase):
        return None
    backend_tok = getattr(raw_tok, "backend_tokenizer", None)
    if backend_tok is None:
        return None

    # Prefer loading directly from tokenizer.json when no tokens were added in memory; otherwise serialize
    # the live HF backend so runtime modifications are honored.
    gt = None
    name_or_path = getattr(raw_tok, "name_or_path", None)
    if isinstance(name_or_path, str):
        tok_json = os.path.join(name_or_path, "tokenizer.json")
        if os.path.isfile(tok_json):
            try:
                cand = gigatoken.Tokenizer(tok_json)
                if cand.vocab_size == backend_tok.get_vocab_size(with_added_tokens=True):
                    gt = cand
            except Exception:
                gt = None
    if gt is None:
        try:
            gt = gigatoken.Tokenizer(raw_tok)
        except Exception:
            return None

    # Verify bit-exact parity on Halo's standard equivalence probes (untruncated, add_special_tokens=False).
    try:
        probes = [p for p in _equivalence_probes(raw_tok) if isinstance(p, str) and p]
        for text in probes:
            expected = raw_tok(text, add_special_tokens=False, truncation=False)["input_ids"]
            actual = gt.encode(text).tolist()
            if actual != expected:
                return None
    except Exception:
        return None
    return gt


def _arrow_string_array_to_ak(arr: pa.Array) -> Any:
    """Zero-copy Arrow string/large_string array (non-null) -> awkward string Array."""
    bufs = arr.buffers()
    is_large = pa.types.is_large_string(arr.type)
    offs = np.frombuffer(bufs[1], dtype=np.int64 if is_large else np.int32)
    data = np.frombuffer(bufs[2], dtype=np.uint8)
    n = len(arr)
    if arr.offset or len(offs) != n + 1:
        offs = offs[arr.offset : arr.offset + n + 1]
    if len(offs) and offs[0] != 0:
        base = int(offs[0])
        data = data[base : int(offs[-1])]
        offs = offs.astype(np.int64, copy=True) - base
    else:
        offs = offs.astype(np.int64, copy=False)
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(offs),
            ak.contents.NumpyArray(data, parameters={"__array__": "char"}),
            parameters={"__array__": "string"},
        )
    )


def _assemble_ids_and_mask(
    raw_chunks: list[pa.Array],
    *,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    max_length: int,
    num_threads: int,
    include_attention_mask: bool,
) -> tuple[pa.Table, Features]:
    """Vectorized truncation + EOS append into flat Arrow arrays, matching build_text_row_processor bit for bit."""
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None

    if not raw_chunks:
        empty_ids = pa.array([], type=pa.list_(pa.int32()))
        if include_attention_mask:
            empty_mask = pa.array([], type=pa.list_(pa.int8()))
            feats = Features({"input_ids": List(Value("int32")), "attention_mask": List(Value("int8"))})
            return pa.table({"input_ids": empty_ids, "attention_mask": empty_mask}), feats
        feats = Features({"input_ids": List(Value("int32"))})
        return pa.table({"input_ids": empty_ids}), feats

    # Collect per-chunk offsets/values and compute final row lengths
    chunk_infos = []
    total_rows = 0
    total_tokens = 0
    for arr in raw_chunks:
        offs = arr.offsets.to_numpy(zero_copy_only=False)
        vals = arr.values.to_numpy(zero_copy_only=False)
        n = len(offs) - 1
        lens = np.diff(offs)
        kept = np.minimum(lens, cap) if cap is not None else lens
        out_lens = kept + (1 if add_eos else 0)
        chunk_infos.append((offs, vals, n, lens, kept, out_lens))
        total_rows += n
        total_tokens += int(out_lens.sum())

    use_large = total_tokens > _INT32_MAX
    off_dtype = np.int64 if use_large else np.int32
    out_offs = np.empty(total_rows + 1, dtype=off_dtype)
    out_offs[0] = 0
    pos_r = 0
    for _, _, n, _, _, out_lens in chunk_infos:
        np.cumsum(out_lens, out=out_offs[pos_r + 1 : pos_r + n + 1])
        if pos_r > 0:
            out_offs[pos_r + 1 : pos_r + n + 1] += out_offs[pos_r]
        pos_r += n

    out_vals = np.empty(total_tokens, dtype=np.int32)
    eos_val = int(eos_id) if add_eos else 0
    workers = max(1, min(num_threads, 16))

    # Fast path when no truncation occurs in a chunk: parallel masked bulk copy + EOS scatter.
    row_base = 0
    for offs, vals, n, lens, kept, _out_lens in chunk_infos:
        needs_trunc = cap is not None and bool(np.any(lens > cap))
        if not needs_trunc and not add_eos:
            o0 = int(out_offs[row_base])
            o1 = int(out_offs[row_base + n])
            out_vals[o0:o1] = vals
        elif not needs_trunc and add_eos:

            def _copy_eos(bounds: tuple[int, int], _offs=offs, _vals=vals, _rb=row_base) -> None:
                s_i, e_i = bounds
                r_s, r_e = int(_offs[s_i]), int(_offs[e_i])
                o_s, o_e = int(out_offs[_rb + s_i]), int(out_offs[_rb + e_i])
                c_len = o_e - o_s
                if c_len == 0:
                    return
                ep = out_offs[_rb + s_i + 1 : _rb + e_i + 1].astype(np.int64) - o_s - 1
                m = np.ones(c_len, dtype=np.bool_)
                m[ep] = False
                dst = out_vals[o_s:o_e]
                dst[m] = _vals[r_s:r_e]
                dst[ep] = eos_val

            if workers > 1 and n >= 4096:
                step = (n + workers - 1) // workers
                spans = [(i, min(i + step, n)) for i in range(0, n, step)]
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(_copy_eos, spans))
            else:
                _copy_eos((0, n))
        else:
            # Truncation occurred on at least one row in this chunk
            def _copy_trunc(bounds: tuple[int, int], _offs=offs, _vals=vals, _kept=kept, _rb=row_base) -> None:
                s_i, e_i = bounds
                for i in range(s_i, e_i):
                    k = int(_kept[i])
                    s0 = int(_offs[i])
                    d0 = int(out_offs[_rb + i])
                    if k:
                        out_vals[d0 : d0 + k] = _vals[s0 : s0 + k]
                    if add_eos:
                        out_vals[d0 + k] = eos_val

            if workers > 1 and n >= 4096:
                step = (n + workers - 1) // workers
                spans = [(i, min(i + step, n)) for i in range(0, n, step)]
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(_copy_trunc, spans))
            else:
                _copy_trunc((0, n))
        row_base += n

    arr_cls = pa.LargeListArray if use_large else pa.ListArray
    feat_cls = LargeList if use_large else List
    pa_offs = pa.array(out_offs)
    ids_arr = arr_cls.from_arrays(pa_offs, pa.array(out_vals, type=pa.int32()))
    if include_attention_mask:
        mask_arr = arr_cls.from_arrays(pa_offs, pa.array(np.ones(total_tokens, dtype=np.int8), type=pa.int8()))
        feats = Features({"input_ids": feat_cls(Value("int32")), "attention_mask": feat_cls(Value("int8"))})
        return pa.table({"input_ids": ids_arr, "attention_mask": mask_arr}), feats
    feats = Features({"input_ids": feat_cls(Value("int32"))})
    return pa.table({"input_ids": ids_arr}), feats


def bulk_tokenize_text_dataset(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str,
    *,
    num_proc: int,
    include_attention_mask: bool = True,
) -> Dataset | None:
    """Bulk Arrow + Rust tokenization for mode='text'. Returns None to fall back to row-wise map."""
    if not isinstance(dataset, Dataset) or config.mode != "text" or config.text_field not in dataset.column_names:
        return None
    gt = _try_build_verified_gigatoken(tokenizer)
    if gt is None:
        return None

    arrow_table = dataset.data.table if hasattr(dataset.data, "table") else dataset.data
    col = arrow_table.column(config.text_field)
    if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
        return None

    original_len = len(dataset)
    logger.info(f"[map operation (tokenizing {split_name})] Main (rank 0)...")
    encoded_chunks: list[pa.Array] = []
    filtered_len = 0
    use_parallel = num_proc > 1
    for chunk in col.chunks:
        if len(chunk) == 0:
            continue
        if chunk.null_count > 0 or pc.any(pc.equal(pc.utf8_length(chunk), 0)).as_py():
            valid_mask = pc.and_kleene(pc.is_valid(chunk), pc.greater(pc.utf8_length(chunk), 0))
            chunk = pc.filter(chunk, valid_mask)
        if len(chunk) == 0:
            continue
        filtered_len += len(chunk)
        ak_texts = _arrow_string_array_to_ak(chunk)
        ak_ids = gt.encode_batch(ak_texts, parallel=use_parallel)
        encoded_chunks.append(ak.to_arrow(ak_ids, extensionarray=False))

    if original_len > 0 and filtered_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization "
            f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / "
            f"text_field) or an assistant_message_template that does not match the rendered assistant turn, "
            f"not max_length={config.max_length}. Inspect one raw example against the config."
        )

    raw_tok = _unwrap_hf_tokenizer(tokenizer)
    table, features = _assemble_ids_and_mask(
        encoded_chunks,
        eos_id=raw_tok.eos_token_id,
        append_eos=config.append_eos,
        truncate=not config.pack_sequences,
        max_length=config.max_length,
        num_threads=num_proc,
        include_attention_mask=include_attention_mask,
    )
    logger.info(f"[map operation (tokenizing {split_name})] Main (rank 0) completed")
    report_rejected_rows(
        original_len,
        filtered_len,
        f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
    )
    fp_src = f"{dataset._fingerprint}:{config.text_field}:{raw_tok.name_or_path}:{raw_tok.eos_token_id}:{config.append_eos}:{config.pack_sequences}:{config.max_length}:{include_attention_mask}"
    fp = hashlib.md5(fp_src.encode()).hexdigest()[:16]
    return Dataset(table, fingerprint=fp)


def _bfd_assign_batch(
    lengths: np.ndarray,
    seq_length: int,
    base_idx: int,
) -> tuple[list[list[int]], list[int], list[list[int]]]:
    """Exact TRL Best-Fit Decreasing bin assignment using a single-integer bitmask (C-speed bit ops)."""
    non_empty = np.flatnonzero(lengths > 0)
    if len(non_empty) == 0:
        return [], [], []
    l_ne = lengths[non_empty]
    order = np.argsort(-l_ne, kind="mergesort")
    s_lens = l_ne[order].tolist()
    s_idx = (non_empty[order] + base_idx).tolist()

    avail = 1 << seq_length  # bit `seq_length` is always set for opening a new bin
    space_to_bin: dict[int, deque[int]] = {}
    bins_ids: list[list[int]] = []
    bins_len: list[int] = []
    bins_slens: list[list[int]] = []

    for length_v, idx_v in zip(s_lens, s_idx, strict=True):
        masked = avail >> length_v
        space = length_v + (masked & -masked).bit_length() - 1
        if space < seq_length:
            q = space_to_bin[space]
            b_i = q.popleft()
            if not q:
                avail ^= 1 << space
        else:
            b_i = len(bins_ids)
            bins_ids.append([])
            bins_len.append(0)
            bins_slens.append([])
        bins_ids[b_i].append(idx_v)
        bins_len[b_i] += length_v
        bins_slens[b_i].append(length_v)
        rem = space - length_v
        if rem > 0:
            q_rem = space_to_bin.get(rem)
            if q_rem is None:
                space_to_bin[rem] = deque([b_i])
                avail |= 1 << rem
            else:
                if not q_rem:
                    avail |= 1 << rem
                q_rem.append(b_i)
    return bins_ids, bins_len, bins_slens


def fast_pack_bfd_table(
    table: pa.Table,
    seq_length: int,
    *,
    strategy: str = "bfd",
    batch_rows: int = 1000,
    num_threads: int = 16,
) -> pa.Table | None:
    """Bit-exact equivalent of TRL's ``_pack_bfd`` across ``batch_rows`` batches with bitmask BFD & flat gather.

    Handles both ``bfd`` (truncate) and ``bfd_split`` (split) across arbitrary numeric list columns.
    Returns None if any column has an unsupported Arrow type so callers can fall back to TRL.
    """
    if strategy not in ("bfd", "bfd_split") or table.num_columns == 0 or table.num_rows == 0:
        return None
    combined = table.combine_chunks()
    cols = [c.chunks[0] for c in combined.columns]
    for c in cols:
        if not (pa.types.is_list(c.type) or pa.types.is_large_list(c.type)):
            return None
        if c.null_count > 0 or c.values.null_count > 0:
            return None
        if not (pa.types.is_integer(c.type.value_type) or pa.types.is_floating(c.type.value_type)):
            return None

    col_names = list(combined.column_names)
    raw_offs = [c.offsets.to_numpy(zero_copy_only=False) for c in cols]
    raw_vals = [c.values.to_numpy(zero_copy_only=False) for c in cols]
    col_types = [c.type for c in cols]

    # Verify all columns share identical per-row sequence lengths (same check as TRL).
    base_offs = raw_offs[0]
    base_lens = np.diff(base_offs)
    for o in raw_offs[1:]:
        if not np.array_equal(np.diff(o), base_lens):
            return None

    n_rows = len(base_lens)
    if strategy == "bfd":
        eff_lens = np.minimum(base_lens, seq_length)
        src_starts = [o[:-1] for o in raw_offs]
        batch_ranges = [(s, min(s + batch_rows, n_rows)) for s in range(0, n_rows, batch_rows)]
    else:
        # bfd_split: expand documents > seq_length into <= seq_length fragments per 1000-row batch
        frag_lens_list = []
        frag_starts_per_col: list[list[np.ndarray]] = [[] for _ in cols]
        batch_ranges = []
        frag_cursor = 0
        for s in range(0, n_rows, batch_rows):
            e = min(s + batch_rows, n_rows)
            bl = base_lens[s:e]
            ne = np.flatnonzero(bl > 0)
            if len(ne) == 0:
                continue
            ne_g = ne + s
            bl_ne = bl[ne]
            n_frags = (bl_ne + seq_length - 1) // seq_length
            total_f = int(n_frags.sum())
            # Build fragment lengths and per-column starting offsets
            fl = np.full(total_f, seq_length, dtype=np.int64)
            cum_f = np.cumsum(n_frags)
            rem_f = bl_ne % seq_length
            last_lens = np.where(rem_f == 0, seq_length, rem_f)
            fl[cum_f - 1] = last_lens
            frag_lens_list.append(fl)

            # Intra-document offset of each fragment: 0, seq_length, 2*seq_length, ...
            doc_of_frag = np.repeat(ne_g, n_frags)
            frag_idx_in_doc = np.arange(total_f, dtype=np.int64) - np.repeat(cum_f - n_frags, n_frags)
            intra_off = frag_idx_in_doc * seq_length
            for ci, o in enumerate(raw_offs):
                frag_starts_per_col[ci].append(o[doc_of_frag] + intra_off)
            batch_ranges.append((frag_cursor, frag_cursor + total_f))
            frag_cursor += total_f
        if not frag_lens_list:
            return None
        eff_lens = np.concatenate(frag_lens_list)
        src_starts = [np.concatenate(lst) for lst in frag_starts_per_col]

    # Run bitmask BFD across all batches
    batch_res = [_bfd_assign_batch(eff_lens[s:e], seq_length, s) for s, e in batch_ranges]
    batch_tot_toks = [sum(blen) for _, blen, _ in batch_res]
    batch_write_offs = np.cumsum([0] + batch_tot_toks, dtype=np.int64)
    total_packed_tokens = int(batch_write_offs[-1])

    # Gather every column into contiguous flat NumPy arrays in parallel across batch groups
    workers = max(1, min(num_threads, 16))
    packed_cols_np = [np.empty(total_packed_tokens, dtype=v.dtype) for v in raw_vals]
    n_batches = len(batch_res)
    group_sz = max(1, (n_batches + workers - 1) // workers)
    groups = [(g, min(g + group_sz, n_batches)) for g in range(0, n_batches, group_sz)]

    def _gather_group(bounds: tuple[int, int]) -> None:
        sb, eb = bounds
        for dst_arr, src_arr, starts_c in zip(packed_cols_np, raw_vals, src_starts, strict=True):
            for bi in range(sb, eb):
                bids, _, bsl = batch_res[bi]
                pos = int(batch_write_offs[bi])
                for ids_b, sl_b in zip(bids, bsl, strict=True):
                    for r_idx, sl in zip(ids_b, sl_b, strict=True):
                        s0 = int(starts_c[r_idx])
                        dst_arr[pos : pos + sl] = src_arr[s0 : s0 + sl]
                        pos += sl

    if workers > 1 and total_packed_tokens >= 65536 and len(groups) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_gather_group, groups))
    else:
        _gather_group((0, n_batches))

    row_lens = [row_len for _, blen, _ in batch_res for row_len in blen]
    seq_lens = [sl for _, _, bsl in batch_res for sl_b in bsl for sl in sl_b]
    seq_counts = [len(sl_b) for _, _, bsl in batch_res for sl_b in bsl]

    use_large_out = total_packed_tokens > _INT32_MAX
    row_offs = np.empty(len(row_lens) + 1, dtype=np.int64 if use_large_out else np.int32)
    row_offs[0] = 0
    np.cumsum(row_lens, out=row_offs[1:])

    sl_offs = np.empty(len(seq_counts) + 1, dtype=np.int32)
    sl_offs[0] = 0
    np.cumsum(seq_counts, out=sl_offs[1:])

    out_arrays = []
    for arr_np, orig_t in zip(packed_cols_np, col_types, strict=True):
        is_large_col = pa.types.is_large_list(orig_t) or use_large_out
        cls = pa.LargeListArray if is_large_col else pa.ListArray
        offs_for_col = pa.array(row_offs.astype(np.int64 if is_large_col else np.int32, copy=False))
        out_arrays.append(cls.from_arrays(offs_for_col, pa.array(arr_np, type=orig_t.value_type)))

    pa_seq_lens = pa.ListArray.from_arrays(pa.array(sl_offs), pa.array(np.asarray(seq_lens, dtype=np.int32)))
    return pa.table(out_arrays + [pa_seq_lens], names=col_names + ["seq_lengths"])
