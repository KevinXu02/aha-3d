#!/usr/bin/env python3
"""Deterministic 32x32-patch RGB-SSIM adaptive frame selector for Pi3X.

Supports both image directories and video files with:
  1. 32x32 zero-padded patch RGB-SSIM adjacent change & disconnected-tail filtering
  2. Structural richness-weighted SSIM arc-length allocation (fixed N or VRAM-aware 'auto')
  3. Local sharpness & quality anchoring with anti-bunching
  4. Global revisit deduplication preserving chronological order
"""
import argparse
import bisect
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np

C1 = (0.01 * 255.0) ** 2  # 6.5025
C2 = (0.03 * 255.0) ** 2  # 58.5225
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
JPEG_SUFFIXES = {".jpg", ".jpeg"}


def _natural_key(name: str) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def list_image_files(images_dir: Path) -> list[str]:
    """Return naturally sorted image filenames in a directory."""
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")
    return sorted(
        (p.name for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=_natural_key,
    )


def detect_cuda_vram_gib() -> float | None:
    """Return total VRAM in GiB of CUDA device 0, or None if unavailable."""
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return float(props.total_memory) / float(2 ** 30)
    except Exception:
        pass
    return None


def resolve_max_frames(max_frames: int | None) -> tuple[int, float | None]:
    """Resolve auto frame-count cap from explicit override or CUDA VRAM."""
    vram_gib = detect_cuda_vram_gib()
    if max_frames is not None:
        cap = int(max_frames)
        if cap < 2:
            raise ValueError(f"max_frames must be >= 2, got {cap}")
        return cap, vram_gib
    if vram_gib is None:
        return 128, None
    if vram_gib <= 32.0:
        return 64, vram_gib
    if vram_gib <= 70.0:
        return 128, vram_gib
    return 192, vram_gib


def _grid_geometry(src_w: int, src_h: int, analysis_width: int, patch_size: int):
    scale = analysis_width / float(src_w)
    rw = analysis_width
    rh = max(1, int(round(src_h * scale)))
    pw = int(math.ceil(rw / patch_size) * patch_size)
    ph = int(math.ceil(rh / patch_size) * patch_size)
    gw = pw // patch_size
    gh = ph // patch_size
    return rw, rh, pw, ph, gw, gh


def _extract_frame_features(bgr: np.ndarray, rw: int, rh: int, pw: int, ph: int, gw: int, gh: int, patch_size: int):
    resized = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    luma = float(gray.mean())
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    if rh != ph or rw != pw:
        padded = np.zeros((ph, pw, 3), dtype=np.uint8)
        padded[:rh, :rw, :] = rgb
    else:
        padded = rgb
    num_patches = gh * gw
    patch_area = patch_size * patch_size
    p_arr = (
        padded.reshape(gh, patch_size, gw, patch_size, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(num_patches, patch_area, 3)
    )
    pf = p_arr.astype(np.float32)
    m = pf.mean(axis=1)
    v = np.maximum(np.mean(pf * pf, axis=1) - m * m, 0.0)
    p_std = np.sqrt(v.mean(axis=-1))
    return p_arr, m, v, sharp, luma, float(p_std.mean()), float((p_std > 8.0).mean())


def _imread_fast(path: Path) -> np.ndarray:
    flag = cv2.IMREAD_REDUCED_COLOR_4 if path.suffix.lower() in JPEG_SUFFIXES else cv2.IMREAD_COLOR
    bgr = cv2.imread(str(path), flag)
    if bgr is None and flag != cv2.IMREAD_COLOR:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read image: {path}")
    return bgr


def _load_image_dir_features(images_dir: Path, files: list[str], analysis_width: int, patch_size: int):
    first = _imread_fast(images_dir / files[0])
    h0, w0 = first.shape[:2]
    rw, rh, pw, ph, gw, gh = _grid_geometry(w0, h0, analysis_width, patch_size)
    num_patches = gh * gw
    patch_area = patch_size * patch_size
    n = len(files)

    patches = np.empty((n, num_patches, patch_area, 3), dtype=np.uint8)
    means = np.empty((n, num_patches, 3), dtype=np.float32)
    vars_ = np.empty((n, num_patches, 3), dtype=np.float32)
    sharpness = np.empty(n, dtype=np.float64)
    mean_luma = np.empty(n, dtype=np.float32)
    patch_texture = np.empty(n, dtype=np.float32)
    active_patch_frac = np.empty(n, dtype=np.float32)

    def _load_one(idx: int):
        bgr = first if idx == 0 else _imread_fast(images_dir / files[idx])
        p_arr, m, v, sharp, luma, p_tex, a_frac = _extract_frame_features(
            bgr, rw, rh, pw, ph, gw, gh, patch_size
        )
        patches[idx] = p_arr
        means[idx] = m
        vars_[idx] = v
        sharpness[idx] = sharp
        mean_luma[idx] = luma
        patch_texture[idx] = p_tex
        active_patch_frac[idx] = a_frac

    workers = min(16, max(1, os.cpu_count() or 8))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_load_one, range(n)))

    meta = {
        "decode_wh": [w0, h0],
        "resized_wh": [rw, rh],
        "padded_wh": [pw, ph],
        "grid_wh": [gw, gh],
        "num_patches": num_patches,
        "patch_size": patch_size,
    }
    return patches, means, vars_, sharpness, mean_luma, patch_texture, active_patch_frac, meta


def _load_video_features(
    video_path: Path, analysis_width: int, patch_size: int, max_candidates: int = 1500
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    reported_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if min(ow, oh) <= 0:
        cap.release()
        raise ValueError(f"Invalid video dimensions: {(ow, oh)}")

    stride = max(1, math.ceil(reported_total / max_candidates)) if reported_total > max_candidates else 1
    rw, rh, pw, ph, gw, gh = _grid_geometry(ow, oh, analysis_width, patch_size)
    num_patches = gh * gw

    cand_ids: list[int] = []
    patches_list: list[np.ndarray] = []
    means_list: list[np.ndarray] = []
    vars_list: list[np.ndarray] = []
    sharp_list: list[float] = []
    luma_list: list[float] = []
    tex_list: list[float] = []
    active_list: list[float] = []

    frame_idx = 0
    try:
        while True:
            if not cap.grab():
                break
            if frame_idx % stride == 0:
                ok, bgr = cap.retrieve()
                if not ok:
                    break
                p_arr, m, v, sharp, luma, p_tex, a_frac = _extract_frame_features(
                    bgr, rw, rh, pw, ph, gw, gh, patch_size
                )
                cand_ids.append(frame_idx)
                patches_list.append(p_arr)
                means_list.append(m)
                vars_list.append(v)
                sharp_list.append(sharp)
                luma_list.append(luma)
                tex_list.append(p_tex)
                active_list.append(a_frac)
            frame_idx += 1
    finally:
        cap.release()

    if len(cand_ids) < 2:
        raise ValueError(f"Video has fewer than 2 decodable frames: {video_path}")

    meta = {
        "decode_wh": [ow, oh],
        "resized_wh": [rw, rh],
        "padded_wh": [pw, ph],
        "grid_wh": [gw, gh],
        "num_patches": num_patches,
        "patch_size": patch_size,
    }
    return (
        np.stack(patches_list),
        np.stack(means_list),
        np.stack(vars_list),
        np.asarray(sharp_list, dtype=np.float64),
        np.asarray(luma_list, dtype=np.float32),
        np.asarray(tex_list, dtype=np.float32),
        np.asarray(active_list, dtype=np.float32),
        cand_ids,
        frame_idx,
        fps if math.isfinite(fps) and fps > 0 else None,
        stride,
        meta,
    )


def compute_adjacent_patch_ssim(patches, means, vars_, compression: float, batch_size: int = 64):
    """Compute adjacent-frame 32x32-patch RGB-SSIM changed fraction c_adj and mean dissimilarity d_adj."""
    n = patches.shape[0]
    adj_c = np.zeros(n, dtype=np.float32)
    adj_d = np.zeros(n, dtype=np.float32)
    for start in range(1, n, batch_size):
        end = min(n, start + batch_size)
        x = patches[start - 1 : end - 1].astype(np.float32)
        y = patches[start:end].astype(np.float32)
        mx = means[start - 1 : end - 1]
        my = means[start:end]
        vx = vars_[start - 1 : end - 1]
        vy = vars_[start:end]
        cov = np.mean(x * y, axis=2) - mx * my
        num = (2.0 * mx * my + C1) * (2.0 * cov + C2)
        den = (mx * mx + my * my + C1) * (vx + vy + C2)
        s_p = (num / den).mean(axis=-1)
        dissim_p = 1.0 - s_p
        adj_c[start:end] = (dissim_p > compression).mean(axis=-1)
        adj_d[start:end] = dissim_p.mean(axis=-1)
    return adj_c, adj_d


def patch_ssim_one_to_many(idx_a: int, idxs_b: list[int], patches, means, vars_, compression: float):
    """Compute (c, d) between frame idx_a and candidate frames idxs_b."""
    if not idxs_b:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    x = patches[idx_a].astype(np.float32)
    mx = means[idx_a]
    vx = vars_[idx_a]
    idx_arr = np.asarray(idxs_b, dtype=np.int64)
    y = patches[idx_arr].astype(np.float32)
    my = means[idx_arr]
    vy = vars_[idx_arr]
    cov = np.mean(y * x[None, ...], axis=2) - my * mx[None, ...]
    num = (2.0 * mx[None, ...] * my + C1) * (2.0 * cov + C2)
    den = (mx[None, ...] ** 2 + my ** 2 + C1) * (vx[None, ...] + vy + C2)
    s_p = (num / den).mean(axis=-1)
    dissim_p = 1.0 - s_p
    c = (dissim_p > compression).mean(axis=-1)
    d = dissim_p.mean(axis=-1)
    return c, d


def detect_disconnected_tail(
    adj_c: np.ndarray, adj_d: np.ndarray, base_jump_d: float = 0.55, jump_c: float = 0.92
):
    """Detect trailing disconnected jumping-frame tail purely from RGB patch-SSIM curves.

    Never reverts back to all frames when valid walkthrough frames are fewer than target_k.
    """
    n = len(adj_d)
    med_d = float(np.median(adj_d[1:])) if n > 1 else 0.0
    mad_d = float(np.median(np.abs(adj_d[1:] - med_d))) if n > 1 else 0.0
    jump_d = max(base_jump_d, min(0.85, med_d + max(0.20, 3.0 * mad_d)))
    is_jump = (adj_d > jump_d) & (adj_c > jump_c)

    tail_start = n
    win = 10
    min_tail = 8
    if n >= 2 * win and med_d < 0.80:
        if is_jump[n - min_tail :].mean() >= 0.50 and float(np.median(adj_d[n - min_tail :])) > jump_d:
            pos = n - min_tail
            floor_idx = int(0.5 * n)
            while pos > floor_idx:
                w_lo = max(floor_idx, pos - win)
                if is_jump[w_lo:pos].mean() >= 0.40 or is_jump[pos - 1]:
                    pos -= 1
                else:
                    break
            jumps_after = np.flatnonzero(is_jump[pos:])
            if jumps_after.size > 0:
                cand_start = int(pos + jumps_after[0])
                if (n - cand_start) >= min_tail and is_jump[cand_start:].mean() >= 0.45:
                    tail_start = cand_start

    valid_mask = np.zeros(n, dtype=bool)
    valid_mask[:tail_start] = True
    extreme_jump = (adj_d > max(0.82, jump_d + 0.12)) & (adj_c > 0.96)
    for t in range(1, tail_start - 1):
        if extreme_jump[t] and extreme_jump[t + 1]:
            valid_mask[t] = False

    # Never pull back rejected tail frames; only guard against empty/single-frame prefix.
    if int(valid_mask.sum()) < 2:
        valid_mask[: max(2, tail_start)] = True

    return valid_mask, is_jump, tail_start, jump_d


def _robust_norm(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = arr[mask]
    p10 = float(np.percentile(vals, 10))
    p90 = float(np.percentile(vals, 90))
    return np.clip((arr - p10) / max(p90 - p10, 1e-6), 0.0, 1.0)


def _auto_target_frames(total_arc: float, n_valid: int, max_cap: int) -> int:
    """Scale smoothly from ~32-64 for simple rooms up to max_cap for large multi-zone rooms."""
    hi = min(max_cap, n_valid)
    lo = min(32, hi)
    raw = int(round(28.0 + total_arc / 4.0))
    return max(lo, min(hi, raw))


def _select_core(
    patches,
    means,
    vars_,
    sharpness,
    mean_luma,
    patch_texture,
    active_patch_frac,
    cand_native_ids: list[int],
    total_frames: int,
    num_frames: int | str,
    max_frames: int | None,
    compression: float,
    dedup_dissim: float,
    grid_meta: dict,
    stride: int,
    t_load: float,
    t0: float,
    labels: list[str] | None = None,
):
    n = len(cand_native_ids)
    if n < 2:
        raise ValueError(f"At least 2 frames are required for selection, got {n}")

    # Stage 1: Adjacent 32x32-patch RGB-SSIM + disconnected-tail filtering
    adj_c, adj_d = compute_adjacent_patch_ssim(patches, means, vars_, compression)
    valid_mask, is_jump, tail_start, adaptive_jump_d = detect_disconnected_tail(adj_c, adj_d)
    valid_indices = np.flatnonzero(valid_mask)
    n_valid = int(valid_indices.size)
    t_ssim = time.perf_counter() - t0 - t_load

    # Stage 2: Richness-weighted SSIM arc-length
    tex_norm = _robust_norm(patch_texture, valid_mask)
    det_norm = _robust_norm(np.log1p(np.maximum(sharpness, 0.0)), valid_mask)
    richness = (0.4 + 0.6 * (0.6 * tex_norm + 0.4 * det_norm)).astype(np.float64)

    d_p95 = float(np.percentile(adj_d[valid_mask], 95))
    d_step = np.where(valid_mask, np.minimum(adj_d, d_p95), 0.0).astype(np.float64)
    d_step[0] = 0.0
    weighted_step = d_step * richness
    cum_arc = np.cumsum(weighted_step)
    total_arc = float(cum_arc[valid_indices[-1]])
    if total_arc <= 1e-9:
        cum_arc = np.arange(n, dtype=np.float64)
        total_arc = float(cum_arc[valid_indices[-1]])

    if isinstance(num_frames, str):
        if num_frames.strip().lower() != "auto":
            raise ValueError(f"Invalid num_frames: {num_frames!r} (use 'auto' or int >= 2)")
        cap, vram_gib = resolve_max_frames(max_frames)
        k = _auto_target_frames(total_arc, n_valid, cap)
        num_frames_mode = "auto"
    else:
        req = int(num_frames)
        if req < 2:
            raise ValueError(f"num_frames must be >= 2, got {req}")
        cap, vram_gib = (int(max_frames) if max_frames is not None else None), None
        k = min(req, n_valid)
        num_frames_mode = "fixed"

    sharp_med = float(np.median(sharpness[valid_mask]))
    active_med = float(np.median(active_patch_frac[valid_mask]))
    sharp_floor = max(15.0, 0.25 * sharp_med)
    wall_floor = max(0.15, 0.35 * active_med)
    clean_mask = (
        valid_mask
        & (sharpness >= sharp_floor)
        & (mean_luma >= 25.0)
        & (mean_luma <= 240.0)
        & (active_patch_frac >= wall_floor)
    )
    sharp_norm = _robust_norm(sharpness, valid_mask)
    quality = (sharp_norm * (0.7 + 0.3 * richness) + 1e-4 * active_patch_frac).astype(np.float64)

    dedup_replacements = []
    if n_valid <= k:
        selected = [int(i) for i in valid_indices]
    else:
        # Stage 3: Local sharpness & quality anchoring per arc-length bin (with anti-bunching)
        bin_edges = np.linspace(0.0, total_arc, k + 1)
        bin_width = total_arc / float(k)
        min_spacing_arc = 0.40 * bin_width
        selected: list[int] = []
        used: set[int] = set()
        for b in range(k):
            lo_a, hi_a = bin_edges[b], bin_edges[b + 1]
            if b < k - 1:
                in_bin = valid_indices[(cum_arc[valid_indices] >= lo_a) & (cum_arc[valid_indices] < hi_a)]
            else:
                in_bin = valid_indices[(cum_arc[valid_indices] >= lo_a) & (cum_arc[valid_indices] <= hi_a)]

            in_bin = np.array([i for i in in_bin if int(i) not in used], dtype=np.int64)
            if in_bin.size == 0:
                center = 0.5 * (lo_a + hi_a)
                unused = np.array([i for i in valid_indices if int(i) not in used], dtype=np.int64)
                nearest = int(unused[np.argmin(np.abs(cum_arc[unused] - center))])
                selected.append(nearest)
                used.add(nearest)
                continue

            if selected:
                prev_arc = cum_arc[selected[-1]]
                spaced = in_bin[cum_arc[in_bin] - prev_arc >= min_spacing_arc]
                if spaced.size > 0:
                    in_bin = spaced

            clean_in_bin = in_bin[clean_mask[in_bin]]
            pool = clean_in_bin if clean_in_bin.size > 0 else in_bin
            chosen = int(pool[np.argmax(quality[pool])])
            selected.append(chosen)
            used.add(chosen)
        selected.sort()

    # Stage 4: Global revisit deduplication via fast patch-SSIM
    def _compute_pair_matrix(sel_list: list[int]):
        m = len(sel_list)
        dmat = np.ones((m, m), dtype=np.float32)
        for i in range(m):
            dmat[i, i] = 0.0
            if i + 1 < m:
                _, ds = patch_ssim_one_to_many(
                    sel_list[i], sel_list[i + 1 :], patches, means, vars_, compression
                )
                dmat[i, i + 1 :] = ds
                dmat[i + 1 :, i] = ds
        return dmat

    dmat = _compute_pair_matrix(selected) if (n_valid > k or k <= 256) else None
    if n_valid > k:
        dropped: set[int] = set()
        valid_clean = valid_indices[clean_mask[valid_indices]]
        cand_universe = valid_clean if valid_clean.size >= k else valid_indices
        triu_i, triu_j = np.triu_indices(k, k=1)

        for _ in range(k):
            pair_ds = dmat[triu_i, triu_j]
            min_pos = int(np.argmin(pair_ds))
            min_d = float(pair_ds[min_pos])
            if min_d >= dedup_dissim:
                break

            ia, ib = int(triu_i[min_pos]), int(triu_j[min_pos])
            fa, fb = selected[ia], selected[ib]
            drop_slot = ia if quality[fa] < quality[fb] else ib
            keep_slot = ib if drop_slot == ia else ia
            drop_frame = selected[drop_slot]

            keep_slots = [s for s in range(k) if s != drop_slot]
            remaining = [selected[s] for s in keep_slots]
            rem_set = set(remaining)
            dropped.add(drop_frame)

            gaps = []
            if remaining[0] > valid_indices[0]:
                gaps.append((float(cum_arc[remaining[0]] - cum_arc[valid_indices[0]]), int(valid_indices[0]), remaining[0]))
            for g in range(len(remaining) - 1):
                a_f, b_f = remaining[g], remaining[g + 1]
                gaps.append((float(cum_arc[b_f] - cum_arc[a_f]), a_f, b_f))
            if remaining[-1] < valid_indices[-1]:
                gaps.append((float(cum_arc[valid_indices[-1]] - cum_arc[remaining[-1]]), remaining[-1], int(valid_indices[-1])))
            gaps.sort(key=lambda x: x[0], reverse=True)

            candidate_frames = []
            candidate_gap_w = {}
            for gap_w, a_f, b_f in gaps[:20]:
                sub = cand_universe[(cand_universe > a_f) & (cand_universe < b_f)]
                sub = np.array(
                    [f for f in sub if int(f) not in rem_set and int(f) not in dropped],
                    dtype=np.int64,
                )
                if sub.size == 0:
                    continue
                mid_arc = 0.5 * (cum_arc[a_f] + cum_arc[b_f])
                order = np.argsort(np.abs(cum_arc[sub] - mid_arc))
                local_pool = sub[order[: max(1, min(15, sub.size // 2 + 1))]]
                best_f = int(local_pool[np.argmax(quality[local_pool])])
                if best_f not in candidate_gap_w:
                    candidate_frames.append(best_f)
                    candidate_gap_w[best_f] = gap_w

            if not candidate_frames:
                break

            best_novel_f = None
            best_novel_score = -1.0
            best_novel_ds = None
            best_fallback_f = None
            best_fallback_d = -1.0
            best_fallback_ds = None
            for cf in candidate_frames:
                _, ds_to_rem = patch_ssim_one_to_many(cf, remaining, patches, means, vars_, compression)
                min_d_cf = float(ds_to_rem.min())
                if min_d_cf > best_fallback_d:
                    best_fallback_d = min_d_cf
                    best_fallback_f = cf
                    best_fallback_ds = ds_to_rem
                if min_d_cf >= dedup_dissim:
                    score = candidate_gap_w[cf] * (0.5 + 0.5 * quality[cf])
                    if score > best_novel_score:
                        best_novel_score = score
                        best_novel_f = cf
                        best_novel_ds = ds_to_rem

            chosen_rep = best_novel_f if best_novel_f is not None else best_fallback_f
            chosen_ds = best_novel_ds if best_novel_f is not None else best_fallback_ds
            chosen_min_d = float(chosen_ds.min()) if chosen_ds is not None else -1.0
            if chosen_rep is None or chosen_min_d <= min_d + 1e-4:
                break

            rep_rec = {
                "dropped_index": int(cand_native_ids[drop_frame]),
                "kept_peer_index": int(cand_native_ids[selected[keep_slot]]),
                "pair_dissim": round(min_d, 4),
                "replacement_index": int(cand_native_ids[chosen_rep]),
                "replacement_min_dissim": round(chosen_min_d, 4),
            }
            if labels is not None:
                rep_rec["dropped_frame"] = labels[drop_frame]
                rep_rec["kept_peer_frame"] = labels[selected[keep_slot]]
                rep_rec["replacement_frame"] = labels[chosen_rep]
            dedup_replacements.append(rep_rec)

            ins_pos = bisect.bisect_left(remaining, int(chosen_rep))
            selected = remaining[:ins_pos] + [int(chosen_rep)] + remaining[ins_pos:]
            new_dmat = np.zeros((k, k), dtype=np.float32)
            dest = [i if i < ins_pos else i + 1 for i in range(k - 1)]
            new_dmat[np.ix_(dest, dest)] = dmat[np.ix_(keep_slots, keep_slots)]
            new_dmat[ins_pos, dest] = chosen_ds
            new_dmat[dest, ins_pos] = chosen_ds
            dmat = new_dmat

    assert len(selected) == k and selected == sorted(set(selected)), "Invalid final selection"

    step_c, step_d = [0.0], [0.0]
    for i in range(1, k):
        c_arr, d_arr = patch_ssim_one_to_many(
            selected[i - 1], [selected[i]], patches, means, vars_, compression
        )
        step_c.append(float(c_arr[0]))
        step_d.append(float(d_arr[0]))

    if dmat is not None and k >= 2:
        triu_i, triu_j = np.triu_indices(k, k=1)
        global_min_pair_d = round(float(dmat[triu_i, triu_j].min()), 4)
        global_p05_pair_d = round(float(np.percentile(dmat[triu_i, triu_j], 5)), 4)
    else:
        global_min_pair_d = None
        global_p05_pair_d = None
    elapsed = time.perf_counter() - t0

    adj_d_nz = adj_d[1:]
    adj_c_nz = adj_c[1:]
    tail_start_native = cand_native_ids[tail_start] if tail_start < n else total_frames
    selected_native = [int(cand_native_ids[i]) for i in selected]

    diagnostics = {
        "mode": num_frames_mode,
        "requested_num_frames": num_frames,
        "selected_num_frames": k,
        "max_frames_cap": cap,
        "vram_gib": round(vram_gib, 2) if vram_gib is not None else None,
        "stride": stride,
        "candidates_analyzed": n,
        "compression": compression,
        "patch_size": grid_meta["patch_size"],
        "dedup_dissim_threshold": dedup_dissim,
        "total_weighted_arc": round(total_arc, 3),
        "grid": grid_meta,
        "tail_filter": {
            "adaptive_jump_d_threshold": round(float(adaptive_jump_d), 4),
            "tail_start_candidate": int(tail_start),
            "tail_start_index": int(tail_start_native),
            "tail_excluded_candidates": int(n - tail_start),
            "tail_excluded_count": int(total_frames - tail_start_native),
            "total_valid_pool": n_valid,
            "total_clean_pool": int(clean_mask.sum()),
            "total_jump_steps_all": int(is_jump.sum()),
            "jump_steps_in_tail": int(is_jump[tail_start:].sum()) if tail_start < n else 0,
        },
        "quality_stats": {
            "sharpness_median_all": round(sharp_med, 2),
            "sharpness_floor": round(sharp_floor, 2),
            "selected_sharpness_min": round(float(sharpness[selected].min()), 2),
            "selected_sharpness_median": round(float(np.median(sharpness[selected])), 2),
            "selected_richness_mean": round(float(richness[selected].mean()), 4),
            "selected_active_patch_frac_min": round(float(active_patch_frac[selected].min()), 4),
        },
        "deduplication": {
            "num_replacements": len(dedup_replacements),
            "final_min_pairwise_dissim": global_min_pair_d,
            "final_p05_pairwise_dissim": global_p05_pair_d,
            "replacements": dedup_replacements,
        },
        "adjacent_ssim_stats": {
            "d_p95_cap": round(d_p95, 4),
            "adj_c_median": round(float(np.median(adj_c_nz)), 4),
            "adj_d_median": round(float(np.median(adj_d_nz)), 4),
            "adj_d_p95": round(float(np.percentile(adj_d_nz, 95)), 4),
            "adj_d_max": round(float(adj_d_nz.max()), 4),
        },
        "inter_keyframe_changed_patch_fraction": [round(v, 4) for v in step_c],
        "inter_keyframe_mean_dissimilarity": [round(v, 4) for v in step_d],
        "timing_seconds": {
            "load_and_patchify": round(t_load, 2),
            "adjacent_ssim": round(t_ssim, 2),
            "total": round(elapsed, 2),
        },
    }
    return selected, selected_native, diagnostics


def select_from_image_dir(
    images_dir: str | Path,
    num_frames: int | str = "auto",
    max_frames: int | None = None,
    *,
    candidate_files: list[str] | None = None,
    compression: float = 0.05,
    patch_size: int = 32,
    analysis_width: int = 384,
    dedup_dissim: float = 0.22,
    max_candidates: int = 3000,
) -> dict:
    """Select representative frames from a directory of images (or an ordered subset)."""
    t0 = time.perf_counter()
    images_dir = Path(images_dir).resolve()
    all_files = list(candidate_files) if candidate_files is not None else list_image_files(images_dir)
    total = len(all_files)
    if total < 2:
        raise ValueError(f"Expected at least 2 images in {images_dir}, found {total}")

    stride = max(1, math.ceil(total / max_candidates)) if total > max_candidates else 1
    cand_native_ids = list(range(0, total, stride))
    cand_files = [all_files[i] for i in cand_native_ids]

    patches, means, vars_, sharpness, mean_luma, patch_texture, active_patch_frac, grid_meta = (
        _load_image_dir_features(images_dir, cand_files, analysis_width, patch_size)
    )
    t_load = time.perf_counter() - t0

    _, selected_native, diagnostics = _select_core(
        patches,
        means,
        vars_,
        sharpness,
        mean_luma,
        patch_texture,
        active_patch_frac,
        cand_native_ids,
        total,
        num_frames,
        max_frames,
        compression,
        dedup_dissim,
        grid_meta,
        stride,
        t_load,
        t0,
        labels=cand_files,
    )
    return {
        "schema_version": 1,
        "method": "ssim_adaptive",
        "source_kind": "image_dir",
        "source": str(images_dir),
        "total_frames": total,
        "num_frames": len(selected_native),
        "indices": selected_native,
        "frames": [all_files[i] for i in selected_native],
        "diagnostics": diagnostics,
    }


def select_from_video(
    video_path: str | Path,
    num_frames: int | str = "auto",
    max_frames: int | None = None,
    *,
    compression: float = 0.05,
    patch_size: int = 32,
    analysis_width: int = 384,
    dedup_dissim: float = 0.22,
    max_candidates: int = 1500,
) -> dict:
    """Select representative native frame IDs from a video file."""
    t0 = time.perf_counter()
    video_path = Path(video_path).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    (
        patches,
        means,
        vars_,
        sharpness,
        mean_luma,
        patch_texture,
        active_patch_frac,
        cand_native_ids,
        total_frames,
        fps,
        stride,
        grid_meta,
    ) = _load_video_features(video_path, analysis_width, patch_size, max_candidates=max_candidates)
    t_load = time.perf_counter() - t0

    _, selected_native, diagnostics = _select_core(
        patches,
        means,
        vars_,
        sharpness,
        mean_luma,
        patch_texture,
        active_patch_frac,
        cand_native_ids,
        total_frames,
        num_frames,
        max_frames,
        compression,
        dedup_dissim,
        grid_meta,
        stride,
        t_load,
        t0,
    )
    return {
        "schema_version": 1,
        "method": "ssim_adaptive",
        "source_kind": "video",
        "source": str(video_path),
        "total_frames": total_frames,
        "source_fps": fps,
        "num_frames": len(selected_native),
        "indices": selected_native,
        "diagnostics": diagnostics,
    }


def parse_num_frames(value: str) -> int | str:
    text = value.strip().lower()
    if text == "auto":
        return "auto"
    try:
        num = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected 'auto' or integer >= 2, got {value!r}") from exc
    if num < 2:
        raise argparse.ArgumentTypeError(f"Frame count must be >= 2, got {num}")
    return num


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Input image directory or video file")
    parser.add_argument("--num-frames", type=parse_num_frames, default="auto", help="'auto' or integer >= 2")
    parser.add_argument("--max-frames", type=int, default=None, help="Override VRAM-aware cap for 'auto'")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--compression", type=float, default=0.05)
    parser.add_argument("--patch-size", type=int, default=32)
    parser.add_argument("--analysis-width", type=int, default=384)
    parser.add_argument("--dedup-dissim", type=float, default=0.22)
    args = parser.parse_args(argv)

    src = args.source.resolve()
    if src.is_dir():
        result = select_from_image_dir(
            src,
            num_frames=args.num_frames,
            max_frames=args.max_frames,
            compression=args.compression,
            patch_size=args.patch_size,
            analysis_width=args.analysis_width,
            dedup_dissim=args.dedup_dissim,
        )
    elif src.is_file():
        result = select_from_video(
            src,
            num_frames=args.num_frames,
            max_frames=args.max_frames,
            compression=args.compression,
            patch_size=args.patch_size,
            analysis_width=args.analysis_width,
            dedup_dissim=args.dedup_dissim,
        )
    else:
        parser.error(f"Input path does not exist: {src}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    diag = result["diagnostics"]
    tf = diag["tail_filter"]
    print(
        f"Selected {result['num_frames']}/{result['total_frames']} frames "
        f"(mode={diag['mode']}, arc={diag['total_weighted_arc']}, "
        f"tail_start={tf['tail_start_index']}, excluded={tf['tail_excluded_count']}, "
        f"dedup={diag['deduplication']['num_replacements']}, "
        f"elapsed={diag['timing_seconds']['total']}s)"
    )


if __name__ == "__main__":
    main()
