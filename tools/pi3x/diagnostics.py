#!/usr/bin/env python3
"""Deterministic post-reconstruction diagnostics for Pi3X bundles."""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np

VOXEL_SIZE_M = 0.15
_NEIGHBOR_OFFSETS = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0)
)


def _largest_component_fraction(vertices: np.ndarray, voxel_size: float = VOXEL_SIZE_M) -> float:
    """Fast O(M) 26-connected 3D voxel-grid largest component fraction."""
    if vertices.size == 0:
        return 0.0
    vox = np.floor(vertices / voxel_size).astype(np.int64)
    unique_vox, counts = np.unique(vox, axis=0, return_counts=True)
    voxel_counts = {
        (int(v[0]), int(v[1]), int(v[2])): int(c)
        for v, c in zip(unique_vox, counts)
    }
    visited: set[tuple[int, int, int]] = set()
    largest = 0
    for start in voxel_counts:
        if start in visited:
            continue
        comp_pts = 0
        queue = deque([start])
        visited.add(start)
        while queue:
            x, y, z = queue.popleft()
            comp_pts += voxel_counts[(x, y, z)]
            for dx, dy, dz in _NEIGHBOR_OFFSETS:
                nb = (x + dx, y + dy, z + dz)
                if nb in voxel_counts and nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        if comp_pts > largest:
            largest = comp_pts
    return float(largest) / float(len(vertices))


def _render_bev(
    out_path: Path,
    vertices: np.ndarray,
    colors: np.ndarray | None,
    cam_xyz: np.ndarray,
    jump_pairs: list[dict],
    summary_line: str,
) -> tuple[str | None, str | None]:
    """Render 3-panel XY / XZ / YZ diagnostic plot with headless Agg."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return None, f"matplotlib unavailable: {exc}"

    try:
        n_pts = len(vertices)
        max_plot = 60000
        if n_pts > max_plot:
            idx = np.random.default_rng(42).choice(n_pts, max_plot, replace=False)
            pts = vertices[idx]
            cols = colors[idx] if colors is not None else None
        else:
            pts = vertices
            cols = colors

        if cols is not None:
            rgb = np.asarray(cols, dtype=np.float32)
            if rgb.size > 0 and rgb.max() > 1.0:
                rgb = rgb / 255.0
            rgb = np.clip(rgb, 0.0, 1.0)
        else:
            rgb = "steelblue"

        fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=130)
        panels = [
            (0, 1, "XY Plan (Top-Down)", "X (m)", "Y (m)", False),
            (0, 2, "XZ Front Elevation", "X (m)", "Z (m)", True),
            (1, 2, "YZ Side Elevation", "Y (m)", "Z (m)", True),
        ]
        n_cam = len(cam_xyz)
        cam_order = np.arange(n_cam)

        for ax, (ix, iy, title, xl, yl, show_floor) in zip(axes, panels):
            if len(pts) > 0:
                ax.scatter(pts[:, ix], pts[:, iy], c=rgb, s=0.4, alpha=0.55, linewidths=0, rasterized=True)
            if n_cam > 1:
                ax.plot(cam_xyz[:, ix], cam_xyz[:, iy], color="#1f77b4", lw=1.2, alpha=0.85, zorder=4)
            if n_cam > 0:
                ax.scatter(
                    cam_xyz[:, ix],
                    cam_xyz[:, iy],
                    c=cam_order,
                    cmap="viridis",
                    s=18,
                    edgecolors="black",
                    linewidths=0.4,
                    zorder=5,
                )
            for jp in jump_pairs:
                a, b = jp["slot_a"], jp["slot_b"]
                ax.plot(
                    [cam_xyz[a, ix], cam_xyz[b, ix]],
                    [cam_xyz[a, iy], cam_xyz[b, iy]],
                    color="red",
                    lw=2.0,
                    linestyle="--",
                    zorder=6,
                )
            if show_floor:
                ax.axhline(0.0, color="red", linestyle="--", lw=1.1, alpha=0.85, label="Z=0 floor")
                ax.legend(loc="upper right", fontsize=8, framealpha=0.75)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel(xl, fontsize=9)
            ax.set_ylabel(yl, fontsize=9)
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(True, alpha=0.25, linewidth=0.5)

        fig.suptitle(summary_line, fontsize=10, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out_path)
        plt.close(fig)
        return str(out_path), None
    except Exception as exc:
        return None, f"plot failed: {exc}"


def diagnose_bundle(bundle_dir: str | Path) -> dict:
    """Compute Pi3X post-reconstruction diagnostics, render BEV, and write diagnostics.json."""
    bundle_dir = Path(bundle_dir).resolve()
    cameras = json.loads((bundle_dir / "cameras.json").read_text())
    run_report = json.loads((bundle_dir / "run_report.json").read_text())
    selection_path = bundle_dir / "selection.json"
    selection = json.loads(selection_path.read_text()) if selection_path.is_file() else None

    with np.load(bundle_dir / "reference_samples.npz", allow_pickle=False) as samples:
        vertices = np.asarray(samples["vertices"], dtype=np.float64)
        colors = np.asarray(samples["colors"]) if "colors" in samples.files else None

    finite_mask = np.isfinite(vertices).all(axis=1)
    vertices = vertices[finite_mask]
    if colors is not None:
        colors = colors[finite_mask]

    frames = cameras.get("frames", [])
    num_cameras = len(frames)
    cam_xyz = (
        np.asarray([np.asarray(f["c2w"], dtype=np.float64)[:3, 3] for f in frames], dtype=np.float64)
        if num_cameras > 0
        else np.zeros((0, 3), dtype=np.float64)
    )
    cam_z = cam_xyz[:, 2] if num_cameras > 0 else np.zeros(0, dtype=np.float64)

    floor_raw = cameras.get("floor_alignment") or run_report.get("floor_alignment") or {}
    support_points = int(floor_raw.get("sampled_inliers", 0) or 0)
    res_block = floor_raw.get("plane_residual_predicted_m") or {}
    residual_median_m = (
        float(res_block["median"]) if res_block.get("median") is not None else None
    )

    cam_h_min = float(cam_z.min()) if cam_z.size else None
    cam_h_max = float(cam_z.max()) if cam_z.size else None
    cam_h_med = float(np.median(cam_z)) if cam_z.size else None

    floor_alignment = {
        "status": floor_raw.get("status"),
        "support_points": support_points,
        "residual_median_m": round(residual_median_m, 6) if residual_median_m is not None else None,
        "camera_height_min_m": round(cam_h_min, 4) if cam_h_min is not None else None,
        "camera_height_max_m": round(cam_h_max, 4) if cam_h_max is not None else None,
        "camera_height_median_m": round(cam_h_med, 4) if cam_h_med is not None else None,
    }

    if num_cameras >= 2:
        steps = np.linalg.norm(np.diff(cam_xyz, axis=0), axis=1)
        step_med = float(np.median(steps))
        step_p95 = float(np.percentile(steps, 95))
        step_max = float(steps.max())
        jump_thresh = max(2.0, 5.0 * step_med)
        jump_pairs = [
            {
                "slot_a": int(i),
                "slot_b": int(i + 1),
                "source_frame_a": int(frames[i]["source_frame"]),
                "source_frame_b": int(frames[i + 1]["source_frame"]),
                "step_m": round(float(s), 4),
            }
            for i, s in enumerate(steps)
            if float(s) > jump_thresh
        ]
    else:
        step_med = 0.0
        step_p95 = 0.0
        step_max = 0.0
        jump_pairs = []

    largest_comp = _largest_component_fraction(vertices, voxel_size=VOXEL_SIZE_M)
    if len(vertices) > 0:
        vmin = vertices.min(axis=0)
        vmax = vertices.max(axis=0)
        bbox_xyz_m = {
            "min": [round(float(x), 4) for x in vmin],
            "max": [round(float(x), 4) for x in vmax],
            "extent": [round(float(x), 4) for x in (vmax - vmin)],
        }
    else:
        bbox_xyz_m = {"min": None, "max": None, "extent": None}

    retained_fraction = run_report.get("retained_fraction")
    if retained_fraction is not None:
        retained_fraction = float(retained_fraction)

    # Anomaly detection (non-paranoid physical sanity checks)
    anomalies: list[dict] = []
    if cam_h_med is not None and (cam_h_med < 0.55 or cam_h_min < 0.25 or cam_h_max > 3.0):
        reasons = []
        if cam_h_med < 0.55:
            reasons.append(f"median={cam_h_med:.3f}m < 0.55m")
        if cam_h_min < 0.25:
            reasons.append(f"min={cam_h_min:.3f}m < 0.25m")
        if cam_h_max > 3.0:
            reasons.append(f"max={cam_h_max:.3f}m > 3.0m")
        anomalies.append({
            "code": "floor_height_implausible",
            "detail": "Aligned camera heights outside plausible standing/handheld range: " + ", ".join(reasons),
            "value": {
                "min_m": round(cam_h_min, 4),
                "median_m": round(cam_h_med, 4),
                "max_m": round(cam_h_max, 4),
            },
            "threshold": {"min_m_ge": 0.25, "median_m_ge": 0.55, "max_m_le": 3.0},
        })

    if support_points < 200 or (residual_median_m is not None and residual_median_m > 0.03):
        reasons = []
        if support_points < 200:
            reasons.append(f"support_points={support_points} < 200")
        if residual_median_m is not None and residual_median_m > 0.03:
            reasons.append(f"residual_median_m={residual_median_m:.4f}m > 0.03m")
        anomalies.append({
            "code": "floor_residual_high",
            "detail": "Floor plane alignment weak or high residual: " + ", ".join(reasons),
            "value": {
                "support_points": support_points,
                "residual_median_m": round(residual_median_m, 6) if residual_median_m is not None else None,
            },
            "threshold": {"support_points_ge": 200, "residual_median_m_le": 0.03},
        })

    jump_ratio_thresh = 8.0 * max(step_med, 0.15)
    if step_max > 3.0 and step_max > jump_ratio_thresh:
        anomalies.append({
            "code": "trajectory_jump",
            "detail": f"Max camera step {step_max:.3f}m exceeds 3.0m and 8x median ({jump_ratio_thresh:.3f}m)",
            "value": round(step_max, 4),
            "threshold": {"abs_m": 3.0, "relative_m": round(jump_ratio_thresh, 4)},
        })

    if largest_comp < 0.85:
        anomalies.append({
            "code": "fragmented_cloud",
            "detail": f"Largest 15cm voxel component holds only {largest_comp:.1%} of points (< 85%)",
            "value": round(largest_comp, 4),
            "threshold": 0.85,
        })

    if retained_fraction is not None and retained_fraction < 0.25:
        anomalies.append({
            "code": "low_retention",
            "detail": f"Retained high-confidence point fraction {retained_fraction:.1%} < 25%",
            "value": round(retained_fraction, 4),
            "threshold": 0.25,
        })

    needs_review = bool(anomalies)
    status_tag = (
        "NEEDS REVIEW: " + ", ".join(a["code"] for a in anomalies)
        if needs_review
        else "OK"
    )
    med_str = f"{cam_h_med:.2f}m" if cam_h_med is not None else "n/a"
    ret_str = f"{retained_fraction:.1%}" if retained_fraction is not None else "n/a"
    summary_line = (
        f"{bundle_dir.name} | cams={num_cameras} | camZ_med={med_str} | "
        f"comp={largest_comp:.1%} | ret={ret_str} | {status_tag}"
    )

    bev_path, bev_err = _render_bev(
        bundle_dir / "diagnostics_bev.png",
        vertices,
        colors,
        cam_xyz,
        jump_pairs,
        summary_line,
    )

    payload = {
        "schema_version": 1,
        "bundle_dir": str(bundle_dir),
        "num_cameras": num_cameras,
        "num_reference_points": int(len(vertices)),
        "retained_fraction": round(retained_fraction, 6) if retained_fraction is not None else None,
        "floor_alignment": floor_alignment,
        "camera_step_median_m": round(step_med, 4),
        "camera_step_p95_m": round(step_p95, 4),
        "camera_step_max_m": round(step_max, 4),
        "jump_pairs": jump_pairs,
        "largest_component_fraction": round(largest_comp, 6),
        "voxel_size_m": VOXEL_SIZE_M,
        "bbox_xyz_m": bbox_xyz_m,
        "needs_review": needs_review,
        "anomalies": anomalies,
        "bev_plot": bev_path,
    }
    if bev_err is not None:
        payload["bev_plot_warning"] = bev_err
    if selection is not None:
        tf = (selection.get("diagnostics") or {}).get("tail_filter") or {}
        payload["selection_summary"] = {
            "method": selection.get("method"),
            "num_frames": selection.get("num_frames"),
            "total_frames": selection.get("total_frames"),
            "tail_start_index": tf.get("tail_start_index"),
            "tail_excluded_count": tf.get("tail_excluded_count"),
        }

    (bundle_dir / "diagnostics.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle_dir", type=Path, help="Path to Pi3X output bundle directory")
    args = parser.parse_args(argv)
    result = diagnose_bundle(args.bundle_dir)
    codes = [a["code"] for a in result["anomalies"]]
    print(
        f"diagnostics.json written to {args.bundle_dir}: "
        f"needs_review={result['needs_review']}, anomalies={codes}, "
        f"cam_h={result['floor_alignment']['camera_height_min_m']}/"
        f"{result['floor_alignment']['camera_height_median_m']}/"
        f"{result['floor_alignment']['camera_height_max_m']}m, "
        f"largest_comp={result['largest_component_fraction']:.3f}"
    )


if __name__ == "__main__":
    main()
