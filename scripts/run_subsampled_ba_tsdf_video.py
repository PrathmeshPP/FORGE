"""
Exact b314_alignment_fix_20261129_1826 (attempt_01_subsampled_ba) pipeline:
1. OpenCV sharp frame extraction (~336 frames, subsampled ::3 -> ~112 frames / ~37 windows)
2. VGGT-Omega overlapping windows (window_size=6, overlap=3) + Umeyama Sim(3)
3. Global Pose-Graph Loop Closure & Held-Out Validated BA (run_global_alignment_and_validated_ba)
4. Backproject & Floor Leveling (R_floor applied once) + early-vs-late top-down overlay
5. One global Open3D ScalableTSDFVolume (voxel_length=0.012, sdf_trunc=0.048) -> extract_triangle_mesh
   (Poisson, selective fusion, and PointTriNet disabled)
6. V3PhotographicTextureEngine 8K atlas & GLB export.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

REPO_ROOT = Path(r"C:\Users\25beevdt025\Desktop\FORGE")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_nov1_191043_v3_reconstruction import V3PhotographicTextureEngine
from src.reconstruction.global_alignment_ba import (
    AlignmentQAThresholds,
    run_global_alignment_and_validated_ba,
)
from src.reconstruction.indoor_pipeline import (
    IndoorPipelineConfig,
    IndoorReconstructionEngine,
    compute_floor_leveling_rotation,
)
from src.reconstruction.point_cloud import save_ply
from src.vggt.inference import DEFAULT_CHECKPOINT_PATH


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def extract_sharp_frames(video_path: Path, frames_dir: Path, target_frames: int = 336, max_long_edge: int = 1280) -> list[Path]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(frames_dir.glob("frame_*.png"))
    if len(existing) >= 100:
        print(f"[Frames] Reusing {len(existing)} existing frames in {frames_dir}")
        return existing

    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Cannot open video: {video_path}"
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    bin_size = max(1, total // target_frames)

    saved: list[Path] = []
    idx = 0
    bin_idx = 0
    best_score = -1.0
    best_frame = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % 3 == 0 or (idx + 1) % bin_size == 0:
            small = cv2.resize(frame, (240, 426))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if score > best_score:
                best_score = score
                best_frame = frame

        if (idx + 1) % bin_size == 0 and best_frame is not None:
            h, w = best_frame.shape[:2]
            if max(h, w) > max_long_edge:
                scale = max_long_edge / float(max(h, w))
                best_frame = cv2.resize(best_frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
            out_p = frames_dir / f"frame_{bin_idx:04d}.png"
            cv2.imwrite(str(out_p), best_frame)
            saved.append(out_p)
            bin_idx += 1
            best_score = -1.0
            best_frame = None
        idx += 1

    cap.release()
    print(f"[Frames] Extracted {len(saved)} sharp frames from {total} total frames ({total/fps:.1f}s)")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    t0 = time.perf_counter()
    video_path = args.video.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    video_sha = sha256_file(video_path)
    print(f"[Subsampled BA] Input: {video_path.name} (SHA-256: {video_sha})")

    all_frames = extract_sharp_frames(video_path, out_dir / "frames", target_frames=336)
    sub_frames = all_frames[::3]  # ~112 frames -> ~37 windows
    image_paths = [str(p) for p in sub_frames]
    print(f"[Subsampled BA] Subsampled {len(all_frames)} -> {len(sub_frames)} frames")

    config = IndoorPipelineConfig(meshing_method="tsdf", tsdf_voxel_length=0.012)
    engine = IndoorReconstructionEngine(config)

    # 1. VGGT-Omega Window Inference + Umeyama Sim(3)
    win_res = engine.run_overlapping_windows(
        image_paths=image_paths,
        window_size=6,
        overlap=3,
        checkpoint_path=str(DEFAULT_CHECKPOINT_PATH),
    )
    extrinsics_base = np.asarray(win_res["extrinsics"], dtype=np.float64)
    intrinsics_infer = np.asarray(win_res["intrinsics"], dtype=np.float64)
    depth_base = np.asarray(win_res["depth"], dtype=np.float32)
    conf_base = np.asarray(win_res["confidence"], dtype=np.float32)
    raw_windows = win_res["raw_windows"]
    window_joins = win_res["window_alignment_manifest"]

    scales = [j.get("scale", 1.0) for j in window_joins]
    non_strong = sum(1 for j in window_joins if j.get("quality_status") != "STRONG")
    print(f"[Subsampled BA] VGGT: {len(raw_windows)} windows, non_strong={non_strong}/{len(window_joins)}, scale=[{min(scales):.3f}, {max(scales):.3f}] (std={np.std(scales):.3f})")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    H_inf, W_inf = depth_base[0].squeeze().shape[:2]
    frames_bgr = [cv2.imread(p) for p in image_paths]
    frames_rgb_infer = [cv2.cvtColor(cv2.resize(im, (W_inf, H_inf)), cv2.COLOR_BGR2RGB) for im in frames_bgr]

    # 2. Global Pose-Graph Loop Closure & Held-Out Validated BA
    extrinsics, depth_maps, confidence_maps, align_rep = run_global_alignment_and_validated_ba(
        raw_windows=raw_windows,
        images_rgb=frames_rgb_infer,
        baseline_extrinsics=extrinsics_base,
        baseline_intrinsics_infer=intrinsics_infer,
        baseline_depths=depth_base,
        baseline_confs=conf_base,
        window_joins_baseline=window_joins,
        dynamic_masks_infer=None,
        enable_pose_graph=True,
        enable_ba=True,
        thresholds=AlignmentQAThresholds(),
    )
    align_dict = align_rep.to_dict()
    (out_dir / "global_alignment_report.json").write_text(json.dumps(align_dict, indent=2), encoding="utf-8")
    (out_dir / "vggt_window_alignment_manifest.json").write_text(json.dumps(window_joins, indent=2), encoding="utf-8")
    print(f"[Subsampled BA] Stage 4: status={align_dict.get('status')}, ba_decision={align_dict.get('ba_decision')}, accepted={align_dict.get('accepted_metrics')}")

    # 3. Backproject & Floor Leveling (R_floor applied once)
    clean_pts, clean_cols, _, _ = engine.backproject_indoor_pcd(
        frames_bgr=frames_bgr,
        depth_maps=depth_maps,
        confidence_maps=confidence_maps,
        extrinsics=extrinsics.astype(np.float32),
        intrinsics=intrinsics_infer.astype(np.float32),
    )
    cam_centers = [(-extrinsics[i, :3, :3].T @ extrinsics[i, :3, 3]).astype(np.float32) for i in range(len(extrinsics))]
    plane_results = engine.detect_room_planes(clean_pts, cam_centers=cam_centers, extrinsics=extrinsics.astype(np.float32))
    (out_dir / "plane_detection.json").write_text(json.dumps(plane_results, indent=2), encoding="utf-8")

    horiz_floors = [p for p in plane_results.get("detected_planes", []) if p.get("type") == "horizontal_floor"]
    if horiz_floors:
        R_floor = compute_floor_leveling_rotation(np.array(horiz_floors[0]["normal"])).astype(np.float32)
        clean_pts = (R_floor @ clean_pts.T).T.astype(np.float32)
        cam_centers = [(R_floor @ c).astype(np.float32) for c in cam_centers]
        for i in range(len(extrinsics)):
            extrinsics[i, :3, :3] = extrinsics[i, :3, :3] @ R_floor.T

    save_ply(clean_pts, clean_cols, str(out_dir / "clean_points_leveled.ply"))

    # Early vs late top-down overlay
    cam_arr = np.array(cam_centers, dtype=np.float32)
    half = len(cam_arr) // 2
    d_early = cKDTree(cam_arr[:half]).query(clean_pts, k=1)[0]
    d_late = cKDTree(cam_arr[half:]).query(clean_pts, k=1)[0]
    early_pts = clean_pts[d_early < d_late - 0.05]
    late_pts = clean_pts[d_late < d_early - 0.05]

    xmin, zmin = clean_pts[:, 0].min() - 0.3, clean_pts[:, 2].min() - 0.3
    xmax, zmax = clean_pts[:, 0].max() + 0.3, clean_pts[:, 2].max() + 0.3
    W, H = 900, 900
    img = np.full((H, W, 3), 24, dtype=np.uint8)
    def to_px(xz):
        u = np.clip(((xz[:, 0] - xmin) / (xmax - xmin) * (W - 1)).astype(np.int32), 0, W - 1)
        v = np.clip(((xz[:, 1] - zmin) / (zmax - zmin) * (H - 1)).astype(np.int32), 0, H - 1)
        return u, v
    if len(early_pts) > 0:
        u, v = to_px(early_pts[::2, [0, 2]])
        img[v, u] = (220, 180, 40)
    if len(late_pts) > 0:
        u, v = to_px(late_pts[::2, [0, 2]])
        img[v, u] = (40, 110, 255)
    ue, ve = to_px(cam_arr[:half, [0, 2]])
    ul, vl = to_px(cam_arr[half:, [0, 2]])
    for k in range(len(ue) - 1):
        cv2.line(img, (int(ue[k]), int(ve[k])), (int(ue[k + 1]), int(ve[k + 1])), (255, 80, 0), 2)
    for k in range(len(ul) - 1):
        cv2.line(img, (int(ul[k]), int(vl[k])), (int(ul[k + 1]), int(vl[k + 1])), (0, 0, 255), 2)
    cv2.putText(img, f"{video_path.stem} (Subsampled BA): Early (Cyan) vs Return (Orange)", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 2)
    cv2.imwrite(str(out_dir / "early_vs_late_top.png"), img)

    # 4. Global Open3D ScalableTSDFVolume (voxel=12mm, sdf_trunc=48mm)
    t_mesh = time.perf_counter()
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=0.012,
        sdf_trunc=0.048,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    for i in range(len(sub_frames)):
        im_rgb = frames_rgb_infer[i]
        d = depth_maps[i].squeeze()
        c = confidence_maps[i].squeeze()
        valid = (d >= config.min_depth) & (d <= config.max_depth) & (c >= config.min_confidence)
        d_clean = np.where(valid, d, 0.0).astype(np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(im_rgb),
            o3d.geometry.Image(d_clean),
            depth_scale=1.0,
            depth_trunc=config.max_depth,
            convert_rgb_to_intensity=False,
        )
        pinhole = o3d.camera.PinholeCameraIntrinsic(
            W_inf, H_inf,
            intrinsics_infer[i, 0, 0], intrinsics_infer[i, 1, 1],
            intrinsics_infer[i, 0, 2], intrinsics_infer[i, 1, 2],
        )
        ext4 = np.eye(4)
        ext4[:3, :] = extrinsics[i]
        volume.integrate(rgbd, pinhole, ext4)

    mesh_raw = volume.extract_triangle_mesh()
    o3d.io.write_triangle_mesh(str(out_dir / "mesh_tsdf_raw.ply"), mesh_raw)
    mesh_clean = o3d.geometry.TriangleMesh(mesh_raw)
    mesh_clean.remove_non_manifold_edges()
    mesh_clean.remove_degenerate_triangles()
    mesh_clean.remove_duplicated_vertices()
    mesh_clean.remove_duplicated_triangles()
    clusters, counts, _ = mesh_clean.cluster_connected_triangles()
    counts = np.asarray(counts)
    keep_clusters = np.where(counts >= config.min_cluster_faces)[0]
    tri_mask = np.isin(np.asarray(clusters), keep_clusters)
    mesh_clean.remove_triangles_by_mask(~tri_mask)
    mesh_clean.remove_unreferenced_vertices()
    if len(mesh_clean.triangles) > 450000:
        mesh_final = mesh_clean.simplify_quadric_decimation(target_number_of_triangles=450000)
    else:
        mesh_final = mesh_clean
    mesh_final.compute_vertex_normals()
    mesh_final.compute_triangle_normals()
    o3d.io.write_triangle_mesh(str(out_dir / "mesh_tsdf_cleaned.ply"), mesh_final)
    print(f"[Subsampled BA] TSDF mesh: {len(mesh_final.vertices):,} verts, {len(mesh_final.triangles):,} tris ({time.perf_counter()-t_mesh:.1f}s)")

    # 5. Bake 8K photographic textures & export GLB
    tex_engine = V3PhotographicTextureEngine(
        mesh=mesh_final,
        extrinsics=extrinsics.astype(np.float32),
        intrinsics=intrinsics_infer.astype(np.float32),
        frame_paths=sub_frames,
        depth_maps=depth_maps,
        floor_rotation=np.eye(3),
        min_cos_theta=0.15,
    )
    best_cams, _, _ = tex_engine.compute_face_visibility_and_best_cameras([100.0] * len(sub_frames))
    atlas_path = out_dir / "texture_atlas.png"
    tile_rects, _ = tex_engine.synthesize_aspect_preserving_8k_atlas(best_cams, atlas_path, atlas_size=8192)
    tex_engine.export_v3_deliverables(out_dir, "room_photographic_model", best_cams, tile_rects, atlas_path, atlas_size=8192)

    glb_path = out_dir / "room_photographic_model.glb"
    report = {
        "attempt": "subsampled_ba_tsdf",
        "source_video": str(video_path),
        "source_video_sha256": video_sha,
        "total_extracted_frames": len(all_frames),
        "num_frames": len(sub_frames),
        "num_windows": len(raw_windows),
        "non_strong_joins": non_strong,
        "scale_min": round(float(min(scales)), 4),
        "scale_max": round(float(max(scales)), 4),
        "scale_std": round(float(np.std(scales)), 4),
        "alignment_status": align_dict.get("status"),
        "ba_decision": align_dict.get("ba_decision"),
        "accepted_metrics": align_dict.get("accepted_metrics"),
        "vertices": int(len(mesh_final.vertices)),
        "triangles": int(len(mesh_final.triangles)),
        "glb_path": str(glb_path),
        "glb_size_bytes": int(glb_path.stat().st_size),
        "glb_sha256": sha256_file(glb_path),
        "total_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "attempt_01_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Subsampled BA] DONE {video_path.name} in {report['total_sec']}s! GLB={glb_path.stat().st_size/1024**2:.2f}MB, sha256={report['glb_sha256']}")


if __name__ == "__main__":
    main()
