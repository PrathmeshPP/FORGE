"""
Generalized Dense Global SfM (pycolmap 4.2.1 SIFT + Sequential Matching + Global BA)
paired with VGGT-Omega dense depth (per-frame median scale-aligned to COLMAP 3D points)
and fused into one global Open3D ScalableTSDFVolume + 8K V3 photographic texture atlas.
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pycolmap
import torch
from scipy.spatial import cKDTree

REPO_ROOT = Path(r"C:\Users\25beevdt025\Desktop\FORGE")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_nov1_191043_v3_reconstruction import V3PhotographicTextureEngine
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
    parser.add_argument("--max-fuse-frames", type=int, default=115)
    parser.add_argument("--exhaustive", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    video_path = args.video.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    video_sha = sha256_file(video_path)
    print(f"[COLMAP+VGGT] Input: {video_path.name} (SHA-256: {video_sha})")

    all_frames = extract_sharp_frames(video_path, out_dir / "frames", target_frames=336)

    colmap_ws = out_dir / "colmap_ws"
    img_dir = colmap_ws / "images"
    db_path = colmap_ws / "database.db"
    sparse_dir = colmap_ws / "sparse"

    if not db_path.exists():
        if colmap_ws.exists():
            shutil.rmtree(colmap_ws)
        img_dir.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(all_frames):
            shutil.copy2(p, img_dir / f"img_{i:04d}.png")
        print(f"[COLMAP+VGGT] Extracting SIFT & matching {len(all_frames)} frames...")
        pycolmap.extract_features(db_path, img_dir, camera_mode=pycolmap.CameraMode.SINGLE)
        if args.exhaustive:
            pycolmap.match_exhaustive(db_path)
        else:
            pairing = pycolmap.SequentialPairingOptions(overlap=35, quadratic_overlap=True)
            pycolmap.match_sequential(db_path, pairing_options=pairing)
    else:
        print("[COLMAP+VGGT] Reusing existing COLMAP database.db...")
        if args.exhaustive:
            print("[COLMAP+VGGT] Running exhaustive matching for full loop closure...")
            pycolmap.match_exhaustive(db_path)

    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    pipe_opts = pycolmap.IncrementalPipelineOptions()
    pipe_opts.min_num_matches = 10
    pipe_opts.mapper.init_min_num_inliers = 50
    pipe_opts.mapper.abs_pose_min_num_inliers = 12
    pipe_opts.mapper.abs_pose_min_inlier_ratio = 0.15
    reconstructions = pycolmap.incremental_mapping(db_path, img_dir, sparse_dir, options=pipe_opts)
    assert len(reconstructions) > 0, "pycolmap produced no reconstructions!"

    best_id = max(reconstructions.keys(), key=lambda k: len(reconstructions[k].images))
    rec = reconstructions[best_id]
    print(
        f"[COLMAP+VGGT] pycolmap: {len(rec.images)}/{len(all_frames)} images registered, "
        f"{len(rec.points3D):,} 3D pts, mean_reproj_err={rec.compute_mean_reprojection_error():.3f}px"
    )

    name_to_img = {img.name: img for img in rec.images.values()}
    all_reg_idx = [i for i in range(len(all_frames)) if f"img_{i:04d}.png" in name_to_img]
    if len(all_reg_idx) > args.max_fuse_frames:
        pick = np.linspace(0, len(all_reg_idx) - 1, args.max_fuse_frames, dtype=int)
        sel_idx = [all_reg_idx[k] for k in pick]
    else:
        sel_idx = all_reg_idx
    sel_frames = [all_frames[i] for i in sel_idx]

    config = IndoorPipelineConfig(meshing_method="tsdf", tsdf_voxel_length=0.012)
    engine = IndoorReconstructionEngine(config)
    win_res = engine.run_overlapping_windows(
        image_paths=[str(p) for p in sel_frames],
        window_size=6,
        overlap=3,
        checkpoint_path=str(DEFAULT_CHECKPOINT_PATH),
    )
    depth_vggt = np.asarray(win_res["depth"], dtype=np.float32)
    conf_vggt = np.asarray(win_res["confidence"], dtype=np.float32)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    H_inf, W_inf = depth_vggt[0].squeeze().shape[:2]

    extrinsics_list, intrinsics_list, depth_aligned_list, conf_list, frames_bgr, scale_factors = [], [], [], [], [], []
    for j, orig_i in enumerate(sel_idx):
        p = all_frames[orig_i]
        cimg = name_to_img[f"img_{orig_i:04d}.png"]
        cam = rec.cameras[cimg.camera_id]
        sx, sy = W_inf / float(cam.width), H_inf / float(cam.height)
        fx, fy, cx, cy = cam.focal_length_x * sx, cam.focal_length_y * sy, cam.principal_point_x * sx, cam.principal_point_y * sy
        K_inf = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

        cfw = cimg.cam_from_world()
        R = cfw.rotation.matrix().astype(np.float32)
        t = cfw.translation.astype(np.float32).reshape(3, 1)
        ext = np.hstack([R, t])

        d_raw = depth_vggt[j].squeeze()
        c_raw = conf_vggt[j].squeeze()
        ratios = []
        for p2d in cimg.points2D:
            if not p2d.has_point3D():
                continue
            u, v = int(round(p2d.xy[0] * sx)), int(round(p2d.xy[1] * sy))
            if 0 <= u < W_inf and 0 <= v < H_inf:
                dv = float(d_raw[v, u])
                if dv > 0.15 and c_raw[v, u] >= 0.5:
                    pt3 = rec.points3D[p2d.point3D_id].xyz
                    z_colmap = float((R @ pt3 + t.ravel())[2])
                    if z_colmap > 0.15:
                        ratios.append(z_colmap / dv)
        med_scale = float(np.median(ratios)) if len(ratios) >= 10 else None
        scale_factors.append(med_scale)

        extrinsics_list.append(ext)
        intrinsics_list.append(K_inf)
        depth_aligned_list.append(d_raw[..., None].astype(np.float32))
        conf_list.append(c_raw)
        frames_bgr.append(cv2.imread(str(p)))

    valid_scales = [s for s in scale_factors if s is not None]
    fallback_scale = float(np.median(valid_scales)) if valid_scales else 1.0
    for idx_s, s in enumerate(scale_factors):
        use_s = s if s is not None else fallback_scale
        depth_aligned_list[idx_s] = (depth_aligned_list[idx_s] * use_s).astype(np.float32)
        scale_factors[idx_s] = use_s

    extrinsics = np.array(extrinsics_list, dtype=np.float32)
    intrinsics = np.array(intrinsics_list, dtype=np.float32)
    depth_maps = np.array(depth_aligned_list, dtype=np.float32)
    confidence_maps = np.array(conf_list, dtype=np.float32)

    global_scale = 2.0 / max(0.2, float(np.median(depth_maps[depth_maps > 0.1])))
    extrinsics[:, :3, 3] *= global_scale
    depth_maps *= global_scale
    print(f"[COLMAP+VGGT] Aligned {len(sel_frames)} frames (scale_factors median={np.median(scale_factors):.3f}, global_scale={global_scale:.3f})")

    clean_pts, clean_cols, _, pcd_stats = engine.backproject_indoor_pcd(
        frames_bgr=frames_bgr,
        depth_maps=depth_maps,
        confidence_maps=confidence_maps,
        extrinsics=extrinsics,
        intrinsics=intrinsics,
    )
    cam_centers = [(-extrinsics[i, :3, :3].T @ extrinsics[i, :3, 3]).astype(np.float32) for i in range(len(extrinsics))]
    plane_results = engine.detect_room_planes(clean_pts, cam_centers=cam_centers, extrinsics=extrinsics)
    (out_dir / "plane_detection.json").write_text(json.dumps(plane_results, indent=2), encoding="utf-8")

    horiz_floors = [p for p in plane_results.get("detected_planes", []) if p.get("type") == "horizontal_floor"]
    if horiz_floors:
        R_floor = compute_floor_leveling_rotation(np.array(horiz_floors[0]["normal"])).astype(np.float32)
        clean_pts = (R_floor @ clean_pts.T).T.astype(np.float32)
        cam_centers = [(R_floor @ c).astype(np.float32) for c in cam_centers]
        for i in range(len(extrinsics)):
            extrinsics[i, :3, :3] = extrinsics[i, :3, :3] @ R_floor.T

    save_ply(clean_pts, clean_cols, str(out_dir / "clean_points_leveled.ply"))

    cam_arr = np.array(cam_centers, dtype=np.float32)
    half = len(cam_arr) // 2
    d_out = cKDTree(cam_arr[:half]).query(clean_pts, k=1)[0]
    d_ret = cKDTree(cam_arr[half:]).query(clean_pts, k=1)[0]
    out_pts = clean_pts[d_out < d_ret - 0.04]
    ret_pts = clean_pts[d_ret < d_out - 0.04]
    floor_thresh = np.percentile(clean_pts[:, 1], 25)
    out_f = out_pts[out_pts[:, 1] < floor_thresh] if len(out_pts) > 0 else np.zeros((0, 3))
    ret_f = ret_pts[ret_pts[:, 1] < floor_thresh] if len(ret_pts) > 0 else np.zeros((0, 3))
    floor_diff = abs(float(np.median(out_f[:, 1]) - np.median(ret_f[:, 1]))) if (len(out_f) > 20 and len(ret_f) > 20) else 0.0

    xmin, zmin = clean_pts[:, 0].min() - 0.2, clean_pts[:, 2].min() - 0.2
    xmax, zmax = clean_pts[:, 0].max() + 0.2, clean_pts[:, 2].max() + 0.2
    W, H = 900, 900
    img = np.full((H, W, 3), 24, dtype=np.uint8)
    def to_px(xz):
        u = np.clip(((xz[:, 0] - xmin) / (xmax - xmin) * (W - 1)).astype(np.int32), 0, W - 1)
        v = np.clip(((xz[:, 1] - zmin) / (zmax - zmin) * (H - 1)).astype(np.int32), 0, H - 1)
        return u, v
    if len(out_pts) > 0:
        u, v = to_px(out_pts[::2, [0, 2]]); img[v, u] = (220, 180, 40)
    if len(ret_pts) > 0:
        u, v = to_px(ret_pts[::2, [0, 2]]); img[v, u] = (40, 110, 255)
    uo, vo = to_px(cam_arr[:half, [0, 2]]); ur, vr = to_px(cam_arr[half:, [0, 2]])
    for k in range(len(uo) - 1): cv2.line(img, (int(uo[k]), int(vo[k])), (int(uo[k+1]), int(vo[k+1])), (255, 80, 0), 2)
    for k in range(len(ur) - 1): cv2.line(img, (int(ur[k]), int(vr[k])), (int(ur[k+1]), int(vr[k+1])), (0, 0, 255), 2)
    cv2.putText(img, f"{video_path.stem} (Dense COLMAP+VGGT): First Half (Cyan) vs Second Half (Orange)", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 2)
    cv2.imwrite(str(out_dir / "pre_tsdf_outward_vs_return_top.png"), img)

    pcd_span = float(np.max(pcd_stats["extents"])) if "extents" in pcd_stats else 4.0
    adaptive_voxel = max(0.010, min(0.016, pcd_span / 350.0))
    sdf_trunc = max(0.035, adaptive_voxel * 3.0)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=adaptive_voxel, sdf_trunc=sdf_trunc, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    for i in range(len(sel_frames)):
        im_rgb = cv2.cvtColor(cv2.resize(frames_bgr[i], (W_inf, H_inf)), cv2.COLOR_BGR2RGB)
        d, c = depth_maps[i].squeeze(), confidence_maps[i].squeeze()
        valid = (d >= 0.2) & (d <= 8.0) & (c >= 0.65)
        d_clean = np.where(valid, d, 0.0).astype(np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(im_rgb), o3d.geometry.Image(d_clean),
            depth_scale=1.0, depth_trunc=8.0, convert_rgb_to_intensity=False,
        )
        pinhole = o3d.camera.PinholeCameraIntrinsic(W_inf, H_inf, intrinsics[i, 0, 0], intrinsics[i, 1, 1], intrinsics[i, 0, 2], intrinsics[i, 1, 2])
        ext4 = np.eye(4); ext4[:3, :] = extrinsics[i]
        volume.integrate(rgbd, pinhole, ext4)

    mesh_raw = volume.extract_triangle_mesh()
    o3d.io.write_triangle_mesh(str(out_dir / "mesh_tsdf_raw.ply"), mesh_raw)
    mesh_clean = o3d.geometry.TriangleMesh(mesh_raw)
    mesh_clean.remove_non_manifold_edges(); mesh_clean.remove_degenerate_triangles()
    mesh_clean.remove_duplicated_vertices(); mesh_clean.remove_duplicated_triangles()
    clusters, counts, _ = mesh_clean.cluster_connected_triangles()
    keep_clusters = np.where(np.asarray(counts) >= config.min_cluster_faces)[0]
    mesh_clean.remove_triangles_by_mask(~np.isin(np.asarray(clusters), keep_clusters))
    mesh_clean.remove_unreferenced_vertices()
    if len(mesh_clean.triangles) > 450000:
        mesh_final = mesh_clean.simplify_quadric_decimation(target_number_of_triangles=450000)
    else:
        mesh_final = mesh_clean
    mesh_final.compute_vertex_normals(); mesh_final.compute_triangle_normals()
    o3d.io.write_triangle_mesh(str(out_dir / "mesh_tsdf_cleaned.ply"), mesh_final)

    tex_engine = V3PhotographicTextureEngine(
        mesh=mesh_final, extrinsics=extrinsics, intrinsics=intrinsics,
        frame_paths=sel_frames, depth_maps=depth_maps, floor_rotation=np.eye(3), min_cos_theta=0.15,
    )
    best_cams, _, _ = tex_engine.compute_face_visibility_and_best_cameras([100.0] * len(sel_frames))
    atlas_path = out_dir / "texture_atlas.png"
    tile_rects, _ = tex_engine.synthesize_aspect_preserving_8k_atlas(best_cams, atlas_path, atlas_size=8192)
    tex_engine.export_v3_deliverables(out_dir, "room_photographic_model", best_cams, tile_rects, atlas_path, atlas_size=8192)

    glb_path = out_dir / "room_photographic_model.glb"
    report = {
        "attempt": "colmap_dense_tsdf",
        "source_video": str(video_path),
        "source_video_sha256": video_sha,
        "colmap_registered_frames": len(rec.images),
        "total_extracted_frames": len(all_frames),
        "fused_frames": len(sel_frames),
        "colmap_points3d": len(rec.points3D),
        "colmap_mean_reproj_error_px": round(float(rec.compute_mean_reprojection_error()), 4),
        "outward_vs_return_floor_diff_model_units": round(floor_diff, 4),
        "voxel_length_m": float(adaptive_voxel),
        "vertices": int(len(mesh_final.vertices)),
        "triangles": int(len(mesh_final.triangles)),
        "glb_path": str(glb_path),
        "glb_size_bytes": int(glb_path.stat().st_size),
        "glb_sha256": sha256_file(glb_path),
        "total_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[COLMAP+VGGT] DONE {video_path.name} in {report['total_sec']}s! reg={len(rec.images)}/{len(all_frames)}, reproj={report['colmap_mean_reproj_error_px']}px, GLB={glb_path.stat().st_size/1024**2:.2f}MB, sha256={report['glb_sha256']}")


if __name__ == "__main__":
    main()

