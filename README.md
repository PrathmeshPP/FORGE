# F.O.R.G.E. — Fast, Optimised Reconstruction for Geometric Environments

F.O.R.G.E. converts an ordinary handheld smartphone video of an indoor room into a photorealistic, navigable 3D digital twin that runs directly in a web browser. Our Techfest IIT Bombay (Namma Space Round 2) pipeline combines OpenCV keyframe curation, VGGT-Ω geometry estimation, Umeyama Sim(3) + held-out validated bundle adjustment, global Open3D `ScalableTSDFVolume` fusion, targeted PointTriNet local gap repair, and 8K photographic texture baking.

> **[Open the live walkthrough (B-314 Verified Submission)]([PENDING_VERCEL_DEPLOY]/?scene=b314_verified_attempt02)** *(Deployment URL will be updated immediately after Vercel sign-in & deploy)*

![F.O.R.G.E. Explorer — B-314 Verified Submission](docs/images/b314_viewer_preview.png)

## Quick Links
- **Submission Index & Links:** [submission/links.txt](submission/links.txt)
- **Technical Abstract & Capture SOP:** [submission/Technical_Abstract_Round2.md](submission/Technical_Abstract_Round2.md) | [submission/raw_capture/README.txt](submission/raw_capture/README.txt)
- **Raw Capture Log:** [submission/raw_capture/capture_log.csv](submission/raw_capture/capture_log.csv) *(source video SHA-256: `de9ae93a43cb15eaa62339d159d920592439d827a587851c1ed45b5d42052454`)*
- **Narrated Demo Video:** `[PENDING TEAM RECORDING]` — see [submission/video/README.txt](submission/video/README.txt)
- **Downloadable Final B-314 GLB (49.14 MB):** [viewer/public/models/b314_room_photographic_model.glb](viewer/public/models/b314_room_photographic_model.glb) (`SHA-256: a57278a96e395cdfb646fdc32559f0895c362caa26e454dee9637149d5ec8f77`)

---

## Try It (Verified Controls)
- **Orbit Mode (default):** `Left-click + drag` to rotate, `Right-click + drag` to pan, `Scroll wheel` to zoom, or use `Top` / `Front` / `Side` / `Iso` / `Reset` in the bottom toolbar.
- **First-Person Walkthrough:** Click **Enter Walkthrough**, click the viewport to lock the mouse, and use `W` `A` `S` `D` to walk, `U` / `P` to move up/down, `Shift` to sprint, `Mouse` to look, and `ESC` or `G` to exit.
- **Inspection & Minimap:** Press `M` to toggle the top-down floor plan minimap, or toggle **Wireframe** / **Clay** material mode to inspect raw triangle geometry.
- **Scope Note:** B-314 is a single-room reconstruction; multi-floor links, fuzzy POI search, and A\* path routing are not active on this scene.

---

## Verified B-314 Reconstruction Pipeline & Metrics

```text
Smartphone Video (de9ae93a..., 480x854, 4,460 frames, 149.02 s)
  → OpenCV 5.0.0 Frame Selection (88 curated frames / 249 candidates)
  → VGGT-Ω Depth, Confidence & Camera Estimates (29 overlapping windows, 6-frame, overlap=3)
  → Umeyama Sim(3) Window Alignment + Held-Out Validated Bundle Adjustment (ALIGNMENT_PASS, ACCEPTED)
  → One Global Open3D ScalableTSDFVolume (voxel=0.008 m, sdf_trunc=0.025 m, 266,387 base tris)
  → Local PointTriNet Gap Repair (+4,121 accepted tris across 6 gaps = 270,508 final tris)
  → 8K Photographic Texture Bake (8192×8192 atlas, 88 cameras) → GLB (49.14 MB) → Three.js Viewer
```

- **Screened Poisson:** Explicitly **excluded** from the final B-314 submission.
- **Measured Alignment (model units):** `1.074 px` held-out reprojection median, `0.0051` cross-view 3D scatter median, `0.0054` revisit scatter, and `0.003` pre-TSDF outward-vs-return floor height difference.
- **Measured Runtimes (Windows 11, NVIDIA GeForce RTX 2070 SUPER 8 GB):** Attempt 1 global TSDF + 8K texture bake: `145.04 s`; Attempt 2 PointTriNet repair + 8K texture bake: `261.64 s`.
- **Separate Comparison Scenes:** Room 316 (`room_316._1mp4.mp4`, `SHA-256: e6d554fb...`) and Lab (`lab.mp4`, `SHA-256: fe469eb9...`) are separate captures with documented multi-window alignment limitations and are **not** the primary Round 2 submission.

---

## Local Setup & Reproduction

### (a) Open the Existing Walkthrough Locally
```bash
cd viewer
npm ci
npm run build
npm run preview -- --port 8000
```
Then open `http://localhost:8000/?scene=b314_verified_attempt02` in Chrome or Edge. (Offline static fallback: `cd submission/web_app && bash run.sh`.)

### (b) Run Reconstruction from Video
1. Install Python 3.12 dependencies (`pip install -r requirements.txt`) and PointTriNet (`nmwsharp/learned-triangulation`, `torch-scatter`, `torch-cluster` for CUDA).
2. Obtain official third-party weights from their upstream repositories:
   - **VGGT-Ω:** Place checkpoint in `model/` per `docs/THIRD_PARTY_ASSET_PROVENANCE.md`.
   - **PointTriNet:** `saved_models/model_state_dict.pth` from `nmwsharp/learned-triangulation` (MIT Licence).
3. Run the generalized global TSDF pipeline:
   ```bash
   python scripts/run_generalized_indoor_reconstruction.py --video "<path_to_video.mp4>" --output "<output_dir>" --meshing global_tsdf_no_repair
   ```

---

## Third-Party Tools & Licences
| Component | Version | Purpose | Licence |
| :--- | :--- | :--- | :--- |
| **OpenCV** | `5.0.0` | Keyframe curation & epipolar verification | Apache-2.0 |
| **Open3D** | `0.19.0` | Global `ScalableTSDFVolume` & mesh ops | MIT |
| **VGGT-Ω** | `vggt_omega` | Monocular depth, confidence & poses | Upstream model licence |
| **PointTriNet** | `learned-triangulation` | Local neural gap triangulation | MIT |
| **Three.js / React / Vite** | `r186 / 19.3 / 8.3` | WebGL 3D viewer | MIT |
