# F.O.R.G.E. — Technical Abstract (Namma Space Round 2)

> **[PENDING TEAM INPUT]**: Fill in Team ID, Member names, College, and Year before final PDF export. Do not replace with organizer sample details.

## Page 1: Overview, Architecture & Data

### Team Details
| Field | Value |
| :--- | :--- |
| **Team ID** | `[PENDING_TEAM_ID]` |
| **Team Name** | F.O.R.G.E. (`PrathmeshPP/FORGE`) |
| **Members** | `[PENDING_MEMBER_NAMES_COLLEGE_YEAR]` (Team Lead: Prathmesh Parekh) |

### Summary
F.O.R.G.E. (Fast, Optimised Reconstruction for Geometric Environments) converts a single handheld smartphone video of an indoor room into an interactive, textured 3D digital twin in the browser. Users inspect Hostel Room B-314 via Orbit controls or First-Person Walkthrough (`WASD` + mouse look + `M` minimap) over a globally fused `ScalableTSDFVolume` mesh locally repaired with PointTriNet and baked with an 8K photographic texture atlas.

### Architecture
`① Smartphone Capture (WhatsApp Video 2026-11-01 at 19.10.43.mp4)` → `② OpenCV 5.0.0 Frame Selection (own code: 88/249 frames)` → `③ VGGT-Ω Depth, Confidence & Poses + Umeyama Sim(3) + Held-Out Validated BA (own pipeline + VGGT-Ω)` → `④ Global Open3D ScalableTSDFVolume (own pipeline + Open3D)` → `⑤ Local PointTriNet Gap Repair (own filtering + PointTriNet)` → `⑥ 8K Photographic Texture Bake & GLB → Three.js F.O.R.G.E. Explorer (own web app)`

### Data Declaration
- **Primary Scene:** Hostel Room B-314 (`WhatsApp Video 2026-11-01 at 19.10.43.mp4`, `480×854`, `29.929 fps`, `149.02 s`, `4,460` frames, `SHA-256 = de9ae93a43cb15eaa62339d159d920592439d827a587851c1ed45b5d42052454`).
- **Separate Comparison Scenes (Not Primary):** Room 316 (`room_316._1mp4.mp4`, `SHA-256 = e6d554fb...`) and Lab (`lab.mp4`, `SHA-256 = fe469eb9...`), logged separately with their alignment limitations.
- No public benchmark dataset or AI-generated room geometry was used.

---

## Page 2: Data Capture SOP
- **Device & Settings:** Handheld smartphone (`480×854` portrait video, `29.929 fps`, `149.02 s` for B-314).
- **Lighting & Scene:** Standard indoor room lighting, stationary beds/desks/curtains, no people in frame.
- **Capture Path:** Slow perimeter walk with overlapping views covering beds, desk, curtains, walls, and entrance doorway.
- **Pre-processing & Checksum:** Original video retained unchanged; SHA-256 verified before any reconstruction.

---

## Page 3: Reconstruction Pipeline, Navigation & Viewer
1. **OpenCV Frame Selection:** `OpenCV5FrameAnalyzer` (`OpenCV 5.0.0`) selected `88` sharp, overlapping keyframes from `249` candidates.
2. **VGGT-Ω Inference:** Overlapping `6`-frame windows (`overlap=3`, `29` windows) estimated per-frame depth, confidence (`conf >= 0.65`), and camera intrinsics/extrinsics on an RTX 2070 SUPER (8 GB VRAM).
3. **Umeyama Sim(3) + Held-Out Validated BA:** Overlapping windows were aligned with Sim(3) and refined with pose-graph + bundle adjustment (`ALIGNMENT_PASS`, `ba_decision=ACCEPTED`, held-out reprojection median `1.074 px`, cross-view 3D scatter `0.0051` model units, outward-vs-return floor diff `0.003` model units).
4. **Global TSDF Fusion:** One global Open3D `ScalableTSDFVolume` (`voxel_length=0.008 m`, `sdf_trunc=0.025 m`) + `extract_triangle_mesh()` produced `141,062` vertices / `266,387` triangles (Screened Poisson, submap TSDF, and selective fusion excluded).
5. **Local PointTriNet Repair:** Pretrained `PointTriNet_Mesher` (`learned-triangulation`) repaired 6 genuine local holes with supporting observed points (`+4,121` accepted triangles after edge-length `<= 0.065`, overlap `> 0.012`, and multi-view free-space ray filtering), yielding `144,912` vertices / `270,508` final triangles.
6. **Photographic Texturing & Viewer:** `V3PhotographicTextureEngine` baked an `8192×8192` atlas (`88` active cameras) into `room_photographic_model.glb` (`49.14 MB`, `SHA-256 = a57278a96e395cdfb646fdc32559f0895c362caa26e454dee9637149d5ec8f77`), served in React 19 + Three.js `F.O.R.G.E. Explorer`.
7. **Round 2 Controls & Limitations:** Supports Orbit/Pan/Zoom, `WASD` + `U`/`P` + `Shift` + Mouse Look First-Person Walkthrough, `M` Minimap overlay, and Clay/Wireframe inspection. B-314 is a single room; fuzzy POI search, clickable POI labels, A* routing, and multi-floor links are not active on this scene.

---

## Page 4: Results, Limitations & Third-Party Tools

### Measured B-314 Results
| Metric | Value | How Measured |
| :--- | :--- | :--- |
| **Input Video** | `88` curated frames (`29` windows) | `adaptive_frame_selection_manifest.json` |
| **Alignment QA** | `1.074 px` median reproj, `0.0051` scatter, `0.003` floor diff | Held-out tracks & outward-vs-return pre-TSDF check |
| **Mesh Geometry** | `266,387` base TSDF tris + `4,121` PointTriNet = `270,508` tris | `attempt_01_report.json`, `attempt_02_report.json` |
| **Output GLB** | `49.14 MB` (`51,526,276` bytes) | `SHA-256 = a57278a9...` |
| **Runtime & Hardware** | Attempt 1: `145.04 s`; Attempt 2: `261.64 s` | Native Windows 11, RTX 2070 SUPER (8 GB VRAM) |

### Third-Party Tools & Licences
| Tool / Model | Version | Purpose | Licence |
| :--- | :--- | :--- | :--- |
| **OpenCV** | `5.0.0` | Frame selection & ORB/epipolar QA | Apache-2.0 |
| **VGGT-Ω** | `vggt_omega` | Feed-forward depth, confidence & poses | Research / upstream model licence |
| **Open3D** | `0.19.0` | `ScalableTSDFVolume` & mesh processing | MIT |
| **PointTriNet** | `learned-triangulation` | Local neural gap triangulation | MIT |
| **Three.js / React / Vite** | `r186 / 19.3 / 8.3` | Browser 3D viewer | MIT |

---

## Page 5: Own Contribution
- **Reused As-Is:** VGGT-Ω inference weights, Open3D `ScalableTSDFVolume`, PointTriNet pretrained weights, Three.js WebGL renderer.
- **Written / Modified by Us:** Adaptive OpenCV 5 frame curation, overlapping-window Umeyama Sim(3) + held-out validated BA gate, pre-TSDF outward-vs-return alignment diagnostics, PointTriNet free-space/overlap filtering, 8K aspect-preserving photographic texture atlas baker, and the F.O.R.G.E. Explorer React/Three.js viewer.
