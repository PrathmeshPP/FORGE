F.O.R.G.E Explorer — Offline / Local Submission Web App Package

To launch locally from a built static bundle (when placed in ./site):
    bash run.sh
Then open http://localhost:8000/?scene=b314_verified_attempt02

Or from the repository viewer source:
    cd ../../viewer && npm ci && npm run build && npm run preview -- --port 8000

Browser: Chrome / Edge (desktop)
Controls:
  Orbit Mode: Left-click drag (rotate), Right-click drag (pan), Scroll (zoom)
  First-Person Walkthrough: Click "Enter Walkthrough", then W/A/S/D (move), U/P (up/down), Shift (sprint), Mouse (look), ESC/G (exit)
  Other: M (minimap toggle), Top/Front/Side/Iso presets, Clay/Neutral mode, Reset view
Known limitations:
  - B-314 is a single-room reconstruction (multi-floor links, fuzzy POI search, and A* routing are not active on this scene).
  - Scale is model-relative VGGT-Omega Sim(3) without physical tape-measure/marker calibration.
