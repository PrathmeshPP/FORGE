#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -d "$SCRIPT_DIR/site" ]; then
  cd "$SCRIPT_DIR/site"
elif [ -d "$SCRIPT_DIR/../../viewer/dist" ]; then
  cd "$SCRIPT_DIR/../../viewer/dist"
else
  echo "Build output not found. Run 'cd ../../viewer && npm ci && npm run build' first."
  exit 1
fi
echo "Serving F.O.R.G.E Explorer at http://localhost:8000/?scene=b314_verified_attempt02"
python3 -m http.server 8000
