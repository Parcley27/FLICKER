#!/usr/bin/env bash
set -euo pipefail
mkdir -p assets

# ProRes 4444 with alpha — the reliable choice for Keynote. Use for the short, precise one-shots.
encodeProRes () {
  local name="$1"; local fps="$2"
  ffmpeg -y -framerate "$fps" -i "frames/${name}/frame_%04d.png" \
    -c:v prores_ks -profile:v 4444 -pix_fmt yuva444p10le \
    "assets/${name}.mov"
}

encodeProRes phasefold 60
encodeProRes dataStream 60
encodeProRes skySweep 30

# Long ambient loop: HEVC with alpha via macOS VideoToolbox keeps the file small.
# If this gives any trouble in Keynote, fall back to encodeProRes starfield 30.
ffmpeg -y -framerate 30 -i "frames/starfield/frame_%04d.png" \
  -c:v hevc_videotoolbox -alpha_quality 0.9 -tag:v hvc1 -pix_fmt bgra \
  "assets/starfield_flicker.mov"

echo "encoded all clips into assets/"
