#!/bin/sh
set -eu
cd "$(dirname "$0")"
latest=$(ls -1 artifacts | sort -nr | head -n 1)
target=../android/app/src/main/assets
mkdir -p "$target"
cp "artifacts/$latest/mobile_model.pt" "$target/mobile_model.pt"
echo "Deployed model version $latest"
