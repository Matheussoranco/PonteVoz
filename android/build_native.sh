#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHERPA_ANDROID="$ROOT/third_party/sherpa-onnx-android"
JNILIBS="$ROOT/android/app/src/main/jniLibs"

if [ ! -d "$SHERPA_ANDROID/jniLibs" ]; then
  echo "Downloading prebuilt sherpa-onnx Android native libraries..."
  python3 "$ROOT/tools/download_models.py" --libs android --libs-only
fi

if ! command -v cargo-ndk >/dev/null 2>&1; then
  echo "Missing cargo-ndk. Install with: cargo install cargo-ndk"
  echo "Also ensure Android NDK is installed and rustup targets aarch64-linux-android & armv7-linux-androideabi are added."
  exit 1
fi

export SHERPA_ONNX_DIR="$SHERPA_ANDROID"

echo "Building live_translator_runtime.so for arm64-v8a and armeabi-v7a..."
cargo ndk \
  -t arm64-v8a \
  -t armeabi-v7a \
  -o "$JNILIBS" \
  build --release -p live-translator-runtime --features android-jni

for abi in arm64-v8a armeabi-v7a; do
  cp "$SHERPA_ANDROID/jniLibs/$abi/libsherpa-onnx-c-api.so" "$JNILIBS/$abi/"
  cp "$SHERPA_ANDROID/jniLibs/$abi/libonnxruntime.so" "$JNILIBS/$abi/"
done

echo "Done. Native libs staged in $JNILIBS."
