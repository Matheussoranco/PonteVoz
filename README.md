# PonteVoz

Offline **Brazilian Portuguese → English** live voice & caption interpreter for in-person conversations.

Built for standalone execution on a basic **Windows 11 PC (CPU-only)** and an **entry-level Android phone** — no internet during sessions, no cloud services, and no recordings or transcripts persisted to disk.

## Key Capabilities

- **Streaming mid-turn translation:** Commits short Portuguese clauses while the speaker is still talking, without flickering provisional captions.
- **Audio-aligned captions:** Displays each committed English caption right when its headphone audio begins.
- **Staleness protection:** Automatically skips overdue headphone audio so the listener stays with the live conversation, while keeping skipped lines in chronological scrollback order.
- **Honest unclear-speech handling:** Marks unclear segments visually (`"Couldn't hear clearly"`) with zero spoken guesses or interruptions, then resumes cleanly.
- **Busy café denoiser:** Optional on-device GTCRN speech enhancement for noisy rooms.
- **Screen-locked Android support:** Foreground microphone service with wake lock and persistent one-tap **Stop & Clear** control.
- **Privacy by design:** Stop immediately halts capture/playback, flushes buffers, and wipes in-memory captions/scrollback. Telemetry logs are strictly numeric.

## Architecture

A single shared **Rust core + C/ONNX runtime** powers all targets:

| Component | Path | Purpose |
|---|---|---|
| Pure Rust Core | [`crates/core`](crates/core) | Streaming `PhraseCommitter`, unclear-speech gate, `PlaybackScheduler` (staleness + onset alignment), `LiveSession` state machine |
| Native Runtime | [`crates/runtime`](crates/runtime) | `sherpa-onnx` v2.0.3 C wrapper (Silero VAD, GTCRN denoiser, Kroko/Nemotron streaming PT ASR, Supertonic INT8 EN TTS) + `ort` MarianMT (`OptimaMT/pt-en`), C ABI, Android JNI |
| Desktop App | [`crates/desktop`](crates/desktop) | Standalone Windows 11 & Linux GUI (`eframe`/`egui` + `cpal` WASAPI/ALSA audio) |
| Android App | [`android/`](android) | Native Kotlin + Jetpack Compose + Foreground Service + one-tap offline model installer |
| Benchmark CLI | [`crates/cli`](crates/cli) | Offline readiness checks, fixture generator, and real-time WAV-seam latency/coverage benchmarks |
| Tooling | [`tools/`](tools) | [`download_models.py`](tools/download_models.py) and [`analyze_metrics.py`](tools/analyze_metrics.py) |

See [SPEC.md](SPEC.md) for the product specification and [ARCHITECTURE.md](ARCHITECTURE.md) for detailed architecture, rules, and build/test protocols.

## Quick Start

### Linux (Development & Benchmarks)
```bash
python3 tools/download_models.py --libs linux-x64 --asr kroko_64l --tts supertonic
cargo test -p live-translator-core
cargo build --release -p live-translator-cli

# Verify offline readiness
LD_LIBRARY_PATH=third_party/sherpa-onnx-linux-x64/lib ./target/release/live-translator-cli check

# Run real-time WAV-seam benchmark
LD_LIBRARY_PATH=third_party/sherpa-onnx-linux-x64/lib ./target/release/live-translator-cli gen-fixture --output fixtures/generated/quiet_pt_br.wav
LD_LIBRARY_PATH=third_party/sherpa-onnx-linux-x64/lib ./target/release/live-translator-cli bench-wav --input fixtures/generated/quiet_pt_br.wav --realtime --metrics-out runs/quiet.jsonl
python3 tools/analyze_metrics.py runs/quiet.jsonl --device "dev-linux" --setting quiet-room
```

### Windows 11 (CPU-Only)
```powershell
python tools\download_models.py --libs win-x64 --asr kroko_64l --tts supertonic
cargo build --release -p live-translator-desktop -p live-translator-cli
copy third_party\sherpa-onnx-win-x64\lib\*.dll target\release\
.\target\release\live-translator-desktop.exe models
```

### Android
```bash
rustup target add aarch64-linux-android armv7-linux-androideabi
cargo install cargo-ndk
./android/build_native.sh
# Open android/ in Android Studio or build with Gradle, install APK,
# run one-time "Download Offline Models", then switch to Airplane Mode.
```

## Status

Prototype verified on dev Linux x86_64 with unit/integration tests and synthetic real-time WAV benchmarks. V1 acceptance remains gated on real-conversation offline testing on the target Windows 11 Dell PC and entry-level Android phone (see tickets in [`.scratch/live-translator-v1/issues`](.scratch/live-translator-v1/issues)).
