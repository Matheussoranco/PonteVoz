# Live Translator — Prototype Architecture & Test Protocol

This document records the architecture, model/runtime selection, behavioral rules, and repeatable test protocol implementing [SPEC.md](SPEC.md).

## 1. Architecture Overview

One shared **Rust core + C/ONNX runtime** runs identically across Linux (dev/CI), Windows 11 (standalone native app), and Android (native Kotlin + Jetpack Compose + Foreground Service):

```
Microphone (16 kHz mono PCM, 80 ms frames)
   │
   ▼
[Optional GTCRN Online Denoiser]  <── Busy Café mode (sherpa-onnx, ~50 KB ONNX)
   │
   ▼
[Silero VAD + Streaming PT ASR]   <── Kroko Zipformer2 INT8 (~147 MB) or Nemotron 3.5 pt-BR (~650 MB)
   │
   ▼
[PhraseCommitter (crates/core)]   <── Commits stable short clauses mid-turn; gates unclear speech
   │                                   (zero provisional/flickering captions)
   ├── Unclear segment ───────────► Visual marker ("Couldn't hear clearly"), ZERO audio, counted separately
   │
   ▼ Committed PT phrase (seq_id, source_phrase_end_ms, mid_turn)
[OptimaMT/pt-en (ONNX Runtime)]   <── INT8 MarianMT encoder + merged KV-cache decoder, disable_quant_qdq=1
   │                                   (reuses libonnxruntime shared with sherpa-onnx)
   ├── Already stale? ────────────► Short-circuit before TTS; keep caption in scrollback order only
   │
   ▼ English text
[Supertonic INT8 / VITS TTS]      <── sherpa-onnx OfflineTts (zero espeak-ng, 3 flow steps on CPU)
   │
   ▼ English PCM + metadata
[PlaybackScheduler (crates/core)] <── Re-checks staleness right before headphone playback
   ├── Stale (> stale_cutoff_ms) ─► Drop audio permanently; retain caption in scrollback order (not current line)
   └── Fresh ─────────────────────► Hardware headphone playback; caption appears AT ACTUAL AUDIO ONSET
```

### Workspace Layout

- `crates/core` — Pure Rust session state machine, streaming `PhraseCommitter`, `Unclear` speech gate, `PlaybackScheduler` (staleness + onset alignment), and privacy-enforcing `LiveSession` (zero disk persistence, in-memory zeroing on Stop, strictly numeric `MetricsEvent`). Zero native dependencies; 100% deterministic unit & integration tests.
- `crates/runtime` — Native ONNX / `sherpa-onnx` v2.0.3 integration (`csrc/sherpa_bridge.c` + `ort` dynamic loader sharing `libonnxruntime`), offline `ModelBundle` verifier, C ABI (`include/live_translator.h`), and Android JNI bridge (`--features android-jni`).
- `crates/cli` — Headless deterministic WAV-seam benchmark & fixture generator (`check`, `probe-text`, `gen-fixture`, `bench-wav`).
- `crates/desktop` — Standalone native Windows 11 & Linux GUI app (`eframe`/`egui` + `cpal` WASAPI/PipeWire/ALSA audio I/O with callback-level onset timestamping).
- `android/` — Standalone Android app (Kotlin + Jetpack Compose + `TranslationService` microphone foreground service + wake lock for screen-locked operation + `AudioRecord`/`AudioTrack` onset alignment + self-contained one-time model setup).
- `tools/` — Python tooling:
  - `tools/download_models.py` — Downloads prebuilt `sherpa-onnx` libraries and verifies offline ONNX models + `models/manifest.json`.
  - `tools/analyze_metrics.py` — Evaluates numeric-only JSONL telemetry against `SPEC.md` (median ≤ 1000 ms, signed overlap, slow cases, mid-turn starts, stale drops, unclear/missed coverage).

## 2. Prototype Rules (Tickets 03 & 04)

### Timing Definitions (used by latency, staleness, and `tools/analyze_metrics.py`)
- **Source phrase end** (`source_phrase_end_ms`) is when the speech actually ended, on the session's monotonic clock:
  - Phrase closed by a pause: the end of the Silero VAD speech segment. The VAD only reports a pause after `vad_min_silence_s` (0.5 s) of silence, so that wait counts against latency rather than being hidden.
  - Mid-turn phrase: the recognizer's start timestamp of the next word (falls back to when the last word first appeared, which is later, if the model gives no timestamps).
  - Microphone frames are stamped with their capture time (cpal `capture` timestamp on desktop, `AudioRecord.getTimestamp` on Android), not with when ASR got to them.
- **English onset** (`playback_onset_ms`) is when the phrase's first sample is audible: cpal's predicted `playback` instant on desktop, the `AudioTrack` presentation timestamp on Android.
- **Long-turn check:** a turn with mid-turn commits passes when its first English onset precedes the turn's final source phrase end.

### Staleness Rule (`stale_cutoff_ms`, default `2500 ms`)
- Every committed phrase records `source_phrase_end_ms` (monotonic clock, as defined above).
- **Early short-circuit:** If `mt_done_ms - source_phrase_end_ms > stale_cutoff_ms`, TTS synthesis is skipped so CPU stays free to catch up with the live speaker.
- **Playback gate:** Immediately before submitting PCM to the headphone output stream, if `now_ms - source_phrase_end_ms > stale_cutoff_ms`, audio is discarded and **never played later**, even after the queue drains.
- **Scrollback retention:** Dropped phrases are inserted into in-memory scrollback in original conversational `seq_id` order tagged `[audio skipped]`, **without** replacing the current active caption line.
- **Counting:** Emits numeric `MetricsEvent::StaleAudioDropped` (zero text stored).

### Unclear Speech Rule
- Speech segments are judged unclear if:
  1. VAD detected speech for at least `min_unclear_speech_ms` (`600 ms`) and ASR produced zero committed words (with a 900 ms trailing-reverb guard after a fresh commit); OR
  2. Speech RMS loudness is below `min_speech_rms_db` (`-48 dBFS`), ASR confidence is below `min_asr_confidence` (`0.30`), or output is non-lexical noise/repetition.
- **Action:** Displays a brief visual marker (`"Couldn't hear clearly"`), produces **no spoken guess and no spoken warning**, increments `unclear_misses` separately from `stale_audio_drops`, and immediately resumes normal aligned captions & audio on the next intelligible phrase.

### Privacy & Stop Guarantee
- **Zero session persistence:** Recordings and transcripts are never written to disk. Telemetry logs (`MetricsEvent`) are structurally numeric-only (timestamps, offsets, counts, fixed reason codes).
- **Stop behavior:** Immediately halts microphone capture and headphone playback, flushes audio buffers, cancels in-flight MT/TTS workers, zeroes and clears in-memory captions and scrollback. A fresh session starts blank.

## 3. Building & Running

### Linux (Development & Automated Benchmarks)
Note: Building `live-translator-desktop` with live audio on Linux requires ALSA development headers (`sudo dnf install alsa-lib-devel` on Fedora or `sudo apt install libasound2-dev` on Debian/Ubuntu). Without them, point pkg-config at the runtime library instead: write an `alsa.pc` with `Libs: -L<dir> -lasound` into `<dir>`, symlink `<dir>/libasound.so` to `/usr/lib64/libasound.so.2`, and build with `PKG_CONFIG_PATH=<dir>`. Headless CLI benchmarks (`live-translator-cli`) and `live-translator-core` tests require no ALSA headers.
```bash
python3 tools/download_models.py --libs linux-x64 --asr kroko_64l --tts supertonic
cargo test -p live-translator-core
cargo build --release -p live-translator-cli

# Verify offline readiness (works with networking disabled)
LD_LIBRARY_PATH=third_party/sherpa-onnx-linux-x64/lib ./target/release/live-translator-cli check

# Build & launch desktop GUI (requires alsa-lib-devel / libasound2-dev on Linux)
cargo build --release -p live-translator-desktop
LD_LIBRARY_PATH=third_party/sherpa-onnx-linux-x64/lib ./target/release/live-translator-desktop models
```

### Windows 11 (Basic Dell PC, CPU-Only)
On a Windows 11 x64 machine with Rust MSVC toolchain + Python 3 (uses built-in WASAPI, no extra audio headers needed):
```powershell
python tools\download_models.py --libs win-x64 --asr kroko_64l --tts supertonic
cargo build --release -p live-translator-desktop -p live-translator-cli
copy third_party\sherpa-onnx-win-x64\lib\*.dll target\release\
.\target\release\live-translator-desktop.exe models
```
After `download_models.py` reports `Offline Ready`, disable Wi-Fi/Ethernet and cold-launch `live-translator-desktop.exe`.

### Android (Entry-Level Phone, Standalone)
Requires Android NDK + `cargo-ndk` + Gradle/Android Studio:
```bash
rustup target add aarch64-linux-android armv7-linux-androideabi
cargo install cargo-ndk
./android/build_native.sh
# Then build/install APK from android/ with Gradle or Android Studio.
```
Launch the app once while online and tap **Download Offline Models** (~350 MB, installs ASR/VAD/GTCRN/MT + Supertonic English voice pack into app-private storage), verify **Offline Ready**, enable Airplane Mode, connect wired/Bluetooth earbuds, start a session, and lock the screen to verify Ticket 07.

## 4. Repeatable Timing & Coverage Protocol

1. **Controlled WAV seam (repeatable across tuning iterations):**
   ```bash
   LD_LIBRARY_PATH=third_party/sherpa-onnx-linux-x64/lib ./target/release/live-translator-cli gen-fixture --output fixtures/generated/quiet_pt_br.wav
   LD_LIBRARY_PATH=third_party/sherpa-onnx-linux-x64/lib ./target/release/live-translator-cli bench-wav --input fixtures/generated/quiet_pt_br.wav --realtime --metrics-out runs/quiet.jsonl
   python3 tools/analyze_metrics.py runs/quiet.jsonl --device "<device>" --setting quiet-room
   ```
2. **Busy café denoiser check (Ticket 06):**
   ```bash
   LD_LIBRARY_PATH=third_party/sherpa-onnx-linux-x64/lib ./target/release/live-translator-cli gen-fixture --output fixtures/generated/cafe_pt_br.wav --cafe-snr-db 10
   LD_LIBRARY_PATH=third_party/sherpa-onnx-linux-x64/lib ./target/release/live-translator-cli bench-wav --input fixtures/generated/cafe_pt_br.wav --realtime --denoiser --metrics-out runs/cafe_gtcrn.jsonl
   python3 tools/analyze_metrics.py runs/cafe_gtcrn.jsonl --device "<device>" --setting busy-cafe-gtcrn
   ```
3. **Stale-drop verification (Ticket 03):**
   Run `bench-wav --realtime --inject-playback-delay-ms 3000 --stale-cutoff-ms 2000` to induce backlog and verify overdue phrases appear as `[STALE]` in conversational order without ever playing audio.
4. **Real-device acceptance (Tickets 10 & 11):**
   Do **not** claim V1 acceptance from dev-laptop or synthetic WAV runs. Run offline sessions on the intended user's actual Dell Windows 11 PC and Android phone in both a quiet room and a busy café, log numeric-only JSONL telemetry, evaluate with `tools/analyze_metrics.py`, and record the intended listener's usability verdict.
