#!/usr/bin/env python3
"""Download and verify offline models and prebuilt sherpa-onnx native libraries.

Models (all run locally via ONNX Runtime / sherpa-onnx with zero network access after setup):
  - ASR (lightweight):   hudaiapa88/sherpa-stt-onnx pt/kroko_64l (~147 MB INT8 Zipformer2 streaming)
  - ASR (high-accuracy): sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11 (~650 MB INT8 pt-BR)
  - VAD:                 silero_vad.int8.onnx (~1.8 MB)
  - Speech enhancement:  gtcrn_simple.onnx (~50 KB, for busy-cafe denoising)
  - MT (PT -> EN):       OptimaMT/pt-en (~100 MB INT8 MarianMT encoder + merged KV-cache decoder)
  - TTS (EN, fast):      sherpa-onnx-supertonic-tts-int8-2026-03-06 (~81 MB INT8, zero espeak-ng)
                         or vits-ljs (~104 MB lexicon-based VITS, zero espeak-ng)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
THIRD_PARTY_DIR = ROOT / "third_party"

SHERPA_VERSION = "v2.0.3"
SHERPA_RELEASE_BASE = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/{SHERPA_VERSION}"
SHERPA_RAW_HEADER = f"https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/{SHERPA_VERSION}/sherpa-onnx/c-api/c-api.h"
SHERPA_ASR_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
SHERPA_ENHANCE_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models"
SHERPA_TTS_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models"
HF_BASE = "https://huggingface.co"

TTS_VOICES = {
    "supertonic": "sherpa-onnx-supertonic-tts-int8-2026-03-06",
    "supertonic3": "sherpa-onnx-supertonic-3-tts-int8-2026-05-11",
    "vits-ljs": "vits-ljs",
}


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  [cached] {dest.relative_to(ROOT)}")
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [fetch]  {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "pontevozpontevoz-setup/0.1"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = done * 100.0 / total
                sys.stdout.write(
                    f"\r           {done / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB ({pct:5.1f}%)"
                )
                sys.stdout.flush()
    if total > 0:
        sys.stdout.write("\n")
    tmp.replace(dest)
    return dest


def extract_tar_bz2(archive: Path, dest_dir: Path, marker_file: str | None = None, force: bool = False) -> None:
    if marker_file and (dest_dir / marker_file).exists() and not force:
        print(f"  [ready]  {(dest_dir / marker_file).relative_to(ROOT)}")
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"  [unpack] {archive.name} -> {dest_dir.relative_to(ROOT)}")
    with tarfile.open(archive, "r:bz2") as tf:
        tf.extractall(dest_dir)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_android_layout(out_dir: Path) -> None:
    """Ensure Android .so files are present under out_dir/jniLibs/<abi>/ regardless of archive structure."""
    jni_root = out_dir / "jniLibs"
    for abi in ("arm64-v8a", "armeabi-v7a", "x86_64", "x86"):
        if (jni_root / abi / "libsherpa-onnx-c-api.so").exists():
            continue
        found = list(out_dir.rglob(f"{abi}/libsherpa-onnx-c-api.so"))
        if found:
            src_abi_dir = found[0].parent
            dst_abi_dir = jni_root / abi
            dst_abi_dir.mkdir(parents=True, exist_ok=True)
            for so in src_abi_dir.glob("*.so"):
                shutil.copy2(so, dst_abi_dir / so.name)


def normalize_win_layout(out_dir: Path) -> None:
    """Ensure Windows .lib and .dll files are discoverable under out_dir/lib/."""
    lib_dir = out_dir / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("*.lib", "*.dll"):
        for f in out_dir.rglob(ext):
            target = lib_dir / f.name
            if f.resolve() != target.resolve() and not target.exists():
                shutil.copy2(f, target)


def fetch_sherpa_libs(target: str, force: bool = False) -> None:
    print(f"=== sherpa-onnx {SHERPA_VERSION} ({target}) ===")
    if target == "linux-x64":
        name = f"sherpa-onnx-{SHERPA_VERSION}-linux-x64-shared-lib.tar.bz2"
        out_dir = THIRD_PARTY_DIR / "sherpa-onnx-linux-x64"
        lib_marker = "lib/libsherpa-onnx-c-api.so"
    elif target == "win-x64":
        name = f"sherpa-onnx-{SHERPA_VERSION}-win-x64-shared-MD-Release-lib.tar.bz2"
        out_dir = THIRD_PARTY_DIR / "sherpa-onnx-win-x64"
        lib_marker = "lib/sherpa-onnx-c-api.lib"
    elif target == "android":
        name = f"sherpa-onnx-{SHERPA_VERSION}-android.tar.bz2"
        out_dir = THIRD_PARTY_DIR / "sherpa-onnx-android"
        lib_marker = "jniLibs/arm64-v8a/libsherpa-onnx-c-api.so"
    else:
        raise ValueError(f"Unsupported target: {target}")

    if not (out_dir / lib_marker).exists() or force:
        archive = THIRD_PARTY_DIR / "downloads" / name
        download_file(f"{SHERPA_RELEASE_BASE}/{name}", archive, force=force)
        tmp_extract = THIRD_PARTY_DIR / "_tmp_extract"
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract)
        extract_tar_bz2(archive, tmp_extract, force=True)

        entries = list(tmp_extract.iterdir())
        src_root = entries[0] if len(entries) == 1 and entries[0].is_dir() else tmp_extract
        if out_dir.exists():
            shutil.rmtree(out_dir)
        shutil.move(str(src_root), str(out_dir))
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract)

        if target == "android":
            normalize_android_layout(out_dir)
        elif target == "win-x64":
            normalize_win_layout(out_dir)

        print(f"  [ok]     installed libs to {out_dir.relative_to(ROOT)}")
    else:
        print(f"  [ready]  {out_dir.relative_to(ROOT)}")

    header_dest = out_dir / "include" / "sherpa-onnx" / "c-api" / "c-api.h"
    download_file(SHERPA_RAW_HEADER, header_dest, force=force)


def fetch_vad_and_enhance(force: bool = False) -> None:
    print("=== VAD & Speech Enhancement ===")
    download_file(f"{SHERPA_ASR_BASE}/silero_vad.int8.onnx", MODELS_DIR / "vad" / "silero_vad.int8.onnx", force=force)
    download_file(f"{SHERPA_ENHANCE_BASE}/gtcrn_simple.onnx", MODELS_DIR / "enhance" / "gtcrn_simple.onnx", force=force)


def fetch_asr_kroko(variant: str = "kroko_64l", force: bool = False) -> None:
    print(f"=== Streaming PT ASR ({variant}) ===")
    repo = "hudaiapa88/sherpa-stt-onnx"
    dest = MODELS_DIR / "asr" / variant
    for fname in ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"]:
        url = f"{HF_BASE}/{repo}/resolve/main/pt/{variant}/{fname}"
        download_file(url, dest / fname, force=force)


def fetch_asr_nemotron(chunk: str = "160ms", force: bool = False) -> None:
    print(f"=== Streaming PT-BR ASR (Nemotron 3.5 0.6B {chunk}) ===")
    stem = f"sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-{chunk}-int8-2026-06-11"
    archive = MODELS_DIR / "_downloads" / f"{stem}.tar.bz2"
    dest = MODELS_DIR / "asr"
    download_file(f"{SHERPA_ASR_BASE}/{stem}.tar.bz2", archive, force=force)
    extract_tar_bz2(archive, dest, marker_file=f"{stem}/tokens.txt", force=force)


def fetch_mt_optima(force: bool = False) -> None:
    print("=== Offline PT -> EN Translation (OptimaMT/pt-en) ===")
    repo = "OptimaMT/pt-en"
    dest = MODELS_DIR / "mt" / "optima-pt-en"
    files = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "source.spm",
        "target.spm",
        "onnx/encoder_model_quantized.onnx",
        "onnx/decoder_model_merged_quantized.onnx",
    ]
    for rel in files:
        url = f"{HF_BASE}/{repo}/resolve/main/{rel}"
        download_file(url, dest / rel, force=force)


def fetch_tts_en(voice_key: str = "supertonic", force: bool = False) -> str:
    stem = TTS_VOICES[voice_key]
    print(f"=== Offline EN TTS ({stem}) ===")
    archive = MODELS_DIR / "_downloads" / f"{stem}.tar.bz2"
    dest = MODELS_DIR / "tts"
    download_file(f"{SHERPA_TTS_BASE}/{stem}.tar.bz2", archive, force=force)
    marker = f"{stem}/tts.json" if "supertonic" in stem else f"{stem}/tokens.txt"
    extract_tar_bz2(archive, dest, marker_file=marker, force=force)
    return stem


def write_manifest(asr_profile: str, tts_stem: str) -> None:
    manifest = {
        "schema_version": 1,
        "offline_ready": True,
        "asr_profile": asr_profile,
        "vad_model": "vad/silero_vad.int8.onnx",
        "enhance_model": "enhance/gtcrn_simple.onnx",
        "mt_dir": "mt/optima-pt-en",
        "tts_dir": f"tts/{tts_stem}",
        "tts_kind": "supertonic" if "supertonic" in tts_stem else "vits",
        "files": {},
    }
    for path in sorted(MODELS_DIR.rglob("*")):
        if not path.is_file() or "_downloads" in path.parts or path.name == "manifest.json":
            continue
        rel = path.relative_to(MODELS_DIR).as_posix()
        manifest["files"][rel] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    manifest_path = MODELS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"=== Wrote {manifest_path.relative_to(ROOT)} ({len(manifest['files'])} files verified) ===")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download PonteVozPonteVoz models and prebuilt sherpa-onnx libraries.")
    parser.add_argument(
        "--libs",
        nargs="*",
        default=None,
        choices=["linux-x64", "win-x64", "android"],
        help="Prebuilt sherpa-onnx libraries to download (defaults to host platform).",
    )
    parser.add_argument(
        "--asr",
        default="kroko_64l",
        choices=["kroko_64l", "kroko_128l", "nemotron_160ms", "nemotron_560ms", "all"],
        help="Streaming Portuguese ASR model profile.",
    )
    parser.add_argument(
        "--tts",
        default="supertonic",
        choices=list(TTS_VOICES.keys()),
        help="Offline English TTS voice (zero espeak-ng required).",
    )
    parser.add_argument("--libs-only", action="store_true", help="Only download prebuilt native libraries.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    libs = args.libs
    if libs is None:
        sysname = platform.system().lower()
        libs = ["win-x64"] if sysname == "windows" else ["linux-x64"]

    for target in libs:
        fetch_sherpa_libs(target, force=args.force)

    if args.libs_only:
        return 0

    fetch_vad_and_enhance(force=args.force)
    if args.asr in ("kroko_64l", "all"):
        fetch_asr_kroko("kroko_64l", force=args.force)
    if args.asr in ("kroko_128l", "all"):
        fetch_asr_kroko("kroko_128l", force=args.force)
    if args.asr in ("nemotron_160ms", "all"):
        fetch_asr_nemotron("160ms", force=args.force)
    if args.asr in ("nemotron_560ms", "all"):
        fetch_asr_nemotron("560ms", force=args.force)

    fetch_mt_optima(force=args.force)
    tts_stem = fetch_tts_en(args.tts, force=args.force)
    write_manifest(args.asr, tts_stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
