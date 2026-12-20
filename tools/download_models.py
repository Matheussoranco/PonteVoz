#!/usr/bin/env python3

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

# Supply-chain pins. HuggingFace `resolve/main` URLs are mutable, so every
# default model file is verified against its SHA-256 before it is accepted;
# a mismatch (upstream change or tampering) fails the download instead of
# silently installing different weights. Hashes recorded 2026-12-18; the two
# GitHub-release files below were re-verified against fresh downloads.
# Models outside the default profiles (kroko_128l, nemotron, vits-ljs,
# supertonic3) have no pin yet and are installed unverified.
EXPECTED_SHA256 = {
    # ASR — hudaiapa88/sherpa-stt-onnx (HuggingFace resolve/main)
    "asr/kroko_64l/encoder.int8.onnx": "a3b9fa84fdea2c562e2370c0a758babdfe9dbb58a9fc283a6fe39bbc93fd8b5f",
    "asr/kroko_64l/decoder.int8.onnx": "b18f935596352cbf21665cad54b29bc2145522972c094dc5c2a8f4add8bf0818",
    "asr/kroko_64l/joiner.int8.onnx": "b247fb370a722263696184dc55f90e3d05d2fb9d9cb182ffebb138b0c98f11db",
    "asr/kroko_64l/tokens.txt": "e9b9b588c138558388c9a53385007082f58130a0ceddce8df6a4aed032162b3f",
    # VAD / speech enhancement — sherpa-onnx GitHub releases
    "vad/silero_vad.int8.onnx": "c36d490aff5ab924ca6c7aeec4d8f6bd3d22db6fa17611b9c5b17eae58ac3a20",
    "enhance/gtcrn_simple.onnx": "e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534",
    # MT — OptimaMT/pt-en (HuggingFace resolve/main)
    "mt/optima-pt-en/config.json": "df1876a346b1852ef4590bc74c6e180eb2ba10193cf2bded24c31876f357d83c",
    "mt/optima-pt-en/generation_config.json": "b743baabb7da4c1a2f19fe558bd6b4c0c7c3b0762fcb5ca7a48fe5a2c2219803",
    "mt/optima-pt-en/tokenizer.json": "34979cc78f4dfa92f7b39ad8f0d4068dc7d1be61940f09db5ac77818e013bd99",
    "mt/optima-pt-en/tokenizer_config.json": "3e2f209841b92e5ed7cbb188e5bb2c2bcbb05afaef4777e3d03b4c4cc25da334",
    "mt/optima-pt-en/special_tokens_map.json": "5e4d1f5e759d74cb1c2fe1d165cfc62b5237aa904de759380cd6f43042eec723",
    "mt/optima-pt-en/vocab.json": "32c8eeec099b448425a7da4e09ec10acbe424a733780c9bcec2062846f03e706",
    "mt/optima-pt-en/source.spm": "baeab21ec00d0b490382b82499ef0348235c5a8e75de28aec8290adf62b007c4",
    "mt/optima-pt-en/target.spm": "121d4e0a20cda2052945d790d335f421f7bea7fa6b0ff7fbc9112eed5f12036f",
    "mt/optima-pt-en/onnx/encoder_model_quantized.onnx": "13750ba31ee80c88f6bbb28aa03320674c50394efb95f791d5c4f5c8894232bf",
    "mt/optima-pt-en/onnx/decoder_model_merged_quantized.onnx": "f056609eacc1bc75f907ec1c4ab43f93783ce30ef5641b6641dbb8cf321ddb01",
}

# Archive-level pins for downloaded tarballs (keyed by file name).
EXPECTED_ARCHIVE_SHA256 = {
    f"sherpa-onnx-{SHERPA_VERSION}-linux-x64-shared-lib.tar.bz2": "898e710a00ae0ed64e82d8696f65e40969e18c65e664b41fa80c52c4d865bd33",
    f"sherpa-onnx-{SHERPA_VERSION}-win-x64-shared-MD-Release-lib.tar.bz2": "4c5f21e6c72ae45cb66138bfe953f573413461a2d45553baf7843f3bec1db288",
    f"sherpa-onnx-{SHERPA_VERSION}-android.tar.bz2": "2a30b222abae6d5cf544df4a1c27944279449c25dbb9c755097189cb45db1df0",
    "sherpa-onnx-supertonic-tts-int8-2026-03-06.tar.bz2": "8c74359f63edd5045d47747f65331f0f6dbcbc91d7e898dd756d631295fe3259",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}. "
            "Refusing to install the file (upstream change or tampering?)."
        )


def expected_model_sha256(dest: Path) -> str | None:
    try:
        rel = dest.relative_to(MODELS_DIR).as_posix()
    except ValueError:
        return None
    return EXPECTED_SHA256.get(rel)


def download_file(url: str, dest: Path, force: bool = False, expected_sha256: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if expected_sha256 is None:
        expected_sha256 = expected_model_sha256(dest)

    if dest.exists() and dest.stat().st_size > 0 and not force:
        if expected_sha256 is not None:
            # Cached files are verified too: a truncated or swapped cache must
            # not pass as a healthy install.
            verify_sha256(dest, expected_sha256)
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

    if expected_sha256 is not None:
        # Verify the temporary file before it takes the place of the real one.
        verify_sha256(tmp, expected_sha256)
    tmp.replace(dest)
    return dest


def _safe_extractall_fallback(tf: tarfile.TarFile, dest_dir: Path) -> None:
    """Extraction for Pythons without tarfile filter support: reject absolute
    paths, traversal and every link before extracting anything."""
    for member in tf.getmembers():
        name = member.name
        if name.startswith("/") or ".." in Path(name).parts:
            raise RuntimeError(f"unsafe tar entry (path traversal): {name}")
        if member.issym() or member.islnk():
            raise RuntimeError(f"unsafe tar entry (link): {name}")
    tf.extractall(dest_dir)


def extract_tar_bz2(archive: Path, dest_dir: Path, marker_file: str | None = None, force: bool = False) -> None:
    if marker_file and (dest_dir / marker_file).exists() and not force:
        print(f"  [ready]  {(dest_dir / marker_file).relative_to(ROOT)}")
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"  [unpack] {archive.name} -> {dest_dir.relative_to(ROOT)}")
    with tarfile.open(archive, "r:bz2") as tf:
        try:
            # 'data' filter: strips absolute paths, refuses traversal and
            # out-of-tree links (Python >= 3.12, backported to 3.10.12+).
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            # Python without filter support: manual pre-flight check.
            _safe_extractall_fallback(tf, dest_dir)
        except tarfile.TarError as e:
            # 'data' filter rejected an entry (traversal / link / absolute
            # path). Fail closed with a clear message.
            raise RuntimeError(f"unsafe tar archive {archive.name}: {e}") from e


def normalize_android_layout(out_dir: Path) -> None:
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
        download_file(
            f"{SHERPA_RELEASE_BASE}/{name}",
            archive,
            force=force,
            expected_sha256=EXPECTED_ARCHIVE_SHA256.get(name),
        )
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
    download_file(
        f"{SHERPA_TTS_BASE}/{stem}.tar.bz2",
        archive,
        force=force,
        expected_sha256=EXPECTED_ARCHIVE_SHA256.get(f"{stem}.tar.bz2"),
    )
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