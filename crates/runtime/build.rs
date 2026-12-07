use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();

    // Allow overriding sherpa-onnx root directory via environment variable for CI/cross-builds.
    let sherpa_dir = if let Ok(explicit) = env::var("SHERPA_ONNX_DIR") {
        PathBuf::from(explicit)
    } else {
        match target_os.as_str() {
            "linux" => workspace_root.join("third_party/sherpa-onnx-linux-x64"),
            "windows" => workspace_root.join("third_party/sherpa-onnx-win-x64"),
            "android" => workspace_root.join("third_party/sherpa-onnx-android"),
            other => panic!("Unsupported target_os for sherpa-onnx: {other}"),
        }
    };

    let include_dir = sherpa_dir.join("include");
    let header = include_dir.join("sherpa-onnx/c-api/c-api.h");
    if !header.exists() {
        panic!(
            "Missing sherpa-onnx header at {}. Run `python3 tools/download_models.py --libs-only` first.",
            header.display()
        );
    }

    let lib_dir = if target_os == "android" {
        let abi = match target_arch.as_str() {
            "aarch64" => "arm64-v8a",
            "arm" => "armeabi-v7a",
            "x86_64" => "x86_64",
            "x86" => "x86",
            other => panic!("Unsupported Android arch: {other}"),
        };
        sherpa_dir.join("jniLibs").join(abi)
    } else {
        sherpa_dir.join("lib")
    };

    println!("cargo:rerun-if-changed=csrc/sherpa_bridge.h");
    println!("cargo:rerun-if-changed=csrc/sherpa_bridge.c");
    println!("cargo:rerun-if-env-changed=SHERPA_ONNX_DIR");

    cc::Build::new()
        .file("csrc/sherpa_bridge.c")
        .include(&include_dir)
        .include("csrc")
        .warnings(true)
        .compile("sherpa_bridge");

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=sherpa-onnx-c-api");
    println!("cargo:rustc-link-lib=dylib=onnxruntime");

    if target_os == "linux" {
        // Embed rpath for local dev runs; packaged binaries can also rely on LD_LIBRARY_PATH or $ORIGIN.
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    }
}
