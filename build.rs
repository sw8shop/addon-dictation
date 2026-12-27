//! On the Mac, builds the part that calls MLX, with the MLX that scripts/setup.sh of sw8shop puts into .tools.

fn main() {
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => mlx(),
        // whisper.rs says why.
        Ok("windows") => {
            println!("cargo:rustc-link-lib=delayimp");
            println!("cargo:rustc-link-arg=/DELAYLOAD:vulkan-1.dll");
        }
        _ => {}
    }
}

fn mlx() {
    let mlx = std::env::var("MLX")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../.tools/mlx").into());
    println!("cargo:rerun-if-env-changed=MLX");
    println!("cargo:rerun-if-changed=src/mlx.cpp");
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .flag("-isystem")
        .flag(format!("{mlx}/include"))
        // The oldest macOS that this build of MLX runs on.
        .flag("-mmacosx-version-min=15.0")
        .file("src/mlx.cpp")
        .compile("dictation_mlx");
    println!("cargo:rustc-link-search=native={mlx}/lib");
    println!("cargo:rustc-link-lib=dylib=mlx");
    // package/lib beside package/bin
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../lib");
}
