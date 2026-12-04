//! Links libxksm (static, from the CMake build), compiles src/termshim.c into libtermshim.a,
//! and emits the system libraries needed (sqlite3, m, pthread, optional OpenCL).
//! XKSM_LIB_DIR selects the directory holding libxksm.a; default ../build, then ../build-install.
use std::path::{Path, PathBuf};
use std::process::Command;

fn compile_termshim(manifest_dir: &Path, out_dir: &Path) {
    let src = manifest_dir.join("src").join("termshim.c");
    let obj = out_dir.join("termshim.o");
    let lib = out_dir.join("libtermshim.a");
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let ar = std::env::var("AR").unwrap_or_else(|_| "ar".to_string());

    let st = Command::new(&cc)
        .args(["-std=c17", "-O2", "-Wall", "-Wextra", "-Werror", "-c"])
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to run C compiler `{cc}`: {e}"));
    assert!(st.success(), "{cc} failed compiling {}", src.display());

    let st = Command::new(&ar)
        .arg("rcs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to run archiver `{ar}`: {e}"));
    assert!(st.success(), "{ar} failed creating {}", lib.display());

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=termshim");
    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=AR");
}

fn find_opencl_dir(build_dir: &Path) -> Option<PathBuf> {
    if let Ok(d) = std::env::var("XKSM_OPENCL_LIB_DIR") {
        if !d.is_empty() {
            return Some(PathBuf::from(d));
        }
    }
    let cache = build_dir.join("CMakeCache.txt");
    if let Ok(text) = std::fs::read_to_string(&cache) {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("OpenCL_LIBRARY:FILEPATH=") {
                let p = Path::new(rest.trim());
                if let Some(parent) = p.parent() {
                    if parent.is_dir() {
                        return Some(parent.to_path_buf());
                    }
                }
            }
        }
    }
    for cand in ["/opt/cuda/lib64", "/usr/local/cuda/lib64"] {
        let p = Path::new(cand);
        if p.join("libOpenCL.so").exists() || p.join("libOpenCL.so.1").exists() {
            return Some(p.to_path_buf());
        }
    }
    None
}

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR set by Cargo"));
    compile_termshim(&manifest_dir, &out_dir);

    let root = manifest_dir.join("..");
    let dir = std::env::var("XKSM_LIB_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        let a = root.join("build");
        if a.join("libxksm.a").exists() {
            a
        } else {
            root.join("build-install")
        }
    });
    let lib = dir.join("libxksm.a");
    if !lib.exists() {
        panic!(
            "libxksm.a not found in {} (build the C library first, or set XKSM_LIB_DIR)",
            dir.display()
        );
    }
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=xksm");
    println!("cargo:rustc-link-lib=dylib=sqlite3");
    println!("cargo:rustc-link-lib=dylib=m");
    println!("cargo:rustc-link-lib=dylib=pthread");

    // Optional OpenCL backend: link the loader only when the archive contains it.
    let bytes = std::fs::read(&lib).unwrap_or_default();
    if bytes.windows(14).any(|w| w == b"xksm__ocl_rsvd") {
        if let Some(ocl_dir) = find_opencl_dir(&dir) {
            println!("cargo:rustc-link-search=native={}", ocl_dir.display());
        }
        println!("cargo:rustc-link-lib=dylib=OpenCL");
    }
    println!("cargo:rerun-if-changed={}", lib.display());
    println!("cargo:rerun-if-env-changed=XKSM_LIB_DIR");
    println!("cargo:rerun-if-env-changed=XKSM_OPENCL_LIB_DIR");
}
