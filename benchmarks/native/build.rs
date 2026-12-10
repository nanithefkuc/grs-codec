use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const KLAUSPOST_MODULE: &str = "github.com/klauspost/reedsolomon";
const KLAUSPOST_ARCHIVE: &str = "grs_codec_klauspost";

fn run(command: &mut Command, description: &str, missing: &str) -> Output {
    let output = command.output().unwrap_or_else(|error| {
        if error.kind() == ErrorKind::NotFound {
            panic!("{description}: {missing}");
        }
        panic!("failed to run {description}: {error}")
    });
    if !output.status.success() {
        panic!(
            "{description} failed with {}\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    output
}

fn stdout_line(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).trim().to_owned()
}

/// Link the system Intel ISA-L shared library located through `pkg-config`.
fn link_isal() {
    const MISSING: &str = "Intel ISA-L was not found through pkg-config (`libisal`); \
                           install the system ISA-L library and headers (for example the \
                           `isa-l` or `libisal-dev` package) and `pkg-config`";
    let pkg_config = env::var_os("PKG_CONFIG").unwrap_or_else(|| "pkg-config".into());
    let query = |arguments: &[&str]| {
        let output = Command::new(&pkg_config)
            .args(arguments)
            .arg("libisal")
            .output()
            .unwrap_or_else(|error| panic!("{MISSING} (running pkg-config: {error})"));
        if !output.status.success() {
            panic!(
                "{MISSING}\npkg-config stderr:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        stdout_line(&output)
    };
    let version = query(&["--modversion"]);
    let libdir = query(&["--variable=libdir"]);
    if !libdir.is_empty() {
        println!("cargo:rustc-link-search=native={libdir}");
    }
    println!("cargo:rustc-link-lib=dylib=isal");
    println!("cargo:rustc-env=GRS_NATIVE_BENCH_ISAL_VERSION={version}");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
}

/// The pinned `klauspost/reedsolomon` release named in `go/go.mod`.
fn klauspost_version(module: &Path) -> String {
    let manifest = fs::read_to_string(module.join("go.mod")).expect("read go/go.mod");
    manifest
        .lines()
        .map(str::trim)
        .map(|line| line.strip_prefix("require").map_or(line, str::trim))
        .find_map(|line| {
            let mut fields = line.split_whitespace();
            (fields.next() == Some(KLAUSPOST_MODULE))
                .then(|| fields.next())
                .flatten()
        })
        .unwrap_or_else(|| panic!("go/go.mod does not require {KLAUSPOST_MODULE}"))
        .to_owned()
}

/// Build the Go adapter as a static C archive and link it.
fn link_klauspost(manifest: &Path, out_dir: &Path) {
    let module = manifest.join("go");
    for file in ["go.mod", "go.sum", "main.go"] {
        println!("cargo:rerun-if-changed=go/{file}");
    }
    println!("cargo:rerun-if-env-changed=GO");

    let go = env::var_os("GO").unwrap_or_else(|| "go".into());
    let archive = out_dir.join(format!("lib{KLAUSPOST_ARCHIVE}.a"));
    run(
        Command::new(&go)
            .current_dir(&module)
            .env("CGO_ENABLED", "1")
            .args([
                "build",
                "-buildmode=c-archive",
                "-mod=readonly",
                "-trimpath",
                "-o",
            ])
            .arg(&archive)
            .arg("."),
        "go build -buildmode=c-archive (klauspost/reedsolomon adapter)",
        "the Go toolchain was not found on PATH (or in $GO); install Go to build the \
         klauspost/reedsolomon adapter",
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static={KLAUSPOST_ARCHIVE}");
    // The Go runtime inside the archive needs the system thread library.
    println!("cargo:rustc-link-lib=dylib=pthread");
    println!(
        "cargo:rustc-env=GRS_NATIVE_BENCH_KLAUSPOST_VERSION={}",
        klauspost_version(&module)
    );
}

fn main() {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest directory"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("build output directory"));
    println!("cargo:rerun-if-changed=build.rs");

    link_isal();
    link_klauspost(&manifest, &out_dir);
}
