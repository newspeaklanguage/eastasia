// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! Compiles `src/try.m`, the one piece that must be Objective-C: a call
//! inside `@try`, so that an Objective-C exception becomes an error rather
//! than unwinding through Rust. Links the system's libffi, libobjc and
//! Foundation; nothing is downloaded.

use std::process::Command;

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let out = std::env::var("OUT_DIR").expect("OUT_DIR");
    let source = "src/try.m";
    println!("cargo:rerun-if-changed={source}");
    let object = format!("{out}/try.o");
    let library = format!("{out}/libeastasia_try.a");
    let ok = Command::new("xcrun")
        .args([
            "clang",
            "-c",
            "-O2",
            "-fobjc-exceptions",
            "-o",
            &object,
            source,
        ])
        .status()
        .is_ok_and(|s| s.success());
    assert!(ok, "cannot compile {source}");
    let ok = Command::new("ar")
        .args(["rcs", &library, &object])
        .status()
        .is_ok_and(|s| s.success());
    assert!(ok, "cannot archive {object}");
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=eastasia_try");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=dylib=objc");
    println!("cargo:rustc-link-lib=dylib=ffi");
}
