// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! Eastasia's foreign function interface on macOS
//! (`newspeak/EASTASIA_FFI_DESIGN_2026-12-02.md`): host objects are
//! Objective-C objects, reached through the contract's host operations
//! (operation list, section 10), so that what a program does with them is
//! logged and replayed like anything else a host does.
//!
//! Steps 1 and 2 (design, section 10): messages to Objective-C objects and
//! classes, with scalars, objects, selectors, C strings and NSStrings by
//! value; structures, pointers, and C functions declared by BridgeSupport
//! or from Newspeak. Step 3: classes defined from Newspeak, whose methods
//! are closures called back during an operation or from the run loop
//! (`app`). Step 4: what the VM releases at clearing points is freed.

#[cfg(target_os = "macos")]
pub mod app;
pub mod bridge;
pub mod encoding;
#[cfg(target_os = "macos")]
mod layout;
#[cfg(target_os = "macos")]
pub mod objc;
#[cfg(target_os = "macos")]
mod runtime;

#[cfg(target_os = "macos")]
pub use objc::{
    ObjcHost, blocks_disposed, dropped_expats, host_operation, reference_counts, released,
    set_idle_handler, set_nested_host,
};
