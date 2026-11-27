// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! Eastasia: a high-performance native Newspeak VM that shares Eurasia's
//! contract (snapshot format, V5 bytecode, kernel operations). The design
//! is `newspeak/EASTASIA_DESIGN_2026-11-23.md`.

extern crate alloc;

pub mod builder;
pub mod feedback;
pub mod gc;
pub mod graph;
pub mod image;
pub mod interpreter;
pub mod jit;
pub mod lineage;
// A copy of Eurasia's file, kept byte for byte: what its compiler alone
// used is dead here.
#[allow(dead_code)]
pub mod natives;
pub mod object;
pub mod replay;
pub mod value;

// Shared with Eurasia as they are: nothing in them knows the heap.
pub use eurasia_core::{bigint, bytecode, host, machine, roles};

pub use eurasia_core::{BYTECODE_VERSION, KERNEL_VERSION};
pub use interpreter::{Completion, SnapshotWriter, Vm, VmError};
pub use value::{SmallInteger, Value};
