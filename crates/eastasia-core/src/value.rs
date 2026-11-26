// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! Values: one 64-bit word, as in the contract Eastasia shares with Eurasia,
//! and Eurasia's own type. Low bit 0 is a 63-bit SmallInteger; low bit 1 is
//! a reference. Here a reference is a **tagged address** (design, section
//! 5.1; see [`crate::object`]).

pub use eurasia_core::value::{SmallInteger, Value};
