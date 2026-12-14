// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! A recursion that runs out of frames: the error names each frame as
//! `Class>>selector`, the receiver's class, innermost first, and ends with
//! the outermost frames, so that it says which object recurses and where
//! the recursion began (newspeak issue 121: a doesNotUnderstand: that
//! called itself on a Workspace, reported only as a run of selectors).

mod common;

use common::*;
use eastasia_core::builder::MethodSpec;
use eastasia_core::bytecode::{Assembler, SendKind, op};
use eastasia_core::object::Access;
use eastasia_core::object::{Body, Space};
use eastasia_core::{Vm, VmError};

#[test]
fn stack_exhausted_names_receiver_classes_and_the_outermost_frames() {
    let mut k = kernel();
    let object = k.b.object;
    let looper = k.b.define_class("Looper", object);
    // Looper>>recurse = ( ^self recurse )
    let recurse = k.b.string("recurse");
    let body = {
        let mut a = Assembler::new();
        a.byte(op::PUSH_SELF)
            .send(SendKind::SelfSend, 0, 0)
            .return_top();
        a.finish()
    };
    k.b.method(
        looper,
        "recurse",
        Access::Public,
        MethodSpec::Bytecode {
            args: 0,
            locals: 0,
            code: body,
            literals: vec![recurse],
        },
    );
    // Main>>main:args: = ( aLooper recurse ), the Looper a literal.
    let instance =
        k.b.heap
            .allocate(looper, Space::Actor(0), Body::Regular(vec![]));
    let main = {
        let mut a = Assembler::new();
        a.push_literal(0)
            .send(SendKind::Ordinary, 1, 0)
            .byte(op::RETURN_NIL);
        a.finish()
    };
    let recurse = k.b.string("recurse");
    k.b.method(
        k.entry_class,
        "main:args:",
        Access::Public,
        MethodSpec::Bytecode {
            args: 2,
            locals: 0,
            code: main,
            literals: vec![instance, recurse],
        },
    );
    let (heap, roles) = k.b.finish();
    let mut vm = Vm::new(heap, roles);
    let result = vm.run(&mut TestHost::default(), &[]);
    let Err(VmError::StackExhausted(frames)) = result else {
        panic!("expected stack exhaustion, got {result:?}");
    };
    assert_eq!(frames.len(), 24 + 1 + 8, "{frames:?}");
    assert!(
        frames[..24].iter().all(|f| f == "Looper>>recurse"),
        "{frames:?}"
    );
    assert_eq!(frames[24], "...");
    assert!(
        frames[25..32].iter().all(|f| f == "Looper>>recurse"),
        "{frames:?}"
    );
    assert_eq!(frames[32], "Main>>main:args:");
    let message = VmError::StackExhausted(frames).to_string();
    assert!(
        message.starts_with("stack exhausted; innermost frames: Looper>>recurse < "),
        "{message}"
    );
    assert!(
        message.ends_with(" < ... < Looper>>recurse < Looper>>recurse < Looper>>recurse < Looper>>recurse < Looper>>recurse < Looper>>recurse < Looper>>recurse < Main>>main:args:"),
        "{message}"
    );
}
