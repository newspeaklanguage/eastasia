// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! Changes to the program while it runs: what was looked up before a
//! change must not be what runs after it.

mod common;

use common::{TestHost, VM, kernel};
use eastasia_core::builder::MethodSpec;
use eastasia_core::bytecode::{Assembler, SendKind, op};
use eastasia_core::natives::Native;
use eastasia_core::object::Access;
use eastasia_core::roles::Role;
use eastasia_core::{Value, Vm};

/// Runs `vm print: self foo. fooMethod header: word. vm print: self foo.`
/// where `foo` is an unfrozen method of the entry class with the access
/// given, answering 'old'; answers what was printed.
fn foo_then_header(access: Access, word: i64) -> Vec<String> {
    let mut k = kernel();
    let object = k.b.object;
    let method_class = k.b.define_class("Method", object);
    k.b.set_role(Role::MethodClass, method_class);
    k.b.method(
        method_class,
        "header:",
        Access::Public,
        MethodSpec::Native(Native::MethodHeaderPut),
    );
    let old = k.b.string("old");
    let method = k.b.method(
        k.entry_class,
        "foo",
        access,
        MethodSpec::Bytecode {
            args: 0,
            locals: 0,
            code: {
                let mut a = Assembler::new();
                a.push_literal(0).return_top();
                a.finish()
            },
            literals: vec![old],
        },
    );
    k.b.heap.set_flags(method, 0);
    let word = Value::small_integer(word).unwrap();
    let literals = vec![
        k.b.string("print:"),
        k.b.string("foo"),
        method,
        k.b.string("header:"),
        word,
    ];
    let mut a = Assembler::new();
    a.push_parameter(VM)
        .byte(op::PUSH_SELF)
        .send(SendKind::Ordinary, 1, 0)
        .send(SendKind::Ordinary, 0, 1)
        .byte(op::POP)
        .push_literal(2)
        .push_literal(4)
        .send(SendKind::Ordinary, 3, 1)
        .byte(op::POP)
        .push_parameter(VM)
        .byte(op::PUSH_SELF)
        .send(SendKind::Ordinary, 1, 0)
        .send(SendKind::Ordinary, 0, 1)
        .byte(op::RETURN_NIL);
    k.b.method(
        k.entry_class,
        "main:args:",
        Access::Public,
        MethodSpec::Bytecode {
            args: 2,
            locals: 0,
            code: a.finish(),
            literals,
        },
    );
    let (heap, roles) = k.b.finish();
    let mut vm = Vm::new(heap, roles);
    let mut host = TestHost::default();
    let result = vm.run(&mut host, &[]);
    assert!(result.is_ok(), "{result:?}");
    host.printed
}

// An ordinary send passes a private method over, and Object's
// doesNotUnderstand: answers the selector.

#[test]
fn a_method_made_private_after_it_ran_is_no_longer_found() {
    // The first send has looked the method up and run it: the second must
    // not run what the first found.
    assert_eq!(foo_then_header(Access::Public, 2 << 28), ["old", "foo"]);
}

#[test]
fn a_method_made_public_after_a_lookup_passed_it_over_is_found() {
    // The method has never run, but the first send's lookup read it, in
    // the mixin of the receiver's class: the second must look again.
    assert_eq!(foo_then_header(Access::Private, 0), ["foo", "old"]);
}
