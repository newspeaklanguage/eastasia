// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! `vm run: method on: receiver withArguments: args` (native 186): a given
//! method runs with no lookup, whatever its access, and its super sends start
//! from its own mixin's application in the receiver's class chain.

mod common;

use common::*;
use eastasia_core::Value;
use eastasia_core::builder::MethodSpec;
use eastasia_core::bytecode::{Assembler, SendKind, op};
use eastasia_core::natives::Native;
use eastasia_core::object::{Access, Body, Space};
use eastasia_core::roles::Role;
use eastasia_core::{Completion, Vm, VmError};

fn code(f: impl FnOnce(&mut Assembler)) -> Vec<u8> {
    let mut a = Assembler::new();
    f(&mut a);
    a.finish()
}

fn si(n: i64) -> Value {
    Value::small_integer(n).unwrap()
}

/// A method answering the integer n.
fn answering(n: i16) -> MethodSpec {
    MethodSpec::Bytecode {
        args: 0,
        locals: 0,
        code: code(|a| {
            a.push_integer(n).return_top();
        }),
        literals: vec![],
    }
}

/// The classes the tests run methods of:
/// A, with `who` answering 1;
/// B, a subclass of A, with `who` answering 2, `up` answering `super who`,
/// and a private `secret:` answering its argument plus 1;
/// C, a subclass of B, with `who` answering 3;
/// D, unrelated, with `who` answering 4.
/// Answers {B>>up. B>>secret:. D>>who. an instance of C}.
fn classes(k: &mut Kernel) -> (Value, Value, Value, Value) {
    let object = k.b.object;
    let a = k.b.define_class("A", object);
    k.b.method(a, "who", Access::Public, answering(1));
    let b = k.b.define_class("B", a);
    k.b.method(b, "who", Access::Public, answering(2));
    let who = k.b.string("who");
    let up = k.b.method(
        b,
        "up",
        Access::Public,
        MethodSpec::Bytecode {
            args: 0,
            locals: 0,
            code: code(|a| {
                a.send(SendKind::Super, 0, 0).return_top();
            }),
            literals: vec![who],
        },
    );
    let secret = k.b.method(
        b,
        "secret:",
        Access::Private,
        MethodSpec::Bytecode {
            args: 1,
            locals: 0,
            code: code(|a| {
                a.push_parameter(1)
                    .push_integer(1)
                    .common_send(0)
                    .return_top();
            }),
            literals: vec![],
        },
    );
    let c = k.b.define_class("C", b);
    k.b.method(c, "who", Access::Public, answering(3));
    let d = k.b.define_class("D", object);
    let d_who = k.b.method(d, "who", Access::Public, answering(4));
    let instance = k.b.heap.allocate(c, Space::Actor(0), Body::Regular(vec![]));
    (up, secret, d_who, instance)
}

/// main = ( vm print: (vm run: method on: receiver withArguments: args) asString ),
/// or without asString when it fails: a failure's signal answers its reason's
/// name, a String,
/// with run:on:withArguments: on Object, since the test kernel's VMMirror
/// class is not at hand: the native does not use its receiver.
fn run(
    fails: bool,
    method: impl FnOnce(&mut Kernel) -> (Value, Value, Vec<Value>),
) -> (Result<Completion, VmError>, Vec<String>) {
    let mut k = kernel();
    let object = k.b.object;
    k.b.method(
        object,
        "run:on:withArguments:",
        Access::Public,
        MethodSpec::Native(Native::VmRunMethod),
    );
    let (m, receiver, args) = method(&mut k);
    let array_class = k.b.role(Role::ArrayClass).unwrap();
    let args =
        k.b.heap
            .allocate(array_class, Space::Actor(0), Body::Array(args));
    let literals = vec![
        k.b.string("print:"),
        k.b.string("asString"),
        k.b.string("run:on:withArguments:"),
        m,
        receiver,
        args,
    ];
    k.b.method(
        k.entry_class,
        "main:args:",
        Access::Public,
        MethodSpec::Bytecode {
            args: 2,
            locals: 0,
            code: code(|a| {
                a.push_parameter(VM)
                    .push_parameter(VM)
                    .push_literal(3)
                    .push_literal(4)
                    .push_literal(5)
                    .send(SendKind::Ordinary, 2, 3);
                if !fails {
                    a.send(SendKind::Ordinary, 1, 0);
                }
                a.send(SendKind::Ordinary, 0, 1).byte(op::RETURN_NIL);
            }),
            literals,
        },
    );
    let (heap, roles) = k.b.finish();
    let mut vm = Vm::new(heap, roles);
    let mut host = TestHost::default();
    let result = vm.run(&mut host, &[]);
    (result, host.printed)
}

#[test]
fn a_private_method_runs_with_no_lookup() {
    let (result, printed) = run(false, |k| {
        let (_, secret, _, c) = classes(k);
        (secret, c, vec![si(41)])
    });
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(printed, ["42"]);
}

#[test]
fn super_starts_above_the_methods_own_mixin() {
    // B>>up run on a C: super who is A's (1), not C's (3) or B's (2).
    let (result, printed) = run(false, |k| {
        let (up, _, _, c) = classes(k);
        (up, c, vec![])
    });
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(printed, ["1"]);
}

#[test]
fn a_receiver_without_the_methods_mixin_fails() {
    let (result, printed) = run(true, |k| {
        let (_, _, d_who, c) = classes(k);
        (d_who, c, vec![])
    });
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(printed, ["wrongKind"]);
}

#[test]
fn the_wrong_number_of_arguments_fails() {
    let (result, printed) = run(true, |k| {
        let (_, secret, _, c) = classes(k);
        (secret, c, vec![])
    });
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(printed, ["arity"]);
}

#[test]
fn a_method_that_is_not_one_fails() {
    let (result, printed) = run(true, |k| {
        let (_, _, _, c) = classes(k);
        (si(5), c, vec![])
    });
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(printed, ["wrongKind"]);
}
