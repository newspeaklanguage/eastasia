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

/// Runs `vm print: self callFoo. self commit: {{foo}. {foo'}. {}}. vm
/// print: self callFoo.` where `callFoo` answers `self foo`, `foo` answers
/// 'old' and `foo'` answers 'new', compiling a method at its `threshold`th
/// activation (0: never); answers what was printed.
fn call_commit_call(threshold: u32) -> Vec<String> {
    let mut k = kernel();
    let object = k.b.object;
    k.b.method(
        object,
        "commit:",
        Access::Public,
        MethodSpec::Native(Native::VmCommit),
    );
    let answering = |k: &mut common::Kernel, class: Value, text: &str| {
        let literal = k.b.string(text);
        k.b.method(
            class,
            "foo",
            Access::Public,
            MethodSpec::Bytecode {
                args: 0,
                locals: 0,
                code: {
                    let mut a = Assembler::new();
                    a.push_literal(0).return_top();
                    a.finish()
                },
                literals: vec![literal],
            },
        )
    };
    let entry_class = k.entry_class;
    let old = answering(&mut k, entry_class, "old");
    // The method to come is built as another class's, which nothing uses.
    let spare = k.b.define_class("Spare", object);
    let new = answering(&mut k, spare, "new");
    let selector = k.b.string("foo");
    k.b.method(
        entry_class,
        "callFoo",
        Access::Public,
        MethodSpec::Bytecode {
            args: 0,
            locals: 0,
            code: {
                let mut a = Assembler::new();
                a.byte(op::PUSH_SELF)
                    .send(SendKind::Ordinary, 0, 0)
                    .return_top();
                a.finish()
            },
            literals: vec![selector],
        },
    );
    let olds = k.b.array(vec![old]);
    let news = k.b.array(vec![new]);
    let maps = k.b.array(vec![]);
    let change_set = k.b.array(vec![olds, news, maps]);
    let literals = vec![
        k.b.string("print:"),
        k.b.string("callFoo"),
        change_set,
        k.b.string("commit:"),
    ];
    let mut a = Assembler::new();
    a.push_parameter(VM)
        .byte(op::PUSH_SELF)
        .send(SendKind::Ordinary, 1, 0)
        .send(SendKind::Ordinary, 0, 1)
        .byte(op::POP)
        .byte(op::PUSH_SELF)
        .push_literal(2)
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
    vm.set_jit_threshold(threshold);
    // A send site notes only methods that are old.
    vm.collect_garbage();
    let mut host = TestHost::default();
    let result = vm.run(&mut host, &[]);
    assert!(result.is_ok(), "{result:?}");
    host.printed
}

#[test]
fn a_commit_that_replaces_a_method_is_seen_by_a_send_that_found_the_old_one() {
    // The send in `callFoo` has found `foo` for the receiver's lineage,
    // which the commit leaves as it is: what the site learned for it, and
    // the code compiled from that, must go all the same.
    assert_eq!(call_commit_call(0), ["old", "new"]);
    assert_eq!(call_commit_call(1), ["old", "new"]);
}

#[test]
fn compiled_code_does_not_take_a_new_lineage_for_one_whose_id_it_had() {
    // `fooOf: holder` is `self garbageCollect. ^(self instantiate:
    // (holder at: 1)) foo`. The loop looks for compiled code after a
    // collection, so from its second activation the send of `foo` runs
    // compiled, for the lineage of A's instances. A's `foo` answers the
    // receiver, which compiled code does in line once it has tested the
    // lineage. Then A dies; the collection in the next activation
    // releases its lineage's id, and B's first instance takes it. The
    // compiled send must not do for a B what A's `foo` does.
    let mut k = kernel();
    let object = k.b.object;
    for (selector, native) in [
        ("instantiate:", Native::VmInstantiate),
        ("garbageCollect", Native::VmGarbageCollect),
    ] {
        k.b.method(object, selector, Access::Public, MethodSpec::Native(native));
    }
    let array = k.b.role(Role::ArrayClass).unwrap();
    for (selector, native) in [
        ("at:", Native::IndexedAt),
        ("at:put:", Native::IndexedAtPut),
    ] {
        k.b.method(array, selector, Access::Public, MethodSpec::Native(native));
    }
    let class_a = k.b.define_class("A", object);
    k.b.method(class_a, "foo", Access::Public, MethodSpec::ReturnSelf(0));
    let class_b = k.b.define_class("B", object);
    let literal = k.b.string("b");
    k.b.method(
        class_b,
        "foo",
        Access::Public,
        MethodSpec::Bytecode {
            args: 0,
            locals: 0,
            code: {
                let mut a = Assembler::new();
                a.push_literal(0).return_top();
                a.finish()
            },
            literals: vec![literal],
        },
    );
    let holder_a = k.b.array(vec![class_a]);
    let holder_b = k.b.array(vec![class_b]);
    let one = Value::small_integer(1).unwrap();
    let literals = vec![
        k.b.string("garbageCollect"),
        k.b.string("instantiate:"),
        k.b.string("at:"),
        one,
        k.b.string("foo"),
    ];
    k.b.method(
        k.entry_class,
        "fooOf:",
        Access::Public,
        MethodSpec::Bytecode {
            args: 1,
            locals: 0,
            code: {
                let mut a = Assembler::new();
                a.byte(op::PUSH_SELF)
                    .send(SendKind::Ordinary, 0, 0)
                    .byte(op::POP)
                    .byte(op::PUSH_SELF)
                    .push_parameter(1)
                    .push_literal(3)
                    .send(SendKind::Ordinary, 2, 1)
                    .send(SendKind::Ordinary, 1, 1)
                    .send(SendKind::Ordinary, 4, 0)
                    .return_top();
                a.finish()
            },
            literals,
        },
    );
    let literals = vec![
        k.b.string("print:"),
        k.b.string("fooOf:"),
        holder_a,
        holder_b,
        k.b.string("at:put:"),
        one,
    ];
    let mut a = Assembler::new();
    for _ in 0..4 {
        a.byte(op::PUSH_SELF)
            .push_literal(2)
            .send(SendKind::Ordinary, 1, 1)
            .byte(op::POP);
    }
    // holderA at: 1 put: nil. vm print: (self fooOf: holderB).
    a.push_literal(2)
        .push_literal(5)
        .byte(op::PUSH_NIL)
        .send(SendKind::Ordinary, 4, 2)
        .byte(op::POP)
        .push_parameter(VM)
        .byte(op::PUSH_SELF)
        .push_literal(3)
        .send(SendKind::Ordinary, 1, 1)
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
    vm.set_jit_threshold(2);
    // A send site notes only methods that are old.
    vm.collect_garbage();
    let mut host = TestHost::default();
    let result = vm.run(&mut host, &[]);
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(host.printed, ["b"]);
}
