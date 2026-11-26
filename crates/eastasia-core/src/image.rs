// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! Loading and saving images. Eastasia reads and writes the format through
//! Eurasia's own snapshot crate, by way of Eurasia's heap, so the two VMs
//! cannot disagree about the format (design, section 12). An image is in
//! the canonical order whichever VM writes it: one Eurasia wrote, loaded
//! here and saved, comes back byte for byte.

use std::collections::HashMap;

use eurasia_core::object::Heap as EurasiaHeap;
use eurasia_snapshot::{LoadError, read_image, write_image};

use crate::machine::{ActorState, FrameState, MachineState};
use crate::object::{Activation, Behavior, Body, Closure, Detached, Heap, Method, Mixin, shape};
use crate::object::{PromiseRecord, address_of};
use crate::roles::Roles;
use crate::value::Value;

/// Loads a snapshot (a checkpoint's machine state is ignored: the image
/// starts afresh).
pub fn load(bytes: &[u8]) -> Result<(Heap, Roles), LoadError> {
    let (heap, roles) = read_image(bytes)?;
    Ok(from_eurasia(&heap, &roles))
}

/// Saves a heap as a snapshot. The caller has collected it, as a snapshot
/// holds only what the roles reach.
pub fn save(heap: &Heap, roles: &Roles) -> Vec<u8> {
    let (heap, roles, _) = to_eurasia(heap, roles);
    write_image(&heap, &roles, None)
}

/// `body` with every value in it replaced by its image under `f`.
fn map_body(body: Body, f: &dyn Fn(Value) -> Value) -> Body {
    let all = |e: Vec<Value>| -> Vec<Value> { e.into_iter().map(f).collect() };
    let behavior = |b: Behavior| Behavior {
        mixin: f(b.mixin),
        superclass: f(b.superclass),
        enclosing_object: f(b.enclosing_object),
        name: f(b.name),
        this_class: f(b.this_class),
        library: f(b.library),
    };
    match body {
        Body::Regular(e) => Body::Regular(all(e)),
        Body::Array(e) => Body::Array(all(e)),
        Body::WeakArray(e) => Body::WeakArray(all(e)),
        Body::Ephemeron {
            key,
            value,
            finalizer,
        } => Body::Ephemeron {
            key: f(key),
            value: f(value),
            finalizer: f(finalizer),
        },
        Body::Method(m) => Body::Method(Method {
            literals: f(m.literals),
            mixin: f(m.mixin),
            selector: f(m.selector),
            source: f(m.source),
            library: f(m.library),
            ..m
        }),
        Body::Mixin(m) => Body::Mixin(Mixin {
            name: f(m.name),
            methods: f(m.methods),
            enclosing_mixin: f(m.enclosing_mixin),
            slot_names: f(m.slot_names),
            class_mixin: f(m.class_mixin),
            library: f(m.library),
            ..m
        }),
        Body::Class(b) => Body::Class(behavior(b)),
        Body::Metaclass(b) => Body::Metaclass(behavior(b)),
        Body::Closure(c) => Body::Closure(Closure {
            defining: f(c.defining),
            copied: all(c.copied),
            ..c
        }),
        Body::Activation(a) => Body::Activation(Activation {
            method: f(a.method),
            receiver: f(a.receiver),
            closure: f(a.closure),
            detached: a.detached.map(|d| Detached {
                sender: f(d.sender),
                bci: f(d.bci),
                temps: f(d.temps),
            }),
            ..a
        }),
        Body::FarRef { actor, target } => Body::FarRef {
            actor,
            target: f(target),
        },
        Body::Promise(p) => Body::Promise(PromiseRecord {
            value: f(p.value),
            owner: f(p.owner),
            waiters: f(p.waiters),
            queue: f(p.queue),
            ..p
        }),
        bytes @ (Body::Bytes(_) | Body::String(_) | Body::Float(_) | Body::LargeInteger { .. }) => {
            bytes
        }
    }
}

/// A heap holding what a Eurasia heap describes, and the roles in its
/// terms.
pub fn from_eurasia(source: &EurasiaHeap, roles: &Roles) -> (Heap, Roles) {
    let (heap, roles, _) = from_checkpoint(source, roles, None);
    (heap, roles)
}

/// As [`from_eurasia`], with a checkpoint's machine state in the new
/// heap's terms too.
pub fn from_checkpoint(
    source: &EurasiaHeap,
    roles: &Roles,
    machine: Option<MachineState>,
) -> (Heap, Roles, Option<MachineState>) {
    let mut heap = Heap::new();
    // Every object first, so that references can be filled in whatever
    // their direction.
    let mut place: HashMap<u64, Value> = HashMap::new();
    let mut made = Vec::with_capacity(source.len());
    for e in source.objects() {
        let o = source.object(e).expect("an object");
        let (code, size) = shape(&o.body);
        let v = heap.allocate_raw(code, o.header.flags, o.header.space, size);
        place.insert(e.to_bits(), v);
        made.push((v, o));
    }
    let tr = |e: Value| -> Value {
        if e.is_small_integer() {
            e
        } else {
            place[&e.to_bits()]
        }
    };
    let mut classes = Vec::with_capacity(made.len());
    for (v, o) in made {
        let at = address_of(v).expect("an object");
        heap.write_body(at, map_body(o.body, &tr));
        heap.set_hash_word_at(at, o.header.hash);
        classes.push((at, tr(o.header.class)));
    }
    // Classes last: a lineage is read off the classes' own fields.
    for (at, class) in classes {
        heap.give_class(at, class);
    }
    heap.set_allocation_counter(source.allocation_counter());
    heap.set_hash_counters(source.hash_counters().to_vec());
    // Everything loaded is old, as Eurasia's reader leaves it.
    heap.seal();
    let pairs: Vec<_> = roles.pairs().map(|(r, e)| (r, tr(e))).collect();
    let machine = machine.map(|m| map_machine(m, &tr));
    (heap, Roles::new(&pairs).expect("every role"), machine)
}

/// `m` with every value in it replaced by its image under `f`.
pub fn map_machine(m: MachineState, f: &dyn Fn(Value) -> Value) -> MachineState {
    MachineState {
        stack: m.stack.into_iter().map(f).collect(),
        frames: m
            .frames
            .into_iter()
            .map(|fr| FrameState {
                method: f(fr.method),
                receiver: f(fr.receiver),
                activation: fr.activation.map(f),
                closure: fr.closure.map(f),
                ..fr
            })
            .collect(),
        actors: m
            .actors
            .into_iter()
            .map(|a| ActorState {
                message_loop: f(a.message_loop),
                mailbox: a.mailbox.into_iter().map(f).collect(),
                ..a
            })
            .collect(),
        expats: m.expats.into_iter().map(|(c, o)| (f(c), o)).collect(),
        symbols: m.symbols.into_iter().map(|(k, v)| (k, f(v))).collect(),
        ..m
    }
}

/// Eurasia's description of a heap, the roles in its terms, and where each
/// object went (for whatever else the caller holds: a machine state).
pub fn to_eurasia(heap: &Heap, roles: &Roles) -> (EurasiaHeap, Roles, HashMap<u64, Value>) {
    let all: Vec<Value> = heap.objects().collect();
    // Where each will lie in Eurasia's arena: its shape decides.
    let mut place: HashMap<u64, Value> = HashMap::with_capacity(all.len());
    let mut offset = 0u64;
    let mut described = Vec::with_capacity(all.len());
    for &v in &all {
        let o = heap.object(v).expect("an object");
        place.insert(v.to_bits(), Value::reference(offset).expect("in range"));
        offset += EurasiaHeap::words_for(&o.body) as u64;
        described.push(o);
    }
    let tr = |v: Value| -> Value {
        if v.is_small_integer() {
            v
        } else {
            place[&v.to_bits()]
        }
    };
    let mut out = EurasiaHeap::new();
    for (&v, o) in all.iter().zip(described) {
        let e = out.insert_loaded(
            o.header.hash,
            tr(o.header.class),
            o.header.flags,
            o.header.space,
            map_body(o.body, &tr),
        );
        debug_assert_eq!(e, place[&v.to_bits()]);
    }
    out.set_allocation_counter(heap.allocation_counter());
    out.set_hash_counters(heap.hash_counters().to_vec());
    let pairs: Vec<_> = roles.pairs().map(|(r, v)| (r, tr(v))).collect();
    let roles = Roles::new(&pairs).expect("every role");
    (out, roles, place)
}
