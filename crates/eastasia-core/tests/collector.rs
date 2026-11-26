// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! The collector (design, section 5.4): minor collections, full ones, and
//! what they must agree on.

use eastasia_core::image;
use eastasia_core::object::{Body, Heap, Space};
use eastasia_core::roles::{Role, Roles};
use eastasia_core::value::Value;
use eurasia_core::builder::first_light_image;

const ACTOR: Space = Space::Actor(0);

/// A loaded image: everything in it is old. A full collection slides the
/// survivors down over the dead, so with nothing dead among them the
/// image's objects (the roles, the classes) stay where they are, and the
/// tests forward only what they allocate.
fn heap() -> (Heap, Roles, Value, Value) {
    let (heap, roles) = first_light_image();
    let (mut heap, roles) = image::from_eurasia(&heap, &roles);
    let nil = roles.get(Role::Nil);
    // What the builder left unreachable goes first.
    let (fwd, _) = heap.collect(&roots(&roles, &[]), nil);
    let pairs: Vec<_> = roles.pairs().map(|(r, v)| (r, fwd.forward(v))).collect();
    let roles = Roles::new(&pairs).unwrap();
    let (nil, array) = (roles.get(Role::Nil), roles.get(Role::ArrayClass));
    // Every collection of these tests checks the heap.
    heap.set_verifying(true);
    (heap, roles, nil, array)
}

fn roots(roles: &Roles, more: &[Value]) -> Vec<Value> {
    roles
        .pairs()
        .map(|(_, v)| v)
        .chain(more.iter().copied())
        .collect()
}

fn array(h: &mut Heap, class: Value, elements: &[Value]) -> Value {
    h.allocate(class, ACTOR, Body::Array(elements.to_vec()))
}

fn small(n: i64) -> Value {
    Value::small_integer(n).unwrap()
}

/// The heap's own count is the number of objects a walk finds.
fn counted(h: &Heap) {
    assert_eq!(h.len(), h.objects().len());
}

#[test]
fn a_full_collection_drops_the_dead_and_clears_weak_references() {
    let (mut h, roles, nil, class) = heap();
    let weak_class = roles.get(Role::WeakArrayClass);
    let dead = array(&mut h, class, &[nil]);
    let kept = array(&mut h, class, &[small(7)]);
    let weak = h.allocate(weak_class, ACTOR, Body::WeakArray(vec![dead, kept]));
    let before = h.len();
    let (fwd, stats) = h.collect(&roots(&roles, &[weak, kept]), nil);
    assert_eq!((stats.before, stats.after), (before, before - 1));
    assert!(fwd.survived(kept) && !fwd.survived(dead));
    let (weak, kept, nil) = (fwd.forward(weak), fwd.forward(kept), fwd.forward(nil));
    assert_eq!(h.fields(weak).unwrap(), &[nil, kept]);
    assert_eq!(h.fields(kept).unwrap(), &[small(7)]);
    counted(&h);
}

#[test]
fn a_minor_collection_keeps_what_old_objects_refer_to() {
    let (mut h, roles, nil, class) = heap();
    let old = array(&mut h, class, &[nil]);
    let (fwd, _) = h.collect_minor(&roots(&roles, &[old]), nil);
    let old = fwd.forward(old);
    // Only the old object refers to the young one; no root does.
    let young = array(&mut h, class, &[small(42)]);
    let garbage = array(&mut h, class, &[nil]);
    h.fields_mut(old).unwrap()[0] = young;
    let before = h.len();
    let (fwd, stats) = h.collect_minor(&roots(&roles, &[]), nil);
    assert_eq!(stats.after, before - 1);
    assert!(fwd.survived(young) && !fwd.survived(garbage));
    // The old object did not move, and refers to the young one's copy.
    assert_eq!(fwd.forward(old), old);
    let young = h.fields(old).unwrap()[0];
    assert_eq!(young, fwd.forward(young));
    assert_eq!(h.fields(young).unwrap(), &[small(42)]);
    counted(&h);
    // A minor collection does not look at old objects: unreachable, the
    // pair stays until a full one.
    let n = h.len();
    h.collect_minor(&roots(&roles, &[]), nil);
    assert_eq!(h.len(), n);
    h.collect(&roots(&roles, &[]), nil);
    assert_eq!(h.len(), n - 2);
    counted(&h);
}

#[test]
fn a_minor_collection_clears_weak_references_to_young_garbage_only() {
    let (mut h, roles, nil, class) = heap();
    let weak_class = roles.get(Role::WeakArrayClass);
    let old_dead = array(&mut h, class, &[nil]);
    let weak = h.allocate(weak_class, ACTOR, Body::WeakArray(vec![nil, nil, nil]));
    let (fwd, _) = h.collect_minor(&roots(&roles, &[weak, old_dead]), nil);
    let (weak, old_dead) = (fwd.forward(weak), fwd.forward(old_dead));
    let young_dead = array(&mut h, class, &[nil]);
    let young_kept = array(&mut h, class, &[nil]);
    h.fields_mut(weak)
        .unwrap()
        .copy_from_slice(&[old_dead, young_dead, young_kept]);
    let (fwd, _) = h.collect_minor(&roots(&roles, &[weak, young_kept]), nil);
    let young_kept = fwd.forward(young_kept);
    assert_eq!(h.fields(weak).unwrap(), &[old_dead, nil, young_kept]);
    // The full collection clears the reference to the dead old object.
    let (fwd, _) = h.collect(&roots(&roles, &[weak, young_kept]), nil);
    let (weak, young_kept, nil) = (fwd.forward(weak), fwd.forward(young_kept), fwd.forward(nil));
    assert_eq!(h.fields(weak).unwrap(), &[nil, nil, young_kept]);
}

#[test]
fn an_ephemeron_value_lives_only_while_its_key_does() {
    for minor in [true, false] {
        let (mut h, roles, nil, class) = heap();
        let ephemeron_class = roles.get(Role::EphemeronClass);
        let make = |h: &mut Heap| {
            let key = array(h, class, &[nil]);
            let value = array(h, class, &[small(1)]);
            let e = h.allocate(
                ephemeron_class,
                ACTOR,
                Body::Ephemeron {
                    key,
                    value,
                    finalizer: nil,
                },
            );
            (key, e)
        };
        let (key1, e1) = make(&mut h);
        let (_, e2) = make(&mut h);
        let all = roots(&roles, &[key1, e1, e2]);
        let (fwd, _) = if minor {
            h.collect_minor(&all, nil)
        } else {
            h.collect(&all, nil)
        };
        let (e1, e2, nil) = (fwd.forward(e1), fwd.forward(e2), fwd.forward(nil));
        let [key, value, _] = h.ephemeron(e1).unwrap();
        assert_eq!(key, fwd.forward(key1));
        assert_eq!(h.fields(value).unwrap(), &[small(1)]);
        assert_eq!(h.ephemeron(e2).unwrap(), [nil, nil, nil]);
        counted(&h);
    }
}

#[test]
fn survivors_keep_their_contents_classes_and_hashes_across_many_chunks() {
    let (mut h, roles, mut nil, class) = heap();
    let string_class = roles.get(Role::StringClass);
    // A list a few megabytes long, every other cell garbage, with strings
    // of every length and a hash asked of some.
    let mut head = nil;
    let mut hashes = Vec::new();
    let n = 60_000;
    for i in 0..n {
        let text = h.allocate(string_class, ACTOR, Body::String(vec![b'a'; i % 40]));
        array(&mut h, class, &[text, nil, nil, nil, nil]);
        head = array(&mut h, class, &[small(i as i64), text, head]);
        if i % 7 == 0 {
            hashes.push((i, h.hash_number(head, 0).unwrap()));
        }
        // Collections of both kinds along the way.
        if i % 9_000 == 8_999 {
            let all = roots(&roles, &[head]);
            let (fwd, _) = if i % 18_000 == 8_999 {
                h.collect_minor(&all, nil)
            } else {
                h.collect(&all, nil)
            };
            (head, nil) = (fwd.forward(head), fwd.forward(nil));
            counted(&h);
        }
    }
    let class = h.class(head).unwrap();
    let (fwd, _) = h.collect(&roots(&roles, &[head]), nil);
    let (mut cell, nil, class) = (fwd.forward(head), fwd.forward(nil), fwd.forward(class));
    counted(&h);
    let mut hashes = hashes.into_iter().rev().peekable();
    for i in (0..n).rev() {
        let f = h.fields(cell).unwrap().to_vec();
        assert_eq!(f[0], small(i as i64));
        assert_eq!(h.string_bytes(f[1]).unwrap(), vec![b'a'; i % 40]);
        assert_eq!(h.class(cell), Some(class));
        if hashes.peek().is_some_and(|&(at, _)| at == i) {
            let (_, hash) = hashes.next().unwrap();
            assert_eq!(h.hash_number(cell, 0), Some(hash));
        }
        cell = f[2];
    }
    assert_eq!(cell, nil);
}

#[test]
fn a_full_collection_gives_memory_back() {
    let (mut h, roles, nil, class) = heap();
    let (start, _) = h.memory_words();
    let mut keep = Vec::new();
    for i in 0..200_000 {
        let a = array(&mut h, class, &[small(i), nil, nil, nil, nil, nil]);
        if i % 100 == 0 {
            keep.push(a);
        }
    }
    let holder = array(&mut h, class, &keep);
    // A minor collection promotes the survivors and keeps the nursery.
    let (fwd, _) = h.collect_minor(&roots(&roles, &[holder]), nil);
    let (grown, _) = h.memory_words();
    assert!(grown > start + 1_000_000);
    // With nothing kept and nothing allocated since, a full collection
    // gives back the old chunks and all of the nursery but a chunk.
    drop(fwd);
    h.collect(&roots(&roles, &[]), nil);
    let (end, used) = h.memory_words();
    assert!(end < grown / 2, "{end} of {grown} words still held");
    assert!(used <= end);
    counted(&h);
}

#[test]
fn a_large_object_is_not_moved_and_keeps_young_objects_alive() {
    let (mut h, roles, nil, class) = heap();
    let big = array(&mut h, class, &vec![nil; 100_000]);
    let young = array(&mut h, class, &[small(5)]);
    // Stored at allocation or afterwards, the reference is seen.
    h.fields_mut(big).unwrap()[99_999] = young;
    let (fwd, _) = h.collect_minor(&roots(&roles, &[big]), nil);
    assert_eq!(fwd.forward(big), big);
    let young = h.fields(big).unwrap()[99_999];
    assert_eq!(h.fields(young).unwrap(), &[small(5)]);
    let later = array(&mut h, class, &[small(6)]);
    h.fields_mut(big).unwrap()[0] = later;
    let (fwd, _) = h.collect(&roots(&roles, &[big]), nil);
    assert_eq!(fwd.forward(big), big);
    let later = h.fields(big).unwrap()[0];
    assert_eq!(h.fields(later).unwrap(), &[small(6)]);
    // Unreachable, it goes, and its memory with it.
    let (held, _) = h.memory_words();
    let before = h.len();
    let (fwd, _) = h.collect(&roots(&roles, &[]), nil);
    assert!(!fwd.survived(big));
    drop(fwd);
    assert_eq!(h.len(), before - 3);
    assert!(h.memory_words().0 + 100_000 <= held);
    counted(&h);
}

#[test]
fn when_a_full_collection_is_due_does_not_depend_on_the_layout() {
    // The same objects, loaded and sealed or left by a full collection,
    // count the same old words.
    let (mut h, roles, nil, class) = heap();
    let mut head = nil;
    for i in 0..50_000 {
        array(&mut h, class, &[nil, nil]);
        head = array(&mut h, class, &[small(i), head]);
    }
    let all = roots(&roles, &[head]);
    let (fwd, _) = h.collect(&all, nil);
    let all: Vec<_> = all.iter().map(|&v| fwd.forward(v)).collect();
    drop(fwd);
    let pairs: Vec<_> = roles.pairs().zip(&all).map(|((r, _), &v)| (r, v)).collect();
    let bytes = image::save(&h, &Roles::new(&pairs).unwrap());
    let (loaded, _) = image::load(&bytes).unwrap();
    assert_eq!(loaded.len(), h.len());
    assert_eq!(loaded.old_words(), h.old_words());
}
