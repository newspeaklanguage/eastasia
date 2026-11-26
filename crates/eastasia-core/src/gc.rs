// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! The collector (design, section 5.4), with the interface of Eurasia's
//! (`gc.rs` there).
//!
//! - **A minor collection** copies the young objects that the roots and
//!   the old objects reach into the old chunks of their spaces, and empties
//!   the nurseries. An object is promoted the first time it survives. The
//!   old objects that may refer to young ones are those whose card the
//!   write barrier marked ([`Heap::contents_mut`]).
//! - **A full collection** marks what the roots reach, then slides the
//!   survivors down over the dead (`Heap::compact`): the old objects keep
//!   their order, and the nursery's survivors follow them.
//! - **A large object** is not moved. It dies in a full collection, and its
//!   memory goes back to the system.
//!
//! Every space of the cohort is collected together, with the program
//! stopped. Collecting an actor's heap on its own waits for actors that run
//! in parallel (design, section 8).
//!
//! Reachability, as in Eurasia: a WeakArray's elements and an ephemeron's
//! key are weak; an ephemeron's value and finalizer are reachable once its
//! key is. A collected weak element becomes nil; an ephemeron whose key is
//! collected has key, value and finalizer set to nil. A minor collection
//! clears only what refers to young objects: a dead old one stays until
//! the next full collection.
//!
//! **What a collection clears is the collector's business** (design,
//! section 3.2). The interpreter lets it clear only at clearing points,
//! asks what it cleared ([`Heap::take_cleared`]) and has a recording log
//! it; a replay clears what the log says and collects with
//! [`Heap::collect_keeping_weak`]. So nothing here need be the same in a
//! recording and its replay: not when a collection runs, nor which kind,
//! nor how memory is laid out.

use alloc::vec::Vec;
use std::collections::{BTreeMap, HashSet};

use crate::object::{
    Chunk, Code, FROZEN, Format, Heap, SHARED, Space, VALUE, address_of, content_words, raw,
    value_at,
};
use crate::value::Value;
use eurasia_core::host::MOURNED;

/// Where each object went in a collection. It reads what the collection
/// left in the heap, so it is used, and dropped, before the heap allocates
/// or collects again.
pub struct Forwarding {
    full: bool,
    /// The memory the collection gave up, kept until this is dropped: what
    /// says where its objects went is in it.
    _retired: Vec<Chunk>,
}

impl Forwarding {
    /// Where the object that was at `o` is; `None` if it was collected.
    fn to(&self, o: usize) -> Option<usize> {
        match (raw::kind(o), self.full) {
            // Not moved; one that died is filler.
            (raw::LARGE, _) => (raw::code(o) != Code::Filler).then_some(o),
            (_, true) => raw::is_live(o).then(|| raw::slid(o)),
            (raw::YOUNG, false) => (raw::code(o) == Code::Forwarded).then(|| raw::forwarded(o)),
            (_, false) => Some(o),
        }
    }

    /// The value after the collection.
    #[inline]
    pub fn forward(&self, v: Value) -> Value {
        match address_of(v) {
            Some(o) => value_at(self.to(o).unwrap_or(o)),
            None => v,
        }
    }

    /// Whether the object `v` referred to survived (immediates always do).
    pub fn survived(&self, v: Value) -> bool {
        address_of(v).is_none_or(|o| self.to(o).is_some())
    }
}

/// What a collection did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Statistics {
    /// Objects before.
    pub before: usize,
    /// Objects after.
    pub after: usize,
}

/// What the collector has done since the heap was made, for measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    /// Minor collections, and the nanoseconds they took.
    pub minor: (u64, u64),
    /// Full collections, and the nanoseconds of their marking and of their
    /// compaction.
    pub full: (u64, u64, u64),
    /// The objects minor collections promoted.
    pub promoted: u64,
}

/// A full collection's objects still to scan. The marks themselves are in
/// the headers.
struct Marker {
    work: Vec<usize>,
    /// The objects scanned, and their words.
    count: usize,
    words: usize,
}

impl Marker {
    fn mark(&mut self, v: Value) {
        if let Some(o) = address_of(v)
            && raw::mark(o)
        {
            self.work.push(o);
        }
    }

    fn is_marked(&self, v: Value) -> bool {
        address_of(v).is_none_or(raw::is_marked)
    }
}

/// A minor collection's state.
#[derive(Default)]
struct Scavenge {
    /// The copies still to scan.
    work: Vec<usize>,
    /// Ephemerons whose key is not (yet) known to survive.
    pending: Vec<usize>,
    /// The WeakArrays that may refer to young objects.
    weak: Vec<usize>,
    survivors: usize,
}

/// The contents of object `o`, to rewrite in a collection (no barrier).
fn body<'a>(o: usize) -> &'a mut [Value] {
    // SAFETY: the object module's invariant; a collection has the heap to
    // itself, and holds one object's body at a time.
    unsafe { raw::body_mut(o, content_words(raw::code(o), raw::size(o))) }
}

/// Whether the object `v` refers to is not young, or has been copied.
fn survives_minor(v: Value) -> bool {
    address_of(v).is_none_or(|o| raw::kind(o) != raw::YOUNG || raw::code(o) == Code::Forwarded)
}

impl Heap {
    /// Forwards identities (`vm commit:`'s forwarding pairs): every
    /// reference to an object that `forward` maps is replaced by its image,
    /// in every object's class and fields, except an activation's method:
    /// frames already running keep their code.
    pub fn forward_identities(&mut self, forward: &impl Fn(Value) -> Value) {
        for v in self.objects() {
            let o = self.start(v).expect("an object");
            let class = forward(self.class_at(o));
            self.give_class(o, class);
            let code = self.code_at(o);
            if !code.has_references() {
                continue;
            }
            for (i, w) in self.contents_mut(o).iter_mut().enumerate() {
                if !(code == Code::Activation && i == 1) {
                    *w = forward(*w);
                }
            }
        }
        // Classes may have new mixins or superclasses.
        self.mark_lineages_stale();
    }

    /// A full collection: what `roots` (and nil) do not reach is gone.
    pub fn collect(&mut self, roots: &[Value], nil: Value) -> (Forwarding, Statistics) {
        self.collect_full(roots, nil, false)
    }

    /// A full collection that keeps everything reachable weakly or
    /// strongly, and clears nothing (a checkpoint's).
    pub fn collect_keeping_weak(
        &mut self,
        roots: &[Value],
        nil: Value,
    ) -> (Forwarding, Statistics) {
        self.collect_full(roots, nil, true)
    }

    /// Whether the next collection should be full: a commit asked for it,
    /// or the old objects have doubled since the last full one.
    pub fn full_collection_due(&self) -> bool {
        self.full_due || self.old_words > 2 * self.old_words_at_full.max(1 << 20)
    }

    /// A minor collection: the young objects that `roots`, nil and the old
    /// objects reach become old; the rest are gone.
    pub fn collect_minor(&mut self, roots: &[Value], nil: Value) -> (Forwarding, Statistics) {
        let before = self.count;
        self.verified("the program ran");
        let started = std::time::Instant::now();
        // A class's lineage is kept by the class, if it is the one the
        // class has now.
        self.refresh_lineages();
        let dirty = self.take_dirty();
        let mut s = Scavenge::default();
        self.evacuate(&mut s, nil);
        for &v in roots {
            self.evacuate(&mut s, v);
        }
        for o in dirty {
            self.scan(&mut s, o);
        }
        loop {
            while let Some(o) = s.work.pop() {
                self.scan(&mut s, o);
            }
            // An ephemeron whose key now survives enables its value.
            let mut enabled = false;
            for o in core::mem::take(&mut s.pending) {
                if survives_minor(body(o)[0]) {
                    self.scan_all(&mut s, o);
                    enabled = true;
                } else {
                    s.pending.push(o);
                }
            }
            if !enabled {
                break;
            }
        }
        // Ephemerons whose key died are mourned; weak references to dead
        // young objects become nil, and those to survivors follow them.
        // What is cleared is noted, by the weak object's hash number, for
        // the log (`Heap::take_cleared`).
        for &o in &s.pending {
            body(o).fill(nil);
            let number = self.hash_word_at(o).wrapping_sub(1);
            self.cleared.push((number, MOURNED));
        }
        for &o in &s.weak {
            let number = self.hash_word_at(o).wrapping_sub(1);
            for (i, w) in body(o).iter_mut().enumerate() {
                if let Some(young) = address_of(*w)
                    && raw::kind(young) == raw::YOUNG
                {
                    *w = if raw::code(young) == Code::Forwarded {
                        value_at(raw::forwarded(young))
                    } else {
                        self.cleared.push((number, i as u32));
                        nil
                    };
                }
            }
        }
        debug_assert!(s.work.is_empty());
        let forwarding = Forwarding {
            full: false,
            _retired: self.finish_minor(s.survivors),
        };
        self.totals.minor.0 += 1;
        self.totals.minor.1 += started.elapsed().as_nanos() as u64;
        self.totals.promoted += s.survivors as u64;
        self.verified("a minor collection");
        (
            forwarding,
            Statistics {
                before,
                after: self.count,
            },
        )
    }

    /// If asked to ([`Heap::set_verifying`]), checks the heap after `what`.
    fn verified(&self, what: &str) {
        if self.verifying
            && let Err(e) = self.verify()
        {
            panic!("the heap is unsound after {what}: {e}");
        }
    }

    /// The value `v` after the minor collection under way: the copy of a
    /// young object, made now if it has none; anything else as it is.
    fn evacuate(&mut self, s: &mut Scavenge, v: Value) -> Value {
        match address_of(v) {
            Some(o) if raw::kind(o) == raw::YOUNG => {
                if raw::code(o) == Code::Forwarded {
                    return value_at(raw::forwarded(o));
                }
                let to = self.promote(o);
                s.survivors += 1;
                s.work.push(to);
                value_at(to)
            }
            _ => v,
        }
    }

    /// Keeps what the old object `o` (a copy, or one whose card was
    /// marked) strongly refers to, and rewrites its references. An
    /// ephemeron whose key does not yet survive goes to `pending`, a
    /// WeakArray to `weak`.
    fn scan(&mut self, s: &mut Scavenge, o: usize) {
        match raw::code(o) {
            Code::Filler => {}
            Code::Ephemeron if !survives_minor(body(o)[0]) => {
                // The table finds the class's copy at the end.
                let class = self.class_at(o);
                self.evacuate(s, class);
                s.pending.push(o);
            }
            Code::WeakArray => {
                let class = self.class_at(o);
                self.evacuate(s, class);
                s.weak.push(o);
            }
            _ => self.scan_all(s, o),
        }
    }

    /// [`Heap::scan`], for an object all of whose references are strong.
    fn scan_all(&mut self, s: &mut Scavenge, o: usize) {
        let class = self.class_at(o);
        self.evacuate(s, class);
        if raw::code(o).has_references() {
            for w in body(o) {
                *w = self.evacuate(s, *w);
            }
        }
    }

    fn collect_full(
        &mut self,
        roots: &[Value],
        nil: Value,
        keep_weak: bool,
    ) -> (Forwarding, Statistics) {
        let before = self.count;
        self.verified("the program ran");
        let started = std::time::Instant::now();
        // As in a minor collection.
        self.refresh_lineages();
        self.start_marking();
        let mut m = Marker {
            work: Vec::new(),
            count: 0,
            words: 0,
        };
        m.mark(nil);
        roots.iter().for_each(|&v| m.mark(v));
        // Ephemerons whose key is not (yet) known to be reachable, and the
        // WeakArrays.
        let mut pending: Vec<usize> = Vec::new();
        let mut weak: Vec<usize> = Vec::new();
        loop {
            while let Some(o) = m.work.pop() {
                self.trace(o, &mut m, &mut pending, &mut weak, keep_weak);
            }
            // An ephemeron whose key has become reachable enables its value.
            let mut enabled = Vec::new();
            pending.retain(|&o| {
                let c = self.contents(o);
                if m.is_marked(c[0]) {
                    enabled.push(c[1]);
                    enabled.push(c[2]);
                    false
                } else {
                    true
                }
            });
            if enabled.is_empty() {
                break;
            }
            enabled.into_iter().for_each(|v| m.mark(v));
        }
        // Clear weak observations of collected objects. What is cleared
        // is noted, by the weak object's hash number, for the log
        // (`Heap::take_cleared`).
        for &o in &pending {
            body(o).fill(nil);
            let number = self.hash_word_at(o).wrapping_sub(1);
            self.cleared.push((number, MOURNED));
        }
        for &o in &weak {
            let number = self.hash_word_at(o).wrapping_sub(1);
            for (i, w) in body(o).iter_mut().enumerate() {
                if !m.is_marked(*w) {
                    *w = nil;
                    self.cleared.push((number, i as u32));
                }
            }
        }
        let marked = started.elapsed().as_nanos() as u64;
        let retired = self.compact(m.count, m.words);
        self.totals.full.0 += 1;
        self.totals.full.1 += marked;
        self.totals.full.2 += started.elapsed().as_nanos() as u64 - marked;
        self.verified("a full collection");
        let forwarding = Forwarding {
            full: true,
            _retired: retired,
        };
        (
            forwarding,
            Statistics {
                before,
                after: self.count,
            },
        )
    }

    /// Marks what object `o` strongly refers to; an ephemeron whose key is
    /// not yet marked goes to `pending`, a WeakArray to `weak`.
    fn trace(
        &self,
        o: usize,
        m: &mut Marker,
        pending: &mut Vec<usize>,
        weak: &mut Vec<usize>,
        keep_weak: bool,
    ) {
        let words = raw::words(o);
        raw::count_marked(o, words);
        m.count += 1;
        m.words += words;
        m.mark(self.class_at(o));
        match self.code_at(o) {
            Code::Ephemeron => {
                let c = self.contents(o);
                let (key, value, finalizer) = (c[0], c[1], c[2]);
                if keep_weak {
                    m.mark(key);
                }
                if m.is_marked(key) {
                    m.mark(value);
                    m.mark(finalizer);
                } else {
                    pending.push(o);
                }
            }
            Code::WeakArray if !keep_weak => weak.push(o),
            code if code.has_references() => {
                for &w in self.contents(o) {
                    m.mark(w);
                }
            }
            _ => {}
        }
    }

    /// Clones the mutable graph reachable from `root` into `space`, as
    /// actor creation copies the platform template. Shared, and not copied:
    /// immediates, values, frozen objects, objects marked [`SHARED`],
    /// program objects (methods, mixins), far references, and a class or
    /// metaclass whose enclosing object is shared. A class nested in a
    /// copied object is copied with it, so the copies' code reaches the
    /// copies' state. Copies are allocated in discovery order and keep
    /// their flags; weak elements are copied like strong ones. Answers the
    /// copy of `root`, or `root` itself if it is shared.
    pub fn clone_graph(&mut self, root: Value, space: Space) -> Value {
        let mut seen: HashSet<usize> = HashSet::new();
        // Breadth first; `order` is both the queue and the discovery order.
        let mut order: Vec<usize> = Vec::new();
        let visit = |v: Value, heap: &Heap, seen: &mut HashSet<usize>, order: &mut Vec<usize>| {
            if let Some(o) = heap.start(v)
                && !seen.contains(&o)
                && !heap.is_shared(o)
            {
                seen.insert(o);
                order.push(o);
            }
        };
        visit(root, self, &mut seen, &mut order);
        let mut head = 0;
        while head < order.len() {
            let o = order[head];
            head += 1;
            let mut refs = alloc::vec![self.class_at(o)];
            if self.code_at(o).has_references() {
                refs.extend_from_slice(self.contents(o));
            }
            for v in refs {
                visit(v, self, &mut seen, &mut order);
            }
        }
        // Allocate the copies, in discovery order, then rewrite them.
        let mut copy_of: BTreeMap<usize, Value> = BTreeMap::new();
        let mut copies = Vec::with_capacity(order.len());
        for &o in &order {
            let original = self.object(value_at(o)).expect("an object");
            let copy = self.allocate(original.header.class, space, original.body);
            self.set_flags(copy, original.header.flags);
            copy_of.insert(o, copy);
            copies.push(copy);
        }
        let forward = |v: Value| match address_of(v) {
            Some(o) => copy_of.get(&o).copied().unwrap_or(v),
            None => v,
        };
        for copy in copies {
            let o = self.start(copy).expect("a copy");
            let class = forward(self.class_at(o));
            self.give_class(o, class);
            if self.code_at(o).has_references() {
                for w in self.contents_mut(o) {
                    *w = forward(*w);
                }
            }
        }
        // The copied classes' lineages were read off their originals'
        // fields before these were rewritten.
        self.mark_lineages_stale();
        forward(root)
    }

    /// Whether object `o` is shared by every actor rather than copied with
    /// a platform (see [`Heap::clone_graph`]).
    fn is_shared(&self, o: usize) -> bool {
        let v = value_at(o);
        if self.flags(v) & (FROZEN | VALUE | SHARED) != 0 || self.space(v) == Some(Space::Program) {
            return true;
        }
        match self.format(v) {
            Some(Format::Method | Format::Mixin | Format::FarRef | Format::Promise) => true,
            Some(Format::Class | Format::Metaclass) => {
                match self.start(self.behavior(v).expect("a class").enclosing_object()) {
                    Some(e) => e == o || self.is_shared(e),
                    None => true,
                }
            }
            _ => false,
        }
    }
}
