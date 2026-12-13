// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! The object model and the heap (design, sections 5.1 to 5.4).
//!
//! **A fork.** The heap's interface, from `impl Heap` down, is Eurasia's
//! (`eurasia-core/src/object.rs`, at its branch `contract-v9`), so that
//! Eurasia's natives and interpreter could be forked onto it with few
//! changes. What differs is underneath:
//!
//! - A reference is a **tagged address**, not an arena offset, so a field
//!   access is one instruction. The value type is Eurasia's own: the bits
//!   of a reference to the object at `address` are `address | 1`, which is
//!   the reference to "arena offset `address / 2`" in Eurasia's reading.
//! - The header is **two words**, and holds the object's **lineage**
//!   ([`crate::lineage`]) and class id, not its class.
//! - Each actor has its own space, and the program has one. A space is a
//!   nursery, old chunks and large objects ([`Chunks`]); the collector is in
//!   [`crate::gc`].
//!
//! | word | bits | holds |
//! |---|---|---|
//! | 0 | 0-4 | format code |
//! | 0 | 5-12 | flags (the snapshot format's) |
//! | 0 | 16-39 | class id: an index into the cohort's class table |
//! | 0 | 40-63 | lineage id |
//! | 1 | 0-31 | size: fields or bytes, by format |
//! | 1 | 32-63 | hash field (see [`Heap::hash_word`]) |
//!
//! A guard in compiled code compares the top of word 0 with a constant.
//!
//! **The invariant the unsafe code here relies on:** a reference held
//! anywhere in the VM points to the header of an object this heap
//! allocated. Objects move and memory is given back only in a collection
//! ([`crate::gc`]), which the interpreter runs at a safepoint and after
//! which it replaces every reference it holds through the collection's
//! [`crate::gc::Forwarding`], before it allocates again. Nothing outside
//! the crate can make a reference except by `Value::reference` or
//! `Value::from_bits` with a number of its own invention; the VM never
//! does.

use alloc::rc::Rc;
use alloc::vec::Vec;
use std::collections::{HashMap, HashSet};

pub use eurasia_core::object::{
    Access, Activation, Behavior, Body, Closure, Detached, FLAGS, FROZEN, Format, HashWord, Header,
    Method, MethodHeader, MethodKind, Mixin, Object, PromiseRecord, SHARED, SIMULATION_ROOT, Space,
    VALUE, VALUE_CLASS,
};

use crate::lineage::Lineages;
use crate::value::Value;

// A body is read as a slice of values, which are words.
const _: () = assert!(size_of::<Value>() == 8 && align_of::<Value>() == 8);

/// The header words of an object.
pub(crate) const HEADER: usize = 2;

/// The heap's format codes. `Filler` marks where an object was: one that
/// moved (see [`Heap::reshape`]), or a large one that was collected. Every
/// walk skips it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Code {
    Regular = 0,
    Bytes = 1,
    String = 2,
    Array = 3,
    WeakArray = 4,
    Ephemeron = 5,
    Float = 6,
    LargePositive = 7,
    LargeNegative = 8,
    Method = 9,
    Mixin = 10,
    Class = 11,
    Metaclass = 12,
    Closure = 13,
    Activation = 14,
    FarRef = 15,
    Promise = 16,
    Filler = 17,
    /// Where a young object was, during a minor collection and until its
    /// [`crate::gc::Forwarding`] is done with: the second header word is
    /// the address of the copy.
    Forwarded = 18,
}

impl Code {
    #[inline]
    fn from_bits(b: u64) -> Code {
        match b {
            0 => Code::Regular,
            1 => Code::Bytes,
            2 => Code::String,
            3 => Code::Array,
            4 => Code::WeakArray,
            5 => Code::Ephemeron,
            6 => Code::Float,
            7 => Code::LargePositive,
            8 => Code::LargeNegative,
            9 => Code::Method,
            10 => Code::Mixin,
            11 => Code::Class,
            12 => Code::Metaclass,
            13 => Code::Closure,
            14 => Code::Activation,
            15 => Code::FarRef,
            16 => Code::Promise,
            18 => Code::Forwarded,
            _ => Code::Filler,
        }
    }

    fn format(self) -> Option<Format> {
        Some(match self {
            Code::Regular => Format::Regular,
            Code::Bytes => Format::Bytes,
            Code::String => Format::String,
            Code::Array => Format::Array,
            Code::WeakArray => Format::WeakArray,
            Code::Ephemeron => Format::Ephemeron,
            Code::Float => Format::Float,
            Code::LargePositive | Code::LargeNegative => Format::LargeInteger,
            Code::Method => Format::Method,
            Code::Mixin => Format::Mixin,
            Code::Class => Format::Class,
            Code::Metaclass => Format::Metaclass,
            Code::Closure => Format::Closure,
            Code::Activation => Format::Activation,
            Code::FarRef => Format::FarRef,
            Code::Promise => Format::Promise,
            Code::Filler | Code::Forwarded => return None,
        })
    }

    /// Whether the contents are bytes (the size is their count).
    pub(crate) fn is_bytes(self) -> bool {
        matches!(
            self,
            Code::Bytes | Code::String | Code::LargePositive | Code::LargeNegative
        )
    }

    /// Whether the contents are values the collector scans (all but bytes,
    /// Float and Filler).
    pub(crate) fn has_references(self) -> bool {
        !self.is_bytes() && !matches!(self, Code::Float | Code::Filler | Code::Forwarded)
    }
}

/// The number of content words of an object with this code and size.
#[inline]
pub(crate) fn content_words(code: Code, size: usize) -> usize {
    match code {
        Code::Bytes | Code::String | Code::LargePositive | Code::LargeNegative => size.div_ceil(8),
        Code::Float => 1,
        _ => size,
    }
}

/// The code and size of an object with this body.
pub(crate) fn shape(body: &Body) -> (Code, usize) {
    match body {
        Body::Regular(e) => (Code::Regular, e.len()),
        Body::Bytes(b) => (Code::Bytes, b.len()),
        Body::String(b) => (Code::String, b.len()),
        Body::Array(e) => (Code::Array, e.len()),
        Body::WeakArray(e) => (Code::WeakArray, e.len()),
        Body::Ephemeron { .. } => (Code::Ephemeron, 3),
        Body::Float(_) => (Code::Float, 0),
        Body::LargeInteger {
            negative,
            magnitude,
        } => (
            if *negative {
                Code::LargeNegative
            } else {
                Code::LargePositive
            },
            magnitude.len(),
        ),
        Body::Method(_) => (Code::Method, 8),
        Body::Mixin(_) => (Code::Mixin, 7),
        Body::Class(_) => (Code::Class, 6),
        Body::Metaclass(_) => (Code::Metaclass, 6),
        Body::Closure(c) => (Code::Closure, C_COPIED + c.copied.len()),
        Body::Activation(_) => (Code::Activation, 8),
        Body::FarRef { .. } => (Code::FarRef, 2),
        Body::Promise(_) => (Code::Promise, 5),
    }
}

/// The header address of the object `v` refers to, or `None` for a
/// SmallInteger.
#[inline]
pub(crate) fn address_of(v: Value) -> Option<usize> {
    (!v.is_small_integer()).then(|| (v.to_bits() - 1) as usize)
}

/// The reference to the object whose header is at `o`.
#[inline]
pub(crate) fn value_at(o: usize) -> Value {
    Value::from_bits(o as u64 | 1)
}

/// Raw access to objects by header address, and to the chunk an object
/// lies in. This, [`Chunk`] and [`Chunks`] are the only code in the VM that
/// dereferences addresses.
///
/// **A chunk** is a block of memory aligned to [`CHUNK_BYTES`], so the chunk
/// of an object is its address with the low bits cleared. A chunk starts
/// with a header:
///
/// | words | holds |
/// |---|---|
/// | 0 | the owner: an actor's number, or [`PROGRAM`] |
/// | 1 | the kind: [`YOUNG`], [`OLD`] or [`LARGE`] |
/// | 2-5 | where a full collection slides the chunk's survivors |
/// | 6 | the words of the objects a full collection has marked |
/// | 7 | the value of an object's mark bit that means it is marked |
/// | from 8 | the card table: a byte per card of 64 words |
/// | then | the start table: a byte per card, where its first object starts |
/// | then | the live bitmap: a bit per word |
/// | then | the live words before each card, 32 bits each |
///
/// That is 2.8% of the chunk. A large object has a chunk of its own, with
/// only the first 16 words of header: its one card byte is where the card
/// table starts.
pub(crate) mod raw {
    use super::{Code, HEADER, Space, Value, content_words};

    const FLAGS_SHIFT: u32 = 5;
    const MARK: u64 = 1 << 13;
    const CLASS_SHIFT: u32 = 16;
    const LINEAGE_SHIFT: u32 = 40;
    const ID_MASK: u64 = (1 << 24) - 1;
    /// The largest class or lineage id.
    pub(crate) const MAX_ID: u32 = ID_MASK as u32;
    /// The bytes of a chunk, and its alignment.
    pub(crate) const CHUNK_BYTES: usize = 1 << 18;
    /// The words of a chunk.
    pub(crate) const CHUNK_WORDS: usize = CHUNK_BYTES / 8;
    /// The words a card covers. A card is also one word of the live bitmap.
    pub(crate) const CARD_WORDS: usize = 64;
    /// The cards of a chunk.
    pub(crate) const CARDS: usize = CHUNK_WORDS / CARD_WORDS;
    const H_KIND: usize = 1;
    const H_DEST0: usize = 2;
    const H_SPLIT: usize = 3;
    const H_DEST1: usize = 4;
    const H_FIXED: usize = 5;
    const H_MARKED: usize = 6;
    const H_BLACK: usize = 7;
    const H_CARDS: usize = 8;
    const H_STARTS: usize = H_CARDS + CARDS / 8;
    const H_LIVE: usize = H_STARTS + CARDS / 8;
    const H_BEFORE: usize = H_LIVE + CARDS;
    /// The words of a chunk's header: its first object is here.
    pub(crate) const CHUNK_HEADER: usize = H_BEFORE + CARDS / 2;
    /// The words of a large object's chunk header.
    pub(crate) const LARGE_HEADER: usize = 16;
    /// An object of more words than this has a chunk of its own.
    pub(crate) const LARGE_WORDS: usize = 2048;
    /// The chunk header's word for the program space.
    pub(crate) const PROGRAM: u64 = u64::MAX;
    /// The kind of a chunk of the nursery: its objects are young.
    pub(crate) const YOUNG: u64 = 0;
    /// The kind of a chunk of old objects.
    pub(crate) const OLD: u64 = 1;
    /// The kind of a large object's chunk. A large object is old.
    pub(crate) const LARGE: u64 = 2;
    /// The start table's byte for a card in which no object starts.
    const NO_START: u8 = 0xff;

    #[inline]
    fn w0(o: usize) -> u64 {
        // SAFETY: the module invariant: `o` is a live object's header.
        unsafe { *(o as *const u64) }
    }
    #[inline]
    fn w1(o: usize) -> u64 {
        // SAFETY: the module invariant.
        unsafe { *(o as *const u64).add(1) }
    }

    /// The header bit a full collection marks with: bit 13 of word 0.
    pub(crate) const MARK_BIT: u64 = MARK;

    /// Writes a fresh header: no class, no hash. `mark` is the mark bit's
    /// value: every object's is the same between collections
    /// ([`is_marked`]).
    pub(crate) fn init(o: usize, code: Code, flags: u8, size: usize, mark: u64) {
        let size = u32::try_from(size).expect("an object of at most 2^32 fields or bytes");
        // SAFETY: the caller allocated the two words at `o`.
        unsafe {
            *(o as *mut u64) = code as u64 | u64::from(flags) << FLAGS_SHIFT | mark;
            *(o as *mut u64).add(1) = u64::from(size);
        }
    }
    /// The first header word [`init`] and [`set_ids`] leave.
    pub(crate) fn fresh_word(code: Code, flags: u8, mark: u64, class_id: u32, lineage: u32) -> u64 {
        assert!(class_id <= MAX_ID && lineage <= MAX_ID, "ids in range");
        code as u64
            | u64::from(flags) << FLAGS_SHIFT
            | mark
            | u64::from(class_id) << CLASS_SHIFT
            | u64::from(lineage) << LINEAGE_SHIFT
    }
    #[inline]
    pub(crate) fn code(o: usize) -> Code {
        Code::from_bits(w0(o) & 31)
    }
    /// Whether object `o` has format code `code` (which is not `Filler`).
    #[inline(always)]
    pub(crate) fn is(o: usize, code: Code) -> bool {
        w0(o) & 31 == code as u64
    }
    #[inline]
    pub(crate) fn flags(o: usize) -> u8 {
        (w0(o) >> FLAGS_SHIFT) as u8
    }
    pub(crate) fn set_flags(o: usize, flags: u8) {
        let w = w0(o) & !(0xff << FLAGS_SHIFT) | u64::from(flags) << FLAGS_SHIFT;
        // SAFETY: the module invariant.
        unsafe { *(o as *mut u64) = w }
    }
    #[inline]
    pub(crate) fn class_id(o: usize) -> u32 {
        ((w0(o) >> CLASS_SHIFT) & ID_MASK) as u32
    }
    #[inline]
    pub(crate) fn lineage(o: usize) -> u32 {
        (w0(o) >> LINEAGE_SHIFT) as u32
    }
    pub(crate) fn set_ids(o: usize, class_id: u32, lineage: u32) {
        assert!(class_id <= MAX_ID && lineage <= MAX_ID, "ids in range");
        let w = w0(o) & 0xffff
            | u64::from(class_id) << CLASS_SHIFT
            | u64::from(lineage) << LINEAGE_SHIFT;
        // SAFETY: the module invariant.
        unsafe { *(o as *mut u64) = w }
    }
    #[inline]
    pub(crate) fn size(o: usize) -> usize {
        (w1(o) & 0xffff_ffff) as usize
    }
    /// The words of object `o`, its header included.
    #[inline]
    pub(crate) fn words(o: usize) -> usize {
        HEADER + content_words(code(o), size(o))
    }
    #[inline]
    pub(crate) fn hash_field(o: usize) -> u32 {
        (w1(o) >> 32) as u32
    }
    pub(crate) fn set_hash_field(o: usize, field: u32) {
        let w = w1(o) & 0xffff_ffff | u64::from(field) << 32;
        // SAFETY: the module invariant.
        unsafe { *(o as *mut u64).add(1) = w }
    }
    /// Whether the full collection under way has marked object `o`: its
    /// mark bit has the value its chunk's header gives. A collection
    /// leaves that value in every survivor, new objects are made with it,
    /// and the next collection takes the other value to mean marked, so
    /// no mark is ever cleared. Filler has no mark.
    #[inline]
    pub(crate) fn is_marked(o: usize) -> bool {
        w0(o) & MARK == header(chunk_of(o), H_BLACK)
    }
    /// Marks object `o`; answers whether it was not marked.
    #[inline]
    pub(crate) fn mark(o: usize) -> bool {
        let w = w0(o);
        if w & MARK == header(chunk_of(o), H_BLACK) {
            return false;
        }
        // SAFETY: the module invariant.
        unsafe { *(o as *mut u64) = w ^ MARK };
        true
    }
    /// Counts the `words` words of object `o`, just marked, in its chunk.
    #[inline]
    pub(crate) fn count_marked(o: usize, words: usize) {
        // SAFETY: inside the chunk header (a large object's too).
        unsafe { *(chunk_of(o) as *mut u64).add(H_MARKED) += words as u64 }
    }
    /// Turns object `o` into filler of the same extent.
    pub(crate) fn make_filler(o: usize) {
        let words = content_words(code(o), size(o));
        init(o, Code::Filler, 0, words, 0);
    }
    /// Leaves, where the young object `o` was, the address it was copied
    /// to. Only a collection reads it, and the [`crate::gc::Forwarding`] it
    /// answers.
    pub(crate) fn forward_to(o: usize, to: usize) {
        // SAFETY: the module invariant.
        unsafe {
            *(o as *mut u64) = Code::Forwarded as u64;
            *(o as *mut u64).add(1) = to as u64;
        }
    }
    /// Where the object that was at `o` was copied to
    /// (`code(o) == Code::Forwarded`).
    #[inline]
    pub(crate) fn forwarded(o: usize) -> usize {
        w1(o) as usize
    }
    /// Copies the `words` words of an object from `from` to `to`. They may
    /// overlap.
    ///
    /// # Safety
    /// Both extents are inside chunks, and no reference to either is held.
    #[inline]
    pub(crate) unsafe fn copy(from: usize, to: usize, words: usize) {
        // SAFETY: the caller's.
        unsafe { core::ptr::copy(from as *const u64, to as *mut u64, words) }
    }

    // ----- The chunk of an object -----

    #[inline]
    fn chunk_of(o: usize) -> usize {
        o & !(CHUNK_BYTES - 1)
    }
    #[inline]
    fn header(chunk: usize, word: usize) -> u64 {
        // SAFETY: every object lies in a chunk aligned to CHUNK_BYTES, its
        // header within the chunk's first CHUNK_BYTES, and every chunk has
        // the first LARGE_HEADER words of header.
        unsafe { *(chunk as *const u64).add(word) }
    }
    /// The space whose chunk object `o` is in.
    #[inline]
    pub(crate) fn space(o: usize) -> Space {
        match owner(o) {
            PROGRAM => Space::Program,
            n => Space::Actor(n as u32),
        }
    }
    /// The owner word of the chunk object `o` is in.
    #[inline]
    pub(crate) fn owner(o: usize) -> u64 {
        header(chunk_of(o), 0)
    }
    /// The kind of the chunk object `o` is in.
    #[inline]
    pub(crate) fn kind(o: usize) -> u64 {
        header(chunk_of(o), H_KIND)
    }
    /// What compiled code is told of this layout ([`crate::jit`]): the
    /// header words, a regular object's slots, the lineage, the flags
    /// that forbid a plain store, and the write barrier below.
    pub(crate) fn layout() -> crate::jit::ObjectLayout {
        let flags = u64::from(super::FROZEN | super::VALUE) << FLAGS_SHIFT;
        crate::jit::ObjectLayout {
            header: -1,
            size: 7,
            slots: 8 * HEADER as i32 - 1,
            writable_mask: 31 | flags,
            regular_mask: 31,
            lineage_shift: LINEAGE_SHIFT,
            chunk: CHUNK_BYTES as u64,
            cards: (H_CARDS * 8) as i64,
            card_shift: 9,
            array_writable_mask: 31 | u64::from(super::FROZEN) << FLAGS_SHIFT,
            array_mask: 31,
            array: Code::Array as u64,
            code_mask: 31,
            closure: Code::Closure as u64,
            activation: Code::Activation as u64,
            method: Code::Method as u64,
            float: Code::Float as u64,
            bytes: Code::Bytes as u64,
            string: Code::String as u64,
            closure_defining: 0,
            closure_initial_ip: super::C_INITIAL_IP,
            closure_num_args: super::C_NUM_ARGS,
            closure_copied: super::C_COPIED,
            activation_frame: super::A_FRAME,
            activation_method: super::A_METHOD,
            activation_receiver: super::A_RECEIVER,
            activation_closure: super::A_CLOSURE,
            activation_words: super::A_TEMPS + 1,
            method_code: super::M_CODE,
            simulation_root: u64::from(super::SIMULATION_ROOT) << FLAGS_SHIFT,
            class_shift: CLASS_SHIFT,
            id_mask: ID_MASK,
            behavior_superclass: 1,
            behavior_enclosing: 2,
        }
    }
    /// The write barrier: marks the card of object `o`, which is about to
    /// be written and may come to refer to a young object. One store,
    /// whatever the object's age.
    #[inline]
    pub(crate) fn dirty(o: usize) {
        let chunk = chunk_of(o);
        // SAFETY: the card table has a byte for every card in which an
        // object's header can lie (a large object's is the first).
        unsafe { *((chunk + H_CARDS * 8 + ((o - chunk) >> 9)) as *mut u8) = 1 }
    }
    /// Whether the card of object `o` is marked.
    pub(crate) fn is_dirty(o: usize) -> bool {
        let chunk = chunk_of(o);
        // SAFETY: as in `dirty`.
        (unsafe { *((chunk + H_CARDS * 8 + ((o - chunk) >> 9)) as *const u8) }) != 0
    }
    /// Sets object `o`'s first bit in its chunk's live bitmap; answers
    /// whether it was clear. For a walk between collections, after
    /// [`Meta::clear_live`]. `o` is in a chunk that is not a large
    /// object's.
    #[inline]
    pub(crate) fn note_live(o: usize) -> bool {
        let chunk = chunk_of(o);
        let at = (o - chunk) / 8;
        let bit = 1u64 << (at % 64);
        // SAFETY: `o` is inside the chunk, so its bit is in the bitmap.
        unsafe {
            let word = (chunk as *mut u64).add(H_LIVE + at / 64);
            let was = *word;
            *word = was | bit;
            was & bit == 0
        }
    }
    /// Whether the last full collection found object `o` live. `o` is in a
    /// chunk that is not a large object's.
    #[inline]
    pub(crate) fn is_live(o: usize) -> bool {
        let chunk = chunk_of(o);
        let at = (o - chunk) / 8;
        header(chunk, H_LIVE + at / 64) >> (at % 64) & 1 != 0
    }
    /// Where the last full collection slid object `o` to. `o` is live, in a
    /// chunk that is not a large object's.
    #[inline]
    pub(crate) fn slid(o: usize) -> usize {
        let chunk = chunk_of(o);
        let at = (o - chunk) / 8;
        // Most of a settled heap: the objects no dead one lies before.
        if at < header(chunk, H_FIXED) as usize {
            return o;
        }
        let bits = header(chunk, H_LIVE + at / 64) & ((1u64 << (at % 64)) - 1);
        // SAFETY: the table of counts is inside the chunk header.
        let before = unsafe { *((chunk + H_BEFORE * 8) as *const u32).add(at / 64) };
        let k = before as usize + bits.count_ones() as usize;
        let split = header(chunk, H_SPLIT) as usize;
        if k < split {
            header(chunk, H_DEST0) as usize + 8 * k
        } else {
            header(chunk, H_DEST1) as usize + 8 * (k - split)
        }
    }

    /// The header of a chunk, by its base address. The chunk is not a large
    /// object's unless a method says so.
    #[derive(Clone, Copy)]
    pub(crate) struct Meta(pub(crate) *mut u64);

    impl Meta {
        pub(crate) fn init(self, owner: u64, kind: u64, black: u64) {
            // SAFETY: the first words of a chunk being made.
            unsafe {
                *self.0 = owner;
                *self.0.add(H_KIND) = kind;
                *self.0.add(H_BLACK) = black;
            }
            if kind == OLD {
                self.clear_starts();
            }
        }
        /// (Any chunk.)
        pub(crate) fn kind(self) -> u64 {
            // SAFETY: inside the chunk header.
            unsafe { *self.0.add(H_KIND) }
        }
        pub(crate) fn set_kind(self, kind: u64) {
            // SAFETY: inside the chunk header.
            unsafe { *self.0.add(H_KIND) = kind }
        }
        fn cards(self) -> *mut u8 {
            // SAFETY: inside the chunk header.
            unsafe { self.0.add(H_CARDS) as *mut u8 }
        }
        fn starts(self) -> *mut u8 {
            // SAFETY: inside the chunk header.
            unsafe { self.0.add(H_STARTS) as *mut u8 }
        }
        /// (Any chunk: a large object's has the one card.)
        pub(crate) fn clear_cards(self) {
            let n = if self.kind() == LARGE { 8 } else { CARDS };
            // SAFETY: the card table, or a large chunk's one word of it.
            unsafe { core::ptr::write_bytes(self.cards(), 0, n) }
        }
        /// Whether a large object's card is marked; clears it.
        pub(crate) fn take_large_card(self) -> bool {
            // SAFETY: a large object's card is the first byte of the table.
            unsafe {
                let dirty = *(self.cards() as *const u64) != 0;
                *(self.cards() as *mut u64) = 0;
                dirty
            }
        }
        pub(crate) fn clear_starts(self) {
            // SAFETY: the start table.
            unsafe { core::ptr::write_bytes(self.starts(), NO_START, CARDS) }
        }
        /// Notes that an object starts at word `at` of the chunk. Objects
        /// are noted in address order, so the first in a card stays.
        #[inline]
        pub(crate) fn note_start(self, at: usize) {
            // SAFETY: `at` is inside the chunk, so its card is in the table.
            unsafe {
                let s = self.starts().add(at / CARD_WORDS);
                if *s == NO_START {
                    *s = (at % CARD_WORDS) as u8;
                }
            }
        }
        /// Calls `f` with the word at which the first object of each marked
        /// card starts and the word at which the card ends, and clears the
        /// cards.
        pub(crate) fn take_cards(self, mut f: impl FnMut(usize, usize)) {
            for word in 0..CARDS / 8 {
                // SAFETY: the card table, eight cards at a time.
                let eight = unsafe { self.cards().add(word * 8) as *mut u64 };
                // SAFETY: as above.
                if unsafe { *eight } == 0 {
                    continue;
                }
                for card in word * 8..word * 8 + 8 {
                    // SAFETY: the card's byte, and its start's.
                    let (dirty, start) =
                        unsafe { (*self.cards().add(card), *self.starts().add(card)) };
                    if dirty != 0 && start != NO_START {
                        f(card * CARD_WORDS + start as usize, (card + 1) * CARD_WORDS);
                    }
                }
                // SAFETY: as above.
                unsafe { *eight = 0 };
            }
        }
        /// Forgets what the last full collection found live here.
        pub(crate) fn clear_live(self) {
            // SAFETY: the live bitmap.
            unsafe { core::ptr::write_bytes(self.0.add(H_LIVE), 0, CARDS) }
        }
        /// Before a full collection marks: `black` is the mark bit's value
        /// that means marked, and nothing here is. (Any chunk.)
        pub(crate) fn start_marking(self, black: u64) {
            // SAFETY: inside the chunk header.
            unsafe {
                *self.0.add(H_BLACK) = black;
                *self.0.add(H_MARKED) = 0;
            }
        }
        /// The mark bit's value that means marked here.
        pub(crate) fn black(self) -> u64 {
            // SAFETY: inside the chunk header.
            unsafe { *self.0.add(H_BLACK) }
        }
        /// The words of the objects marked here.
        pub(crate) fn marked_words(self) -> usize {
            // SAFETY: inside the chunk header.
            (unsafe { *self.0.add(H_MARKED) }) as usize
        }
        /// Notes the `n` words from word `at` as a live object's.
        pub(crate) fn set_live(self, at: usize, n: usize) {
            let (mut i, end) = (at, at + n);
            while i < end {
                let upto = end.min((i / 64 + 1) * 64);
                let bits = if upto - i == 64 {
                    u64::MAX
                } else {
                    ((1u64 << (upto - i)) - 1) << (i % 64)
                };
                // SAFETY: `i` is inside the chunk, so its bit is in the map.
                unsafe { *self.0.add(H_LIVE + i / 64) |= bits };
                i = upto;
            }
        }
        pub(crate) fn set_fixed(self, fixed: usize) {
            // SAFETY: inside the chunk header.
            unsafe { *self.0.add(H_FIXED) = fixed as u64 }
        }
        /// The word of the chunk below which the last full collection moved
        /// nothing.
        pub(crate) fn fixed(self) -> usize {
            // SAFETY: inside the chunk header.
            (unsafe { *self.0.add(H_FIXED) }) as usize
        }
        /// The start table's entries for the cards from word `at` on are
        /// forgotten; an object that starts in `at`'s card before `at`
        /// stays noted.
        pub(crate) fn clear_starts_from(self, at: usize) {
            let card = at / CARD_WORDS;
            // SAFETY: the start table.
            unsafe {
                let s = self.starts().add(card);
                let keep = *s != NO_START && (*s as usize) < at % CARD_WORDS;
                core::ptr::write_bytes(
                    s.add(usize::from(keep)),
                    NO_START,
                    CARDS - card - usize::from(keep),
                );
            }
        }
        /// Records where the chunk's live words go: those below word
        /// `fixed` stay; of the others, with those, the first `split` go
        /// to `dest0` on and the rest to `dest1` on. Counts the live words
        /// before each card.
        pub(crate) fn set_destination(
            self,
            fixed: usize,
            dest0: usize,
            split: usize,
            dest1: usize,
        ) {
            // SAFETY: inside the chunk header.
            unsafe {
                *self.0.add(H_FIXED) = fixed as u64;
                *self.0.add(H_DEST0) = dest0 as u64;
                *self.0.add(H_SPLIT) = split as u64;
                *self.0.add(H_DEST1) = dest1 as u64;
                let before = self.0.add(H_BEFORE) as *mut u32;
                let mut total = 0u32;
                for i in 0..CARDS {
                    *before.add(i) = total;
                    total += (*self.0.add(H_LIVE + i)).count_ones();
                }
            }
        }
    }

    /// The `n` content words of object `o`.
    ///
    /// # Safety
    /// `o` is a live object's header, its body has `n` words, and nothing
    /// writes them during `'a`.
    #[inline]
    pub(crate) unsafe fn body<'a>(o: usize, n: usize) -> &'a [Value] {
        // SAFETY: the caller's.
        unsafe { core::slice::from_raw_parts((o as *const Value).add(HEADER), n) }
    }
    /// [`body`], to write.
    ///
    /// # Safety
    /// As [`body`], and nothing else reads them during `'a`.
    #[inline]
    pub(crate) unsafe fn body_mut<'a>(o: usize, n: usize) -> &'a mut [Value] {
        // SAFETY: the caller's.
        unsafe { core::slice::from_raw_parts_mut((o as *mut Value).add(HEADER), n) }
    }
    /// The `n` content bytes of byte object `o`.
    ///
    /// # Safety
    /// As [`body`].
    #[inline]
    pub(crate) unsafe fn bytes<'a>(o: usize, n: usize) -> &'a [u8] {
        // SAFETY: the caller's.
        unsafe { core::slice::from_raw_parts((o as *const u64).add(HEADER) as *const u8, n) }
    }
    /// [`bytes`], to write.
    ///
    /// # Safety
    /// As [`body_mut`].
    #[inline]
    pub(crate) unsafe fn bytes_mut<'a>(o: usize, n: usize) -> &'a mut [u8] {
        // SAFETY: the caller's.
        unsafe { core::slice::from_raw_parts_mut((o as *mut u64).add(HEADER) as *mut u8, n) }
    }
}

/// One block of a space's memory, freed when dropped.
pub(crate) struct Chunk {
    base: *mut u64,
    /// Its size in words, the chunk header included.
    words: usize,
    /// The words in use, the chunk header included.
    used: usize,
}

impl Chunk {
    fn layout(words: usize) -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(words * 8, raw::CHUNK_BYTES).expect("chunk layout")
    }

    /// A chunk of `words` words, all zero but its header.
    fn new(owner: u64, kind: u64, words: usize, black: u64) -> Chunk {
        let layout = Chunk::layout(words);
        // SAFETY: the layout's size is not zero.
        let base = unsafe { std::alloc::alloc_zeroed(layout) } as *mut u64;
        if base.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        let chunk = Chunk {
            base,
            words,
            used: if kind == raw::LARGE {
                raw::LARGE_HEADER
            } else {
                raw::CHUNK_HEADER
            },
        };
        chunk.meta().init(owner, kind, black);
        chunk
    }

    fn meta(&self) -> raw::Meta {
        raw::Meta(self.base)
    }

    /// The address of word `at` of the chunk.
    fn address(&self, at: usize) -> usize {
        debug_assert!(at <= self.words);
        // SAFETY: inside the chunk, or one past its end.
        (unsafe { self.base.add(at) }) as usize
    }

    /// The word of the chunk at which its first object is.
    fn first(&self) -> usize {
        if self.meta().kind() == raw::LARGE {
            raw::LARGE_HEADER
        } else {
            raw::CHUNK_HEADER
        }
    }

    /// Calls `f` with the header address of everything allocated in the
    /// words from `from` up to `to`, filler included, in address order.
    /// `from` is where an object starts.
    fn each_between(&self, from: usize, to: usize, mut f: impl FnMut(usize)) {
        let mut at = from;
        while at < to.min(self.used) {
            // Allocation leaves no gaps below `used`, so `at` is a header.
            let o = self.address(at);
            // `f` may move the object: its extent first.
            let words = raw::words(o);
            f(o);
            at += words;
        }
    }

    /// [`Chunk::each_between`], for the whole chunk.
    fn each(&self, f: impl FnMut(usize)) {
        self.each_between(self.first(), self.used, f)
    }

    /// Notes every object's start, for a chunk that has become old.
    fn note_starts(&self) {
        let meta = self.meta();
        meta.clear_starts();
        self.each(|o| meta.note_start((o - self.base as usize) / 8));
    }
}

impl Drop for Chunk {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout, and freed once.
        unsafe { std::alloc::dealloc(self.base as *mut u8, Chunk::layout(self.words)) };
    }
}

/// The memory of one space: the program's, or an actor's (design, section
/// 5.4).
///
/// - **The nursery**: young chunks, in which objects are allocated by
///   bumping a pointer. It grows by a chunk whenever it is full; when it is
///   collected is the interpreter's decision.
/// - **The old chunks**: objects that survived a collection, packed.
/// - **Large objects**, each in a chunk of its own, old from the start and
///   never moved.
pub(crate) struct Chunks {
    /// The chunk header's word: whose space this is.
    owner: u64,
    /// The old chunks, then the young ones.
    chunks: Vec<Chunk>,
    /// How many of `chunks` are old.
    old: usize,
    /// The young chunk allocation is in (`chunks.len()` when there is
    /// none). The young chunks after it are empty.
    at: usize,
    large: Vec<Chunk>,
    /// The value of every object's mark bit, between collections; in a
    /// full collection, of a marked object's ([`raw::is_marked`]).
    black: u64,
}

impl Chunks {
    fn new(space: Space, black: u64) -> Chunks {
        Chunks {
            black,
            owner: match space {
                Space::Program => raw::PROGRAM,
                Space::Actor(n) => u64::from(n),
            },
            chunks: Vec::new(),
            old: 0,
            at: 0,
            large: Vec::new(),
        }
    }

    /// Allocates an object with a fresh header; its contents are zero
    /// (every value in it the SmallInteger 0). Answers it and whether it is
    /// young.
    #[inline]
    fn allocate(&mut self, code: Code, flags: u8, size: usize) -> (usize, bool) {
        let words = HEADER + content_words(code, size);
        // The common case: room in the nursery's chunk.
        if let Some(chunk) = self.chunks.get_mut(self.at)
            && chunk.words - chunk.used >= words
            && words <= raw::LARGE_WORDS
        {
            // SAFETY: the object's words are inside the chunk, and ours
            // alone. A chunk used before is not zero.
            let o = unsafe { chunk.base.add(chunk.used) } as usize;
            chunk.used += words;
            unsafe { core::ptr::write_bytes(o as *mut u64, 0, words) };
            raw::init(o, code, flags, size, self.black);
            return (o, true);
        }
        self.allocate_slowly(code, flags, size, words)
    }

    /// Where the next young object goes, and the end of its chunk, as
    /// addresses: (0, 0) when there is no chunk to allocate in.
    fn window(&self) -> (usize, usize) {
        match self.chunks.get(self.at) {
            Some(chunk) => (chunk.address(chunk.used), chunk.address(chunk.words)),
            None => (0, 0),
        }
    }

    /// Takes over what was allocated through [`Chunks::window`]: the next
    /// young object now goes at address `to`.
    fn close(&mut self, to: usize) {
        if let Some(chunk) = self.chunks.get_mut(self.at) {
            let used = (to - chunk.base as usize) / 8;
            debug_assert!(used >= chunk.used && used <= chunk.words);
            chunk.used = used;
        }
    }

    #[inline(never)]
    fn allocate_slowly(
        &mut self,
        code: Code,
        flags: u8,
        size: usize,
        words: usize,
    ) -> (usize, bool) {
        if words > raw::LARGE_WORDS {
            let mut chunk = Chunk::new(
                self.owner,
                raw::LARGE,
                raw::LARGE_HEADER + words,
                self.black,
            );
            let o = chunk.address(raw::LARGE_HEADER);
            chunk.used += words;
            raw::init(o, code, flags, size, self.black);
            // It is old, and whoever fills it may give it young objects.
            raw::dirty(o);
            self.large.push(chunk);
            return (o, false);
        }
        let black = self.black;
        loop {
            match self.chunks.get_mut(self.at) {
                Some(chunk) if chunk.words - chunk.used >= words => {
                    let o = chunk.address(chunk.used);
                    chunk.used += words;
                    // SAFETY: the object's words are inside the chunk, and
                    // ours alone. A chunk used before is not zero.
                    unsafe { core::ptr::write_bytes(o as *mut u64, 0, words) };
                    raw::init(o, code, flags, size, black);
                    return (o, true);
                }
                Some(_) => self.at += 1,
                None => {
                    self.chunks
                        .push(Chunk::new(self.owner, raw::YOUNG, raw::CHUNK_WORDS, black));
                }
            }
        }
    }

    /// Room for an object of `words` words among the old ones. The caller
    /// writes it, header and all, before anything walks the space.
    fn promote(&mut self, words: usize) -> usize {
        let fits = self.old > 0 && {
            let last = &self.chunks[self.old - 1];
            last.words - last.used >= words
        };
        if !fits {
            let chunk = Chunk::new(self.owner, raw::OLD, raw::CHUNK_WORDS, self.black);
            self.chunks.insert(self.old, chunk);
            self.old += 1;
            self.at += 1;
        }
        let chunk = &mut self.chunks[self.old - 1];
        let o = chunk.address(chunk.used);
        chunk.meta().note_start(chunk.used);
        chunk.used += words;
        o
    }

    /// Calls `f` with the header address of everything allocated, filler
    /// included.
    fn each_object(&self, mut f: impl FnMut(usize)) {
        for chunk in self.chunks.iter().chain(&self.large) {
            chunk.each(&mut f);
        }
    }

    /// Makes every young object old where it lies. Answers their words.
    fn seal(&mut self) -> usize {
        let mut words = 0;
        while self.old < self.chunks.len() && self.chunks[self.old].used > raw::CHUNK_HEADER {
            let chunk = &self.chunks[self.old];
            chunk.meta().set_kind(raw::OLD);
            chunk.note_starts();
            words += chunk.used - raw::CHUNK_HEADER;
            self.old += 1;
        }
        self.at = self.old;
        for chunk in self.chunks.iter().chain(&self.large) {
            chunk.meta().clear_cards();
        }
        words
    }

    /// Adds to `out` every old object whose card is marked, and clears the
    /// cards.
    fn take_dirty(&self, out: &mut Vec<usize>) {
        for chunk in &self.chunks[..self.old] {
            chunk.meta().take_cards(|from, to| {
                chunk.each_between(from, to, |o| out.push(o));
            });
        }
        for chunk in &self.large {
            if chunk.meta().take_large_card() {
                out.push(chunk.address(raw::LARGE_HEADER));
            }
        }
    }

    /// How many young chunks have objects in them: what the program
    /// needed of the nursery since the last collection.
    fn nursery_in_use(&self) -> usize {
        let partly = self
            .chunks
            .get(self.at)
            .is_some_and(|chunk| chunk.used > raw::CHUNK_HEADER);
        self.at - self.old + usize::from(partly)
    }

    /// After a minor collection: the nursery is empty. It keeps the chunks
    /// that were in use; the others go to `retired`.
    fn empty_nursery(&mut self, retired: &mut Vec<Chunk>) {
        let keep = self.old + self.nursery_in_use();
        if keep < self.chunks.len() {
            retired.extend(self.chunks.drain(keep..));
        }
        for chunk in &mut self.chunks[self.old..] {
            chunk.used = raw::CHUNK_HEADER;
        }
        self.at = self.old;
    }

    /// Clears the live bitmaps, for a walk that notes what it meets there.
    fn forget_live(&self) {
        for chunk in &self.chunks {
            if chunk.used > raw::CHUNK_HEADER {
                chunk.meta().clear_live();
            }
        }
    }

    /// Before a full collection marks: nothing is marked.
    fn start_marking(&mut self) {
        self.black ^= raw::MARK_BIT;
        for chunk in self.chunks.iter().chain(&self.large) {
            chunk.meta().start_marking(self.black);
        }
    }

    /// A full collection's plan, after marking: where each marked object
    /// will slide to, recorded in the chunk headers ([`raw::slid`]). The
    /// survivors keep their order, the old chunks' first and then the
    /// nursery's, and are packed from the first chunk on. An object's
    /// destination is never after the object, so they can be moved in
    /// address order ([`Chunks::slide`]). A large object that is not
    /// marked becomes filler and its chunk goes to `retired`.
    ///
    /// A chunk in which everything is marked, and before which nothing
    /// died, is not walked: nothing in it moves. Answers whether that is
    /// so of every old chunk, as in a heap whose old objects have settled.
    fn plan(&mut self, retired: &mut Vec<Chunk>) -> bool {
        let mut settled = true;
        // The chunk and word the next survivor goes to.
        let (mut d, mut to) = (0, raw::CHUNK_HEADER);
        for (c, chunk) in self.chunks.iter().enumerate() {
            let meta = chunk.meta();
            if chunk.used == raw::CHUNK_HEADER {
                // Nothing to plan for, and no one refers into it.
                meta.set_fixed(raw::CHUNK_HEADER);
                continue;
            }
            let at_of = |o: usize| (o - chunk.base as usize) / 8;
            if meta.marked_words() == chunk.used - raw::CHUNK_HEADER {
                let first = raw::words(chunk.address(raw::CHUNK_HEADER));
                let stays = (d == c && to == raw::CHUNK_HEADER)
                    || (d + 1 == c && to + first > raw::CHUNK_WORDS);
                if stays {
                    meta.clear_live();
                    meta.set_live(raw::CHUNK_HEADER, chunk.used - raw::CHUNK_HEADER);
                    meta.set_destination(chunk.used, 0, usize::MAX, 0);
                    (d, to) = (c, chunk.used);
                    continue;
                }
            }
            meta.clear_live();
            // The chunk's live words so far, and where the first went.
            let mut live = 0;
            let mut dest0 = 0;
            // A chunk's survivors fit one chunk, so they go to two at most.
            let (mut split, mut dest1) = (usize::MAX, 0);
            // The word below which nothing moves: up to the first object
            // that is dead or has a dead one somewhere before it.
            let mut fixed = None;
            // The dead objects since the last live one: where they start,
            // how many they are and their words. They become one piece of
            // filler, which the walks to come pass in a step.
            let mut run = (0, 0, 0);
            let white = meta.black() ^ raw::MARK_BIT;
            chunk.each(|o| {
                if raw::code(o) == Code::Filler || !raw::is_marked(o) {
                    fixed.get_or_insert(at_of(o));
                    if run.1 == 0 {
                        run.0 = o;
                    }
                    run.1 += 1;
                    run.2 += raw::words(o);
                    return;
                }
                if run.1 > 1 {
                    raw::init(run.0, Code::Filler, 0, run.2 - HEADER, white);
                }
                run.1 = 0;
                run.2 = 0;
                let n = raw::words(o);
                if to + n > raw::CHUNK_WORDS {
                    d += 1;
                    to = raw::CHUNK_HEADER;
                    if live > 0 {
                        (split, dest1) = (live, self.chunks[d].address(to));
                    }
                }
                if live == 0 {
                    dest0 = self.chunks[d].address(to);
                }
                if self.chunks[d].address(to) != o {
                    fixed.get_or_insert(at_of(o));
                }
                meta.set_live(at_of(o), n);
                to += n;
                live += n;
            });
            if run.1 > 1 {
                raw::init(run.0, Code::Filler, 0, run.2 - HEADER, white);
            }
            let fixed = fixed.unwrap_or(chunk.used);
            meta.set_destination(fixed, dest0, split, dest1);
            settled &= c >= self.old || fixed == chunk.used;
        }
        let (live, dead): (Vec<Chunk>, Vec<Chunk>) = core::mem::take(&mut self.large)
            .into_iter()
            .partition(|chunk| raw::is_marked(chunk.address(raw::LARGE_HEADER)));
        for chunk in &dead {
            raw::make_filler(chunk.address(raw::LARGE_HEADER));
        }
        self.large = live;
        retired.extend(dead);
        settled
    }

    /// Calls `f` with the header address of everything in the nursery.
    fn each_young(&self, mut f: impl FnMut(usize)) {
        for chunk in &self.chunks[self.old..] {
            chunk.each(&mut f);
        }
    }

    /// Carries out [`Chunks::plan`]: moves every live object that has to
    /// move to its destination. The chunks that hold survivors are then
    /// the old ones; as many empty ones as the nursery had in use stay as
    /// the nursery, and the rest go to `retired`. The marks have been
    /// cleared: what is live is in the chunks' bitmaps.
    fn slide(&mut self, retired: &mut Vec<Chunk>) {
        let young = self.nursery_in_use();
        let mut used: Vec<usize> = Vec::with_capacity(self.chunks.len());
        for (i, chunk) in self.chunks.iter().enumerate() {
            let (meta, fixed) = (chunk.meta(), chunk.meta().fixed());
            meta.clear_cards();
            if i < self.old {
                // What does not move is where the start table has it.
                meta.clear_starts_from(fixed);
            } else {
                meta.clear_starts();
                chunk.each_between(raw::CHUNK_HEADER, fixed, |o| {
                    meta.note_start((o - chunk.base as usize) / 8);
                });
            }
            used.push(fixed);
        }
        let mut d = 0;
        for chunk in &self.chunks {
            chunk.each_between(chunk.meta().fixed(), chunk.used, |o| {
                if !raw::is_live(o) {
                    return;
                }
                let n = raw::words(o);
                let to = raw::slid(o);
                // SAFETY: the plan put `to` inside a chunk, at or before
                // `o` in the order of the walk, so nothing not yet moved is
                // overwritten.
                unsafe { raw::copy(o, to, n) };
                while to < self.chunks[d].base as usize
                    || to >= self.chunks[d].base as usize + raw::CHUNK_BYTES
                {
                    d += 1;
                }
                let at = (to - self.chunks[d].base as usize) / 8;
                self.chunks[d].meta().note_start(at);
                used[d] = at + n;
            });
        }
        let mut old = 0;
        for (chunk, used) in self.chunks.iter_mut().zip(used) {
            chunk.used = used;
            if used > raw::CHUNK_HEADER {
                old += 1;
            }
        }
        for (i, chunk) in self.chunks.iter().enumerate() {
            chunk
                .meta()
                .set_kind(if i < old { raw::OLD } else { raw::YOUNG });
        }
        let keep = (old + young).min(self.chunks.len());
        retired.extend(self.chunks.drain(keep..));
        self.old = old;
        self.at = old;
        for chunk in &self.large {
            chunk.meta().clear_cards();
        }
    }

    fn used_words(&self) -> usize {
        self.chunks.iter().chain(&self.large).map(|c| c.used).sum()
    }

    fn reserved_words(&self) -> usize {
        self.chunks.iter().chain(&self.large).map(|c| c.words).sum()
    }
}

/// The hash field's flag for an index into the heap's table of hash words.
const HASH_INDEXED: u32 = 1 << 31;

/// The bit that marks a hash number given on first request, apart from the
/// sequence numbers of images older than format version 9.
const FRESH_HASH: u64 = 1 << 61;
/// Where the actor number sits in a fresh hash number.
const HASH_ACTOR_SHIFT: u32 = 40;

/// An entry of the code table: a method's bytecode, the words Eurasia's
/// compiler keeps for it (unused here so far), and what the interpreter
/// has learned running it (design, section 6). A method's entry keeps its
/// index for as long as the method lives.
#[derive(Clone, Debug)]
pub(crate) struct CodeEntry {
    pub(crate) bytes: Rc<[u8]>,
    pub(crate) jit: i64,
    pub(crate) entries: Option<Rc<[u32]>>,
    /// How often the method was activated, and how often a loop in it
    /// went round.
    pub(crate) invocations: u32,
    pub(crate) back_edges: u32,
    /// For compiled code: whether a site has seen a lineage since the
    /// code was compiled, how many sends the code has left to the helper
    /// since, and how often it was compiled again.
    pub(crate) stale: bool,
    pub(crate) misses: u32,
    pub(crate) recompiles: u8,
    /// One more than the place in the VM's compiled methods that code
    /// being compiled for this method will take, or 0.
    pub(crate) pending: u32,
    /// For compiled code: how often a method inlined in it left to the
    /// interpreter; and whether nothing is inlined in it any more, which
    /// is so once that has happened too often.
    pub(crate) traps: u32,
    pub(crate) flat: bool,
    /// Whether an arithmetic send whose feedback has only Floats is
    /// compiled as for anything all the same: it met two SmallIntegers,
    /// which leave no feedback.
    pub(crate) plain: bool,
    /// How often the code has been compiled again because of that.
    pub(crate) retries: u8,
    pub(crate) feedback: Option<alloc::boxed::Box<crate::feedback::Feedback>>,
    /// No method has this entry.
    free: bool,
}

impl CodeEntry {
    fn new(bytes: Rc<[u8]>) -> CodeEntry {
        CodeEntry {
            bytes,
            jit: 0,
            entries: None,
            invocations: 0,
            back_edges: 0,
            stale: false,
            misses: 0,
            recompiles: 0,
            pending: 0,
            traps: 0,
            retries: 0,
            flat: false,
            plain: false,
            feedback: None,
            free: false,
        }
    }
}

/// The size of the heap's cache of recently used classes.
const RECENT_CLASSES: usize = 256;

/// The objects of a cohort: the program space, each actor's space, and the
/// tables they share.
pub struct Heap {
    program: Chunks,
    actors: Vec<Chunks>,
    pub(crate) codes: Vec<CodeEntry>,
    /// How often the ids of dead lineages were given back: whoever keeps
    /// a lineage id outside feedback (compiled code) must drop it then.
    pub(crate) lineage_releases: u64,
    /// The indices of the code table's free entries.
    free_codes: Vec<u32>,
    pub(crate) count: usize,
    /// How many of the objects are young.
    pub(crate) young: usize,
    /// The words of the old objects (the dead among them too, until a full
    /// collection), and what they were after the last full collection.
    pub(crate) old_words: usize,
    pub(crate) old_words_at_full: usize,
    /// A commit asked that the next collection be full.
    pub(crate) full_due: bool,
    pub(crate) totals: crate::gc::Totals,
    /// What the last collections cleared ([`Heap::take_cleared`]).
    pub(crate) cleared: Vec<(u64, u32)>,
    /// Whether every collection ends with [`Heap::verify`].
    pub(crate) verifying: bool,
    /// The value of every object's mark bit ([`raw::is_marked`]).
    black: u64,
    next_seq: u64,
    /// Each actor's hash counter.
    hash_counts: Vec<u64>,
    /// Hash words that do not fit a header's hash field: those of objects
    /// numbered by another actor than their own, kept from an image older
    /// than format version 9, or beyond 2^31.
    hash_words: Vec<u64>,
    /// The class table: class id minus one to the class, or 0 for an id
    /// that is free. It is the cohort's, not an actor's, because actors
    /// share objects, and whoever holds one must be able to find its class.
    /// It does not keep a class alive: the objects of a class do.
    classes: Vec<Value>,
    class_ids: HashMap<u64, u32>,
    /// A class's bits, id and lineage, for some of the classes last given
    /// to an object (a cache of `class_ids` and `class_lineages`).
    recent_classes: Vec<(u64, u32, u32)>,
    free_class_ids: Vec<u32>,
    /// The ids of the classes that were young when they were given one.
    young_classes: Vec<u32>,
    /// Each class's lineage, by class id minus one.
    class_lineages: Vec<u32>,
    lineages: Lineages,
    /// A class's mixin or superclass was written: lineages in headers may
    /// be out of date until [`Heap::refresh_lineages`].
    lineages_stale: bool,
}

impl core::fmt::Debug for Heap {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Heap({} objects)", self.count)
    }
}

impl Default for Heap {
    fn default() -> Heap {
        Heap {
            program: Chunks::new(Space::Program, 0),
            actors: Vec::new(),
            codes: Vec::new(),
            lineage_releases: 0,
            free_codes: Vec::new(),
            count: 0,
            young: 0,
            old_words: 0,
            old_words_at_full: 0,
            full_due: false,
            totals: crate::gc::Totals::default(),
            cleared: Vec::new(),
            verifying: false,
            black: 0,
            next_seq: 0,
            hash_counts: Vec::new(),
            hash_words: Vec::new(),
            classes: Vec::new(),
            class_ids: HashMap::new(),
            recent_classes: alloc::vec![(0, 0, 0); RECENT_CLASSES],
            free_class_ids: Vec::new(),
            young_classes: Vec::new(),
            class_lineages: Vec::new(),
            lineages: Lineages::default(),
            lineages_stale: false,
        }
    }
}

/// What is under the interface Eurasia's heap has.
impl Heap {
    fn spaces(&self) -> impl Iterator<Item = &Chunks> {
        core::iter::once(&self.program).chain(self.actors.iter())
    }

    fn spaces_mut(&mut self) -> impl Iterator<Item = &mut Chunks> {
        core::iter::once(&mut self.program).chain(self.actors.iter_mut())
    }

    /// The space with this owner word, made if it is an actor's first.
    fn space_mut(&mut self, owner: u64) -> &mut Chunks {
        if owner == raw::PROGRAM {
            return &mut self.program;
        }
        let n = owner as usize;
        while self.actors.len() <= n {
            let actor = Space::Actor(self.actors.len() as u32);
            self.actors.push(Chunks::new(actor, self.black));
        }
        &mut self.actors[n]
    }

    /// Allocates an object with no class and no hash, its contents zero.
    /// It counts as an object, but not as an allocation of the program's.
    #[inline]
    pub(crate) fn allocate_raw(
        &mut self,
        code: Code,
        flags: u8,
        space: Space,
        size: usize,
    ) -> Value {
        let chunks = match space {
            Space::Actor(n) if (n as usize) < self.actors.len() => &mut self.actors[n as usize],
            Space::Actor(n) => self.space_mut(u64::from(n)),
            Space::Program => &mut self.program,
        };
        let (o, young) = chunks.allocate(code, flags & FLAGS, size);
        self.count += 1;
        if young {
            self.young += 1;
        } else {
            self.old_words += raw::words(o);
        }
        value_at(o)
    }

    // ----- What compiled code asks of the memory (`jit.rs`) -----

    /// The room compiled code may allocate young objects of `space` in by
    /// itself: the address of the next one and the end of the room, or
    /// (0, 0). What it allocates there it writes in full, header and
    /// contents, and reports with [`Heap::nursery_take`] before anything
    /// else allocates or walks the heap.
    pub(crate) fn nursery_window(&mut self, space: Space) -> (usize, usize) {
        match space {
            Space::Actor(n) if (n as usize) < self.actors.len() => self.actors[n as usize].window(),
            Space::Actor(_) => (0, 0),
            Space::Program => self.program.window(),
        }
    }

    /// Takes over the `objects` young objects that compiled code allocated
    /// in the room [`Heap::nursery_window`] gave it, up to address `to`.
    /// The program's allocations there were `counted`: the two differ by
    /// the Floats compiled code kept as numbers.
    pub(crate) fn nursery_take(&mut self, space: Space, to: usize, counted: usize, objects: usize) {
        // No room was given: nothing was allocated there, but what
        // compiled code counted and did not make is counted all the same.
        if to == 0 {
            debug_assert!(objects == 0);
            self.next_seq += counted as u64;
            return;
        }
        match space {
            Space::Actor(n) => self.actors[n as usize].close(to),
            Space::Program => self.program.close(to),
        }
        self.next_seq += counted as u64;
        self.count += objects;
        self.young += objects;
    }

    /// The first header word of a fresh object of `class` with format
    /// `code` and `flags`, as [`Heap::allocate_raw`] and
    /// [`Heap::give_class`] leave it; `None` while the class has had no
    /// instance, or lineages are stale.
    pub(crate) fn fresh_header(&self, class: Value, code: Code, flags: u8) -> Option<u64> {
        if self.lineages_stale {
            return None;
        }
        let id = *self.class_ids.get(&class.to_bits())?;
        let lineage = self.class_lineages[id as usize - 1];
        Some(raw::fresh_word(
            code,
            flags & FLAGS,
            self.black,
            id,
            lineage,
        ))
    }

    // ----- What the collector asks of the memory (`gc.rs`) -----

    /// The old objects that were written since the last collection, and so
    /// may refer to young ones. Their cards are cleared.
    pub(crate) fn take_dirty(&mut self) -> Vec<usize> {
        let mut dirty = Vec::new();
        for space in self.spaces() {
            space.take_dirty(&mut dirty);
        }
        dirty
    }

    /// Copies the young object `o` to the old chunks of its space, leaves
    /// the copy's address where it was, and answers that.
    pub(crate) fn promote(&mut self, o: usize) -> usize {
        let words = raw::words(o);
        let to = self.space_mut(raw::owner(o)).promote(words);
        // SAFETY: `to` is fresh room for `words` words, apart from `o`.
        unsafe { raw::copy(o, to, words) };
        raw::forward_to(o, to);
        self.old_words += words;
        to
    }

    /// The end of a minor collection that promoted `survivors` objects:
    /// the tables follow the classes and mixins that moved and drop those
    /// that died, and the nursery is empty. Answers the memory given up,
    /// to keep while anyone asks where a young object went.
    pub(crate) fn finish_minor(&mut self, survivors: usize) -> Vec<Chunk> {
        self.forget_recent_classes();
        let moved = |v: Value| match address_of(v) {
            Some(o) if raw::kind(o) != raw::YOUNG => Some(v),
            Some(o) if raw::code(o) == Code::Forwarded => Some(value_at(raw::forwarded(o))),
            Some(_) => None,
            None => Some(v),
        };
        for id in core::mem::take(&mut self.young_classes) {
            let class = self.classes[id as usize - 1];
            self.class_ids.remove(&class.to_bits());
            match moved(class) {
                Some(class) => {
                    self.classes[id as usize - 1] = class;
                    self.class_ids.insert(class.to_bits(), id);
                }
                None => {
                    self.classes[id as usize - 1] = small(0);
                    self.free_class_ids.push(id);
                }
            }
        }
        self.lineages.follow(false, false, moved);
        let mut retired = Vec::new();
        for space in self.spaces_mut() {
            space.empty_nursery(&mut retired);
        }
        self.count = self.count - self.young + survivors;
        self.young = 0;
        retired
    }

    /// Before a full collection marks: nothing is marked.
    pub(crate) fn start_marking(&mut self) {
        self.black ^= raw::MARK_BIT;
        for space in self.spaces_mut() {
            space.start_marking();
        }
    }

    /// The second half of a full collection, after marking and the
    /// clearing of weak references: the `count` marked objects, of `words`
    /// words, slide down over the dead ones, and every reference in the
    /// heap and its tables follows. Until the answer is dropped,
    /// [`raw::slid`] still says where each object went; the answer keeps
    /// the memory that was given up.
    pub(crate) fn compact(&mut self, count: usize, words: usize) -> Vec<Chunk> {
        self.forget_recent_classes();
        let mut retired = Vec::new();
        let mut settled = true;
        for space in self.spaces_mut() {
            settled &= space.plan(&mut retired);
        }
        // Where a marked object will be; `None` for one that is not.
        let moved = |v: Value| match address_of(v) {
            Some(o) if !raw::is_marked(o) => None,
            Some(o) if raw::kind(o) != raw::LARGE => Some(value_at(raw::slid(o))),
            _ => Some(v),
        };
        // The tables: only the entries of classes that moved or died
        // change. An object may move to where another was, so the old keys
        // all go before a new one comes.
        let mut changed = Vec::new();
        for i in 0..self.classes.len() {
            let class = self.classes[i];
            if address_of(class).is_some() && moved(class) != Some(class) {
                self.class_ids.remove(&class.to_bits());
                changed.push(i);
            }
        }
        for i in changed {
            match moved(self.classes[i]) {
                Some(class) => {
                    self.classes[i] = class;
                    self.class_ids.insert(class.to_bits(), i as u32 + 1);
                }
                None => {
                    self.classes[i] = small(0);
                    self.free_class_ids.push(i as u32 + 1);
                }
            }
        }
        self.young_classes.clear();
        // What the interpreter learned follows the methods, and forgets
        // those that died and the lineages that did, before a lineage's id
        // is given out again. With the old objects settled, no method it
        // names moved or died; the ids of the lineages that died are then
        // not given out again yet.
        self.lineages.follow(true, !settled, moved);
        if !settled {
            self.lineage_releases += 1;
            for entry in &mut self.codes {
                if let Some(feedback) = &mut entry.feedback {
                    feedback.after_full_collection(moved, |id| !self.lineages.chain(id).is_empty());
                }
            }
        }
        // Then every reference to an object that will move, while every
        // object is still where the references say. A live object refers
        // only to live ones.
        let follow = |o: usize| {
            let code = raw::code(o);
            if !code.has_references() || !raw::is_marked(o) {
                return;
            }
            // SAFETY: a live object's body, and no one else's.
            let body = unsafe { raw::body_mut(o, content_words(code, raw::size(o))) };
            for w in body.iter_mut() {
                if let Some(to) = address_of(*w)
                    && raw::kind(to) != raw::LARGE
                {
                    let now = raw::slid(to);
                    if now != to {
                        *w = value_at(now);
                    }
                }
            }
        };
        if settled {
            // No old object moves, so the references to follow are to the
            // nursery's survivors. Those are in the nursery, and in the
            // old objects written since the last collection.
            for o in self.take_dirty() {
                follow(o);
            }
            for space in self.spaces() {
                space.each_young(follow);
            }
        } else {
            // Every live object. The code of a method that is not live
            // goes, and its entry is free.
            let mut live = alloc::vec![false; self.codes.len()];
            for space in self.spaces() {
                space.each_object(|o| {
                    follow(o);
                    if raw::code(o) == Code::Method && raw::is_marked(o) {
                        // SAFETY: a Method's eight fields.
                        let fields = unsafe { raw::body(o, 8) };
                        live[small_of(fields[M_CODE]) as usize] = true;
                    }
                });
            }
            for (i, live) in live.into_iter().enumerate() {
                if !live && !self.codes[i].free {
                    self.codes[i] = CodeEntry::new(Rc::from([]));
                    self.codes[i].free = true;
                    self.free_codes.push(i as u32);
                }
            }
        }
        // Then the objects.
        for space in self.spaces_mut() {
            space.slide(&mut retired);
        }
        self.count = count;
        self.young = 0;
        self.old_words = words;
        self.old_words_at_full = words;
        self.full_due = false;
        retired
    }

    /// The class of object `o`.
    #[inline]
    /// The class table, for compiled code: the class of id `k` is word
    /// `k - 1`. Good until a class is given its id.
    pub(crate) fn class_table(&self) -> *const u64 {
        self.classes.as_ptr().cast()
    }

    pub(crate) fn class_at(&self, o: usize) -> Value {
        self.classes[raw::class_id(o) as usize - 1]
    }

    /// Gives object `o` the class `class`: its id, registered at first
    /// sight, and its lineage as the class's fields now give it.
    #[inline]
    pub(crate) fn give_class(&mut self, o: usize, class: Value) {
        // Most allocations are of a class seen a moment ago.
        let recent = &self.recent_classes[(class.to_bits() >> 4) as usize % RECENT_CLASSES];
        if recent.0 == class.to_bits() {
            raw::set_ids(o, recent.1, recent.2);
            raw::dirty(o);
            return;
        }
        self.give_class_slowly(o, class);
    }

    fn give_class_slowly(&mut self, o: usize, class: Value) {
        let id = match self.class_ids.get(&class.to_bits()) {
            Some(&id) => id,
            None => {
                let lineage = self.lineage_of_class(class);
                let id = match self.free_class_ids.pop() {
                    Some(id) => {
                        self.classes[id as usize - 1] = class;
                        self.class_lineages[id as usize - 1] = lineage;
                        id
                    }
                    None => {
                        self.classes.push(class);
                        self.class_lineages.push(lineage);
                        u32::try_from(self.classes.len()).expect("class ids in range")
                    }
                };
                self.class_ids.insert(class.to_bits(), id);
                if address_of(class).is_some_and(|c| raw::kind(c) == raw::YOUNG) {
                    self.young_classes.push(id);
                }
                id
            }
        };
        let lineage = self.class_lineages[id as usize - 1];
        raw::set_ids(o, id, lineage);
        if !self.lineages_stale {
            self.recent_classes[(class.to_bits() >> 4) as usize % RECENT_CLASSES] =
                (class.to_bits(), id, lineage);
        }
        // The class is a reference the object holds, by way of the table:
        // an old object may have been given a young class.
        raw::dirty(o);
    }

    /// Forgets the classes [`Heap::give_class`] remembers: they may have
    /// moved or died, or their lineages changed.
    pub(crate) fn forget_recent_classes(&mut self) {
        self.recent_classes.fill((0, 0, 0));
    }

    /// The lineage of `class`: the mixins of it and its superclasses.
    fn lineage_of_class(&mut self, class: Value) -> u32 {
        let mut chain = Vec::new();
        let mut c = class;
        while let Some(b) = self.behavior(c) {
            chain.push(b.mixin());
            c = b.superclass();
            assert!(chain.len() < 1 << 16, "a superclass chain ends");
        }
        self.lineages.intern(chain)
    }

    /// The lineage id of object `v` (0 for one whose class is not a class),
    /// or `None` for a SmallInteger. Call [`Heap::refresh_lineages`] first
    /// if classes may have changed.
    #[inline]
    pub fn lineage(&self, v: Value) -> Option<u32> {
        debug_assert!(!self.lineages_stale);
        self.start(v).map(raw::lineage)
    }

    /// The class id in the header of object `v`: an index into the cohort's
    /// class table, good until the next collection; 0 for a SmallInteger.
    #[inline]
    pub fn class_id(&self, v: Value) -> u32 {
        self.start(v).map_or(0, raw::class_id)
    }

    /// Whether object `v` is young: a minor collection may move it or
    /// collect it.
    #[inline]
    pub fn is_young(&self, v: Value) -> bool {
        self.start(v).is_some_and(|o| raw::kind(o) == raw::YOUNG)
    }

    /// Whether `id` is the id of a lineage (it is not free).
    pub fn is_lineage(&self, id: u32) -> bool {
        !self.lineages.chain(id).is_empty()
    }

    /// Whether lineages in headers may be out of date
    /// ([`Heap::refresh_lineages`]).
    #[inline]
    pub fn lineages_stale(&self) -> bool {
        self.lineages_stale
    }

    /// The lineage of the instances of `class` (0 if it is not a class).
    pub fn class_lineage(&mut self, class: Value) -> u32 {
        self.lineage_of_class(class)
    }

    /// Whether `mixin` is in a lineage: a class that applies it has had
    /// an instance, so a lookup may have read it.
    pub fn mixin_in_lineage(&self, mixin: Value) -> bool {
        self.lineages.mixins().any(|m| m == mixin)
    }

    /// Whether `method` is among the methods of a mixin that is in a
    /// lineage: a lookup may have read it.
    pub fn method_in_lineage(&self, method: Value) -> bool {
        self.lineages.mixins().any(|m| {
            self.mixin(m)
                .and_then(|m| self.array_elements(m.methods()))
                .is_some_and(|methods| methods.contains(&method))
        })
    }

    /// The lineages for which what was looked up may be wrong once the
    /// objects `olds` are forwarded to others (a commit), in ascending
    /// order: those with a mixin in their chain that is **touched**. A
    /// mixin is touched if it is one of `olds`, or a field of it is, or
    /// one of its methods or a field of one (so not a literal, which
    /// code reads when it runs), or if the mixin enclosing it is touched:
    /// sends to an implicit receiver look there.
    ///
    /// A lineage whose mixin is itself replaced is among them, though
    /// its classes then get another lineage and nothing has it.
    pub(crate) fn lineages_touched(&self, olds: &HashSet<u64>) -> Vec<u32> {
        let hit = |v: &Value| v.as_reference().is_some_and(|r| olds.contains(&r));
        let fields = |v: Value| self.start(v).map_or(&[][..], |o| self.contents(o));
        let direct = |mixin: Value| {
            hit(&mixin)
                || fields(mixin).iter().any(hit)
                || self
                    .mixin(mixin)
                    .and_then(|m| self.array_elements(m.methods()))
                    .is_some_and(|methods| {
                        methods.iter().any(|m| {
                            hit(m) || (self.method(*m).is_some() && fields(*m).iter().any(hit))
                        })
                    })
        };
        let mut known: HashMap<u64, bool> = HashMap::new();
        let mut touched = |mixin: Value| {
            let mut path = Vec::new();
            let mut m = mixin;
            let answer = loop {
                let Some(r) = m.as_reference() else {
                    break false;
                };
                if let Some(&k) = known.get(&r) {
                    break k;
                }
                path.push(r);
                if direct(m) {
                    break true;
                }
                match self.mixin(m) {
                    Some(x) if path.len() < 1 << 12 => m = x.enclosing_mixin(),
                    _ => break false,
                }
            };
            for r in path {
                known.insert(r, answer);
            }
            answer
        };
        let mut ids = Vec::new();
        for (id, chain) in self.lineages.chains() {
            if chain.iter().any(|&m| touched(m)) {
                ids.push(id);
            }
        }
        ids
    }

    /// The lineage ids released by collections since this was last asked,
    /// sorted.
    pub(crate) fn take_released_lineages(&mut self) -> Vec<u32> {
        let mut ids = self.lineages.take_released();
        ids.sort_unstable();
        ids
    }

    /// The mixins of lineage `id`, a class's own first.
    pub fn lineage_chain(&self, id: u32) -> &[Value] {
        self.lineages.chain(id)
    }

    /// The number of classes that have had instances, and of lineages
    /// among them.
    pub fn class_and_lineage_counts(&self) -> (usize, usize) {
        (
            self.classes.len() - self.free_class_ids.len(),
            self.lineages.len(),
        )
    }

    /// Brings every object's lineage up to date after classes changed
    /// their mixins or superclasses (bootstrap, loading, a commit).
    pub fn refresh_lineages(&mut self) {
        if !self.lineages_stale {
            return;
        }
        for i in 0..self.classes.len() {
            if address_of(self.classes[i]).is_some() {
                self.class_lineages[i] = self.lineage_of_class(self.classes[i]);
            }
        }
        for v in self.objects() {
            let o = self.start(v).expect("an object");
            let id = raw::class_id(o);
            raw::set_ids(o, id, self.class_lineages[id as usize - 1]);
        }
        self.lineages_stale = false;
    }

    /// Notes that classes may have changed their mixins or superclasses.
    pub(crate) fn mark_lineages_stale(&mut self) {
        self.forget_recent_classes();
        self.lineages_stale = true;
    }

    /// The hash word of object `o`, as Eurasia's heap holds it: 0 for no
    /// hash yet, else the hash number plus one.
    pub(crate) fn hash_word_at(&self, o: usize) -> u64 {
        match raw::hash_field(o) {
            0 => 0,
            f if f & HASH_INDEXED != 0 => self.hash_words[(f & !HASH_INDEXED) as usize],
            f => {
                let Space::Actor(actor) = raw::space(o) else {
                    unreachable!("a program object numbered by its own actor")
                };
                (FRESH_HASH | u64::from(actor) << HASH_ACTOR_SHIFT | u64::from(f - 1)) + 1
            }
        }
    }

    /// Sets the hash word of object `o`. The header's field holds the
    /// common case: one more than the count the object's own actor gave
    /// it. Any other word goes to the table.
    pub(crate) fn set_hash_word_at(&mut self, o: usize, word: u64) {
        let old = raw::hash_field(o);
        let field = match HashWord::of(word) {
            HashWord::None => 0,
            HashWord::Fresh { actor, count }
                if raw::space(o) == Space::Actor(actor) && count < u64::from(HASH_INDEXED - 1) =>
            {
                count as u32 + 1
            }
            _ if old & HASH_INDEXED != 0 => {
                self.hash_words[(old & !HASH_INDEXED) as usize] = word;
                old
            }
            _ => {
                self.hash_words.push(word);
                let index = u32::try_from(self.hash_words.len() - 1).expect("hash words");
                assert!(index < HASH_INDEXED, "hash words in range");
                HASH_INDEXED | index
            }
        };
        raw::set_hash_field(o, field);
    }
}

/// The actor whose counter numbers a weak object made in `space`.
fn weak_actor(space: Space) -> u32 {
    match space {
        Space::Actor(actor) => actor,
        Space::Program => 0,
    }
}

/// The fields of an object of format `code` that are references, in the
/// order of its edge record in the snapshot format ([`Object::edges`]),
/// for the formats whose fields are at fixed places. With `strong`, an
/// ephemeron's key is left out. `detached`: of an Activation, whether it
/// is.
fn edge_fields(code: Code, strong: bool, detached: bool) -> &'static [usize] {
    match code {
        Code::Method => &[2, 3, 4, 5, 6],
        Code::Mixin => &[0, 1, 2, 3, 5, 6],
        Code::Class => &[0, 1, 2, 3, 5],
        Code::Metaclass => &[0, 1, 2, 4, 5],
        Code::Ephemeron if strong => &[1, 2],
        Code::Ephemeron => &[0, 1, 2],
        Code::Activation if detached => &[1, 2, 3, 5, 6, 7],
        Code::Activation => &[1, 2, 3],
        Code::FarRef => &[1],
        Code::Promise => &[1, 2, 3, 4],
        _ => &[],
    }
}

fn small(n: i64) -> Value {
    Value::small_integer(n).expect("a SmallInteger")
}

fn small_of(v: Value) -> i64 {
    v.as_small_integer().expect("a SmallInteger field")
}

// Field positions in the contents of the program objects.
const M_HEADER1: usize = 0;
const M_HEADER2: usize = 1;
const M_LITERALS: usize = 2;
const M_CODE: usize = 7;

/// The compiler's word for a method it does not compile ([`CodeEntry`]).
pub const JIT_NEVER: i64 = -1;
const MIXIN_SLOT_COUNT: usize = 4;
const C_INITIAL_IP: usize = 1;
const C_NUM_ARGS: usize = 2;
const C_COPIED: usize = 3;
const A_FRAME: usize = 0;
const A_METHOD: usize = 1;
const A_RECEIVER: usize = 2;
const A_CLOSURE: usize = 3;
const A_DETACHED: usize = 4;
const A_SENDER: usize = 5;
const A_BCI: usize = 6;
const A_TEMPS: usize = 7;
const P_STATE: usize = 0;
const P_VALUE: usize = 1;
const P_WAITERS: usize = 3;
const P_QUEUE: usize = 4;

/// The two SmallIntegers a method header is stored as.
fn encode_header(h: &MethodHeader) -> (Value, Value) {
    let kind = match h.kind {
        MethodKind::Ordinary => 0,
        MethodKind::Native => 1,
        MethodKind::Getter => 2,
        MethodKind::Setter => 3,
        MethodKind::ReturnSelf => 4,
    };
    let access = match h.access {
        Access::Public => 0,
        Access::Protected => 1,
        Access::Private => 2,
    };
    assert!(
        h.arg_count < 1 << 24 && h.slot < 1 << 29,
        "method header in range"
    );
    let one =
        kind | (access << 3) | (i64::from(h.arg_count) << 5) | (i64::from(h.local_count) << 29);
    let two = i64::from(h.native) | (i64::from(h.slot) << 32);
    (small(one), small(two))
}

fn decode_header(one: Value, two: Value) -> MethodHeader {
    let (one, two) = (small_of(one), small_of(two));
    MethodHeader {
        kind: match one & 7 {
            0 => MethodKind::Ordinary,
            1 => MethodKind::Native,
            2 => MethodKind::Getter,
            3 => MethodKind::Setter,
            _ => MethodKind::ReturnSelf,
        },
        access: match (one >> 3) & 3 {
            0 => Access::Public,
            1 => Access::Protected,
            _ => Access::Private,
        },
        arg_count: ((one >> 5) & ((1 << 24) - 1)) as u32,
        local_count: ((one >> 29) & 0xffff_ffff) as u32,
        native: (two & 0xffff_ffff) as u32,
        slot: (two >> 32) as u32,
    }
}

/// The interface Eurasia's heap has.
impl Heap {
    /// An empty heap.
    pub fn new() -> Heap {
        Heap::default()
    }

    /// The number of objects.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether the heap has no objects.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The allocation counter `n_α`: how many objects have been allocated.
    /// It is the clock of safepoints, collections and checkpoints; since
    /// format version 9 an object does not carry its number.
    pub fn allocation_counter(&self) -> u64 {
        self.next_seq
    }

    /// The arena's size in words (for statistics).
    pub fn words(&self) -> usize {
        self.spaces().map(|s| s.used_words()).sum()
    }

    /// Allocates an object. Strings, floats and large integers are values
    /// from allocation. A class takes a hash number at once, from its
    /// actor's counter, so that classes can be listed in the order they
    /// were made (section 3.3 of the Eastasia design).
    pub fn allocate(&mut self, class: Value, space: Space, body: Body) -> Value {
        self.next_seq += 1;
        let flags = match body {
            Body::String(_) | Body::Float(_) | Body::LargeInteger { .. } => VALUE,
            _ => 0,
        };
        let hash = match (&body, space) {
            (Body::Class(_), Space::Actor(actor)) => self.fresh_hash_word(actor),
            // A weak object is numbered too: the log of what was cleared
            // names it by its number (section 3.2 of the design).
            (Body::WeakArray(_) | Body::Ephemeron { .. }, _) => {
                self.fresh_hash_word(weak_actor(space))
            }
            _ => 0,
        };
        self.push(hash, class, flags, space, body)
    }

    /// [`Heap::allocate`], not counted: an object the program's allocation
    /// was counted for earlier, when compiled code did not make it.
    pub(crate) fn allocate_uncounted(&mut self, class: Value, space: Space, body: Body) -> Value {
        let v = self.allocate(class, space, body);
        self.next_seq -= 1;
        v
    }

    /// Takes the last allocation off the program's count: an object the
    /// program's allocation was counted for earlier, when compiled code
    /// did not make it.
    pub(crate) fn uncount(&mut self) {
        self.next_seq -= 1;
    }

    /// What collections cleared since this was last asked: for each
    /// element of a WeakArray that became nil, the array's hash number and
    /// the element's index; for each Ephemeron mourned, its hash number
    /// and [`eurasia_core::host::MOURNED`].
    pub fn take_cleared(&mut self) -> Vec<(u64, u32)> {
        core::mem::take(&mut self.cleared)
    }

    /// The next hash word of `actor`: a fresh hash number, plus one.
    fn fresh_hash_word(&mut self, actor: u32) -> u64 {
        let a = actor as usize;
        if self.hash_counts.len() <= a {
            self.hash_counts.resize(a + 1, 0);
        }
        let count = self.hash_counts[a];
        assert!(
            count < 1 << HASH_ACTOR_SHIFT && u64::from(actor) < 1 << (61 - HASH_ACTOR_SHIFT),
            "hash numbers exhausted"
        );
        self.hash_counts[a] = count + 1;
        (FRESH_HASH | u64::from(actor) << HASH_ACTOR_SHIFT | count) + 1
    }

    /// The hash word of object `v`: 0 if its identity hash has never been
    /// asked for, else its hash number plus one.
    pub fn hash_word(&self, v: Value) -> Option<u64> {
        Some(self.hash_word_at(self.start(v)?))
    }

    /// The hash number of object `v`, giving it one from `actor`'s counter
    /// if it has none: the first request fixes it (eq:kernel-identity-hash
    /// as revised; Eastasia design, section 3.1). The order of first
    /// requests is the program's, so the number does not depend on what the
    /// VM allocates behind the program's back, or elides.
    pub fn hash_number(&mut self, v: Value, actor: u32) -> Option<u64> {
        let o = self.start(v)?;
        let mut word = self.hash_word_at(o);
        if word == 0 {
            word = self.fresh_hash_word(actor);
            self.set_hash_word_at(o, word);
        }
        Some(word - 1)
    }

    /// The hash number a class was given when it was made, by which classes
    /// are ordered; `u64::MAX` for one without (from an image whose writer
    /// gave it none).
    pub fn creation_number(&self, v: Value) -> u64 {
        match self.hash_word(v) {
            Some(w) if w != 0 => w - 1,
            _ => u64::MAX,
        }
    }

    /// Each actor's hash counter, by actor number.
    pub fn hash_counters(&self) -> &[u64] {
        &self.hash_counts
    }

    /// Sets the hash counters (a loaded image's).
    pub fn set_hash_counters(&mut self, counters: Vec<u64>) {
        self.hash_counts = counters;
    }

    /// Whether `v` is a value by its flag (immediates are).
    pub fn is_value(&self, v: Value) -> bool {
        match self.start(v) {
            Some(o) => raw::flags(o) & VALUE != 0,
            None => true,
        }
    }

    /// Adds an object read from a snapshot, with its own hash word. Objects
    /// lie in the arena in the order they are added.
    pub fn insert_loaded(
        &mut self,
        hash: u64,
        class: Value,
        flags: u8,
        space: Space,
        body: Body,
    ) -> Value {
        self.next_seq += 1;
        self.push(hash, class, flags, space, body)
    }

    /// Sets the allocation counter (a loaded image's).
    pub fn set_allocation_counter(&mut self, counter: u64) {
        self.next_seq = counter;
    }

    fn push(&mut self, hash: u64, class: Value, flags: u8, space: Space, body: Body) -> Value {
        let (code, size) = shape(&body);
        let v = self.allocate_raw(code, flags, space, size);
        let o = self.start(v).expect("just allocated");
        self.write_body(o, body);
        if hash != 0 {
            self.set_hash_word_at(o, hash);
        }
        self.give_class(o, class);
        v
    }

    /// Writes `body` into object `o`, which was allocated with its shape.
    pub(crate) fn write_body(&mut self, o: usize, body: Body) {
        let z = small(0);
        match body {
            Body::Regular(e) | Body::Array(e) | Body::WeakArray(e) => {
                self.contents_mut(o).copy_from_slice(&e);
            }
            Body::Bytes(b) | Body::String(b) => self.byte_slice_mut(o).copy_from_slice(&b),
            Body::LargeInteger { magnitude, .. } => {
                self.byte_slice_mut(o).copy_from_slice(&magnitude);
            }
            Body::Float(f) => self.contents_mut(o)[0] = Value::from_bits(f.to_bits()),
            Body::Ephemeron {
                key,
                value,
                finalizer,
            } => self
                .contents_mut(o)
                .copy_from_slice(&[key, value, finalizer]),
            Body::Method(m) => {
                let (one, two) = encode_header(&m.header);
                let entry = CodeEntry::new(m.bytecode);
                let code = match self.free_codes.pop() {
                    Some(i) => {
                        self.codes[i as usize] = entry;
                        small(i64::from(i))
                    }
                    None => {
                        self.codes.push(entry);
                        small(self.codes.len() as i64 - 1)
                    }
                };
                self.contents_mut(o).copy_from_slice(&[
                    one, two, m.literals, m.mixin, m.selector, m.source, m.library, code,
                ]);
            }
            Body::Mixin(m) => self.contents_mut(o).copy_from_slice(&[
                m.name,
                m.methods,
                m.enclosing_mixin,
                m.slot_names,
                small(i64::from(m.slot_count)),
                m.class_mixin,
                m.library,
            ]),
            Body::Class(b) | Body::Metaclass(b) => {
                self.contents_mut(o).copy_from_slice(&behavior_words(&b));
            }
            Body::Closure(c) => {
                let w = self.contents_mut(o);
                w[0] = c.defining;
                w[C_INITIAL_IP] = small(i64::from(c.initial_ip));
                w[C_NUM_ARGS] = small(i64::from(c.num_args));
                w[C_COPIED..].copy_from_slice(&c.copied);
            }
            Body::Activation(a) => {
                let frame = a.frame.map_or(small(-1), |s| small(s as i64));
                let (detached, sender, bci, temps) = match a.detached {
                    Some(d) => (small(1), d.sender, d.bci, d.temps),
                    None => (z, z, z, z),
                };
                self.contents_mut(o).copy_from_slice(&[
                    frame, a.method, a.receiver, a.closure, detached, sender, bci, temps,
                ]);
            }
            Body::FarRef { actor, target } => {
                self.contents_mut(o)
                    .copy_from_slice(&[small(i64::from(actor)), target]);
            }
            Body::Promise(p) => self.contents_mut(o).copy_from_slice(&[
                small(i64::from(p.state)),
                p.value,
                p.owner,
                p.waiters,
                p.queue,
            ]),
        }
    }

    /// Allocates a Closure without building its description first (the
    /// interpreter's `PUSH_CLOSURE`).
    pub fn allocate_closure(
        &mut self,
        class: Value,
        space: Space,
        defining: Value,
        initial_ip: u32,
        num_args: u32,
        copied: &[Value],
    ) -> Value {
        self.next_seq += 1;
        let v = self.allocate_raw(Code::Closure, 0, space, C_COPIED + copied.len());
        let o = self.start(v).expect("just allocated");
        let w = self.contents_mut(o);
        w[0] = defining;
        w[C_INITIAL_IP] = small(i64::from(initial_ip));
        w[C_NUM_ARGS] = small(i64::from(num_args));
        w[C_COPIED..].copy_from_slice(copied);
        self.give_class(o, class);
        v
    }

    /// Allocates an Array of these elements without building its
    /// description first.
    pub fn allocate_array(&mut self, class: Value, space: Space, elements: &[Value]) -> Value {
        self.allocate_filled(class, space, Code::Array, elements.len(), |w| {
            w.copy_from_slice(elements)
        })
    }

    /// Allocates the activation handle of a live frame (serial `frame`),
    /// not detached, without building its description first.
    pub fn allocate_live_activation(
        &mut self,
        class: Value,
        space: Space,
        frame: u64,
        method: Value,
        receiver: Value,
        closure: Value,
    ) -> Value {
        let z = small(0);
        self.allocate_filled(class, space, Code::Activation, 8, |w| {
            w.copy_from_slice(&[small(frame as i64), method, receiver, closure, z, z, z, z])
        })
    }

    /// Allocates an Array (`weak`: a WeakArray) of `n` elements, all
    /// `fill`, without building its description first (`new:`).
    pub fn allocate_array_of(
        &mut self,
        class: Value,
        space: Space,
        weak: bool,
        n: usize,
        fill: Value,
    ) -> Value {
        let code = if weak { Code::WeakArray } else { Code::Array };
        let v = self.allocate_filled(class, space, code, n, |w| w.fill(fill));
        if weak {
            let word = self.fresh_hash_word(weak_actor(space));
            self.set_hash_word_at(self.start(v).expect("just allocated"), word);
        }
        v
    }

    /// Allocates a Regular object of `n` slots, all `fill` (`basicNew`).
    pub fn allocate_regular(&mut self, class: Value, space: Space, n: usize, fill: Value) -> Value {
        self.allocate_filled(class, space, Code::Regular, n, |w| w.fill(fill))
    }

    fn allocate_filled(
        &mut self,
        class: Value,
        space: Space,
        code: Code,
        n: usize,
        fill: impl FnOnce(&mut [Value]),
    ) -> Value {
        self.next_seq += 1;
        let v = self.allocate_raw(code, 0, space, n);
        let o = self.start(v).expect("just allocated");
        fill(self.contents_mut(o));
        self.give_class(o, class);
        v
    }

    // ----- Locating objects -----

    /// The word offset of object `v`, or `None` for a SmallInteger or an
    /// offset outside the arena.
    #[inline(always)]
    pub(crate) fn start(&self, v: Value) -> Option<usize> {
        address_of(v)
    }

    pub(crate) fn code_at(&self, o: usize) -> Code {
        raw::code(o)
    }

    /// The contents of object `o`.
    pub(crate) fn contents(&self, o: usize) -> &[Value] {
        // SAFETY: the module invariant; the slice is the object's body, and
        // the borrow of the heap keeps writers away while it lives.
        unsafe { raw::body(o, content_words(raw::code(o), raw::size(o))) }
    }

    /// The contents of object `o`, to write. This is where the write
    /// barrier is: every store of a reference into an object that the
    /// interpreter or a native makes comes through here.
    pub(crate) fn contents_mut(&mut self, o: usize) -> &mut [Value] {
        raw::dirty(o);
        // SAFETY: the module invariant; the exclusive borrow of the heap
        // makes this the only access to the body.
        unsafe { raw::body_mut(o, content_words(raw::code(o), raw::size(o))) }
    }

    /// The contents of `v` if its code is `code`, a pointer format (whose
    /// content words are its size).
    #[inline(always)]
    fn contents_of(&self, v: Value, code: Code) -> Option<&[Value]> {
        let o = self.start(v)?;
        // SAFETY: the module invariant; the object has this code, so its
        // body is this long, and the borrow of the heap keeps writers away.
        raw::is(o, code).then(|| unsafe { raw::body(o, content_words(code, raw::size(o))) })
    }

    #[inline(always)]
    fn contents_of_mut(&mut self, v: Value, code: Code) -> Option<&mut [Value]> {
        let o = self.start(v)?;
        if raw::is(o, code) {
            raw::dirty(o);
            // SAFETY: as in `contents_of`, and the heap is borrowed
            // exclusively.
            Some(unsafe { raw::body_mut(o, content_words(code, raw::size(o))) })
        } else {
            None
        }
    }

    /// The bytes of byte object `o`.
    pub(crate) fn byte_slice(&self, o: usize) -> &[u8] {
        // SAFETY: the module invariant; a byte object's body holds `size`
        // bytes.
        unsafe { raw::bytes(o, raw::size(o)) }
    }

    /// [`Heap::byte_slice`], to write.
    pub(crate) fn byte_slice_mut(&mut self, o: usize) -> &mut [u8] {
        // SAFETY: as above, and the heap is borrowed exclusively.
        unsafe { raw::bytes_mut(o, raw::size(o)) }
    }

    /// Every object (between full collections, the dead old ones too), in
    /// no order that means anything, as a list the caller owns, so that it may change the heap
    /// while it goes through them.
    pub fn objects(&self) -> alloc::vec::IntoIter<Value> {
        let mut all = Vec::with_capacity(self.count);
        for space in self.spaces() {
            space.each_object(|o| {
                if raw::code(o) != Code::Filler {
                    all.push(value_at(o));
                }
            });
        }
        all.into_iter()
    }

    /// The objects `roots` reach, in the **canonical order**: the order in
    /// which a depth-first walk first meets them, the roots in the order
    /// given and each object's references in the order of its edge record
    /// in the snapshot format, its class first ([`Object::edges`]). The
    /// object graph alone determines it, so every VM computes the same
    /// order (Eastasia design, sections 3.3 and 3.4). With `strong`, the
    /// walk does not follow a WeakArray's elements or an ephemeron's key.
    pub fn canonical_order(&self, roots: &[Value], strong: bool) -> Vec<Value> {
        // What the walk has met is noted in the chunks' live bitmaps, which
        // are free between collections; a large object has none.
        for space in self.spaces() {
            space.forget_live();
        }
        let mut large: HashSet<usize> = HashSet::new();
        let mut order = Vec::new();
        // Preorder: the first of an object's references is on top.
        let mut work: Vec<Value> = roots.iter().rev().copied().collect();
        while let Some(v) = work.pop() {
            let Some(o) = self.start(v) else { continue };
            let met = if raw::kind(o) == raw::LARGE {
                !large.insert(o)
            } else {
                !raw::note_live(o)
            };
            if met {
                continue;
            }
            order.push(v);
            match self.code_at(o) {
                // The common shapes, straight from the heap.
                Code::Regular | Code::Array => {
                    work.extend(
                        self.contents(o)
                            .iter()
                            .rev()
                            .filter(|x| !x.is_small_integer()),
                    );
                    work.push(self.class_at(o));
                }
                // Bytes refer to their class alone.
                Code::Bytes
                | Code::String
                | Code::Float
                | Code::LargePositive
                | Code::LargeNegative => work.push(self.class_at(o)),
                // A closure: its class, what defined it, what it copied.
                Code::Closure => {
                    let c = self.contents(o);
                    work.extend(c[C_COPIED..].iter().rev().filter(|x| !x.is_small_integer()));
                    work.push(c[0]);
                    work.push(self.class_at(o));
                }
                // A WeakArray: its elements only in the walk that
                // follows weak references.
                Code::WeakArray => {
                    if !strong {
                        work.extend(
                            self.contents(o)
                                .iter()
                                .rev()
                                .filter(|x| !x.is_small_integer()),
                        );
                    }
                    work.push(self.class_at(o));
                }
                code => {
                    let c = self.contents(o);
                    let detached = code == Code::Activation && c[A_DETACHED] == small(1);
                    debug_assert_eq!(
                        edge_fields(code, strong, detached)
                            .iter()
                            .map(|&i| c[i])
                            .collect::<Vec<_>>(),
                        self.object(v).expect("an object").edges(strong)[1..],
                        "the edges of a {code:?}"
                    );
                    work.extend(
                        edge_fields(code, strong, detached)
                            .iter()
                            .rev()
                            .map(|&i| c[i])
                            .filter(|x| !x.is_small_integer()),
                    );
                    work.push(self.class_at(o));
                }
            }
        }
        order
    }

    /// A description of object `v` (the snapshot writer's, and tests').
    pub fn object(&self, v: Value) -> Option<Object> {
        let o = self.start(v)?;
        let code = raw::code(o);
        let c = self.contents(o);
        let body = match code {
            Code::Regular => Body::Regular(c.to_vec()),
            Code::Array => Body::Array(c.to_vec()),
            Code::WeakArray => Body::WeakArray(c.to_vec()),
            Code::Bytes => Body::Bytes(self.byte_slice(o).to_vec()),
            Code::String => Body::String(self.byte_slice(o).to_vec()),
            Code::LargePositive | Code::LargeNegative => Body::LargeInteger {
                negative: code == Code::LargeNegative,
                magnitude: self.byte_slice(o).to_vec(),
            },
            Code::Float => Body::Float(f64::from_bits(c[0].to_bits())),
            Code::Ephemeron => Body::Ephemeron {
                key: c[0],
                value: c[1],
                finalizer: c[2],
            },
            Code::Method => {
                let m = self.method(v)?;
                Body::Method(Method {
                    header: m.header(),
                    bytecode: m.bytecode().clone(),
                    literals: m.literals(),
                    mixin: m.mixin(),
                    selector: m.selector(),
                    source: m.source(),
                    library: m.library(),
                })
            }
            Code::Mixin => Body::Mixin(Mixin {
                name: c[0],
                methods: c[1],
                enclosing_mixin: c[2],
                slot_names: c[3],
                slot_count: small_of(c[MIXIN_SLOT_COUNT]) as u32,
                class_mixin: c[5],
                library: c[6],
            }),
            Code::Class => Body::Class(behavior_of(c)),
            Code::Metaclass => Body::Metaclass(behavior_of(c)),
            Code::Closure => Body::Closure(Closure {
                defining: c[0],
                initial_ip: small_of(c[C_INITIAL_IP]) as u32,
                num_args: small_of(c[C_NUM_ARGS]) as u32,
                copied: c[C_COPIED..].to_vec(),
            }),
            Code::Activation => {
                let a = ActivationRef(self, o);
                Body::Activation(Activation {
                    frame: a.frame(),
                    method: a.method(),
                    receiver: a.receiver(),
                    closure: a.closure(),
                    detached: a.detached().map(|d| Detached {
                        sender: d.sender(),
                        bci: d.bci(),
                        temps: c[A_TEMPS],
                    }),
                })
            }
            Code::FarRef => Body::FarRef {
                actor: small_of(c[0]) as u32,
                target: c[1],
            },
            Code::Promise => Body::Promise(PromiseRecord {
                state: small_of(c[0]) as u8,
                value: c[1],
                owner: c[2],
                waiters: c[3],
                queue: c[4],
            }),
            Code::Filler | Code::Forwarded => return None,
        };
        Some(Object {
            header: Header {
                hash: self.hash_word_at(o),
                class: self.class_at(o),
                flags: raw::flags(o),
                space: raw::space(o),
            },
            body,
        })
    }

    // ----- The object API (EURASIA_ARENA_DESIGN_2026-11-19.md section 6) -----
    //
    // Outside the heap itself (this file, the collector and the snapshot
    // reader and writer), object contents are read and written only
    // through these.

    /// The format of object `v`; `None` for a SmallInteger.
    #[inline]
    pub fn format(&self, v: Value) -> Option<Format> {
        self.code_at(self.start(v)?).format()
    }

    /// The class of object `v`.
    pub fn class(&self, v: Value) -> Option<Value> {
        Some(self.class_at(self.start(v)?))
    }

    /// Sets the class of object `v` (bootstrap and commit only).
    pub fn set_class(&mut self, v: Value, class: Value) {
        if let Some(o) = self.start(v) {
            self.give_class(o, class);
        }
    }

    /// The flags of object `v` (0 for a SmallInteger).
    #[inline]
    pub fn flags(&self, v: Value) -> u8 {
        self.start(v).map_or(0, raw::flags)
    }

    /// Sets the flags of object `v`.
    pub fn set_flags(&mut self, v: Value, flags: u8) {
        if let Some(o) = self.start(v) {
            raw::set_flags(o, flags & FLAGS);
        }
    }

    /// Makes everything old where it lies (a loaded image, a finished
    /// build): the next minor collection looks only at what is allocated
    /// after this. The heap is then as a full collection would leave it,
    /// if it holds nothing dead.
    pub fn seal(&mut self) {
        let mut words = 0;
        for space in self.spaces_mut() {
            words += space.seal();
        }
        self.old_words += words;
        self.old_words_at_full = self.old_words;
        self.young = 0;
        self.young_classes.clear();
        self.lineages.follow(false, false, Some);
    }

    /// A commit rewrote references across the heap: the next collection is
    /// full.
    pub fn require_full_collection(&mut self) {
        self.full_due = true;
    }

    /// Has every collection from now on check the heap ([`Heap::verify`])
    /// and panic if it is not sound: for testing the collector.
    pub fn set_verifying(&mut self, on: bool) {
        self.verifying = on;
    }

    /// Checks what the collector and the unsafe code rely on:
    /// - every reference in an object or in the heap's tables is to an
    ///   object of this heap;
    /// - every object has a class of this heap, by an id the table knows;
    /// - an old object that refers to a young one has its card marked;
    /// - the counts of objects are right;
    /// - the interpreter's feedback names only old methods of this heap.
    ///
    /// The dead old objects between full collections are checked too: what
    /// they refer to is kept until they go.
    pub fn verify(&self) -> Result<(), alloc::string::String> {
        use alloc::format;
        let mut objects: HashSet<usize> = HashSet::with_capacity(self.count);
        let mut young = 0;
        for space in self.spaces() {
            space.each_object(|o| {
                if raw::code(o) != Code::Filler {
                    objects.insert(o);
                    young += usize::from(raw::kind(o) == raw::YOUNG);
                }
            });
        }
        if objects.len() != self.count || young != self.young {
            return Err(format!(
                "{} objects, {} young, counted as {} and {}",
                objects.len(),
                young,
                self.count,
                self.young
            ));
        }
        let known = |v: Value| address_of(v).is_none_or(|o| objects.contains(&o));
        let is_young = |v: Value| address_of(v).is_some_and(|o| raw::kind(o) == raw::YOUNG);
        for &o in &objects {
            let code = raw::code(o);
            if code == Code::Forwarded {
                return Err(format!("a forwarding address left at {o:#x}"));
            }
            let id = raw::class_id(o) as usize;
            if id == 0 || id > self.classes.len() {
                return Err(format!("object {o:#x} ({code:?}) has class id {id}"));
            }
            let class = self.classes[id - 1];
            if address_of(class).is_none() || !known(class) {
                return Err(format!("object {o:#x} ({code:?}) has a class that is gone"));
            }
            if self.class_ids.get(&class.to_bits()) != Some(&(id as u32)) {
                return Err(format!("class id {id} is not its class's"));
            }
            let old = raw::kind(o) != raw::YOUNG;
            let mut to_young = is_young(class);
            if code.has_references() {
                for (i, &w) in self.contents(o).iter().enumerate() {
                    if !known(w) {
                        return Err(format!(
                            "field {i} of object {o:#x} ({code:?}) refers to no object"
                        ));
                    }
                    to_young |= is_young(w);
                }
            }
            if old && to_young && !raw::is_dirty(o) {
                return Err(format!(
                    "old object {o:#x} ({code:?}) refers to a young one, its card clean"
                ));
            }
        }
        // What the interpreter learned names only methods that are old.
        for entry in &self.codes {
            for site in entry.feedback.iter().flat_map(|f| &f.sites) {
                for case in &site.cases[..site.n as usize] {
                    let method = address_of(case.method);
                    if !method.is_some_and(|m| {
                        objects.contains(&m)
                            && raw::code(m) == Code::Method
                            && raw::kind(m) != raw::YOUNG
                    }) {
                        return Err("feedback names a method that is gone or young".into());
                    }
                }
            }
        }
        for id in 1..=self.lineages.len_with_free() as u32 {
            if !self.lineages.chain(id).iter().all(|&v| known(v)) {
                return Err(format!("lineage {id} has a mixin that is gone"));
            }
        }
        Ok(())
    }

    /// What the collector has done so far.
    pub fn collector_totals(&self) -> crate::gc::Totals {
        self.totals
    }

    /// The words of the old objects, the dead among them too until a full
    /// collection: what decides when one is due.
    pub fn old_words(&self) -> usize {
        self.old_words
    }

    /// The words the heap holds from the system, and those of them that
    /// are objects or chunk headers (for statistics).
    pub fn memory_words(&self) -> (usize, usize) {
        (
            self.spaces().map(Chunks::reserved_words).sum(),
            self.words(),
        )
    }

    /// Adds `flags` to those of object `v`.
    pub fn add_flags(&mut self, v: Value, flags: u8) {
        let old = self.flags(v);
        self.set_flags(v, old | flags);
    }

    /// The space of object `v`.
    pub fn space(&self, v: Value) -> Option<Space> {
        Some(raw::space(self.start(v)?))
    }

    /// Exchanges the hash words, and so the identity hashes, of objects `a`
    /// and `b` (`vm commit:`: a new program object takes the identity of
    /// the old one it replaces).
    pub(crate) fn exchange_hashes(&mut self, a: Value, b: Value) {
        let (Some(i), Some(j)) = (self.start(a), self.start(b)) else {
            return;
        };
        let (wi, wj) = (self.hash_word_at(i), self.hash_word_at(j));
        self.set_hash_word_at(i, wj);
        self.set_hash_word_at(j, wi);
    }

    /// The slots of a Regular object or the elements of an Array or
    /// WeakArray.
    pub fn fields(&self, v: Value) -> Option<&[Value]> {
        let o = self.start(v)?;
        matches!(
            self.code_at(o),
            Code::Regular | Code::Array | Code::WeakArray
        )
        .then(|| self.contents(o))
    }

    /// [`Heap::fields`], to write.
    pub fn fields_mut(&mut self, v: Value) -> Option<&mut [Value]> {
        let o = self.start(v)?;
        if matches!(
            self.code_at(o),
            Code::Regular | Code::Array | Code::WeakArray
        ) {
            Some(self.contents_mut(o))
        } else {
            None
        }
    }

    /// The slots of a Regular object (only), for the accessors' fast path.
    #[inline]
    pub fn regular_slots(&self, v: Value) -> Option<&[Value]> {
        self.contents_of(v, Code::Regular)
    }

    /// [`Heap::regular_slots`], to write.
    #[inline]
    pub fn regular_slots_mut(&mut self, v: Value) -> Option<&mut [Value]> {
        self.contents_of_mut(v, Code::Regular)
    }

    /// The elements of an Array object.
    #[inline]
    pub fn array_elements(&self, v: Value) -> Option<&[Value]> {
        self.contents_of(v, Code::Array)
    }

    /// [`Heap::array_elements`], to write.
    #[inline]
    pub fn array_elements_mut(&mut self, v: Value) -> Option<&mut [Value]> {
        self.contents_of_mut(v, Code::Array)
    }

    /// The bytes of a String object.
    pub fn string_bytes(&self, v: Value) -> Option<&[u8]> {
        let o = self.start(v)?;
        (self.code_at(o) == Code::String).then(|| self.byte_slice(o))
    }

    /// The bytes of a Bytes or String object.
    pub fn bytes(&self, v: Value) -> Option<&[u8]> {
        let o = self.start(v)?;
        matches!(self.code_at(o), Code::Bytes | Code::String).then(|| self.byte_slice(o))
    }

    /// [`Heap::bytes`], to write.
    pub fn bytes_mut(&mut self, v: Value) -> Option<&mut [u8]> {
        let o = self.start(v)?;
        if matches!(self.code_at(o), Code::Bytes | Code::String) {
            Some(self.byte_slice_mut(o))
        } else {
            None
        }
    }

    /// The value of a Float object.
    pub fn float(&self, v: Value) -> Option<f64> {
        self.contents_of(v, Code::Float)
            .map(|c| f64::from_bits(c[0].to_bits()))
    }

    /// The sign and magnitude (little-endian bytes) of a LargeInteger.
    pub fn large_integer(&self, v: Value) -> Option<(bool, &[u8])> {
        let o = self.start(v)?;
        match self.code_at(o) {
            Code::LargePositive => Some((false, self.byte_slice(o))),
            Code::LargeNegative => Some((true, self.byte_slice(o))),
            _ => None,
        }
    }

    /// The key, value and finalizer of an Ephemeron.
    pub fn ephemeron(&self, v: Value) -> Option<[Value; 3]> {
        self.contents_of(v, Code::Ephemeron)
            .map(|c| [c[0], c[1], c[2]])
    }

    /// Sets field `i` (0 key, 1 value, 2 finalizer) of an Ephemeron.
    pub fn set_ephemeron_field(&mut self, v: Value, i: usize, x: Value) -> bool {
        match self.contents_of_mut(v, Code::Ephemeron) {
            Some(c) if i < 3 => {
                c[i] = x;
                true
            }
            _ => false,
        }
    }

    /// The actor and target of a far reference.
    pub fn far_ref(&self, v: Value) -> Option<(u32, Value)> {
        self.contents_of(v, Code::FarRef)
            .map(|c| (small_of(c[0]) as u32, c[1]))
    }

    /// A Method object.
    #[inline]
    pub fn method(&self, v: Value) -> Option<MethodRef<'_>> {
        self.contents_of(v, Code::Method)
            .map(|c| MethodRef(self, c))
    }

    /// A Mixin object.
    #[inline]
    pub fn mixin(&self, v: Value) -> Option<MixinRef<'_>> {
        self.contents_of(v, Code::Mixin).map(MixinRef)
    }

    /// A Closure object.
    pub fn closure(&self, v: Value) -> Option<ClosureRef<'_>> {
        self.contents_of(v, Code::Closure).map(ClosureRef)
    }

    /// An activation handle.
    pub fn activation(&self, v: Value) -> Option<ActivationRef<'_>> {
        let o = self.start(v)?;
        (self.code_at(o) == Code::Activation).then_some(ActivationRef(self, o))
    }

    /// A class or metaclass.
    #[inline]
    pub fn behavior(&self, v: Value) -> Option<BehaviorRef<'_>> {
        let o = self.start(v)?;
        matches!(self.code_at(o), Code::Class | Code::Metaclass)
            .then(|| BehaviorRef(self.contents(o)))
    }

    /// A promise record.
    pub fn promise(&self, v: Value) -> Option<PromiseRef<'_>> {
        let o = self.start(v)?;
        (self.code_at(o) == Code::Promise).then_some(PromiseRef(self, o))
    }

    // Writes to the program objects, field by field.

    /// Sets field `i` of a Method, in `vm slotOf:at:`'s order (literals,
    /// mixin, selector, source, library).
    pub fn set_method_field(&mut self, v: Value, i: usize, x: Value) -> bool {
        match self.contents_of_mut(v, Code::Method) {
            Some(c) if i < 5 => {
                c[M_LITERALS + i] = x;
                true
            }
            _ => false,
        }
    }

    /// Sets a Method's header.
    pub fn set_method_header(&mut self, v: Value, header: MethodHeader) -> bool {
        let (one, two) = encode_header(&header);
        match self.contents_of_mut(v, Code::Method) {
            Some(c) => {
                c[M_HEADER1] = one;
                c[M_HEADER2] = two;
                true
            }
            None => false,
        }
    }

    /// A Method's compiler word ([`CodeEntry::jit`]).
    #[inline]
    pub fn method_jit(&self, v: Value) -> Option<i64> {
        let c = self.contents_of(v, Code::Method)?;
        Some(self.codes[small_of(c[M_CODE]) as usize].jit)
    }

    /// Sets a Method's compiler word.
    pub fn set_method_jit(&mut self, v: Value, word: i64) {
        if let Some(c) = self.contents_of(v, Code::Method) {
            let i = small_of(c[M_CODE]) as usize;
            self.codes[i].jit = word;
        }
    }

    /// Records a Method's compiled function `function`, enterable at the
    /// instruction indices `entries` (sorted).
    pub fn set_method_compiled(&mut self, v: Value, function: u32, entries: Rc<[u32]>) {
        if let Some(c) = self.contents_of(v, Code::Method) {
            let i = small_of(c[M_CODE]) as usize;
            self.codes[i].jit = -2 - i64::from(function);
            self.codes[i].entries = Some(entries);
        }
    }

    /// The compiled function of `method` and its block for instruction `ip`,
    /// if the method is compiled and `ip` is one of its entries (for a frame
    /// that runs the method's current code).
    #[inline]
    pub fn compiled_entry(&self, method: Value, ip: usize) -> Option<(u32, u32)> {
        let c = self.contents_of(method, Code::Method)?;
        let e = &self.codes[small_of(c[M_CODE]) as usize];
        if e.jit > -2 {
            return None;
        }
        let entries = e.entries.as_ref()?;
        let k = entries.binary_search(&(ip as u32)).ok()?;
        Some(((-2 - e.jit) as u32, k as u32))
    }

    /// The compiled function of `method` and the bytecode it was compiled
    /// from, if it is compiled (its start is block 0).
    #[inline]
    pub fn compiled_start(&self, method: Value) -> Option<(u32, &Rc<[u8]>)> {
        let c = self.contents_of(method, Code::Method)?;
        let e = &self.codes[small_of(c[M_CODE]) as usize];
        if e.jit > -2 {
            return None;
        }
        Some(((-2 - e.jit) as u32, &e.bytes))
    }

    /// Sets a Method's bytecode.
    pub fn set_method_bytecode(&mut self, v: Value, bytecode: Rc<[u8]>) -> bool {
        let Some(c) = self.contents_of(v, Code::Method) else {
            return false;
        };
        let i = small_of(c[M_CODE]) as usize;
        self.codes[i] = CodeEntry::new(bytecode);
        true
    }

    /// Sets field `i` of a Mixin, in `vm slotOf:at:`'s order (name,
    /// methods, enclosing mixin, slot names, class mixin, library); setting
    /// the slot names also sets the slot count to `slot_count`.
    pub fn set_mixin_field(&mut self, v: Value, i: usize, x: Value, slot_count: u32) -> bool {
        match self.contents_of_mut(v, Code::Mixin) {
            Some(c) if i < 6 => {
                if i == 3 {
                    c[MIXIN_SLOT_COUNT] = small(i64::from(slot_count));
                }
                // The slot count sits between the slot names and the class
                // mixin.
                c[if i < 4 { i } else { i + 1 }] = x;
                true
            }
            _ => false,
        }
    }

    /// Sets a Mixin's slot count alone (the builder's).
    pub fn set_mixin_slot_count(&mut self, v: Value, count: u32) -> bool {
        match self.contents_of_mut(v, Code::Mixin) {
            Some(c) => {
                c[MIXIN_SLOT_COUNT] = small(i64::from(count));
                true
            }
            None => false,
        }
    }

    /// Sets a class's or metaclass's `this_class` field.
    pub fn set_this_class(&mut self, v: Value, this_class: Value) -> bool {
        self.set_behavior_field(v, 4, this_class)
    }

    /// Sets field `i` of a class or metaclass (mixin, superclass, enclosing
    /// object, name, this class, library).
    pub fn set_behavior_field(&mut self, v: Value, i: usize, x: Value) -> bool {
        let Some(o) = self.start(v) else {
            return false;
        };
        if !matches!(self.code_at(o), Code::Class | Code::Metaclass) || i >= 6 {
            return false;
        }
        self.contents_mut(o)[i] = x;
        // A class's mixin or superclass decides its lineage, and so its
        // subclasses' and all their instances'.
        if i < 2 {
            self.mark_lineages_stale();
        }
        true
    }

    /// Sets an activation handle's frame (its frame's serial, or `None`
    /// when it has none).
    #[inline]
    pub fn set_activation_frame(&mut self, v: Value, frame: Option<u64>) -> bool {
        match self.contents_of_mut(v, Code::Activation) {
            Some(c) => {
                c[A_FRAME] = frame.map_or(small(-1), |s| small(s as i64));
                true
            }
            None => false,
        }
    }

    /// Sets an activation's method (0), receiver (1) or closure (2).
    pub fn set_activation_field(&mut self, v: Value, i: usize, x: Value) -> bool {
        match self.contents_of_mut(v, Code::Activation) {
            Some(c) if i < 3 => {
                c[A_METHOD + i] = x;
                true
            }
            _ => false,
        }
    }

    /// Makes an activation handle detached, with this sender, bci and temps
    /// (a new Array of class `array_class`): it no longer names a frame.
    pub fn detach_activation(
        &mut self,
        v: Value,
        sender: Value,
        bci: Value,
        temps: Vec<Value>,
        array_class: Value,
    ) -> bool {
        let Some(space) = self.space(v) else {
            return false;
        };
        if self.format(v) != Some(Format::Activation) {
            return false;
        }
        let temps = self.allocate(array_class, space, Body::Array(temps));
        let c = self.contents_of_mut(v, Code::Activation).expect("checked");
        c[A_FRAME] = small(-1);
        c[A_DETACHED] = small(1);
        c[A_SENDER] = sender;
        c[A_BCI] = bci;
        c[A_TEMPS] = temps;
        true
    }

    /// Makes a detached activation handle live again, naming the frame
    /// `serial`, and answers its sender, bci and temps.
    pub fn attach_activation(
        &mut self,
        v: Value,
        serial: u64,
    ) -> Option<(Value, Value, Vec<Value>)> {
        let d = self.activation(v)?.detached()?;
        let state = (d.sender(), d.bci(), d.temps().to_vec());
        let c = self.contents_of_mut(v, Code::Activation)?;
        c[A_FRAME] = small(serial as i64);
        c[A_DETACHED] = small(0);
        let z = small(0);
        c[A_SENDER] = z;
        c[A_BCI] = z;
        c[A_TEMPS] = z;
        Some(state)
    }

    /// Sets a detached activation's sender.
    pub fn set_detached_sender(&mut self, v: Value, sender: Value) -> bool {
        self.set_detached_word(v, A_SENDER, sender)
    }

    /// Sets a detached activation's bci.
    pub fn set_detached_bci(&mut self, v: Value, bci: Value) -> bool {
        self.set_detached_word(v, A_BCI, bci)
    }

    fn set_detached_word(&mut self, v: Value, i: usize, x: Value) -> bool {
        match self.contents_of_mut(v, Code::Activation) {
            Some(c) if c[A_DETACHED] == small(1) => {
                c[i] = x;
                true
            }
            _ => false,
        }
    }

    /// Sets temp `i` (from 0) of a detached activation.
    pub fn set_detached_temp(&mut self, v: Value, i: usize, x: Value) -> bool {
        let Some(temps) = self
            .activation(v)
            .and_then(|a| a.detached())
            .map(|d| d.temps_array())
        else {
            return false;
        };
        match self.array_elements_mut(temps) {
            Some(e) if i < e.len() => {
                e[i] = x;
                true
            }
            _ => false,
        }
    }

    /// Gives a detached activation `n` temps: its first ones, then `fill`;
    /// a new Array of class `array_class`.
    pub fn resize_detached_temps(
        &mut self,
        v: Value,
        n: usize,
        fill: Value,
        array_class: Value,
    ) -> bool {
        let Some(d) = self.activation(v).and_then(|a| a.detached()) else {
            return false;
        };
        let mut temps = d.temps().to_vec();
        temps.resize(n, fill);
        let space = self.space(v).expect("an object");
        let array = self.allocate(array_class, space, Body::Array(temps));
        self.set_detached_word(v, A_TEMPS, array)
    }

    /// Sets a Closure's copied value `i` (from 0).
    pub fn set_closure_copied(&mut self, v: Value, i: usize, x: Value) -> bool {
        match self.contents_of_mut(v, Code::Closure) {
            Some(c) if C_COPIED + i < c.len() => {
                c[C_COPIED + i] = x;
                true
            }
            _ => false,
        }
    }

    /// Sets a promise's state and value.
    pub fn set_promise(&mut self, v: Value, state: u8, value: Value) -> bool {
        match self.contents_of_mut(v, Code::Promise) {
            Some(c) => {
                c[P_STATE] = small(i64::from(state));
                c[P_VALUE] = value;
                true
            }
            None => false,
        }
    }

    /// Adds a waiter to a promise: its waiters become a new, longer Array
    /// of class `array_class`.
    pub fn push_promise_waiter(&mut self, v: Value, waiter: Value, array_class: Value) -> bool {
        self.extend_promise_list(v, P_WAITERS, &[waiter], array_class)
    }

    /// Adds entries to a promise's queue: it becomes a new, longer Array of
    /// class `array_class`.
    pub fn push_promise_queue(&mut self, v: Value, entries: &[Value], array_class: Value) -> bool {
        self.extend_promise_list(v, P_QUEUE, entries, array_class)
    }

    fn extend_promise_list(
        &mut self,
        v: Value,
        field: usize,
        more: &[Value],
        array_class: Value,
    ) -> bool {
        let Some(c) = self.contents_of(v, Code::Promise) else {
            return false;
        };
        let mut list = self
            .array_elements(c[field])
            .map_or_else(Vec::new, <[Value]>::to_vec);
        list.extend_from_slice(more);
        let space = self.space(v).expect("an object");
        let array = self.allocate(array_class, space, Body::Array(list));
        self.contents_of_mut(v, Code::Promise).expect("checked")[field] = array;
        true
    }

    /// Takes a promise's waiters and queue, leaving it none (`nil`).
    pub fn take_promise_lists(&mut self, v: Value, nil: Value) -> Option<(Vec<Value>, Vec<Value>)> {
        let p = self.promise(v)?;
        let lists = (p.waiters().to_vec(), p.queue().to_vec());
        let c = self.contents_of_mut(v, Code::Promise)?;
        c[P_WAITERS] = nil;
        c[P_QUEUE] = nil;
        Some(lists)
    }

    /// Gives Regular object `v` class `class` and these slots (commit's
    /// reshape), keeping its hash word, flags and space. With as many
    /// slots as before, it stays where it is; otherwise it moves to newly
    /// allocated room, its old place becomes filler, and the answer is
    /// where it is now: the caller forwards every reference to it.
    pub fn reshape(&mut self, v: Value, class: Value, slots: Vec<Value>) -> Value {
        let o = self.start(v).expect("an object");
        if raw::size(o) == slots.len() {
            self.give_class(o, class);
            self.contents_mut(o).copy_from_slice(&slots);
            return v;
        }
        let hash = self.hash_word_at(o);
        let (flags, space) = (raw::flags(o), raw::space(o));
        let moved = self.allocate_raw(Code::Regular, flags, space, slots.len());
        // The old place is filler; the count is of objects, and there is
        // still one.
        raw::make_filler(o);
        self.count -= 1;
        if raw::kind(o) == raw::YOUNG {
            self.young -= 1;
        }
        let n = self.start(moved).expect("just allocated");
        self.contents_mut(n).copy_from_slice(&slots);
        if hash != 0 {
            self.set_hash_word_at(n, hash);
        }
        self.give_class(n, class);
        moved
    }
}

fn behavior_words(b: &Behavior) -> Vec<Value> {
    alloc::vec![
        b.mixin,
        b.superclass,
        b.enclosing_object,
        b.name,
        b.this_class,
        b.library
    ]
}

fn behavior_of(c: &[Value]) -> Behavior {
    Behavior {
        mixin: c[0],
        superclass: c[1],
        enclosing_object: c[2],
        name: c[3],
        this_class: c[4],
        library: c[5],
    }
}

/// A Method object, read.
#[derive(Clone, Copy, Debug)]
pub struct MethodRef<'h>(&'h Heap, &'h [Value]);

#[allow(missing_docs)]
impl<'h> MethodRef<'h> {
    #[inline]
    fn c(self) -> &'h [Value] {
        self.1
    }
    pub fn header(self) -> MethodHeader {
        let c = self.c();
        decode_header(c[M_HEADER1], c[M_HEADER2])
    }
    pub fn bytecode(self) -> &'h Rc<[u8]> {
        &self.0.codes[small_of(self.c()[M_CODE]) as usize].bytes
    }
    /// The index of the method's entry in the code table.
    pub(crate) fn code_index(self) -> u32 {
        small_of(self.c()[M_CODE]) as u32
    }
    pub fn literals(self) -> Value {
        self.c()[M_LITERALS]
    }
    pub fn mixin(self) -> Value {
        self.c()[3]
    }
    pub fn selector(self) -> Value {
        self.c()[4]
    }
    pub fn source(self) -> Value {
        self.c()[5]
    }
    pub fn library(self) -> Value {
        self.c()[6]
    }
}

/// A Mixin object, read.
#[derive(Clone, Copy, Debug)]
pub struct MixinRef<'h>(&'h [Value]);

#[allow(missing_docs)]
impl MixinRef<'_> {
    pub fn name(self) -> Value {
        self.0[0]
    }
    pub fn methods(self) -> Value {
        self.0[1]
    }
    pub fn enclosing_mixin(self) -> Value {
        self.0[2]
    }
    pub fn slot_names(self) -> Value {
        self.0[3]
    }
    pub fn slot_count(self) -> u32 {
        small_of(self.0[MIXIN_SLOT_COUNT]) as u32
    }
    pub fn class_mixin(self) -> Value {
        self.0[5]
    }
    pub fn library(self) -> Value {
        self.0[6]
    }
}

/// A class or metaclass, read.
#[derive(Clone, Copy, Debug)]
pub struct BehaviorRef<'h>(&'h [Value]);

#[allow(missing_docs)]
impl BehaviorRef<'_> {
    pub fn mixin(self) -> Value {
        self.0[0]
    }
    pub fn superclass(self) -> Value {
        self.0[1]
    }
    pub fn enclosing_object(self) -> Value {
        self.0[2]
    }
    pub fn name(self) -> Value {
        self.0[3]
    }
    pub fn this_class(self) -> Value {
        self.0[4]
    }
    pub fn library(self) -> Value {
        self.0[5]
    }
}

/// A Closure object, read.
#[derive(Clone, Copy, Debug)]
pub struct ClosureRef<'h>(&'h [Value]);

#[allow(missing_docs)]
impl<'h> ClosureRef<'h> {
    pub fn defining(self) -> Value {
        self.0[0]
    }
    pub fn initial_ip(self) -> u32 {
        small_of(self.0[C_INITIAL_IP]) as u32
    }
    pub fn num_args(self) -> u32 {
        small_of(self.0[C_NUM_ARGS]) as u32
    }
    pub fn copied(self) -> &'h [Value] {
        &self.0[C_COPIED..]
    }
}

/// An activation handle, read.
#[derive(Clone, Copy, Debug)]
pub struct ActivationRef<'h>(&'h Heap, usize);

#[allow(missing_docs)]
impl<'h> ActivationRef<'h> {
    fn c(self) -> &'h [Value] {
        self.0.contents(self.1)
    }
    pub fn frame(self) -> Option<u64> {
        let f = small_of(self.c()[A_FRAME]);
        (f >= 0).then_some(f as u64)
    }
    pub fn method(self) -> Value {
        self.c()[A_METHOD]
    }
    pub fn receiver(self) -> Value {
        self.c()[A_RECEIVER]
    }
    pub fn closure(self) -> Value {
        self.c()[A_CLOSURE]
    }
    pub fn detached(self) -> Option<DetachedRef<'h>> {
        (self.c()[A_DETACHED] == small(1)).then_some(DetachedRef(self.0, self.1))
    }
}

/// A detached activation's own state, read.
#[derive(Clone, Copy, Debug)]
pub struct DetachedRef<'h>(&'h Heap, usize);

#[allow(missing_docs)]
impl<'h> DetachedRef<'h> {
    fn c(self) -> &'h [Value] {
        self.0.contents(self.1)
    }
    pub fn sender(self) -> Value {
        self.c()[A_SENDER]
    }
    pub fn bci(self) -> Value {
        self.c()[A_BCI]
    }
    /// The temps Array (or nil).
    pub fn temps_array(self) -> Value {
        self.c()[A_TEMPS]
    }
    pub fn temps(self) -> &'h [Value] {
        self.0.array_elements(self.temps_array()).unwrap_or(&[])
    }
}

/// A promise record, read.
#[derive(Clone, Copy, Debug)]
pub struct PromiseRef<'h>(&'h Heap, usize);

#[allow(missing_docs)]
impl<'h> PromiseRef<'h> {
    fn c(self) -> &'h [Value] {
        self.0.contents(self.1)
    }
    pub fn state(self) -> u8 {
        small_of(self.c()[P_STATE]) as u8
    }
    pub fn value(self) -> Value {
        self.c()[P_VALUE]
    }
    pub fn owner(self) -> Value {
        self.c()[2]
    }
    pub fn waiters(self) -> &'h [Value] {
        self.0.array_elements(self.c()[P_WAITERS]).unwrap_or(&[])
    }
    pub fn queue(self) -> &'h [Value] {
        self.0.array_elements(self.c()[P_QUEUE]).unwrap_or(&[])
    }
}
