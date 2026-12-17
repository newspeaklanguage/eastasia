// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! The compiler (design, section 7): V5 bytecode to machine code through
//! Cranelift, **over the interpreter's frames**.
//!
//! A compiled method runs in the frame the interpreter pushed for it, with
//! the interpreter's layout, on the VM's operand stack. Its code is
//! generated from the method's graph ([`crate::graph`]), in which the
//! frame's slots are values: between two instructions that may call out,
//! they live in registers. Before such an instruction the code writes to
//! the frame what the frame does not hold yet, and after it reads from the
//! frame what it goes on to use. So wherever it calls out, the machine
//! state is the interpreter's: a collection, a checkpoint, a population
//! query, the debugger and a replay see what they would see without the
//! compiler, and leaving compiled code (an uncommon case, a safepoint that
//! is due, a change to the program) is a return to the interpreter's loop,
//! which carries on at the frame's instruction.
//!
//! In registers: pushes, pops, stores to locals, literals, branches on
//! booleans, returns, the common sends of two SmallIntegers, behind tag
//! and overflow tests, and, where a send site has seen a lineage, what
//! the send ran if that needs no frame: the slot of an accessor is read
//! or written, a native is done in line. On the frame: a send that ran an
//! ordinary method or a closure, whose frame is pushed, exactly the
//! interpreter's, and whose code is called, which pops the frame when it
//! returns ([`RETURNED`]); and every other instruction, which calls [`Step`], the
//! runtime's one helper, which runs that instruction as the interpreter
//! would and then runs compiled callees natively. The helper answers
//! whether the compiled code may go on at the instruction it expects; if
//! not, the code returns to its caller at once and touches nothing more,
//! and so does its caller.
//!
//! While compiled code runs, [`Regs`] says which frame is on top; the
//! helper takes the VM's frame count from it, and the stack's length from
//! its arguments.
//!
//! The entries are the first instruction of each block of the graph and
//! every instruction that happens on the frame, so the interpreter's loop
//! can enter a compiled method where a frame is after a callee returns,
//! at the head of a loop that became hot, after a safepoint. A frame at
//! another instruction (a push between two of those) goes on interpreted
//! to the next.
//!
//! Nothing compiled refers to the heap: literals are read through the
//! frame, and nil, true and false through [`Regs`], which the runtime
//! refreshes after anything that can move objects.

use std::rc::Rc;

use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types::I64;
use cranelift_codegen::ir::{self, AbiParam, InstBuilder, MemFlagsData, Signature, UserFuncName};
use cranelift_codegen::isa::{CallConv, OwnedTargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::{Context, ir::Function};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Switch, Variable};
use eurasia_core::bytecode::{instruction_length, op};

use crate::graph::{Answer, Block, Edge, End, Graph, Op, State, Turn, Value};

/// What compiled code reads from the VM, at a fixed address for the VM's
/// life. The runtime fills it before compiled code runs and after every
/// call out ([`crate::interpreter::Vm`]'s `jit_publish`).
#[repr(C)]
pub struct Regs {
    /// The operand stack's first word.
    pub stack: *mut u64,
    /// The top frame.
    pub frame: *mut u8,
    /// nil, true and false.
    pub nil: u64,
    /// See `nil`.
    pub truth: u64,
    /// See `nil`.
    pub falsity: u64,
    /// The VM, for the helper.
    pub vm: *mut u8,
    /// The end of the operand stack's memory.
    pub stack_limit: *mut u64,
    /// Where no further frame may start: the end of the frames' memory, or
    /// the deepest frame stack the VM allows.
    pub frames_limit: *mut u8,
    /// The compiled methods, by the index of their code ([`Target`]).
    pub targets: *mut Target,
    /// The VM's next frame serial number.
    pub serial: *mut u64,
    /// How many more compiled activations may nest on the machine's stack.
    pub room: u64,
    /// After a return in line: the operand stack's length.
    pub sp: u64,
    /// Where compiled code allocates: the address of the next young
    /// object, and the end of the room for them. Both 0 when there is
    /// none.
    pub alloc: *mut u64,
    /// See `alloc`.
    pub alloc_limit: *mut u64,
    /// How many objects compiled code may still allocate before something
    /// falls due at the allocation clock (a collection, a checkpoint).
    pub allowance: u64,
    /// The first header word of a fresh activation, closure and Array; 0
    /// while one cannot be made in line.
    pub activation_header: u64,
    /// See `activation_header`.
    pub closure_header: u64,
    /// See `activation_header`.
    pub array_header: u64,
    /// The Array class.
    pub array_class: u64,
    /// The classes whose instances `basicNew` makes in line ([`New`]),
    /// [`NEWS`] of them, found by [`news_index`].
    pub news: *const New,
    /// The first frame.
    pub frames: *mut u8,
    /// The methods a non-local return does not pass in line: that of
    /// `ensure:`, and the two it cannot pass at all (nil where there is
    /// none).
    pub ensure: u64,
    /// See `ensure`.
    pub simulation_root: u64,
    /// See `ensure`.
    pub callback_dispatch: u64,
    /// The class table: the class of id `k` is word `k - 1`.
    pub classes: *const u64,
    /// What megamorphic sites have run ([`Mega`]), [`MEGAS`] entries,
    /// found by [`mega_index`].
    pub megas: *const Mega,
    /// The first header word of a fresh String; 0 while one cannot be
    /// made in line.
    pub string_header: u64,
    /// The first header word of a fresh Float; 0 while one cannot be
    /// made in line.
    pub float_header: u64,
    /// How many of the allocations counted in `allowance` made no object
    /// (a Float kept as a number), less the objects made that were not
    /// counted (such a Float, made after all): the runtime takes the
    /// difference when it takes the window.
    pub elided: i64,
}

/// What a megamorphic send site ran for receivers of one lineage, in the
/// table compiled code looks it up in. Nothing in it is a reference.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Mega {
    /// The site's number, shifted left 32, and the lineage; 0 for none.
    pub key: u64,
    /// What the send does: [`MEGA_CALL`], [`MEGA_GET`], [`MEGA_SET`] or
    /// [`MEGA_ITSELF`]; above its low byte, the method's locals.
    pub kind: u64,
    /// The index of the method's code, or the accessor's slot.
    pub a: u64,
    /// 0 for a send that runs with the receiver. For one that runs with
    /// the object enclosing it one level out ([`Path`]): [`MEGA_OUT`],
    /// the hops shifted left 32, and that object's lineage.
    pub path: u64,
}

impl Mega {
    /// No entry.
    pub const NONE: Mega = Mega {
        key: 0,
        kind: 0,
        a: 0,
        path: 0,
    };
}

/// The size of the table of [`Mega`]s, a power of two.
pub const MEGAS: usize = 8192;
/// An ordinary method: its frame is pushed and its code called.
pub const MEGA_CALL: u64 = 1;
/// A getter.
pub const MEGA_GET: u64 = 2;
/// A setter.
pub const MEGA_SET: u64 = 3;
/// A method that answers its receiver.
pub const MEGA_ITSELF: u64 = 4;
/// See [`Mega::path`].
pub const MEGA_OUT: u64 = 1 << 63;

/// What spreads the sites over the table.
const fn mega_spread(site: u32) -> u32 {
    site.wrapping_mul(0x9E37_79B1)
}

/// Where the table of [`Mega`]s has the entry of a site and a lineage.
pub const fn mega_index(site: u32, lineage: u32) -> usize {
    lineage.wrapping_add(mega_spread(site)) as usize & (MEGAS - 1)
}

/// The key of that entry.
pub const fn mega_key(site: u32, lineage: u32) -> u64 {
    (site as u64) << 32 | lineage as u64
}

/// A class of which `basicNew` makes a plain object, in the table compiled
/// code looks it up in.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct New {
    /// The class; 0 for none.
    pub class: u64,
    /// The first header word of a fresh instance.
    pub header: u64,
    /// Its slots.
    pub slots: u64,
}

impl New {
    /// No class.
    pub const NONE: New = New {
        class: 0,
        header: 0,
        slots: 0,
    };
}

/// The size of the table of [`New`]s.
pub const NEWS: usize = 256;

/// The most slots of a class in the table.
pub const MAX_NEW_SLOTS: usize = 64;

/// The most elements of an Array that `new:` makes in line.
pub const MAX_NEW_ELEMENTS: i64 = 1024;

/// Where the class with reference bits `class` is in the table.
pub fn news_index(class: u64) -> usize {
    (class >> 4) as usize % NEWS
}

/// What a send in line needs of the method it runs, kept by the runtime
/// for each compiled method: `code` is 0 while there is none.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Target {
    /// The method's compiled code ([`Entry`]), or 0.
    pub code: usize,
    /// The method, its literals and its mixin, for the frame.
    pub method: u64,
    /// See `method`.
    pub literals: u64,
    /// See `method`.
    pub mixin: u64,
    /// The stack the method needs above its first local, in words.
    pub need: u64,
}

impl Target {
    /// No compiled code.
    pub const NONE: Target = Target {
        code: 0,
        method: 0,
        literals: 0,
        mixin: 0,
        need: 0,
    };
}

/// What a compiled function answers when asked to start at an instruction
/// that is not one of its entries: it did nothing.
pub const NO_SUCH_ENTRY: u64 = 3;

/// What a compiled function answers when its frame returned in line: the
/// frame is popped, its result is where its receiver was, and [`Regs`]'s
/// `frame` and `sp` say so. Any other answer: the VM's own state is right.
pub const RETURNED: u64 = 2;

/// What [`Invoke`] answers when it did not call: the method's code is
/// gone, or there is no room for its frame, its operands or one more
/// level of the machine's stack. Nothing is done.
pub const NOT_CALLED: u64 = 5;

/// What compiled code answers after a non-local return in line: the
/// frames down to the home method's are popped and the result is where
/// that method's receiver was, as after [`RETURNED`], but the frames
/// popped are several. Compiled code whose frame is gone passes it on.
pub const UNWOUND: u64 = 4;

const REGS_STACK: i32 = 0;
const REGS_FRAME: i32 = 8;
const REGS_NIL: i32 = 16;
const REGS_TRUE: i32 = 24;
const REGS_FALSE: i32 = 32;
const REGS_STACK_LIMIT: i32 = 48;
const REGS_FRAMES_LIMIT: i32 = 56;
const REGS_TARGETS: i32 = 64;
const REGS_SERIAL: i32 = 72;
const REGS_ROOM: i32 = 80;
const REGS_SP: i32 = 88;
const REGS_ALLOC: i32 = 96;
const REGS_ALLOC_LIMIT: i32 = 104;
const REGS_ALLOWANCE: i32 = 112;
const REGS_ACTIVATION_HEADER: i32 = 120;
const REGS_CLOSURE_HEADER: i32 = 128;
const REGS_ARRAY_HEADER: i32 = 136;
const REGS_ARRAY_CLASS: i32 = 144;
const REGS_NEWS: i32 = 152;
const REGS_FRAMES: i32 = 160;
const REGS_ENSURE: i32 = 168;
const REGS_SIMULATION_ROOT: i32 = 176;
const REGS_CALLBACK_DISPATCH: i32 = 184;
const REGS_CLASSES: i32 = 192;
const REGS_MEGAS: i32 = 200;
const REGS_STRING_HEADER: i32 = 208;
const REGS_FLOAT_HEADER: i32 = 216;
const REGS_ELIDED: i32 = 224;

/// The longest String, in bytes, that compiled code makes by itself.
pub const MAX_NEW_BYTES: i64 = 1024;

/// What compiled code calls for the sine of the Float whose bits are
/// `x`, as bits: the runtime's own function. The other parameters are not
/// used.
extern "C" fn sine(x: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    libm::sin(f64::from_bits(x)).to_bits()
}

/// As [`sine`], the cosine.
extern "C" fn cosine(x: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    libm::cos(f64::from_bits(x)).to_bits()
}

/// What compiled code calls for whether the `n` bytes at `a` and at `b`
/// are the same: 1 or 0. The other parameters are not used.
extern "C" fn same_bytes(a: *const u8, b: *const u8, n: u64, _: u64, _: u64) -> u64 {
    // SAFETY: `a` and `b` are the bytes of two Strings of `n` bytes.
    unsafe {
        let n = n as usize;
        u64::from(core::slice::from_raw_parts(a, n) == core::slice::from_raw_parts(b, n))
    }
}

/// What compiled code calls to fill a fresh String of `la + lb` bytes at
/// `to` with the `la` bytes at `a` and then the `lb` bytes at `b`; the
/// rest of its last word is zero, as in every String.
extern "C" fn join(to: *mut u8, a: *const u8, la: u64, b: *const u8, lb: u64) -> u64 {
    let (la, lb) = (la as usize, lb as usize);
    let total = la + lb;
    // SAFETY: the compiled code allocated the words that hold `total`
    // bytes at `to`, and `a` and `b` are the bytes of two Strings of
    // these sizes, which the fresh one is not.
    unsafe {
        core::ptr::copy_nonoverlapping(a, to, la);
        core::ptr::copy_nonoverlapping(b, to.add(la), lb);
        core::ptr::write_bytes(to.add(total), 0, total.next_multiple_of(8) - total);
    }
    0
}
const MEGA_SIZE_SHIFT: i64 = 5;
const MEGA_KEY: i32 = 0;
const MEGA_KIND: i32 = 8;
const MEGA_A: i32 = 16;
const MEGA_PATH: i32 = 24;
const NEW_SIZE: i64 = 24;
const NEW_CLASS: i32 = 0;
const NEW_HEADER: i32 = 8;
const NEW_SLOTS: i32 = 16;

const TARGET_SIZE: i64 = 40;
const TARGET_CODE: i64 = 0;
const TARGET_METHOD: i64 = 8;
const TARGET_LITERALS: i64 = 16;
const TARGET_MIXIN: i64 = 24;
const TARGET_NEED: i64 = 32;

const _: () = {
    use core::mem::{offset_of, size_of};
    assert!(offset_of!(Regs, stack) == REGS_STACK as usize);
    assert!(offset_of!(Regs, frame) == REGS_FRAME as usize);
    assert!(offset_of!(Regs, nil) == REGS_NIL as usize);
    assert!(offset_of!(Regs, truth) == REGS_TRUE as usize);
    assert!(offset_of!(Regs, falsity) == REGS_FALSE as usize);
    assert!(offset_of!(Regs, stack_limit) == REGS_STACK_LIMIT as usize);
    assert!(offset_of!(Regs, frames_limit) == REGS_FRAMES_LIMIT as usize);
    assert!(offset_of!(Regs, targets) == REGS_TARGETS as usize);
    assert!(offset_of!(Regs, serial) == REGS_SERIAL as usize);
    assert!(offset_of!(Regs, room) == REGS_ROOM as usize);
    assert!(offset_of!(Regs, sp) == REGS_SP as usize);
    assert!(offset_of!(Regs, alloc) == REGS_ALLOC as usize);
    assert!(offset_of!(Regs, alloc_limit) == REGS_ALLOC_LIMIT as usize);
    assert!(offset_of!(Regs, allowance) == REGS_ALLOWANCE as usize);
    assert!(offset_of!(Regs, activation_header) == REGS_ACTIVATION_HEADER as usize);
    assert!(offset_of!(Regs, closure_header) == REGS_CLOSURE_HEADER as usize);
    assert!(offset_of!(Regs, array_header) == REGS_ARRAY_HEADER as usize);
    assert!(offset_of!(Regs, array_class) == REGS_ARRAY_CLASS as usize);
    assert!(offset_of!(Regs, news) == REGS_NEWS as usize);
    assert!(offset_of!(Regs, frames) == REGS_FRAMES as usize);
    assert!(offset_of!(Regs, ensure) == REGS_ENSURE as usize);
    assert!(offset_of!(Regs, simulation_root) == REGS_SIMULATION_ROOT as usize);
    assert!(offset_of!(Regs, callback_dispatch) == REGS_CALLBACK_DISPATCH as usize);
    assert!(offset_of!(Regs, classes) == REGS_CLASSES as usize);
    assert!(offset_of!(Regs, megas) == REGS_MEGAS as usize);
    assert!(offset_of!(Regs, string_header) == REGS_STRING_HEADER as usize);
    assert!(offset_of!(Regs, float_header) == REGS_FLOAT_HEADER as usize);
    assert!(offset_of!(Regs, elided) == REGS_ELIDED as usize);
    assert!(size_of::<Mega>() == 1 << MEGA_SIZE_SHIFT);
    assert!(offset_of!(Mega, key) == MEGA_KEY as usize);
    assert!(offset_of!(Mega, kind) == MEGA_KIND as usize);
    assert!(offset_of!(Mega, a) == MEGA_A as usize);
    assert!(offset_of!(Mega, path) == MEGA_PATH as usize);
    assert!(size_of::<New>() == NEW_SIZE as usize);
    assert!(offset_of!(New, class) == NEW_CLASS as usize);
    assert!(offset_of!(New, header) == NEW_HEADER as usize);
    assert!(offset_of!(New, slots) == NEW_SLOTS as usize);
    assert!(NEWS.is_power_of_two());
    assert!(size_of::<Target>() == TARGET_SIZE as usize);
    assert!(offset_of!(Target, code) == TARGET_CODE as usize);
    assert!(offset_of!(Target, method) == TARGET_METHOD as usize);
    assert!(offset_of!(Target, literals) == TARGET_LITERALS as usize);
    assert!(offset_of!(Target, mixin) == TARGET_MIXIN as usize);
    assert!(offset_of!(Target, need) == TARGET_NEED as usize);
};

/// The most locals a method may have for a send to it to be in line (they
/// are filled with nil one by one).
pub const MAX_INLINE_LOCALS: usize = 16;

/// The helper compiled code calls: `(regs, ip, depth, next) -> status`.
/// It sets the top frame's instruction to `ip` and the stack's length to
/// the frame's locals plus `depth`, runs that instruction as the
/// interpreter would, runs what it called while that is compiled, and
/// answers 0 if the frame is on top again at instruction `next` with
/// nothing pending; anything else means: return.
pub type Step = extern "C" fn(*mut Regs, u64, u64, u64) -> u64;

/// What an inlined method calls to leave for its instruction `ip`, which
/// the stack already holds: `(regs, ip, depths, code, frames, written)`.
/// The runtime pushes the method's frame and those of the methods it is
/// inlined in ([`push_inlined`]: `frames` is where their [`Pushed`] are,
/// outermost first, and `written` holds how many they are above its 32
/// low bits, which say which of them are written already), and runs the
/// instruction as the helper does, with the operand depth in the low 32
/// bits of `depths`. `code` is the index of the unit's code, which the
/// runtime counts this against; above its 32 bits, 0 if the code does not
/// go on, else one more than the instruction it goes on at if the helper
/// lets it. Then the runtime takes the frames off again
/// ([`pop_inlined`]) and answers 0; if they cannot be taken off, it runs
/// the instruction gone on at too (the operand depth there is above the
/// 32 low bits of `depths`), and the code leaves.
pub type Trap = extern "C" fn(*mut Regs, u64, u64, u64, u64, u64) -> u64;

/// The frame of an inlined method, or of a closure's body, as the
/// interpreter would have pushed it: what does not depend on the run.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Pushed {
    /// Where the frame below goes on: after the send.
    pub next: u64,
    /// The slot of the frame compiled that holds its receiver (for a
    /// closure's body, the closure), and the slot that is its first
    /// local.
    pub bp: u64,
    /// See `bp`.
    pub base: u64,
    /// How many arguments it has.
    pub args: u64,
    /// One more than the index of the code of its method, whose entry in
    /// the table of targets has the method; or 0 if its method is the
    /// frame compiled's (a closure of that frame's making).
    pub code: u64,
    /// The slot that holds its method's receiver, where `code` is not 0.
    pub receiver: u64,
    /// Whether it is a closure's body.
    pub closure: u64,
    /// Whether its code must still be there for the frame to be taken
    /// off again ([`Pushed::CODE`]), and whether it must have no
    /// activation ([`Pushed::FREE`]).
    pub checks: u64,
}

impl Pushed {
    /// See [`Pushed::checks`].
    pub const CODE: u64 = 1;
    /// See [`Pushed::checks`].
    pub const FREE: u64 = 2;
}

/// Writes the frames `chain` above the top frame, as the interpreter
/// would have pushed them at their sends: each at the instruction after
/// the send of the next, the last at `ip`, which becomes the top frame.
/// Bit `k` of `written` says frame `k` is written already, but for where
/// it goes on. Their serial numbers are in place.
///
/// # Safety
///
/// `regs` is what compiled code runs with: its top frame is the frame
/// compiled, with room above it for the chain, and the stack holds what
/// the chain's slots say.
pub unsafe fn push_inlined(
    regs: *mut Regs,
    fl: &FrameLayout,
    chain: &[Pushed],
    written: u64,
    ip: u64,
) {
    // SAFETY: the caller's condition.
    unsafe {
        let frame = (*regs).frame;
        let at = |frame: *mut u8, offset: i32| frame.offset(offset as isize);
        let lp = at(frame, fl.lp).cast::<u64>().read();
        let slot = |k: u64| (*regs).stack.add((lp + k) as usize).read();
        let mut below = frame;
        for (k, p) in chain.iter().enumerate() {
            let callee = at(below, fl.size);
            at(below, fl.ip).cast::<u64>().write(p.next);
            if written >> k & 1 == 0 {
                let (method, literals, mixin, receiver, site_code) = if p.code != 0 {
                    let t = &*(*regs).targets.add(p.code as usize - 1);
                    (
                        t.method,
                        t.literals,
                        t.mixin,
                        slot(p.receiver),
                        p.code as u32,
                    )
                } else {
                    (
                        at(frame, fl.method).cast::<u64>().read(),
                        at(frame, fl.literals).cast::<u64>().read(),
                        at(frame, fl.mixin).cast::<u64>().read(),
                        at(frame, fl.receiver).cast::<u64>().read(),
                        at(frame, fl.site_code).cast::<u32>().read(),
                    )
                };
                let closure = if p.closure != 0 { slot(p.bp) } else { 0 };
                for (v, offset) in [
                    (method, fl.method),
                    (literals, fl.literals),
                    (mixin, fl.mixin),
                    (receiver, fl.receiver),
                    (0, fl.activation),
                    (closure, fl.closure),
                    (lp + p.bp, fl.bp),
                    (p.args, fl.arg_count),
                    (lp + p.base, fl.lp),
                ] {
                    at(callee, offset).cast::<u64>().write(v);
                }
                at(callee, fl.code).cast::<u32>().write(0);
                at(callee, fl.site_code).cast::<u32>().write(site_code);
            }
            below = callee;
        }
        at(below, fl.ip).cast::<u64>().write(ip);
        (*regs).frame = below;
    }
}

/// Takes the frames `chain` off again, the last of which is the top
/// frame, unless the code of one is gone or something took hold of one:
/// answers whether it did.
///
/// # Safety
///
/// As [`push_inlined`], the frames pushed.
pub unsafe fn pop_inlined(regs: *mut Regs, fl: &FrameLayout, chain: &[Pushed]) -> bool {
    // SAFETY: the caller's condition.
    unsafe {
        let top = (*regs).frame;
        for (k, p) in chain.iter().rev().enumerate() {
            if p.checks & Pushed::CODE != 0 && (*(*regs).targets.add(p.code as usize - 1)).code == 0
            {
                return false;
            }
            let frame = top.offset(-(k as isize) * fl.size as isize);
            if p.checks & Pushed::FREE != 0
                && frame.offset(fl.activation as isize).cast::<u64>().read() != 0
            {
                return false;
            }
        }
        (*regs).frame = top.offset(-(chain.len() as isize) * fl.size as isize);
        true
    }
}

/// What compiled code calls when code it called did not return in line:
/// `(regs, its frame's serial number, the instruction after the send, the
/// operands there, the code's epoch) -> status`, 0 if it may go on there
/// all the same (a non-local return came down to this frame, say).
pub type Resume = extern "C" fn(*mut Regs, u64, u64, u64, u64) -> u64;

/// What compiled code calls when `basicNew` meets a class that is not in
/// the table of [`New`]s: `(regs, the class)`. The runtime enters the
/// class if its instances can be made in line; it changes nothing else,
/// and the send then goes to the helper as usual.
pub type Learn = extern "C" fn(*mut Regs, u64) -> u64;

/// What compiled code calls to make the Float of a number it kept
/// unboxed, where it cannot make it itself: `(regs, the number's bits)`.
/// Answers the Float. The allocation was counted when the number was
/// computed: this one is not counted, and nothing is collected.
pub type MakeFloat = extern "C" fn(*mut Regs, u64) -> u64;

/// What compiled code calls to make a closure it counted and did not
/// make ([`Graph::lazy`]), where it leaves with one: `(regs, the frame
/// whose activation makes it, its shape, where the values it holds
/// are)`. The shape: the instruction its body starts at, above it its
/// argument count (bit 32) and how many values it holds (bit 40); or 0,
/// for no closure. The frame gets its activation first if it has none.
/// Answers the closure (the activation, for no closure). Nothing is
/// counted, and nothing is collected.
pub type MakeClosure = extern "C" fn(*mut Regs, *mut u8, u64, *const u64) -> u64;

/// A compiled function: `(regs, entry instruction)`.
pub type Entry = extern "C" fn(*mut Regs, u64) -> u64;

/// What compiled code calls for a send in line to a compiled method:
/// `(regs, the method's target, the receiver, the frame, its first
/// slot, the index of the method's code and one, the send's shape)`.
/// The shape: the operand depth, above it the arguments (bit 16), the
/// method's locals (bit 24), whether the receiver is on the stack (bit
/// 31), and where the frame goes on (bit 32). Answers [`NOT_CALLED`], or
/// what the method's code answered, its frame pushed as the interpreter
/// would have pushed it ([`invoke`]).
pub type Invoke = extern "C" fn(*mut Regs, *const Target, u64, *mut u8, *mut u64, u32, u64) -> u64;

/// [`Invoke`], for a runtime whose frames are laid out as `fl` says.
///
/// # Safety
///
/// `regs` is what compiled code runs with; `frame` is the frame the send
/// is in and `base` its first slot, the stack holding the send's
/// operands; `target` is an entry of the table of targets.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn invoke(
    regs: *mut Regs,
    fl: &FrameLayout,
    target: *const Target,
    key: u64,
    frame: *mut u8,
    base: *mut u64,
    site_code: u32,
    shape: u64,
) -> u64 {
    // SAFETY: the caller's condition.
    unsafe {
        let (r, t) = (&mut *regs, &*target);
        let (d, n) = ((shape & 0xffff) as usize, (shape >> 16 & 0xff) as usize);
        let (count, present) = ((shape >> 24 & 0x7f) as usize, (shape >> 31 & 1) as usize);
        let field = |frame: *mut u8, offset: i32| frame.offset(offset as isize);
        let callee = field(frame, fl.size);
        let locals = base.add(d + 1 - present);
        if t.code == 0
            || callee >= r.frames_limit
            || r.room == 0
            || locals.add(t.need as usize) > r.stack_limit
        {
            return NOT_CALLED;
        }
        // From here the send happens. A receiver that is not on the
        // stack goes below the arguments.
        if present == 0 {
            for i in (d - n..d).rev() {
                base.add(i + 1).write(base.add(i).read());
            }
            base.add(d - n).write(key);
        }
        field(frame, fl.ip).cast::<u64>().write(shape >> 32);
        for i in 0..count {
            locals.add(i).write(r.nil);
        }
        let serial = r.serial.read();
        r.serial.write(serial + 1);
        let lp = field(frame, fl.lp).cast::<u64>().read();
        for (v, offset) in [
            (serial, fl.serial),
            (t.method, fl.method),
            (t.literals, fl.literals),
            (t.mixin, fl.mixin),
            (key, fl.receiver),
            (0, fl.activation),
            (0, fl.closure),
            (lp + (d - n - present) as u64, fl.bp),
            (n as u64, fl.arg_count),
            (lp + (d + 1 - present) as u64, fl.lp),
            (0, fl.ip),
        ] {
            field(callee, offset).cast::<u64>().write(v);
        }
        field(callee, fl.code).cast::<u32>().write(0);
        field(callee, fl.site_code).cast::<u32>().write(site_code);
        r.frame = callee;
        let room = r.room;
        r.room = room - 1;
        // SAFETY: a target's code is an `Entry`.
        let code = core::mem::transmute::<usize, Entry>(t.code);
        let status = code(regs, 0);
        (*regs).room = room;
        status
    }
}

/// Where a frame's fields are, for compiled code.
#[derive(Clone, Copy, Debug)]
pub struct FrameLayout {
    /// Offset of the receiver.
    pub receiver: i32,
    /// Offset of the literals.
    pub literals: i32,
    /// Offset of the mixin.
    pub mixin: i32,
    /// Offset of the index of the message receiver.
    pub bp: i32,
    /// Offset of the argument count.
    pub arg_count: i32,
    /// Offset of the index of the first local.
    pub lp: i32,
    /// Offsets of the rest, for a send or a return in line.
    pub serial: i32,
    /// See `serial`.
    pub method: i32,
    /// See `serial`.
    pub activation: i32,
    /// See `serial`.
    pub closure: i32,
    /// See `serial`.
    pub code: i32,
    /// See `serial`.
    pub site_code: i32,
    /// See `serial`.
    pub ip: i32,
    /// A frame's size.
    pub size: i32,
}

/// What a send does for receivers of one lineage, in line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// A getter: the slot is read.
    Get(usize),
    /// A setter: the slot is written.
    Set(usize),
    /// A method that answers its receiver.
    Itself,
    /// [`Action::Itself`], for a Float: the answer is known to be one.
    FloatItself,
    /// An ordinary method: its frame is pushed and its code called.
    Call {
        /// The index of the method's code.
        code: usize,
        /// The method's locals.
        locals: usize,
    },
    /// The natives `at:`, `at:put:` and `size` of an Array.
    At,
    /// See `At`.
    AtPut,
    /// See `At`.
    Size,
    /// The native `==`.
    Identical,
    /// The natives `value`, `value:` and so on of a closure: its frame is
    /// pushed and the code of its method called at the closure's body.
    Value,
    /// The natives `bitAnd:`, `bitOr:` and `bitXor:` of a SmallInteger
    /// with another.
    BitAnd,
    /// See `BitAnd`.
    BitOr,
    /// See `BitAnd`.
    BitXor,
    /// The native `basicNew` of a class in the table of [`New`]s.
    New,
    /// The native `new:` of the Array class.
    NewArray,
    /// The natives `quo:` and `rem:` of a SmallInteger with another:
    /// division that rounds toward zero, and what it leaves.
    Quo,
    /// See `Quo`.
    Rem,
    /// A comparison native of a Float with a Float or a SmallInteger.
    Compare(Comparison),
    /// The native `,` of a String with another: a fresh String.
    Concatenate,
    /// The native `numArgs` of a closure.
    NumArgs,
    /// The native `valueWithArguments:` of a closure with an Array of as
    /// many elements as it takes arguments: as `Value`, the elements
    /// pushed as the arguments.
    ValueWithArguments,
    /// An arithmetic native of a Float with a Float or a SmallInteger: a
    /// fresh Float.
    Float(Arithmetic),
    /// The native `asFloat` of a SmallInteger: a fresh Float.
    AsFloat,
    /// The native `+`, `-` or `*` of a SmallInteger with a Float, where
    /// the kernel's are as they were made: the native sends the Float
    /// `addFromInteger:` and the like, which answers the SmallInteger
    /// `asFloat`, then that with the Float. Two fresh Floats, as there,
    /// and a frame's serial number taken.
    SmallFloat(Arithmetic),
    /// A comparison native of a SmallInteger with another, at a send
    /// that is not one of the instructions for arithmetic (a send to
    /// the frame's receiver, in a method of the kernel's).
    SmallCompare(Comparison),
    /// The native `sqrt` of a Float: a fresh Float.
    Sqrt,
    /// The native `=` of a String with another String.
    StringEquals,
    /// The native `asInteger` of a Float whose whole part is a
    /// SmallInteger.
    Truncate,
    /// The native `sin` of a Float: a fresh Float.
    Sine,
    /// The native `cos` of a Float: a fresh Float.
    Cosine,
    /// The native `copyFrom:to:` of an instance of String itself: a fresh
    /// String.
    CopyString,
}

impl Action {
    /// Whether the action happens on the frame: it pushes a frame and
    /// calls code. The others answer from the send's operands.
    pub fn on_frame(self) -> bool {
        matches!(
            self,
            Action::Call { .. } | Action::Value | Action::ValueWithArguments
        )
    }
}

/// The operations of [`Action::Float`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arithmetic {
    /// `+`.
    Add,
    /// `-`.
    Subtract,
    /// `*`.
    Multiply,
    /// `/`.
    Divide,
}

/// The comparisons of [`Action::Compare`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Comparison {
    /// `<`.
    Less,
    /// `>`.
    Greater,
    /// `<=`.
    LessEqual,
    /// `>=`.
    GreaterEqual,
    /// `=`.
    Equal,
}

/// The way from a frame's receiver to the enclosing object a send runs
/// with: `n` levels out. At each level, from the class of the object so
/// far, `hops` superclasses up, the class's enclosing object is the next
/// object, which must have the lineage given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Path {
    /// The levels.
    pub n: usize,
    /// See [`Path`].
    pub hops: [u8; 4],
    /// See [`Path`].
    pub lineages: [u32; 4],
}

/// One lineage a send site has seen, and what the send does for it.
#[derive(Clone, Copy, Debug)]
pub struct Case {
    /// The receiver's lineage; [`SMALL`] for a SmallInteger.
    pub lineage: u32,
    /// For a send that runs with an object enclosing the frame's
    /// receiver: the way there.
    pub path: Option<Path>,
    /// What the send does.
    pub action: Action,
}

/// The lineage of a [`Case`] for SmallIntegers (no object has it).
pub const SMALL: u32 = 0;

/// A send site compiled from its feedback: the code tests the receiver's
/// lineage against each case and does what the case says; any other
/// receiver, and anything a case does not cover, is the helper's.
#[derive(Clone, Debug)]
pub struct Site {
    /// The instruction.
    pub ip: usize,
    /// The send's arguments.
    pub args: usize,
    /// Whether the receiver is on the stack; else it is the frame's.
    pub ordinary: bool,
    /// The cases.
    pub cases: Vec<Case>,
    /// For a site that has seen more lineages than it has cases: its
    /// number in the table of [`Mega`]s, where the code looks up a
    /// receiver no case is for. Else 0.
    pub mega: u32,
}

/// What compiled code knows of objects in memory, from a reference.
#[derive(Clone, Copy, Debug)]
pub struct ObjectLayout {
    /// Offset of the first header word.
    pub header: i32,
    /// Offset of the second, whose low 32 bits are the size.
    pub size: i32,
    /// Offset of a regular object's first slot.
    pub slots: i32,
    /// In the first header word: the bits that are zero for a regular
    /// object that may be written, the bits that are zero for a regular
    /// object, and where the lineage is.
    pub writable_mask: u64,
    /// See `writable_mask`.
    pub regular_mask: u64,
    /// See `writable_mask`.
    pub lineage_shift: u32,
    /// The write barrier: an object at address `o` is in the chunk
    /// `o & !(chunk - 1)`, whose card bytes start `cards` bytes in, one
    /// for each `1 << card_shift` bytes.
    pub chunk: u64,
    /// See `chunk`.
    pub cards: i64,
    /// See `chunk`.
    pub card_shift: u32,
    /// In the first header word: the bits whose value is `array` for an
    /// Array that may be written, and those whose value is `array` for an
    /// Array. Its elements are where a regular object's slots are, and
    /// its size is their number.
    pub array_writable_mask: u64,
    /// See `array_writable_mask`.
    pub array_mask: u64,
    /// See `array_writable_mask`.
    pub array: u64,
    /// The low bits of the first header word that say what an object is,
    /// and their values for a closure, an activation and a method.
    pub code_mask: u64,
    /// See `code_mask`.
    pub closure: u64,
    /// See `code_mask`.
    pub activation: u64,
    /// See `code_mask`.
    pub method: u64,
    /// See `code_mask`: a Float, whose value is where slots start.
    pub float: u64,
    /// See `code_mask`: a ByteArray and a String, whose bytes are where
    /// slots start and whose size is their number. With an Array's, the
    /// three values are consecutive.
    pub bytes: u64,
    /// See `bytes`.
    pub string: u64,
    /// The words of a closure, counted from where slots start: the
    /// activation that made it, where its body starts and how many
    /// arguments it takes (SmallIntegers), and the first value it copied.
    pub closure_defining: usize,
    /// See `closure_defining`.
    pub closure_initial_ip: usize,
    /// See `closure_defining`.
    pub closure_num_args: usize,
    /// See `closure_defining`.
    pub closure_copied: usize,
    /// The words of an activation: its frame's serial number (a
    /// SmallInteger, -1 once the frame is gone), its method and receiver.
    pub activation_frame: usize,
    /// See `activation_frame`.
    pub activation_method: usize,
    /// See `activation_frame`.
    pub activation_receiver: usize,
    /// The closure whose body the frame runs, or nil.
    pub activation_closure: usize,
    /// An activation's words.
    pub activation_words: usize,
    /// The word of a method that is the index of its code (a
    /// SmallInteger).
    pub method_code: usize,
    /// In a method's first header word: the bit that marks a method no
    /// non-local return passes.
    pub simulation_root: u64,
    /// In the first header word, where an object's class id is, and the
    /// bits of an id once it is shifted down.
    pub class_shift: u32,
    /// See `class_shift`.
    pub id_mask: u64,
    /// The words of a class that are its superclass and its enclosing
    /// object.
    pub behavior_superclass: usize,
    /// See `behavior_superclass`.
    pub behavior_enclosing: usize,
}

/// A method that may be inlined where a send of the unit calls it: one
/// short enough, whose own sites have feedback.
#[derive(Clone, Copy)]
pub struct Inline<'a> {
    /// The index of its code.
    pub code: usize,
    /// How many arguments it takes.
    pub args: usize,
    /// Its bytecode.
    pub bytes: &'a [u8],
    /// Its locals.
    pub local_count: usize,
    /// How many literals it has.
    pub literal_count: usize,
    /// Its send sites compiled from feedback, by instruction; none
    /// megamorphic.
    pub sites: &'a [Site],
}

/// What the compiler needs to know of a method besides its bytecode.
#[derive(Clone, Copy)]
pub struct Unit<'a> {
    /// The bytecode.
    pub bytes: &'a [u8],
    /// The method's locals: the operand depth at instruction 0.
    pub local_count: usize,
    /// How many literals it has.
    pub literal_count: usize,
    /// The arity of each common send, or `None` where the table has none.
    pub common_arity: [Option<usize>; 32],
    /// Whether common send `k` (0 to 13) on two SmallIntegers may be
    /// computed in line: SmallInteger's method for it is the native.
    pub small_fast: [bool; 14],
    /// From a literal array's reference to its first element.
    pub literal_base: i64,
    /// The frame's layout.
    pub frame: FrameLayout,
    /// The index of the method's code.
    pub index: usize,
    /// The methods that may be inlined.
    pub inlines: &'a [Inline<'a>],
    /// What an inlined method calls for the helper ([`Trap`]).
    pub trap: Trap,
    /// The helper.
    pub step: Step,
    /// See [`Resume`].
    pub resume: Resume,
    /// The runtime's [`Invoke`].
    pub invoke: Invoke,
    /// See [`Learn`].
    pub learn: Learn,
    /// See [`MakeFloat`].
    pub make_float: MakeFloat,
    /// See [`MakeClosure`].
    pub make_closure: MakeClosure,
    /// What the code calls when an arithmetic send compiled for Floats
    /// alone meets two SmallIntegers: `(regs, the code's index)`.
    pub not_float: MakeFloat,
    /// Whether an arithmetic send whose feedback has only Floats is
    /// compiled for Floats alone, its answer kept as a number, whatever
    /// its receiver is known to be.
    pub speculate: bool,
    /// What the runtime calls this generation of compiled code.
    pub epoch: u64,
    /// The send sites compiled from feedback, by instruction.
    pub sites: &'a [Site],
    /// The lineages of false and true.
    pub booleans: [u32; 2],
    /// Objects in memory.
    pub object: ObjectLayout,
}

impl<'a> Unit<'a> {
    /// The unit as it is for the method that may be inlined, `k`: its
    /// bytecode and sites.
    pub(crate) fn callee(&self, k: usize) -> Option<Unit<'a>> {
        let inline = self.inlines.get(k)?;
        Some(Unit {
            bytes: inline.bytes,
            local_count: inline.local_count,
            literal_count: inline.literal_count,
            sites: inline.sites,
            index: inline.code,
            ..*self
        })
    }
}

/// A compiled method.
pub struct Compiled {
    /// Its code.
    pub entry: Entry,
    /// For each instruction index, the operand depth there if it is an
    /// entry, else [`NO_ENTRY`].
    pub depth: Rc<[u16]>,
    /// The greatest operand depth, for the stack's capacity.
    pub max_depth: usize,
    /// The code's size in bytes.
    pub size: usize,
}

/// Not an entry.
pub const NO_ENTRY: u16 = u16::MAX;

/// How an instruction leaves.
pub(crate) enum Flow {
    /// To the next instruction.
    Next,
    /// To `target`.
    Jump(usize),
    /// To `target` or the next instruction.
    Branch(usize),
    /// Nowhere in this frame that the compiler follows.
    Leave,
    /// A closure: its body starts at the next instruction with `copied`
    /// operands, and the frame goes on after it.
    Closure { copied: usize, after: usize },
}

/// An instruction's effect on the operand depth, and where it goes.
pub(crate) fn effect(u: &Unit, ip: usize) -> Option<(usize, usize, Flow)> {
    let b = u.bytes;
    let opcode = b[ip];
    let len = instruction_length(opcode);
    if ip + len > b.len() {
        return None;
    }
    let next = ip + len;
    let b1 = if len > 1 { b[ip + 1] as usize } else { 0 };
    let b2 = if len > 2 { b[ip + 2] as usize } else { 0 };
    let wide = b1 | (b2 << 8);
    Some(match opcode {
        0..=15 => (0, 0, Flow::Jump(next.checked_sub((opcode & 15) as usize)?)),
        16..=31 => (0, 0, Flow::Jump(next + (opcode & 15) as usize)),
        32..=63 => (1, 0, Flow::Branch(next + (opcode & 15) as usize)),
        64..=79 => (((opcode >> 3) & 1) as usize + 1, 1, Flow::Next),
        80..=111 => (((opcode >> 3) & 1) as usize, 1, Flow::Next),
        112..=127 | 144..=156 | 160..=163 => (0, 1, Flow::Next),
        op::DUP => (1, 2, Flow::Next),
        128..=135 | op::POP => (1, 0, Flow::Next),
        136..=143 => (1, 1, Flow::Next),
        op::RETURN_NIL..=op::RETURN_SELF | 171..=174 => (0, 0, Flow::Leave),
        op::RETURN_TOP | 175 => (1, 0, Flow::Leave),
        176..=207 => (u.common_arity[(opcode - 176) as usize]? + 1, 1, Flow::Next),
        op::PUSH_NEW_ARRAY => (0, 1, Flow::Next),
        op::PUSH_NEW_ARRAY_WITH_ELEMENTS => (b1, 1, Flow::Next),
        op::PUSH_PARAMETER | op::PUSH_LOCAL | op::PUSH_ENCLOSING_OBJECT => (0, 1, Flow::Next),
        op::POP_INTO_LOCAL => (1, 0, Flow::Next),
        op::STORE_INTO_LOCAL => (1, 1, Flow::Next),
        op::EVENTUAL_SEND => ((b2 >> 4) + 1, 1, Flow::Next),
        op::BRANCH_BACK => (0, 0, Flow::Jump(next.checked_sub(wide)?)),
        op::BRANCH => (0, 0, Flow::Jump(next + wide)),
        op::BRANCH_IF_TRUE | op::BRANCH_IF_FALSE => (1, 0, Flow::Branch(next + wide)),
        op::PUSH_INDIRECT_LOCAL => (0, 1, Flow::Next),
        op::POP_INTO_INDIRECT_LOCAL => (1, 0, Flow::Next),
        op::STORE_INTO_INDIRECT_LOCAL => (1, 1, Flow::Next),
        op::PUSH_LITERAL | op::PUSH_INTEGER => (0, 1, Flow::Next),
        op::ORDINARY_SEND => ((b2 >> 4) + 1, 1, Flow::Next),
        op::SELF_SEND | op::SUPER_SEND | op::IMPLICIT_RECEIVER_SEND | op::OUTER_SEND => {
            (b2 >> 4, 1, Flow::Next)
        }
        op::PUSH_CLOSURE => {
            let copied = b1 >> 4;
            let length = b2 | ((b[ip + 3] as usize) << 8);
            (
                copied,
                1,
                Flow::Closure {
                    copied,
                    after: next + length,
                },
            )
        }
        _ => return None,
    })
}

/// The operand depth before each reachable instruction, or `None` if the
/// bytecode is not what the compiler takes: an instruction it does not
/// know, a depth that differs by path or goes below the locals, a jump
/// into the middle of an instruction or out of the code.
pub(crate) fn depths(u: &Unit) -> Option<Vec<u16>> {
    let n = u.bytes.len();
    let mut depth = vec![NO_ENTRY; n];
    let mut work = vec![(0usize, u.local_count)];
    while let Some((mut ip, mut d)) = work.pop() {
        loop {
            if ip >= n || d >= NO_ENTRY as usize {
                return None;
            }
            if depth[ip] != NO_ENTRY {
                if depth[ip] as usize != d {
                    return None;
                }
                break;
            }
            depth[ip] = d as u16;
            let (pops, pushes, flow) = effect(u, ip)?;
            let after = d.checked_sub(pops)? + pushes;
            let next = ip + instruction_length(u.bytes[ip]);
            match flow {
                Flow::Next => (ip, d) = (next, after),
                Flow::Jump(target) => (ip, d) = (target, after),
                Flow::Branch(target) => {
                    work.push((target, after));
                    (ip, d) = (next, after);
                }
                Flow::Leave => break,
                Flow::Closure { copied, after: a } => {
                    work.push((next, copied));
                    (ip, d) = (a, after);
                }
            }
        }
    }
    Some(depth)
}

/// A method that may be inlined, as a [`Job`] holds it ([`Inline`]).
pub struct Callee {
    /// The index of its code.
    pub code: usize,
    /// How many arguments it takes.
    pub args: usize,
    /// Its bytecode.
    pub bytes: Vec<u8>,
    /// Its locals.
    pub local_count: usize,
    /// How many literals it has.
    pub literal_count: usize,
    /// Its send sites.
    pub sites: Vec<Site>,
}

/// A method to compile, with all the compiler reads: nothing of it is in
/// the heap, so another thread may compile it while the program runs.
pub struct Job {
    /// The unit, but for its bytecode, sites and methods to inline.
    pub unit: Unit<'static>,
    /// The bytecode.
    pub bytes: Vec<u8>,
    /// The send sites.
    pub sites: Vec<Site>,
    /// The methods that may be inlined.
    pub callees: Vec<Callee>,
}

impl Job {
    fn generate(&self, generator: &mut Generator) -> Option<Generated> {
        let inlines: Vec<Inline> = self
            .callees
            .iter()
            .map(|c| Inline {
                code: c.code,
                args: c.args,
                bytes: &c.bytes,
                local_count: c.local_count,
                literal_count: c.literal_count,
                sites: &c.sites,
            })
            .collect();
        generator.generate(&Unit {
            bytes: &self.bytes,
            sites: &self.sites,
            inlines: &inlines,
            ..self.unit
        })
    }
}

/// A method's machine code, not yet where it can run.
pub struct Generated {
    code: Vec<u8>,
    /// What the code holds the addresses of.
    tables: Vec<Box<[Pushed]>>,
    /// For each instruction index, the operand depth there if it is an
    /// entry, else [`NO_ENTRY`].
    entries: Vec<u16>,
    max_depth: usize,
    inlined: usize,
    bodies: usize,
}

/// A [`Job`] done: the unit's `epoch`, and its code unless the compiler
/// declined.
pub struct Done {
    /// The job's unit's `epoch`.
    pub token: u64,
    /// The code.
    pub generated: Option<Generated>,
    took: std::time::Duration,
}

/// What makes machine code of a unit: Cranelift's state, kept from one
/// method to the next.
struct Generator {
    isa: OwnedTargetIsa,
    context: Context,
    builder: FunctionBuilderContext,
}

impl Generator {
    fn new(isa: OwnedTargetIsa) -> Generator {
        Generator {
            isa,
            context: Context::new(),
            builder: FunctionBuilderContext::new(),
        }
    }

    fn generate(&mut self, u: &Unit) -> Option<Generated> {
        let depth = depths(u)?;
        let graph = Graph::build(u, &depth)?;
        let bodies = graph.scopes.iter().filter(|s| s.closure.is_some()).count();
        let inlined = graph.scopes.len() - 1 - bodies;
        let call_conv = CallConv::triple_default(self.isa.triple());
        let mut signature = Signature::new(call_conv);
        signature.params.extend([AbiParam::new(I64); 2]);
        signature.returns.push(AbiParam::new(I64));
        let mut function = Function::with_name_signature(UserFuncName::default(), signature);
        let emitted = {
            let b = FunctionBuilder::new(&mut function, &mut self.builder);
            Emitter::new(b, u, &depth, &graph, call_conv).emit(self.isa.frontend_config())
        };
        // Given up halfway, the builder's state is not for the next
        // method.
        let Some((max_depth, tables)) = emitted else {
            self.builder = FunctionBuilderContext::new();
            return None;
        };
        self.context.clear();
        self.context.func = function;
        let code = self
            .context
            .compile(&*self.isa, &mut ControlPlane::default())
            .ok()?;
        // The code calls through addresses it holds as constants, and its
        // jump tables are relative: nothing to relocate.
        if !code.buffer.relocs().is_empty() {
            return None;
        }
        // The entries: where a block of the graph starts, and the
        // instructions that happen on the frame.
        let entries: Vec<u16> = depth
            .iter()
            .enumerate()
            .map(|(ip, &d)| if graph.entry(ip) { d } else { NO_ENTRY })
            .collect();
        Some(Generated {
            code: code.code_buffer().to_vec(),
            tables,
            entries,
            max_depth,
            inlined,
            bodies,
        })
    }
}

/// The thread that compiles, and the way to and from it.
struct Worker {
    jobs: std::sync::mpsc::Sender<Job>,
    done: std::sync::mpsc::Receiver<Done>,
}

/// The compiler and the memory its code lives in. Machine code is made
/// of a [`Job`] on a thread of the compiler's own ([`Jit::request`],
/// [`Jit::poll`]), and put where it can run by the VM's thread
/// ([`Jit::install`]), which alone touches that memory.
pub struct Jit {
    generator: Generator,
    worker: Option<Worker>,
    /// Jobs requested whose results `poll` has not answered.
    outstanding: usize,
    /// Results of jobs done on this thread, for want of another.
    ready: std::collections::VecDeque<Done>,
    memory: Memory,
    /// Methods compiled, and the bytes of their code.
    pub compiled: usize,
    /// See `compiled`.
    pub bytes: usize,
    /// Methods the compiler declined.
    pub declined: usize,
    /// Methods inlined into others.
    pub inlined: usize,
    /// How many closures' bodies have been inlined.
    pub bodies: usize,
    /// The time spent making machine code, declined methods' too.
    pub spent: std::time::Duration,
}

impl Jit {
    /// A compiler for this machine, or `None` if Cranelift has no back end
    /// for it or the system gives no executable memory.
    pub fn new() -> Option<Jit> {
        let mut flags = settings::builder();
        flags.set("opt_level", "speed").ok()?;
        // Cranelift checks what it is given unless told not to, which
        // takes as long as allocating registers; the unit tests have it
        // check.
        flags
            .set("enable_verifier", if cfg!(test) { "true" } else { "false" })
            .ok()?;
        flags.set("preserve_frame_pointers", "true").ok()?;
        let isa = cranelift_native::builder()
            .ok()?
            .finish(settings::Flags::new(flags))
            .ok()?;
        Some(Jit {
            generator: Generator::new(isa),
            worker: None,
            outstanding: 0,
            ready: std::collections::VecDeque::new(),
            memory: Memory::default(),
            compiled: 0,
            bytes: 0,
            declined: 0,
            spent: std::time::Duration::ZERO,
            inlined: 0,
            bodies: 0,
        })
    }

    /// Retires all code compiled so far: nothing will enter it again.
    pub fn retire(&mut self) {
        self.memory.retire();
    }

    /// Unmaps retired code. No compiled code may be running.
    pub fn release(&mut self) {
        self.memory.release();
    }

    /// Compiles a method here and now, or declines.
    pub fn compile(&mut self, u: &Unit) -> Option<Compiled> {
        let start = std::time::Instant::now();
        let generated = self.generator.generate(u);
        self.spent += start.elapsed();
        match generated {
            Some(g) => self.install(g),
            None => {
                self.declined += 1;
                None
            }
        }
    }

    /// Has `job` compiled; [`Jit::poll`] answers the result in time. The
    /// compiler's thread starts with the first job; if the system gives
    /// none, the job is done here.
    pub fn request(&mut self, job: Job) {
        self.outstanding += 1;
        if self.worker.is_none() {
            self.worker = Self::start(self.generator.isa.clone());
        }
        let job = match &self.worker {
            Some(w) => match w.jobs.send(job) {
                Ok(()) => return,
                Err(back) => back.0,
            },
            None => job,
        };
        let start = std::time::Instant::now();
        let generated = job.generate(&mut self.generator);
        self.ready.push_back(Done {
            token: job.unit.epoch,
            generated,
            took: start.elapsed(),
        });
    }

    fn start(isa: OwnedTargetIsa) -> Option<Worker> {
        let (jobs, queue) = std::sync::mpsc::channel::<Job>();
        let (results, done) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name(String::from("eastasia compiler"))
            .stack_size(8 << 20)
            .spawn(move || {
                let mut generator = Generator::new(isa);
                for job in queue {
                    let start = std::time::Instant::now();
                    let generated = job.generate(&mut generator);
                    let done = Done {
                        token: job.unit.epoch,
                        generated,
                        took: start.elapsed(),
                    };
                    if results.send(done).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Worker { jobs, done })
    }

    /// Whether a job requested has not been answered.
    pub fn outstanding(&self) -> bool {
        self.outstanding != 0
    }

    /// A job done, if one is; with `wait`, the next one, unless none is
    /// outstanding.
    pub fn poll(&mut self, wait: bool) -> Option<Done> {
        if self.outstanding == 0 {
            return None;
        }
        let done = match self.ready.pop_front() {
            Some(done) => done,
            None => {
                let w = self.worker.as_ref()?;
                if wait {
                    w.done.recv().ok()?
                } else {
                    w.done.try_recv().ok()?
                }
            }
        };
        self.outstanding -= 1;
        self.spent += done.took;
        if done.generated.is_none() {
            self.declined += 1;
        }
        Some(done)
    }

    /// Puts machine code where it can run, or declines.
    pub fn install(&mut self, g: Generated) -> Option<Compiled> {
        let size = g.code.len();
        let Some(address) = self.memory.install(&g.code) else {
            self.declined += 1;
            return None;
        };
        self.memory.tables.extend(g.tables);
        // SAFETY: `address` is the start of the function just installed,
        // whose signature is `Entry`'s.
        let entry = unsafe { core::mem::transmute::<*const u8, Entry>(address) };
        self.compiled += 1;
        self.bytes += size;
        self.inlined += g.inlined;
        self.bodies += g.bodies;
        Some(Compiled {
            entry,
            depth: g.entries.into(),
            max_depth: g.max_depth,
            size,
        })
    }
}

/// A send being generated ([`Op::Send`], or the slow side of
/// [`Op::Small`]).
#[derive(Clone, Copy)]
struct Sending {
    /// The block of the graph it is in.
    block: usize,
    /// Its node, whose state is the frame before the send.
    node: usize,
    /// Where its answer goes, as a parameter, when it is computed without
    /// the frame.
    done: ir::Block,
    /// Where the send goes once the frame is written, if what it then
    /// tries in line cannot be done: the helper.
    framed: ir::Block,
    /// Which case of the site is being generated.
    case: usize,
}

struct Emitter<'a, 'u> {
    b: FunctionBuilder<'a>,
    u: &'u Unit<'u>,
    depth: &'u [u16],
    graph: &'u Graph,
    /// For each instruction that starts a block of the graph: where the
    /// code is entered there from the frame.
    blocks: Vec<Option<ir::Block>>,
    /// For each instruction that happens on the frame: its code, which is
    /// where the code is entered there.
    posts: Vec<Option<ir::Block>>,
    /// The code of each block of the graph, which takes the block's live
    /// slots.
    mains: Vec<ir::Block>,
    /// The graph's nodes generated so far.
    values: Vec<Option<ir::Value>>,
    /// For each node whose value is a Float kept as a number: the number.
    raws: Vec<Option<ir::Value>>,
    /// Likewise for the parameters of the block being generated.
    raw_params: Vec<Option<ir::Value>>,
    /// For each node that is a closure not made ([`Graph::lazy`]): the
    /// values it holds.
    parts: Vec<Option<Vec<ir::Value>>>,
    /// Likewise for the parameters of the block being generated.
    part_params: Vec<Option<Vec<ir::Value>>>,
    /// For each scope, whether its frame has had an activation counted
    /// for it that is not made yet: a closure not made counted it, where
    /// the frame had none. It is made before anything may look at the
    /// frame ([`Emitter::tally`], [`Emitter::record`], [`Trap`]).
    ///
    /// Not used for a scope of [`Emitter::plain`].
    pends: Vec<Variable>,
    /// For each scope that has a closure not made, what its code says of
    /// the closures its frame has made ([`Graph::turns`]).
    turns: Vec<Option<Vec<Turn>>>,
    /// For each scope, whether that is all there is to know: nowhere in
    /// it is it open whether its frame has made a closure. Its frame is
    /// then given the activation, if it has none, where the code leaves
    /// after the first; nothing is kept of it while the code runs.
    plain: Vec<bool>,
    /// Where the frame compiled is, in the block being generated; none
    /// in the code that blocks share, which they come to with nothing
    /// pending.
    place: Option<usize>,
    /// For each instruction that makes a closure not made: the closure,
    /// where the code was entered from a frame that holds it (it was
    /// made when the code left); else 0.
    reals: Vec<((usize, usize), Variable)>,
    /// What the closures not made were made as, for the frames written
    /// after the slots ([`Emitter::flush`], [`Emitter::record`]).
    over: Vec<(Value, ir::Value)>,
    /// The frame compiled, whatever frame the code is writing.
    home_frame: Variable,
    /// Whether the method has a closure that is not made.
    virtual_closures: bool,
    /// Where the values a closure holds are put for the runtime to make
    /// it.
    held: ir::StackSlot,
    /// The block of the graph being generated.
    current: usize,
    /// The receiver of the send being generated, as a number, if it is a
    /// Float kept as one.
    fkey: Option<ir::Value>,
    /// Whether the frame is being written for a call in line (the
    /// Floats it needs are made here) and not for the helper (the
    /// runtime makes them: less code, where time does not matter).
    calling: bool,
    /// The allocations counted in a register and not yet on the VM's
    /// clock ([`Emitter::tally`]): those of Floats kept as numbers.
    owed: Variable,
    /// Whether the method keeps any Float as a number: only then is
    /// anything ever owed.
    lazy: bool,
    /// Edges that make Floats on their way: the block that does it, and
    /// where the edge is.
    pending: Vec<(ir::Block, usize, usize)>,
    /// The slots the block being generated was given.
    params: Vec<Option<ir::Value>>,
    /// The send being generated.
    send: Option<Sending>,
    /// The unit of each scope of the graph.
    units: Vec<Unit<'u>>,
    /// For each scope that is an inlined method, once the code that goes
    /// to it is generated: the serial number its frame would have.
    serials: Vec<Option<ir::Value>>,
    /// For each scope that is inlined: whether its frame has been written
    /// since the code last went to it. A frame taken off again stays as
    /// it was: while the scope runs, nothing else is pushed there, and
    /// whatever may move objects or the frames happens while it is on.
    written: Vec<Variable>,
    /// For each block of an inlined method that follows a send: where
    /// the code comes back to it from the stack, after a call.
    stubs: Vec<Option<ir::Block>>,
    /// The operand depths of each inlined method's instructions, by scope.
    inner: Vec<Vec<u16>>,
    regs: ir::Value,
    /// The address of the frame's first local.
    base: Variable,
    /// The address just past the frame's last argument.
    args: Variable,
    frame: Variable,
    arg_count: Variable,
    leave: ir::Block,
    step_signature: ir::SigRef,
    entry_signature: ir::SigRef,
    resume_signature: ir::SigRef,
    trap_signature: ir::SigRef,
    invoke_signature: ir::SigRef,
    /// For each scope a trap has been generated in: what the runtime
    /// writes its frames from. The code holds where it is.
    tables: Vec<Option<Box<[Pushed]>>>,
    max_depth: usize,
}

impl<'a, 'u> Emitter<'a, 'u> {
    fn new(
        mut b: FunctionBuilder<'a>,
        u: &'u Unit<'u>,
        depth: &'u [u16],
        graph: &'u Graph,
        call_conv: CallConv,
    ) -> Emitter<'a, 'u> {
        let start = b.create_block();
        b.append_block_params_for_function_params(start);
        b.switch_to_block(start);
        b.seal_block(start);
        let regs = b.block_params(start)[0];
        let [base, args, frame, arg_count] = [(); 4].map(|()| b.declare_var(I64));
        let owed = b.declare_var(I64);
        let none = b.ins().iconst(I64, 0);
        b.def_var(owed, none);
        let virtual_closures = graph.lazy.contains(&true);
        let reals: Vec<((usize, usize), Variable)> = graph
            .blocks
            .iter()
            .flat_map(|block| block.nodes.clone().map(move |id| (block.scope, id)))
            .filter(|&(_, id)| graph.lazy[id])
            .filter_map(|(scope, id)| {
                let v = b.declare_var(I64);
                b.def_var(v, none);
                Some(((scope, graph.nodes[id].state.as_ref()?.ip), v))
            })
            .collect();
        let lazy = graph.floats.contains(&1) || virtual_closures;
        let pends: Vec<Variable> = graph
            .scopes
            .iter()
            .map(|_| {
                let v = b.declare_var(I64);
                b.def_var(v, none);
                v
            })
            .collect();
        let turns: Vec<Option<Vec<Turn>>> = (0..graph.scopes.len())
            .map(|s| {
                graph
                    .blocks
                    .iter()
                    .any(|b| b.scope == s && b.nodes.clone().any(|id| graph.lazy[id]))
                    .then(|| graph.turns(u, s))
                    .flatten()
            })
            .collect();
        let plain = turns
            .iter()
            .map(|t| t.as_ref().is_some_and(|t| !t.contains(&Turn::Either)))
            .collect();
        let home_frame = b.declare_var(I64);
        let held = b.create_sized_stack_slot(ir::StackSlotData::new(
            ir::StackSlotKind::ExplicitSlot,
            8 * crate::graph::MAX_HELD as u32,
            3,
        ));
        let leave = b.create_block();
        let mut signature = Signature::new(call_conv);
        signature.params.extend([AbiParam::new(I64); 4]);
        signature.returns.push(AbiParam::new(I64));
        let step_signature = b.import_signature(signature);
        let mut signature = Signature::new(call_conv);
        signature.params.extend([AbiParam::new(I64); 2]);
        signature.returns.push(AbiParam::new(I64));
        let entry_signature = b.import_signature(signature);
        let mut signature = Signature::new(call_conv);
        signature.params.extend([AbiParam::new(I64); 5]);
        signature.returns.push(AbiParam::new(I64));
        let resume_signature = b.import_signature(signature);
        let mut signature = Signature::new(call_conv);
        signature.params.extend([AbiParam::new(I64); 6]);
        signature.returns.push(AbiParam::new(I64));
        let trap_signature = b.import_signature(signature);
        let mut signature = Signature::new(call_conv);
        signature.params.extend([AbiParam::new(I64); 5]);
        signature.params.push(AbiParam::new(ir::types::I32));
        signature.params.push(AbiParam::new(I64));
        signature.returns.push(AbiParam::new(I64));
        let invoke_signature = b.import_signature(signature);
        let blocks = graph.scopes[0]
            .at
            .iter()
            .map(|at| at.map(|_| b.create_block()))
            .collect();
        let posts = graph
            .out
            .iter()
            .map(|&out| out.then(|| b.create_block()))
            .collect();
        let mains = graph
            .blocks
            .iter()
            .map(|block| {
                let main = b.create_block();
                for (k, _) in block.live.iter().enumerate().filter(|&(_, &live)| live) {
                    // A closure not made is the values it holds.
                    if let Some(n) = block.virt[k] {
                        for _ in 0..n {
                            b.append_block_param(main, I64);
                        }
                        continue;
                    }
                    b.append_block_param(main, I64);
                    if block.float[k] {
                        b.append_block_param(main, ir::types::F64);
                    }
                }
                main
            })
            .collect();
        let written: Vec<Variable> = graph
            .scopes
            .iter()
            .map(|_| {
                let v = b.declare_var(I64);
                let zero = b.ins().iconst(I64, 0);
                b.def_var(v, zero);
                v
            })
            .collect();
        let mut stubs = vec![None; graph.blocks.len()];
        for block in graph.blocks.iter().filter(|block| block.scope != 0) {
            let Some(node) = block.nodes.clone().last().map(|id| &graph.nodes[id]) else {
                continue;
            };
            if let (Op::Send { .. } | Op::Small { .. }, Some(state)) = (node.op, &node.state)
                && let Some(callee) = graph.unit_of(u, block.scope)
            {
                let next = state.ip + instruction_length(callee.bytes[state.ip]);
                if let Some(after) = graph.block_at(block.scope, next) {
                    stubs[after].get_or_insert_with(|| b.create_block());
                }
            }
        }
        for block in graph.blocks.iter().filter(|block| block.scope != 0) {
            if let End::Closure { next, .. } = &block.end
                && let Some(after) = graph.block_at(block.scope, *next)
            {
                stubs[after].get_or_insert_with(|| b.create_block());
            }
            // A closure not made, where the clock does not allow that:
            // made on the frame, like the above.
            if let Some(id) = block.nodes.clone().last()
                && matches!(graph.nodes[id].op, Op::Made { .. })
                && let End::Jump(after) = block.end
            {
                stubs[after].get_or_insert_with(|| b.create_block());
            }
        }
        let inner = graph
            .scopes
            .iter()
            .map(|s| match s.inline.and_then(|k| u.callee(k)) {
                Some(callee) => depths(&callee).unwrap_or_default(),
                // A closure's body: the method compiled's code.
                None => depth.to_vec(),
            })
            .collect();
        Emitter {
            b,
            u,
            depth,
            graph,
            blocks,
            posts,
            mains,
            written,
            stubs,
            inner,
            values: vec![None; graph.nodes.len()],
            raws: vec![None; graph.nodes.len()],
            raw_params: Vec::new(),
            parts: vec![None; graph.nodes.len()],
            part_params: Vec::new(),
            pends,
            turns,
            plain,
            place: None,
            reals,
            over: Vec::new(),
            home_frame,
            virtual_closures,
            held,
            current: 0,
            fkey: None,
            calling: false,
            owed,
            lazy,
            pending: Vec::new(),
            params: Vec::new(),
            send: None,
            units: graph
                .scopes
                .iter()
                .map(|s| s.inline.and_then(|k| u.callee(k)).unwrap_or(*u))
                .collect(),
            serials: vec![None; graph.scopes.len()],
            regs,
            base,
            args,
            frame,
            arg_count,
            leave,
            step_signature,
            entry_signature,
            resume_signature,
            trap_signature,
            invoke_signature,
            tables: vec![None; graph.scopes.len()],
            max_depth: 0,
        }
    }

    fn flags() -> MemFlagsData {
        MemFlagsData::trusted()
    }

    /// Reads what the frame's addresses hang from, after anything that can
    /// move the stack or the frames.
    fn reload(&mut self) {
        let f = Self::flags();
        let stack = self.b.ins().load(I64, f, self.regs, REGS_STACK);
        let frame = self.b.ins().load(I64, f, self.regs, REGS_FRAME);
        let lp = self.b.ins().load(I64, f, frame, self.u.frame.lp);
        let bp = self.b.ins().load(I64, f, frame, self.u.frame.bp);
        let count = self.b.ins().load(I64, f, frame, self.u.frame.arg_count);
        let lp8 = self.b.ins().ishl_imm_u(lp, 3);
        let base = self.b.ins().iadd(stack, lp8);
        let last = self.b.ins().iadd(bp, count);
        let last8 = self.b.ins().ishl_imm_u(last, 3);
        let args = self.b.ins().iadd(stack, last8);
        let args = self.b.ins().iadd_imm_s(args, 8);
        self.b.def_var(self.base, base);
        self.b.def_var(self.args, args);
        self.b.def_var(self.frame, frame);
        self.b.def_var(self.home_frame, frame);
        self.b.def_var(self.arg_count, count);
    }

    fn slot(&mut self, k: usize) -> (ir::Value, i32) {
        (self.b.use_var(self.base), (k * 8) as i32)
    }

    fn load_slot(&mut self, k: usize) -> ir::Value {
        let (base, offset) = self.slot(k);
        self.b.ins().load(I64, Self::flags(), base, offset)
    }

    fn store_slot(&mut self, k: usize, v: ir::Value) {
        let (base, offset) = self.slot(k);
        self.b.ins().store(Self::flags(), v, base, offset);
    }

    fn reg(&mut self, offset: i32) -> ir::Value {
        self.b.ins().load(I64, Self::flags(), self.regs, offset)
    }

    fn frame_field(&mut self, offset: i32) -> ir::Value {
        let frame = self.b.use_var(self.frame);
        self.b.ins().load(I64, Self::flags(), frame, offset)
    }

    fn block(&self, ip: usize) -> Option<ir::Block> {
        self.blocks.get(ip).copied().flatten()
    }

    /// Calls the helper for the instruction at `ip`, with `d` operands; if
    /// it lets the code go on, that is at `next`.
    fn step(&mut self, ip: usize, d: usize, next: Option<usize>) -> Option<()> {
        let helper = self.b.ins().iconst(I64, self.u.step as usize as i64);
        let ip_value = self.b.ins().iconst(I64, ip as i64);
        let depth = self.b.ins().iconst(I64, d as i64);
        // An instruction index no frame is at: the helper then never lets
        // the code go on.
        let expected = self.b.ins().iconst(I64, next.map_or(-1, |n| n as i64));
        self.tally();
        let call = self.b.ins().call_indirect(
            self.step_signature,
            helper,
            &[self.regs, ip_value, depth, expected],
        );
        match next {
            None => {
                self.b.ins().jump(self.leave, &[]);
            }
            Some(next) => {
                let status = self.b.inst_results(call)[0];
                let on = self.b.create_block();
                self.b.ins().brif(status, self.leave, &[], on, &[]);
                self.b.switch_to_block(on);
                self.b.seal_block(on);
                self.reload();
                let target = self.block(next)?;
                self.b.ins().jump(target, &[]);
            }
        }
        Some(())
    }

    fn emit(
        mut self,
        config: cranelift_codegen::isa::TargetFrontendConfig,
    ) -> Option<(usize, Vec<Box<[Pushed]>>)> {
        // The entry: the instruction the frame is at.
        self.reload();
        let entry = self.b.block_params(self.b.current_block()?)[1];
        let mut switch = Switch::new();
        for ip in 0..self.depth.len() {
            if let Some(block) = self.blocks[ip].or(self.posts[ip]) {
                switch.set_entry(ip as u128, block);
            }
        }
        let absent = self.b.create_block();
        switch.emit(&mut self.b, entry, absent);
        self.b.switch_to_block(absent);
        self.b.set_cold_block(absent);
        let nothing = self.b.ins().iconst(I64, NO_SUCH_ENTRY as i64);
        self.tally();
        self.b.ins().return_(&[nothing]);
        let deepest = self.depth.iter().filter(|&&d| d != NO_ENTRY).max();
        self.max_depth = deepest
            .map_or(0, |&d| d as usize + 1)
            .max(self.graph.deepest);
        for index in 0..self.graph.blocks.len() {
            let block = &self.graph.blocks[index];
            let sent = self.graph.chain(block.scope).first().copied();
            self.place = Some(sent.map_or(block.ip, |s| self.graph.scopes[s].next));
            self.lower(index)?;
        }
        self.place = None;
        self.b.switch_to_block(self.leave);
        let zero = self.b.ins().iconst(I64, 0);
        self.tally();
        self.b.ins().return_(&[zero]);
        self.b.seal_all_blocks();
        self.b.finalize(config);
        Some((self.max_depth, self.tables.into_iter().flatten().collect()))
    }

    /// The value `v` of the block being generated.
    fn val(&self, v: Value) -> Option<ir::Value> {
        match v {
            Value::Param(k) => *self.params.get(k as usize)?,
            Value::Node(id) => *self.values.get(id as usize)?,
        }
    }

    /// Writes to the frame what `state` says it holds and it does not
    /// hold yet.
    ///
    /// A Float kept as a number that has no Float yet gets one now, the
    /// same in every slot that holds it. The code does not go on with
    /// such numbers after this: it leaves, or goes on from the frame.
    fn flush(&mut self, block: &Block, state: &State) -> Option<()> {
        let mut floats: Vec<(Value, ir::Value)> = Vec::new();
        // A closure not made is made now, once: the slots that hold one
        // of an instruction's making hold the same one.
        // The outermost method's first: an inlined body's frame has its
        // closure.
        self.over.clear();
        let mut keys: Vec<((usize, usize), Value)> = Vec::new();
        for (k, &v) in state.slots.iter().enumerate() {
            if block.dirty(k, v)
                && self.graph.virt(self.current, v).is_some()
                && let Some(key) = self.graph.maker(self.current, v)
                && !keys.iter().any(|m| m.0 == key)
            {
                keys.push((key, v));
            }
        }
        keys.sort_by_key(|m| self.graph.scopes[m.0.0].level);
        let mut closures: Vec<((usize, usize), ir::Value)> = Vec::new();
        for (key, v) in keys {
            let x = self.realize(key, v, state)?;
            closures.push((key, x));
            for &w in &state.slots {
                if self.graph.maker(self.current, w) == Some(key)
                    && !self.over.iter().any(|m| m.0 == w)
                {
                    self.over.push((w, x));
                }
            }
        }
        for (k, &v) in state.slots.iter().enumerate() {
            if block.dirty(k, v) {
                let x = if self.graph.virt(self.current, v).is_some() {
                    let key = self.graph.maker(self.current, v)?;
                    closures.iter().find(|m| m.0 == key)?.1
                } else if self.graph.float(self.current, v) {
                    match floats.iter().find(|m| m.0 == v) {
                        Some(m) => m.1,
                        None => {
                            let x = self.boxed(self.raw(v)?, self.val(v)?, self.calling);
                            floats.push((v, x));
                            x
                        }
                    }
                } else {
                    self.val(v)?
                };
                self.store_slot(k, x);
            }
        }
        Some(())
    }

    /// The closure `v`, one that is not made until the code leaves with
    /// it: the one there is, or one the runtime makes now, of the
    /// instruction `key` ([`MakeClosure`]). The frame that makes it is
    /// the frame compiled, or an inlined method's, written first, with
    /// those it is inlined in ([`Emitter::record`]); `state` is the
    /// stack the code leaves with.
    fn realize(&mut self, key: (usize, usize), v: Value, state: &State) -> Option<ir::Value> {
        let u = *self.units.get(key.0)?;
        let held = self.held(v)?;
        let arity = i64::from(u.bytes[key.1 + 1] & 15);
        let shape = (key.1 as i64 + 4) | arity << 32 | (held.len() as i64) << 40;
        let real = self.b.use_var(self.real(key)?);
        let (make, done) = (self.b.create_block(), self.b.create_block());
        self.b.append_block_param(done, I64);
        self.b.ins().brif(real, done, &[real.into()], make, &[]);
        self.b.switch_to_block(make);
        self.b.seal_block(make);
        for (k, &x) in held.iter().enumerate() {
            self.b.ins().stack_store(I64, x, self.held, 8 * k as i32);
        }
        let frame = if key.0 == 0 {
            self.b.use_var(self.home_frame)
        } else {
            self.record(key.0, state, 0)?
        };
        let at = self.b.ins().stack_addr(I64, self.held, 0);
        let shape = self.b.ins().iconst(I64, shape);
        let helper = self
            .b
            .ins()
            .iconst(I64, self.u.make_closure as usize as i64);
        // The runtime gives the frame its activation, if it has none.
        self.tally_clock();
        let call =
            self.b
                .ins()
                .call_indirect(self.step_signature, helper, &[self.regs, frame, shape, at]);
        let made = self.b.inst_results(call)[0];
        if !self.plain[key.0] {
            let zero = self.b.ins().iconst(I64, 0);
            self.b.def_var(*self.pends.get(key.0)?, zero);
        }
        self.b.ins().jump(done, &[made.into()]);
        self.b.switch_to_block(done);
        self.b.seal_block(done);
        Some(self.b.block_params(done)[0])
    }

    /// Slot `k` of the frame before the send being generated.
    fn operand(&mut self, k: usize) -> Option<ir::Value> {
        let send = self.send?;
        let state = self.graph.nodes[send.node].state.as_ref()?;
        self.val(*state.slots.get(k)?)
    }

    /// The send being generated answers `v`, and has not touched the
    /// frame. Ends the block.
    fn answer(&mut self, v: ir::Value) -> Option<()> {
        let send = self.send?;
        self.b.ins().jump(send.done, &[v.into()]);
        Some(())
    }

    /// The send being generated goes on on the frame: writes to the frame
    /// what it does not hold yet. Answers where to go from there if what
    /// is tried next cannot be done: no value in a register is needed
    /// there, so none is kept across a call for it.
    fn frame(&mut self) -> Option<ir::Block> {
        let send = self.send?;
        let graph = self.graph;
        let state = graph.nodes[send.node].state.as_ref()?;
        self.flush(&graph.blocks[send.block], state)?;
        Some(send.framed)
    }

    /// The send of node `id` in block `index`, whose answer `done` takes:
    /// what the site's feedback says the send does, if it says anything;
    /// else the helper, on the frame. Then the block goes on at `next`
    /// with the answer.
    fn send(&mut self, index: usize, id: usize, done: ir::Block, next: usize) -> Option<()> {
        let graph = self.graph;
        let block = &graph.blocks[index];
        let u = self.units[block.scope];
        let state = graph.nodes[id].state.as_ref()?;
        let (ip, d) = (state.ip, state.slots.len());
        match u.sites.binary_search_by_key(&ip, |c| c.ip) {
            Ok(k) => {
                let framed = self.b.create_block();
                self.send = Some(Sending {
                    block: index,
                    node: id,
                    done,
                    framed,
                    case: 0,
                });
                self.site(&u.sites[k], d, next)?;
                self.send = None;
                self.b.switch_to_block(framed);
                self.b.set_cold_block(framed);
                self.trap(block, state, Some(next))?;
            }
            Err(_) => {
                self.b.set_cold_block(self.b.current_block()?);
                self.flush(block, state)?;
                self.trap(block, state, Some(next))?;
            }
        }
        // The node is its block's last, and the block goes on at the next
        // instruction: with the answer, where one is computed here.
        self.b.switch_to_block(done);
        match block.end {
            End::Jump(t) if Some(t) == graph.block_at(block.scope, next) => {
                self.values[id] = Some(self.b.block_params(done)[0]);
                if graph.floats[id] != 0 {
                    self.raws[id] = Some(self.b.block_params(done)[1]);
                }
                let (on, args) = self.pass(block.edges.first()?)?;
                self.b.ins().jump(on, &args);
                self.settle()?;
            }
            // Nothing answers here.
            End::Framed(t) if t == next => {
                self.b.set_cold_block(done);
                self.b.ins().jump(self.leave, &[]);
            }
            _ => return None,
        }
        Some(())
    }

    /// Writes the frame of the inlined method of scope `index` above the
    /// frame's, below it those of the inlined methods it is inlined in,
    /// as the interpreter would have pushed them at their sends: each at
    /// the instruction after the send of the next, the last at `ip`.
    /// Their receivers are in `state`. Answers where the last is; it is
    /// not yet the top frame.
    fn record(&mut self, index: usize, state: &State, ip: usize) -> Option<ir::Value> {
        let (u, graph) = (self.u, self.graph);
        let (f, fl) = (Self::flags(), u.frame);
        let chain = graph.chain(index);
        let frame = self.b.use_var(self.frame);
        let lp = self.b.ins().load(I64, f, frame, fl.lp);
        let targets = self.reg(REGS_TARGETS);
        let zero = self.b.ins().iconst(I64, 0);
        let zero32 = self.b.ins().iconst(ir::types::I32, 0);
        let mut below = frame;
        for (k, &s) in chain.iter().enumerate() {
            let serial = (*self.serials.get(s)?)?;
            let scope = &graph.scopes[s];
            let held = self.made(*state.slots.get(scope.bp)?)?;
            let callee = self.b.ins().iadd_imm_s(below, i64::from(fl.size));
            let next_ip = self.b.ins().iconst(I64, scope.next as i64);
            self.b.ins().store(f, next_ip, below, fl.ip);
            // Only where the frame goes on changes while the scope runs.
            let flag = *self.written.get(s)?;
            let already = self.b.use_var(flag);
            let (write, done) = (self.b.create_block(), self.b.create_block());
            self.b.ins().brif(already, done, &[], write, &[]);
            self.b.switch_to_block(write);
            self.b.seal_block(write);
            // A method's frame; or a closure's, whose method and receiver
            // are its home's: an inlined method's, or the frame compiled's.
            let home = &graph.scopes[scope.home];
            let closure = if scope.closure.is_none() { zero } else { held };
            let (method, literals, mixin, receiver, site_code) = match home.inline {
                Some(inline) if scope.home != 0 => {
                    let code = u.inlines.get(inline)?.code;
                    let at = |field: i64| {
                        i32::try_from(i64::try_from(code).ok()?.checked_mul(TARGET_SIZE)? + field)
                            .ok()
                    };
                    (
                        self.b.ins().load(I64, f, targets, at(TARGET_METHOD)?),
                        self.b.ins().load(I64, f, targets, at(TARGET_LITERALS)?),
                        self.b.ins().load(I64, f, targets, at(TARGET_MIXIN)?),
                        self.made(*state.slots.get(home.bp)?)?,
                        self.b
                            .ins()
                            .iconst(ir::types::I32, i64::try_from(code + 1).ok()?),
                    )
                }
                _ => (
                    self.b.ins().load(I64, f, frame, fl.method),
                    self.b.ins().load(I64, f, frame, fl.literals),
                    self.b.ins().load(I64, f, frame, fl.mixin),
                    self.b.ins().load(I64, f, frame, fl.receiver),
                    self.b.ins().load(ir::types::I32, f, frame, fl.site_code),
                ),
            };
            let bp = self.b.ins().iadd_imm_s(lp, scope.bp as i64);
            let callee_lp = self.b.ins().iadd_imm_s(lp, scope.base as i64);
            let count = self.b.ins().iconst(I64, scope.args as i64);
            for (v, offset) in [
                (serial, fl.serial),
                (method, fl.method),
                (literals, fl.literals),
                (mixin, fl.mixin),
                (receiver, fl.receiver),
                (zero, fl.activation),
                (closure, fl.closure),
                (zero32, fl.code),
                (site_code, fl.site_code),
                (bp, fl.bp),
                (count, fl.arg_count),
                (callee_lp, fl.lp),
            ] {
                self.b.ins().store(f, v, callee, offset);
            }
            let one = self.b.ins().iconst(I64, 1);
            self.b.def_var(flag, one);
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(done);
            self.b.seal_block(done);
            // An activation counted for it and not made: made now.
            let plain = self.plain[s];
            let at = chain.get(k + 1).map_or(ip, |&t| graph.scopes[t].next);
            if if plain {
                self.turn(s, at)? == Turn::Later
            } else {
                self.unmade(s)
            } {
                let var = *self.pends.get(s)?;
                let pend = if plain {
                    let its = self.b.ins().load(I64, f, callee, fl.activation);
                    self.b.ins().icmp_imm_u(IntCC::Equal, its, 0)
                } else {
                    self.b.use_var(var)
                };
                let (make, on) = (self.b.create_block(), self.b.create_block());
                self.b.ins().brif(pend, make, &[], on, &[]);
                self.b.switch_to_block(make);
                self.b.seal_block(make);
                self.b.set_cold_block(make);
                let helper = self.b.ins().iconst(I64, u.make_closure as usize as i64);
                self.b.ins().call_indirect(
                    self.step_signature,
                    helper,
                    &[self.regs, callee, zero, zero],
                );
                if !plain {
                    self.b.def_var(var, zero);
                }
                self.b.ins().jump(on, &[]);
                self.b.switch_to_block(on);
                self.b.seal_block(on);
            }
            if k + 1 == chain.len() {
                let ip = self.b.ins().iconst(I64, ip as i64);
                self.b.ins().store(f, ip, callee, fl.ip);
            }
            below = callee;
        }
        (below != frame).then_some(below)
    }

    /// Leaves the block for the instruction of `state`, which the stack
    /// already holds. In the method compiled: the helper runs the
    /// instruction, and the code goes on at `next` if the helper lets it.
    /// In an inlined method: its frame is pushed, as the interpreter
    /// would have pushed it at the send. With a `next`, the helper runs
    /// the instruction there and the code goes on, the frame taken off
    /// again; with none, the code leaves to the interpreter, which runs
    /// the instruction (an uncommon trap). Both are counted.
    fn trap(&mut self, block: &Block, state: &State, next: Option<usize>) -> Option<()> {
        if block.scope == 0 {
            return self.step(state.ip, state.slots.len(), next);
        }
        let (u, graph) = (self.u, self.graph);
        let (f, fl) = (Self::flags(), u.frame);
        let scope = &graph.scopes[block.scope];
        // The runtime writes the frames, from what the table says of
        // them: all it needs from here is their serial numbers, and
        // which are written.
        let chain = graph.chain(block.scope);
        let table = self.table(block.scope)?;
        let frame = self.b.use_var(self.frame);
        let mut written = self.b.ins().iconst(I64, (chain.len() as i64) << 32);
        for (k, &s) in chain.iter().enumerate() {
            let serial = (*self.serials.get(s)?)?;
            let at = i32::try_from(k + 1).ok()?.checked_mul(fl.size)? + fl.serial;
            self.b.ins().store(f, serial, frame, at);
            let flag = self.b.use_var(*self.written.get(s)?);
            let bit = self.b.ins().ishl_imm_u(flag, k as i64);
            written = self.b.ins().bor(written, bit);
            // An activation counted for it and not made: the runtime
            // makes it.
            if self.plain[s] {
                let at = chain.get(k + 1).map_or(state.ip, |&t| graph.scopes[t].next);
                if self.turn(s, at)? == Turn::Later {
                    written = self.b.ins().bor_imm_u(written, 1 << (16 + k));
                }
            } else if self.unmade(s) {
                let var = *self.pends.get(s)?;
                let pend = self.b.use_var(var);
                let bit = self.b.ins().ishl_imm_u(pend, 16 + k as i64);
                written = self.b.ins().bor(written, bit);
                let zero = self.b.ins().iconst(I64, 0);
                self.b.def_var(var, zero);
            }
        }
        let ip = self.b.ins().iconst(I64, state.ip as i64);
        let depth = state.slots.len().checked_sub(scope.base)? as i64;
        // Counted against this code: what the inlined method's site has
        // learned since, this code does not know until it is compiled
        // again. The runtime is told which code, and where to go on (and
        // one, above the code's index).
        let after = match next {
            Some(next) => i64::from(self.depth_at(block.scope, next)?),
            None => 0,
        };
        let depths = self.b.ins().iconst(I64, after << 32 | depth);
        let both = next.map_or(0, |n| n as i64 + 1) << 32 | i64::try_from(u.index).ok()?;
        let both = self.b.ins().iconst(I64, both);
        let table = self.b.ins().iconst(I64, table as i64);
        let helper = self.b.ins().iconst(I64, u.trap as usize as i64);
        self.tally();
        let call = self.b.ins().call_indirect(
            self.trap_signature,
            helper,
            &[self.regs, ip, depths, both, table, written],
        );
        let Some(next) = next else {
            self.b.ins().jump(self.leave, &[]);
            return Some(());
        };
        // The code goes on if the helper lets it: the frames are taken
        // off again. One whose scope makes a closure stays as written,
        // since it may have an activation by now; any other is free
        // (the runtime looked), and is written again if it is needed
        // again, which costs less than carrying that it is written.
        let status = self.b.inst_results(call)[0];
        let on = self.b.create_block();
        self.b.ins().brif(status, self.leave, &[], on, &[]);
        self.b.switch_to_block(on);
        self.b.seal_block(on);
        for &s in &chain {
            if self.makes(s) {
                let one = self.b.ins().iconst(I64, 1);
                self.b.def_var(*self.written.get(s)?, one);
            }
        }
        self.reload();
        let after = graph.block_at(block.scope, next)?;
        let stub = (*self.stubs.get(after)?)?;
        self.b.ins().jump(stub, &[]);
        Some(())
    }

    /// Where the [`Pushed`] of the frames of scope `index` and of the
    /// scopes it is inlined in are, outermost first.
    fn table(&mut self, index: usize) -> Option<*const Pushed> {
        if let Some(table) = self.tables.get(index)? {
            return Some(table.as_ptr());
        }
        let (u, graph) = (self.u, self.graph);
        let mut table = Vec::new();
        for s in graph.chain(index) {
            let scope = &graph.scopes[s];
            let home = &graph.scopes[scope.home];
            let code = match home.inline {
                Some(inline) if scope.home != 0 => u.inlines.get(inline)?.code as u64 + 1,
                _ => 0,
            };
            let method = scope.closure.is_none();
            if method && code == 0 {
                return None;
            }
            table.push(Pushed {
                next: scope.next as u64,
                bp: scope.bp as u64,
                base: scope.base as u64,
                args: scope.args as u64,
                code,
                receiver: home.bp as u64,
                closure: u64::from(!method),
                checks: if method { Pushed::CODE } else { 0 }
                    | if self.makes(s) { 0 } else { Pushed::FREE },
            });
        }
        let table = table.into_boxed_slice();
        let at = table.as_ptr();
        *self.tables.get_mut(index)? = Some(table);
        Some(at)
    }

    /// The send being generated goes to the method inlined for the case
    /// (the scope given, along `edge`), if the method's code is still
    /// there and its frame would fit; else to `slow`, nothing done. The
    /// frame is not pushed; it takes its serial number all the same.
    fn enter(&mut self, edge: usize, scope: usize, slow: ir::Block) -> Option<()> {
        let (u, graph) = (self.u, self.graph);
        let (f, fl) = (Self::flags(), u.frame);
        let block = &graph.blocks[self.send?.block];
        // A method's code must still be there; a closure's body is this
        // code.
        if graph.scopes[scope].closure.is_none() {
            let there = self.target(scope, TARGET_CODE)?;
            self.guard(there, slow);
        }
        // Room for its frame and for those of what is inlined in it:
        // seen once, where the method compiled's send goes to a method.
        if graph.scopes[scope].parent == 0 {
            let deepest = graph
                .scopes
                .iter()
                .enumerate()
                .filter(|&(s, _)| graph.chain(s).contains(&scope))
                .map(|(_, s)| s.level)
                .max()?;
            let frame = self.b.use_var(self.frame);
            let level = i64::try_from(deepest).ok()?;
            let callee = self.b.ins().iadd_imm_s(frame, level * i64::from(fl.size));
            let limit = self.reg(REGS_FRAMES_LIMIT);
            let fits = self.b.ins().icmp(IntCC::UnsignedLessThan, callee, limit);
            self.guard(fits, slow);
        }
        let serials = self.reg(REGS_SERIAL);
        let serial = self.b.ins().load(I64, f, serials, 0);
        let after = self.b.ins().iadd_imm_s(serial, 1);
        self.b.ins().store(f, after, serials, 0);
        *self.serials.get_mut(scope)? = Some(serial);
        let zero = self.b.ins().iconst(I64, 0);
        self.b.def_var(*self.written.get(scope)?, zero);
        if self.unmade(scope) && !self.plain[scope] {
            self.b.def_var(*self.pends.get(scope)?, zero);
        }
        let (on, args) = self.pass(block.edges.get(edge)?)?;
        self.b.ins().jump(on, &args);
        self.settle()
    }

    /// Where an edge leads, and what the block there takes of its slots.
    ///
    /// A Float kept as a number is passed as one where the block takes
    /// it so. Where the block takes the Float itself, or takes the
    /// number in two slots (one object, to be the same in both), the
    /// Float is made on the way, in a block of the edge's own that
    /// [`Emitter::settle`] generates once the jump is written.
    fn pass(&mut self, edge: &Edge) -> Option<(ir::Block, Vec<ir::BlockArg>)> {
        let to = self.graph.blocks.get(edge.to)?;
        let made = self.to_make(edge)?;
        if !made.is_empty() {
            let own = self.b.create_block();
            let index = self.graph.blocks[self.current]
                .edges
                .iter()
                .position(|e| core::ptr::eq(e, edge))?;
            self.pending.push((own, self.current, index));
            return Some((own, Vec::new()));
        }
        let mut args = Vec::new();
        for (k, _) in to.live.iter().enumerate().filter(|&(_, &live)| live) {
            let v = *edge.slots.get(k)?;
            if to.virt[k].is_some() {
                args.extend(self.held(v)?.into_iter().map(ir::BlockArg::from));
                continue;
            }
            args.push(self.val(v)?.into());
            if to.float[k] {
                args.push(self.raw(v)?.into());
            }
        }
        Some((self.mains[edge.to], args))
    }

    /// The numbers whose Floats must be made along `edge`.
    fn to_make(&self, edge: &Edge) -> Option<Vec<Value>> {
        let to = self.graph.blocks.get(edge.to)?;
        let mut seen: Vec<Value> = Vec::new();
        let mut made: Vec<Value> = Vec::new();
        for (k, _) in to.live.iter().enumerate().filter(|&(_, &live)| live) {
            let v = *edge.slots.get(k)?;
            if !self.graph.float(self.current, v) {
                if to.float[k] {
                    return None;
                }
                continue;
            }
            if (!to.float[k] || seen.contains(&v)) && !made.contains(&v) {
                made.push(v);
            }
            seen.push(v);
        }
        Some(made)
    }

    /// Generates the blocks of the edges that make Floats on their way
    /// ([`Emitter::pass`]), after the jump along them.
    fn settle(&mut self) -> Option<()> {
        while let Some((own, from, index)) = self.pending.pop() {
            let graph = self.graph;
            let edge = graph.blocks.get(from)?.edges.get(index)?;
            let to = graph.blocks.get(edge.to)?;
            self.b.switch_to_block(own);
            let mut floats: Vec<(Value, ir::Value)> = Vec::new();
            for v in self.to_make(edge)? {
                let x = self.boxed(self.raw(v)?, self.val(v)?, true);
                floats.push((v, x));
            }
            let mut args: Vec<ir::BlockArg> = Vec::new();
            for (k, _) in to.live.iter().enumerate().filter(|&(_, &live)| live) {
                let v = *edge.slots.get(k)?;
                if to.virt[k].is_some() {
                    args.extend(self.held(v)?.into_iter().map(ir::BlockArg::from));
                    continue;
                }
                let x = match floats.iter().find(|m| m.0 == v) {
                    Some(m) => m.1,
                    None => self.val(v)?,
                };
                args.push(x.into());
                if to.float[k] {
                    args.push(self.raw(v)?.into());
                }
            }
            self.b.ins().jump(self.mains[edge.to], &args);
        }
        Some(())
    }

    /// Where the closure the instruction `key` makes is, if it is made.
    fn real(&self, key: (usize, usize)) -> Option<Variable> {
        self.reals.iter().find(|m| m.0 == key).map(|m| m.1)
    }

    /// The value of `v` for a frame written after the slots: a closure
    /// not made until then is the one made ([`Emitter::flush`]).
    fn made(&self, v: Value) -> Option<ir::Value> {
        match self.over.iter().find(|m| m.0 == v) {
            Some(m) => Some(m.1),
            None => self.val(v),
        }
    }

    /// What the code of `scope` says of its frame at `ip`.
    fn turn(&self, scope: usize, ip: usize) -> Option<Turn> {
        self.turns.get(scope)?.as_ref()?.get(ip).copied()
    }

    /// Whether the code of scope `index` has a closure that is not made
    /// ([`Graph::lazy`]).
    fn unmade(&self, index: usize) -> bool {
        self.graph
            .blocks
            .iter()
            .any(|b| b.scope == index && b.nodes.clone().any(|id| self.graph.lazy[id]))
    }

    /// The values that `v` holds, a closure not made in the block being
    /// generated.
    fn held(&self, v: Value) -> Option<Vec<ir::Value>> {
        match v {
            Value::Param(k) => self.part_params.get(k as usize)?.clone(),
            Value::Node(id) => self.parts.get(id as usize)?.clone(),
        }
    }

    /// The number of `v`, a Float kept as one in the block being
    /// generated.
    fn raw(&self, v: Value) -> Option<ir::Value> {
        match v {
            Value::Param(k) => *self.raw_params.get(k as usize)?,
            Value::Node(id) => *self.raws.get(id as usize)?,
        }
    }

    /// The Float of the number `raw`: `shadow` if that is one (the Float
    /// the number came from), else one made now, NaN made canonical. Its
    /// allocation was counted where the number was computed: here it is
    /// not, and where there is no room in the nursery the runtime makes
    /// it ([`MakeFloat`]).
    fn boxed(&mut self, raw: ir::Value, shadow: ir::Value, here: bool) -> ir::Value {
        let (f, o) = (Self::flags(), self.u.object);
        if !here {
            let (there, done) = (self.b.create_block(), self.b.create_block());
            self.b.append_block_param(done, I64);
            self.b
                .ins()
                .brif(shadow, done, &[shadow.into()], there, &[]);
            self.b.switch_to_block(there);
            self.b.seal_block(there);
            let bits = self.b.ins().bitcast(I64, MemFlagsData::new(), raw);
            let helper = self.b.ins().iconst(I64, self.u.make_float as usize as i64);
            self.tally();
            let call = self
                .b
                .ins()
                .call_indirect(self.entry_signature, helper, &[self.regs, bits]);
            let made = self.b.inst_results(call)[0];
            self.b.ins().jump(done, &[made.into()]);
            self.b.switch_to_block(done);
            self.b.seal_block(done);
            return self.b.block_params(done)[0];
        }
        let (make, room, here, there, done) = (
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
        );
        self.b.append_block_param(done, I64);
        self.b.ins().brif(shadow, done, &[shadow.into()], make, &[]);
        self.b.switch_to_block(make);
        self.b.seal_block(make);
        let first = self.reg(REGS_FLOAT_HEADER);
        self.b.ins().brif(first, room, &[], there, &[]);
        self.b.switch_to_block(room);
        self.b.seal_block(room);
        let at = self.reg(REGS_ALLOC);
        let limit = self.reg(REGS_ALLOC_LIMIT);
        let end = self.b.ins().iadd_imm_s(at, 24);
        let fits = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, end, limit);
        self.b.ins().brif(fits, here, &[], there, &[]);
        self.b.switch_to_block(here);
        self.b.seal_block(here);
        self.b.ins().store(f, end, self.regs, REGS_ALLOC);
        let elided = self.reg(REGS_ELIDED);
        let fewer = self.b.ins().iadd_imm_s(elided, -1);
        self.b.ins().store(f, fewer, self.regs, REGS_ELIDED);
        let fresh = self.b.ins().iadd_imm_s(at, -i64::from(o.header));
        self.b.ins().store(f, first, fresh, o.header);
        let zero = self.b.ins().iconst(I64, 0);
        self.b.ins().store(f, zero, fresh, o.size);
        let nan = self.b.ins().fcmp(FloatCC::Unordered, raw, raw);
        let canonical = self.b.ins().f64const(f64::NAN);
        let v = self.b.ins().select(nan, canonical, raw);
        self.b.ins().store(f, v, fresh, o.slots);
        self.b.ins().jump(done, &[fresh.into()]);
        self.b.switch_to_block(there);
        self.b.seal_block(there);
        self.b.set_cold_block(there);
        let bits = self.b.ins().bitcast(I64, MemFlagsData::new(), raw);
        let helper = self.b.ins().iconst(I64, self.u.make_float as usize as i64);
        self.tally();
        let call = self
            .b
            .ins()
            .call_indirect(self.entry_signature, helper, &[self.regs, bits]);
        let made = self.b.inst_results(call)[0];
        self.b.ins().jump(done, &[made.into()]);
        self.b.switch_to_block(done);
        self.b.seal_block(done);
        self.b.block_params(done)[0]
    }

    /// A block of the graph: where it is entered from the frame, whose
    /// slots it reads, and its code.
    fn lower(&mut self, index: usize) -> Option<()> {
        let graph = self.graph;
        let block = &graph.blocks[index];
        let u = self.units[block.scope];
        let main = self.mains[index];
        // Nothing enters an inlined method's block from the frame.
        if block.scope == 0 {
            let stub = self.block(block.ip)?;
            self.b.switch_to_block(stub);
            if !graph.warm[block.ip] {
                self.b.set_cold_block(stub);
            }
            // Not entered from the frame: the interpreter goes on.
            if block.shut {
                self.b.set_cold_block(stub);
                self.step(block.ip, block.depth, None)?;
                let on = self.b.create_block();
                self.b.switch_to_block(on);
                self.b.set_cold_block(on);
            }

            // A slot the block takes as a number must hold a Float: the
            // frame may hold anything there. If it does not, the
            // interpreter runs the instruction.
            let mut args: Vec<ir::BlockArg> = Vec::new();
            let mut refuse = None;
            // A block inside a run: the clock must allow what the run's
            // first send would have seen that it allows.
            if block.promise > 0 {
                let other = *refuse.get_or_insert_with(|| self.b.create_block());
                let allowance = self.reg(REGS_ALLOWANCE);
                let owed = self.b.use_var(self.owed);
                let with = self.b.ins().iadd_imm_s(owed, i64::from(block.promise));
                let may = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, allowance, with);
                self.guard(may, other);
            }
            for (k, _) in block.live.iter().enumerate().filter(|&(_, &live)| live) {
                let v = self.load_slot(k);
                // A closure the block takes as the values it holds: the
                // slot is known to hold it, made; it is the one there is
                // from here on ([`Emitter::realize`]).
                if let Some(n) = block.virt[k] {
                    let (f, o) = (Self::flags(), u.object);
                    for i in 0..usize::from(n) {
                        let word = i32::try_from(o.closure_copied + i).ok()?;
                        args.push(self.b.ins().load(I64, f, v, o.slots + 8 * word).into());
                    }
                    let real = self.real(block.known[k]?)?;
                    self.b.def_var(real, v);
                    continue;
                }
                args.push(v.into());
                if block.float[k] {
                    let other = *refuse.get_or_insert_with(|| self.b.create_block());
                    let (f, o) = (Self::flags(), u.object);
                    let tag = self.b.ins().band_imm_u(v, 1);
                    self.guard(tag, other);
                    let its = self.b.ins().load(I64, f, v, o.header);
                    let bits = self.b.ins().band_imm_u(its, o.code_mask as i64);
                    let float = self.b.ins().icmp_imm_u(IntCC::Equal, bits, o.float as i64);
                    self.guard(float, other);
                    args.push(self.b.ins().load(ir::types::F64, f, v, o.slots).into());
                }
            }
            self.b.ins().jump(main, &args);
            if let Some(other) = refuse {
                self.b.switch_to_block(other);
                self.b.set_cold_block(other);
                self.step(block.ip, block.depth, None)?;
            }
        }
        // An inlined method's block after a send: from the stack, when the
        // send called or the helper sent. What the block takes as a
        // number must be a Float there too (the send may have answered
        // anything): if it is not, the frames are written again and the
        // interpreter goes on.
        if let Some(stub) = self.stubs[index] {
            self.b.switch_to_block(stub);
            if block.shut {
                self.b.set_cold_block(stub);
                let state = State {
                    ip: block.ip,
                    slots: vec![Value::Param(0); block.depth],
                };
                self.trap(block, &state, None)?;
                let on = self.b.create_block();
                self.b.switch_to_block(on);
                self.b.set_cold_block(on);
            }

            let mut args: Vec<ir::BlockArg> = Vec::new();
            let mut refuse = None;
            // A block inside a run: the clock must allow what the run's
            // first send would have seen that it allows.
            if block.promise > 0 {
                let other = *refuse.get_or_insert_with(|| self.b.create_block());
                let allowance = self.reg(REGS_ALLOWANCE);
                let owed = self.b.use_var(self.owed);
                let with = self.b.ins().iadd_imm_s(owed, i64::from(block.promise));
                let may = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, allowance, with);
                self.guard(may, other);
            }
            for (k, _) in block.live.iter().enumerate().filter(|&(_, &live)| live) {
                let v = self.load_slot(k);
                // A closure the block takes as the values it holds: the
                // slot is known to hold it, made; it is the one there is
                // from here on ([`Emitter::realize`]).
                if let Some(n) = block.virt[k] {
                    let (f, o) = (Self::flags(), u.object);
                    for i in 0..usize::from(n) {
                        let word = i32::try_from(o.closure_copied + i).ok()?;
                        args.push(self.b.ins().load(I64, f, v, o.slots + 8 * word).into());
                    }
                    let real = self.real(block.known[k]?)?;
                    self.b.def_var(real, v);
                    continue;
                }
                args.push(v.into());
                if block.float[k] {
                    let other = *refuse.get_or_insert_with(|| self.b.create_block());
                    let (f, o) = (Self::flags(), u.object);
                    let tag = self.b.ins().band_imm_u(v, 1);
                    self.guard(tag, other);
                    let its = self.b.ins().load(I64, f, v, o.header);
                    let bits = self.b.ins().band_imm_u(its, o.code_mask as i64);
                    let float = self.b.ins().icmp_imm_u(IntCC::Equal, bits, o.float as i64);
                    self.guard(float, other);
                    args.push(self.b.ins().load(ir::types::F64, f, v, o.slots).into());
                }
            }
            self.b.ins().jump(main, &args);
            if let Some(other) = refuse {
                self.b.switch_to_block(other);
                self.b.set_cold_block(other);
                let state = State {
                    ip: block.ip,
                    slots: vec![Value::Param(0); block.depth],
                };
                self.trap(block, &state, None)?;
            }
        }
        self.b.switch_to_block(main);
        let given = self.b.block_params(main).to_vec();
        let mut given = given.into_iter();
        self.current = index;
        let mut raws = vec![None; block.live.len()];
        let mut parts = vec![None; block.live.len()];
        self.params = block
            .live
            .iter()
            .enumerate()
            .map(|(k, &live)| {
                if live && let Some(n) = block.virt[k] {
                    parts[k] = (0..n).map(|_| given.next()).collect();
                    return None;
                }
                let v = if live { given.next() } else { None };
                if live && block.float[k] {
                    raws[k] = given.next();
                }
                v
            })
            .collect();
        self.raw_params = raws;
        self.part_params = parts;
        for id in block.nodes.clone() {
            let node = &graph.nodes[id];
            let v = match node.op {
                Op::Nil => self.reg(REGS_NIL),
                Op::False => self.reg(REGS_FALSE),
                Op::True => self.reg(REGS_TRUE),
                Op::Receiver => self.frame_field(u.frame.receiver),
                Op::Mixin(0) => self.frame_field(u.frame.mixin),
                Op::Mixin(scope) => self.target(scope, TARGET_MIXIN)?,
                // A SmallInteger is its value shifted left by one.
                Op::Integer(n) => self.b.ins().iconst(I64, n << 1),
                Op::Literal(scope, i) => {
                    let literals = if scope == 0 {
                        self.frame_field(u.frame.literals)
                    } else {
                        self.target(scope, TARGET_LITERALS)?
                    };
                    let offset = i32::try_from(u.literal_base + 8 * i as i64).ok()?;
                    self.b.ins().load(I64, Self::flags(), literals, offset)
                }
                Op::Parameter(p) => {
                    let state = node.state.as_ref()?;
                    // Parameter p of n is n - p words past the first.
                    let count = self.b.use_var(self.arg_count);
                    let ok =
                        self.b
                            .ins()
                            .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, count, p as i64);
                    let (fast, slow) = (self.b.create_block(), self.b.create_block());
                    self.b.ins().brif(ok, fast, &[], slow, &[]);
                    self.b.switch_to_block(slow);
                    self.b.seal_block(slow);
                    self.b.set_cold_block(slow);
                    self.flush(block, state)?;
                    self.step(state.ip, state.slots.len(), None)?;
                    self.b.switch_to_block(fast);
                    self.b.seal_block(fast);
                    let args = self.b.use_var(self.args);
                    self.b.ins().load(I64, Self::flags(), args, -(8 * p as i32))
                }
                Op::Made { copied } => {
                    let state = node.state.as_ref()?;
                    let (ip, d) = (state.ip, state.slots.len());
                    let Some((_, 1, Flow::Closure { after, .. })) = effect(&u, ip) else {
                        return None;
                    };
                    let arity = (u.bytes[ip + 1] & 15) as usize;
                    let held = state.slots[d.checked_sub(copied)?..]
                        .iter()
                        .map(|&v| self.val(v))
                        .collect::<Option<Vec<_>>>()?;
                    let slow = self.b.create_block();
                    let c = if graph.lazy[id] {
                        self.count_closure(block.scope, ip, slow)?;
                        self.parts[id] = Some(held);
                        let none = self.b.ins().iconst(I64, 0);
                        self.b.def_var(self.real((block.scope, ip))?, none);
                        none
                    } else if block.scope == 0 {
                        self.make(ip, &held, arity, slow)
                    } else {
                        return None;
                    };
                    let on = self.b.create_block();
                    self.b.ins().jump(on, &[]);
                    // In an inlined method, where the clock does not
                    // allow it: made on the method's frame.
                    if block.scope != 0 {
                        self.b.switch_to_block(slow);
                        self.b.seal_block(slow);
                        self.b.set_cold_block(slow);
                        self.framed_closure(block, state, after)?;
                        self.b.switch_to_block(on);
                        self.b.seal_block(on);
                        self.values[id] = Some(c);
                        continue;
                    }
                    // No room, or no leave to allocate: the interpreter's,
                    // on the frame, which is also where the frame is
                    // entered at this instruction.
                    self.b.switch_to_block(slow);
                    self.b.seal_block(slow);
                    self.b.set_cold_block(slow);
                    self.flush(block, state)?;
                    let post = (*self.posts.get(ip)?)?;
                    self.b.ins().jump(post, &[]);
                    self.b.switch_to_block(post);
                    self.b.set_cold_block(post);
                    self.step(ip, d, Some(after))?;
                    self.b.switch_to_block(on);
                    self.b.seal_block(on);
                    c
                }
                Op::Copied { closure, index } => {
                    let o = u.object;
                    if graph.virt(self.current, closure).is_some() {
                        *self.held(closure)?.get(index)?
                    } else {
                        let closure = self.val(closure)?;
                        let word = i32::try_from(o.closure_copied + index).ok()?;
                        self.b
                            .ins()
                            .load(I64, Self::flags(), closure, o.slots + 8 * word)
                    }
                }
                Op::Indirect { vector, index } | Op::SetIndirect { vector, index, .. } => {
                    let state = node.state.as_ref()?;
                    let (f, o) = (Self::flags(), u.object);
                    let stored = match node.op {
                        Op::SetIndirect { value, .. } => Some(self.val(value)?),
                        _ => None,
                    };
                    let vector = self.val(vector)?;
                    // An Array (one that may be written) with the element.
                    let slow = self.b.create_block();
                    let tag = self.b.ins().band_imm_u(vector, 1);
                    self.guard(tag, slow);
                    let header = self.b.ins().load(I64, f, vector, o.header);
                    let mask = if stored.is_some() {
                        o.array_writable_mask
                    } else {
                        o.array_mask
                    };
                    let bits = self.b.ins().band_imm_u(header, mask as i64);
                    let array = self.b.ins().icmp_imm_u(IntCC::Equal, bits, o.array as i64);
                    self.guard(array, slow);
                    let size = self.b.ins().load(ir::types::I32, f, vector, o.size);
                    let has =
                        self.b
                            .ins()
                            .icmp_imm_u(IntCC::UnsignedGreaterThan, size, index as i64);
                    self.guard(has, slow);
                    let offset = o.slots + 8 * i32::try_from(index).ok()?;
                    let v = match stored {
                        Some(v) => {
                            self.barrier(vector)?;
                            self.b.ins().store(f, v, vector, offset);
                            v
                        }
                        None => self.b.ins().load(I64, f, vector, offset),
                    };
                    let on = self.b.create_block();
                    self.b.ins().jump(on, &[]);
                    // Anything else: the interpreter's.
                    self.b.switch_to_block(slow);
                    self.b.seal_block(slow);
                    self.b.set_cold_block(slow);
                    self.flush(block, state)?;
                    self.trap(block, state, None)?;
                    self.b.switch_to_block(on);
                    self.b.seal_block(on);
                    v
                }
                Op::Small { k, x, y } => {
                    let next = node.state.as_ref()?.ip + 1;
                    // A Float kept as a number is no SmallInteger (the
                    // word beside it may be 0): the send.
                    let floats = graph.float(index, x) || graph.float(index, y);
                    let (x, y) = (self.val(x)?, self.val(y)?);
                    let (slow, done) = (self.b.create_block(), self.b.create_block());
                    self.b.append_block_param(done, I64);
                    if graph.floats[id] != 0 {
                        self.b.append_block_param(done, ir::types::F64);
                    }
                    if floats {
                        self.b.ins().jump(slow, &[]);
                    } else if graph.floats[id] != 0 {
                        // Compiled for Floats, on the word of its
                        // feedback alone: two SmallIntegers, which leave
                        // none, have the code compiled again without
                        // that. The helper sends, this once.
                        let both = self.b.ins().bor(x, y);
                        let tag = self.b.ins().band_imm_u(both, 1);
                        let small = self.b.create_block();
                        self.b.ins().brif(tag, slow, &[], small, &[]);
                        self.b.switch_to_block(small);
                        self.b.seal_block(small);
                        self.b.set_cold_block(small);
                        let helper = self.b.ins().iconst(I64, u.not_float as usize as i64);
                        let code = self.b.ins().iconst(I64, self.u.index as i64);
                        self.tally();
                        self.b.ins().call_indirect(
                            self.entry_signature,
                            helper,
                            &[self.regs, code],
                        );
                        self.b.ins().jump(slow, &[]);
                    } else {
                        let v = self.small(176 + k, x, y, slow);
                        self.b.ins().jump(done, &[v.into()]);
                    }
                    // Other operands: the send.
                    self.b.switch_to_block(slow);
                    self.b.seal_block(slow);
                    return self.send(index, id, done, next);
                }
                Op::Send { .. } => {
                    let state = node.state.as_ref()?;
                    let next = state.ip + instruction_length(u.bytes[state.ip]);
                    let done = self.b.create_block();
                    self.b.append_block_param(done, I64);
                    if graph.floats[id] != 0 {
                        self.b.append_block_param(done, ir::types::F64);
                    }
                    return self.send(index, id, done, next);
                }
            };
            self.values[id] = Some(v);
        }
        match &block.end {
            End::Jump(to) => {
                let (on, args) = self.pass(block.edges.first()?)?;
                // A return from an inlined method or body, or from
                // several ([`Graph::thread`]).
                let stays = graph.chain(graph.blocks[*to].scope);
                for &s in graph.chain(block.scope).iter().rev() {
                    if stays.contains(&s) {
                        break;
                    }
                    self.retire(s)?;
                }
                self.b.ins().jump(on, &args);
                self.settle()?;
            }
            // A send ends its block itself.
            End::Framed(_) => return None,
            // Branches on true and false; anything else is the helper's.
            End::Branch { on, state, .. } => {
                let v = self.val(*state.slots.last()?)?;
                let taken = self.pass(block.edges.first()?)?;
                let fall = self.pass(block.edges.get(1)?)?;
                let (if_true, if_false) = if *on { (taken, fall) } else { (fall, taken) };
                let truth = self.reg(REGS_TRUE);
                let falsity = self.reg(REGS_FALSE);
                let is_true = self.b.ins().icmp(IntCC::Equal, v, truth);
                let other = self.b.create_block();
                self.b
                    .ins()
                    .brif(is_true, if_true.0, &if_true.1, other, &[]);
                self.b.switch_to_block(other);
                self.b.seal_block(other);
                let is_false = self.b.ins().icmp(IntCC::Equal, v, falsity);
                let slow = self.b.create_block();
                self.b
                    .ins()
                    .brif(is_false, if_false.0, &if_false.1, slow, &[]);
                self.b.switch_to_block(slow);
                self.b.seal_block(slow);
                self.b.set_cold_block(slow);
                // A non-boolean: where the frame goes then is not known here.
                self.flush(block, state)?;
                self.trap(block, state, None)?;
                self.settle()?;
            }
            End::Return(answer) => {
                let result = match answer {
                    Answer::Nil => self.reg(REGS_NIL),
                    Answer::False => self.reg(REGS_FALSE),
                    Answer::True => self.reg(REGS_TRUE),
                    Answer::Receiver => self.frame_field(u.frame.receiver),
                    Answer::Value(v) => self.val(*v)?,
                };
                self.ret(result);
            }
            End::Closure { state, next } => self.framed_closure(block, state, *next)?,
            End::Home { answer, state } => {
                let (f, o, fl) = (Self::flags(), u.object, u.frame);
                let slow = self.b.create_block();
                let zero = self.b.ins().iconst(I64, 0);
                let chain = graph.chain(block.scope);
                let home = graph.scopes[block.scope].home;
                // Where the home is in the chain: the frames from there on
                // are returned from; none for the frame compiled.
                let from = chain.iter().position(|&s| s == home);
                if home == 0 {
                    // The frame is the home if it is a method's: the
                    // closure was made by it.
                    let own = self.frame_field(fl.closure);
                    let is = self.b.ins().icmp(IntCC::Equal, own, zero);
                    self.guard(is, slow);
                }
                // The frames there would be between: none of a method a
                // return may not pass.
                let stops = [REGS_ENSURE, REGS_SIMULATION_ROOT, REGS_CALLBACK_DISPATCH];
                let between = from.map_or(0, |k| k + 1)..chain.len().checked_sub(1)?;
                for &s in chain.get(between)? {
                    let of = graph.scopes[s].home;
                    let method = if of != 0 {
                        let method = self.target(of, TARGET_METHOD)?;
                        self.guard(method, slow);
                        method
                    } else {
                        self.frame_field(fl.method)
                    };
                    for stop in stops {
                        let stop = self.reg(stop);
                        let other = self.b.ins().icmp(IntCC::NotEqual, method, stop);
                        self.guard(other, slow);
                    }
                    let header = self.b.ins().load(I64, f, method, o.header);
                    let marked = self.b.ins().band_imm_u(header, o.simulation_root as i64);
                    let plain = self.b.ins().icmp(IntCC::Equal, marked, zero);
                    self.guard(plain, slow);
                }
                for &s in chain.get(from.unwrap_or(0)..)?.iter().rev() {
                    self.retire(s)?;
                }
                match block.edges.first() {
                    // On in the caller of the inlined home.
                    Some(edge) => {
                        let (on, args) = self.pass(edge)?;
                        self.b.ins().jump(on, &args);
                        self.settle()?;
                    }
                    None => {
                        let result = match answer {
                            Answer::Nil => self.reg(REGS_NIL),
                            Answer::False => self.reg(REGS_FALSE),
                            Answer::True => self.reg(REGS_TRUE),
                            Answer::Receiver => self.frame_field(fl.receiver),
                            Answer::Value(v) => self.val(*v)?,
                        };
                        self.ret(result);
                    }
                }
                self.b.switch_to_block(slow);
                self.b.seal_block(slow);
                self.b.set_cold_block(slow);
                self.flush(block, state)?;
                self.trap(block, state, None)?;
            }
            End::Out { state, .. } => {
                self.flush(block, state)?;
                let post = (*self.posts.get(state.ip)?)?;
                self.b.ins().jump(post, &[]);
                self.b.switch_to_block(post);
                self.out(state.ip)?;
            }
        }
        Some(())
    }

    /// The instruction of `state`, in an inlined method or body, makes a
    /// closure on the method's frame ([`End::Closure`]): the frame is
    /// written, the closure made in line on the stack, and the code goes
    /// on at `next` from what the stack holds.
    fn framed_closure(&mut self, block: &Block, state: &State, next: usize) -> Option<()> {
        let u = self.units[block.scope];
        let scope = &self.graph.scopes[block.scope];
        let Some((copied, 1, Flow::Closure { .. })) = effect(&u, state.ip) else {
            return None;
        };
        let arity = (u.bytes[state.ip + 1] & 15) as usize;
        self.flush(block, state)?;
        // The method's frame, written but not pushed, is the frame the
        // closure is made in.
        let callee = self.record(block.scope, state, state.ip)?;
        let base = self.b.use_var(self.base);
        let locals = self.b.ins().iadd_imm_s(base, 8 * scope.base as i64);
        self.b.def_var(self.frame, callee);
        self.b.def_var(self.base, locals);
        let d = state.slots.len().checked_sub(scope.base)?;
        self.max_depth = self.max_depth.max(state.slots.len() + 1);
        self.closure(block.scope, state.ip, d, copied, arity, next)
    }

    /// A word of the table's entry for the code of the method inlined as
    /// `scope`: its literals or its mixin. The entry is there: the code
    /// that went to the method's blocks saw that it was.
    fn target(&mut self, scope: usize, field: i64) -> Option<ir::Value> {
        let code = self
            .u
            .inlines
            .get(self.graph.scopes.get(scope)?.inline?)?
            .code;
        let offset = i64::try_from(code).ok()?.checked_mul(TARGET_SIZE)? + field;
        let targets = self.reg(REGS_TARGETS);
        Some(
            self.b
                .ins()
                .load(I64, Self::flags(), targets, i32::try_from(offset).ok()?),
        )
    }

    /// Common send `opcode` of `x` and `y`: answers the result where both
    /// are SmallIntegers and it is one, with the interpreter's conditions;
    /// else goes to `slow`.
    fn small(&mut self, opcode: u8, x: ir::Value, y: ir::Value, slow: ir::Block) -> ir::Value {
        let both = self.b.ins().bor(x, y);
        let tag = self.b.ins().band_imm_u(both, 1);
        let fast = self.b.create_block();
        self.b.ins().brif(tag, slow, &[], fast, &[]);
        self.b.switch_to_block(fast);
        self.b.seal_block(fast);
        match opcode {
            176 | 177 => {
                let (v, overflow) = if opcode == 176 {
                    self.b.ins().sadd_overflow(x, y)
                } else {
                    self.b.ins().ssub_overflow(x, y)
                };
                let on = self.b.create_block();
                self.b.ins().brif(overflow, slow, &[], on, &[]);
                self.b.switch_to_block(on);
                self.b.seal_block(on);
                v
            }
            // `*`: the product of one operand's value and the other as it
            // is, if it is a SmallInteger.
            178 => {
                let a = self.b.ins().sshr_imm_u(x, 1);
                let low = self.b.ins().imul(a, y);
                let high = self.b.ins().smulhi(a, y);
                let sign = self.b.ins().sshr_imm_u(low, 63);
                let fits = self.b.ins().icmp(IntCC::Equal, high, sign);
                self.guard(fits, slow);
                low
            }
            // `//` and `\\`, which round down: for a divisor other than 0
            // and -1 (whose quotient may not be a SmallInteger).
            179 | 180 => {
                let zero = self.b.ins().icmp_imm_u(IntCC::NotEqual, y, 0);
                self.guard(zero, slow);
                let minus = self.b.ins().icmp_imm_s(IntCC::NotEqual, y, -2);
                self.guard(minus, slow);
                // The remainder of the operands as they are is that of
                // their values, as a SmallInteger.
                let r = self.b.ins().srem(x, y);
                let signs = self.b.ins().bxor(r, y);
                let differ = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, signs, 0);
                let some = self.b.ins().icmp_imm_u(IntCC::NotEqual, r, 0);
                let down = self.b.ins().band(differ, some);
                if opcode == 179 {
                    let q = self.b.ins().sdiv(x, y);
                    let lower = self.b.ins().iadd_imm_s(q, -1);
                    let q = self.b.ins().select(down, lower, q);
                    self.b.ins().ishl_imm_u(q, 1)
                } else {
                    let other = self.b.ins().iadd(r, y);
                    self.b.ins().select(down, other, r)
                }
            }
            // `<<` by 0 to 62 bits, if nothing is lost.
            181 => {
                let within = self
                    .b
                    .ins()
                    .icmp_imm_u(IntCC::UnsignedLessThanOrEqual, y, 2 * 62);
                self.guard(within, slow);
                let by = self.b.ins().ushr_imm_u(y, 1);
                let v = self.b.ins().ishl(x, by);
                let back = self.b.ins().sshr(v, by);
                let kept = self.b.ins().icmp(IntCC::Equal, back, x);
                self.guard(kept, slow);
                v
            }
            // `>>` of a SmallInteger that is not negative, by 0 to 63
            // bits.
            182 => {
                let positive = self
                    .b
                    .ins()
                    .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, x, 0);
                self.guard(positive, slow);
                let within = self
                    .b
                    .ins()
                    .icmp_imm_u(IntCC::UnsignedLessThanOrEqual, y, 2 * 63);
                self.guard(within, slow);
                let by = self.b.ins().ushr_imm_u(y, 1);
                // The value of the receiver, shifted: at most 62 bits, so
                // by 63 it is 0.
                let a = self.b.ins().ushr_imm_u(x, 1);
                let a = self.b.ins().ushr(a, by);
                self.b.ins().ishl_imm_u(a, 1)
            }
            183 => self.b.ins().band(x, y),
            184 => self.b.ins().bor(x, y),
            _ => {
                let condition = match opcode {
                    185 => IntCC::SignedLessThan,
                    186 => IntCC::SignedGreaterThan,
                    187 => IntCC::SignedLessThanOrEqual,
                    188 => IntCC::SignedGreaterThanOrEqual,
                    _ => IntCC::Equal,
                };
                let test = self.b.ins().icmp(condition, x, y);
                let truth = self.reg(REGS_TRUE);
                let falsity = self.reg(REGS_FALSE);
                self.b.ins().select(test, truth, falsity)
            }
        }
    }

    /// A return from the frame: `result` goes where the receiver was and
    /// the frame is popped here. An activation that names the frame is
    /// told the frame is gone. The frame's slots are not written: nothing
    /// reads them again.
    fn ret(&mut self, result: ir::Value) {
        let u = self.u;
        let f = Self::flags();
        let o = u.object;
        let frame = self.b.use_var(self.frame);
        let activation = self.b.ins().load(I64, f, frame, u.frame.activation);
        let (retire, pop) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(activation, retire, &[], pop, &[]);
        self.b.switch_to_block(retire);
        self.b.seal_block(retire);
        // SmallInteger -1.
        let gone = self.b.ins().iconst(I64, -2);
        self.b
            .ins()
            .store(f, gone, activation, o.slots + 8 * o.activation_frame as i32);
        self.b.ins().jump(pop, &[]);
        self.b.switch_to_block(pop);
        self.b.seal_block(pop);
        let bp = self.b.ins().load(I64, f, frame, u.frame.bp);
        let stack = self.reg(REGS_STACK);
        let bp8 = self.b.ins().ishl_imm_u(bp, 3);
        let at = self.b.ins().iadd(stack, bp8);
        self.b.ins().store(f, result, at, 0);
        let sp = self.b.ins().iadd_imm_s(bp, 1);
        self.b.ins().store(f, sp, self.regs, REGS_SP);
        let below = self.b.ins().iadd_imm_s(frame, -i64::from(u.frame.size));
        self.b.ins().store(f, below, self.regs, REGS_FRAME);
        let returned = self.b.ins().iconst(I64, RETURNED as i64);
        // The frame is gone: an activation counted for it is never made.
        self.tally_clock();
        self.b.ins().return_(&[returned]);
    }
    /// The instruction at `ip`, one that ends its block with
    /// [`End::Out`], on the frame, which holds every slot: what the site's
    /// feedback says the send does, an allocation written here, or the
    /// helper. Where the frame goes on, the code goes to that
    /// instruction's entry.
    fn out(&mut self, ip: usize) -> Option<()> {
        let u = self.u;
        let bytes = u.bytes;
        let opcode = bytes[ip];
        let len = instruction_length(opcode);
        let next = ip + len;
        let d = self.depth[ip] as usize;
        let b1 = if len > 1 { bytes[ip + 1] as usize } else { 0 };
        let b2 = if len > 2 { bytes[ip + 2] as usize } else { 0 };
        let (_, _, flow) = effect(u, ip)?;
        match opcode {
            // A local kept in an Array that closures share: read or
            // written there, if it is an Array (that may be written) with
            // that element.
            op::PUSH_INDIRECT_LOCAL
            | op::POP_INTO_INDIRECT_LOCAL
            | op::STORE_INTO_INDIRECT_LOCAL => {
                let f = Self::flags();
                let o = u.object;
                let push = opcode == op::PUSH_INDIRECT_LOCAL;
                let limit = if push { d } else { d.checked_sub(1)? };
                if b2 >= limit {
                    return None;
                }
                let vector = self.load_slot(b2);
                let slow = self.b.create_block();
                let tag = self.b.ins().band_imm_u(vector, 1);
                self.guard(tag, slow);
                let header = self.b.ins().load(I64, f, vector, o.header);
                let mask = if push {
                    o.array_mask
                } else {
                    o.array_writable_mask
                };
                let bits = self.b.ins().band_imm_u(header, mask as i64);
                let array = self.b.ins().icmp_imm_u(IntCC::Equal, bits, o.array as i64);
                self.guard(array, slow);
                let size = self.b.ins().load(ir::types::I32, f, vector, o.size);
                let has = self
                    .b
                    .ins()
                    .icmp_imm_u(IntCC::UnsignedGreaterThan, size, b1 as i64);
                self.guard(has, slow);
                let offset = o.slots + 8 * b1 as i32;
                if push {
                    let v = self.b.ins().load(I64, f, vector, offset);
                    self.store_slot(d, v);
                } else {
                    let v = self.load_slot(d - 1);
                    self.barrier(vector)?;
                    self.b.ins().store(f, v, vector, offset);
                }
                self.next(next)?;
                self.b.switch_to_block(slow);
                self.b.seal_block(slow);
                self.b.set_cold_block(slow);
                self.step(ip, d, Some(next))?;
            }
            // An Array of nils, or of the operands on top: written here
            // in the nursery, if compiled code may allocate it.
            op::PUSH_NEW_ARRAY | op::PUSH_NEW_ARRAY_WITH_ELEMENTS => {
                let f = Self::flags();
                let o = u.object;
                let taken = if opcode == op::PUSH_NEW_ARRAY { 0 } else { b1 };
                let result = d.checked_sub(taken)?;
                let slow = self.b.create_block();
                let first = self.reg(REGS_ARRAY_HEADER);
                self.guard(first, slow);
                let bytes = self.b.ins().iconst(I64, 16 + 8 * b1 as i64);
                self.reserve(bytes, 1, slow);
                let fresh = self.take(bytes);
                self.b.ins().store(f, first, fresh, o.header);
                let count = self.b.ins().iconst(I64, b1 as i64);
                self.b.ins().store(f, count, fresh, o.size);
                if taken == 0 {
                    let nil = self.reg(REGS_NIL);
                    for k in 0..b1 {
                        self.b.ins().store(f, nil, fresh, o.slots + 8 * k as i32);
                    }
                } else {
                    for k in 0..b1 {
                        let v = self.load_slot(result + k);
                        self.b.ins().store(f, v, fresh, o.slots + 8 * k as i32);
                    }
                }
                self.store_slot(result, fresh);
                self.next(next)?;
                self.b.switch_to_block(slow);
                self.b.seal_block(slow);
                self.b.set_cold_block(slow);
                self.step(ip, d, Some(next))?;
            }
            // A closure: the frame's activation, made now if nothing has
            // asked for it yet, and the closure itself, both written here
            // in the nursery.
            op::PUSH_CLOSURE => {
                let Flow::Closure { copied, after } = flow else {
                    return None;
                };
                if after > bytes.len() {
                    return None;
                }
                self.closure(0, ip, d, copied, b1 & 15, after)?;
            }
            // A non-local return, in a closure's frame whose home method's
            // frame is alive below with nothing in between that must see
            // the return (`ensure:`) or stops it: every frame from this
            // one down to the home's is popped, its activation told so,
            // and the result goes where the home's receiver was. Anything
            // else is the helper's.
            171..=175 => {
                let f = Self::flags();
                let o = u.object;
                let fl = u.frame;
                let size = i64::from(fl.size);
                let word = |k: usize| o.slots + 8 * k as i32;
                let slow = self.b.create_block();
                let frame = self.b.use_var(self.frame);
                let result = match opcode {
                    171 => self.reg(REGS_NIL),
                    172 => self.reg(REGS_FALSE),
                    173 => self.reg(REGS_TRUE),
                    174 => self.frame_field(fl.receiver),
                    _ => self.load_slot(d.checked_sub(1)?),
                };
                let closure = self.b.ins().load(I64, f, frame, fl.closure);
                self.guard(closure, slow);
                let nil = self.reg(REGS_NIL);
                // The home method's activation: the one that made the
                // closure, or the one that made the closure that one runs,
                // and so on outward.
                let at = self.b.declare_var(I64);
                self.b.def_var(at, closure);
                let (head, found) = (self.b.create_block(), self.b.create_block());
                self.b.ins().jump(head, &[]);
                self.b.switch_to_block(head);
                let c = self.b.use_var(at);
                let tag = self.b.ins().band_imm_u(c, 1);
                self.guard(tag, slow);
                let header = self.b.ins().load(I64, f, c, o.header);
                let code = self.b.ins().band_imm_u(header, o.code_mask as i64);
                let is = self
                    .b
                    .ins()
                    .icmp_imm_u(IntCC::Equal, code, o.closure as i64);
                self.guard(is, slow);
                let a = self.b.ins().load(I64, f, c, word(o.closure_defining));
                let tag = self.b.ins().band_imm_u(a, 1);
                self.guard(tag, slow);
                let header = self.b.ins().load(I64, f, a, o.header);
                let code = self.b.ins().band_imm_u(header, o.code_mask as i64);
                let is = self
                    .b
                    .ins()
                    .icmp_imm_u(IntCC::Equal, code, o.activation as i64);
                self.guard(is, slow);
                let outer = self.b.ins().load(I64, f, a, word(o.activation_closure));
                self.b.def_var(at, outer);
                let home = self.b.ins().icmp(IntCC::Equal, outer, nil);
                self.b.ins().brif(home, found, &[], head, &[]);
                self.b.seal_block(head);
                self.b.switch_to_block(found);
                self.b.seal_block(found);
                // Its frame's serial number, a SmallInteger; -1 once the
                // frame is gone.
                let serial = self.b.ins().load(I64, f, a, word(o.activation_frame));
                let zero = self.b.ins().iconst(I64, 0);
                let alive = self
                    .b
                    .ins()
                    .icmp(IntCC::SignedGreaterThanOrEqual, serial, zero);
                self.guard(alive, slow);
                // The frames below this one, down to that frame.
                let frames = self.reg(REGS_FRAMES);
                let ensure = self.reg(REGS_ENSURE);
                let root = self.reg(REGS_SIMULATION_ROOT);
                let dispatch = self.reg(REGS_CALLBACK_DISPATCH);
                let p = self.b.declare_var(I64);
                let below = self.b.ins().iadd_imm_s(frame, -size);
                self.b.def_var(p, below);
                let (head, cut) = (self.b.create_block(), self.b.create_block());
                self.b.ins().jump(head, &[]);
                self.b.switch_to_block(head);
                let q = self.b.use_var(p);
                let within = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, q, frames);
                self.guard(within, slow);
                let its = self.b.ins().load(I64, f, q, fl.serial);
                let its = self.b.ins().ishl_imm_u(its, 1);
                let pass = self.b.create_block();
                let same = self.b.ins().icmp(IntCC::Equal, its, serial);
                self.b.ins().brif(same, cut, &[], pass, &[]);
                self.b.switch_to_block(pass);
                self.b.seal_block(pass);
                let method = self.b.ins().load(I64, f, q, fl.method);
                for stop in [ensure, root, dispatch] {
                    let other = self.b.ins().icmp(IntCC::NotEqual, method, stop);
                    self.guard(other, slow);
                }
                let header = self.b.ins().load(I64, f, method, o.header);
                let marked = self.b.ins().band_imm_u(header, o.simulation_root as i64);
                let plain = self.b.ins().icmp(IntCC::Equal, marked, zero);
                self.guard(plain, slow);
                let lower = self.b.ins().iadd_imm_s(q, -size);
                self.b.def_var(p, lower);
                self.b.ins().jump(head, &[]);
                self.b.seal_block(head);
                self.b.switch_to_block(cut);
                self.b.seal_block(cut);
                let home = q;
                // From here the return happens.
                let gone = self.b.ins().iconst(I64, -2);
                self.b.def_var(p, frame);
                let (head, retire, after, done) = (
                    self.b.create_block(),
                    self.b.create_block(),
                    self.b.create_block(),
                    self.b.create_block(),
                );
                self.b.ins().jump(head, &[]);
                self.b.switch_to_block(head);
                let q = self.b.use_var(p);
                let activation = self.b.ins().load(I64, f, q, fl.activation);
                self.b.ins().brif(activation, retire, &[], after, &[]);
                self.b.switch_to_block(retire);
                self.b.seal_block(retire);
                self.b
                    .ins()
                    .store(f, gone, activation, word(o.activation_frame));
                self.b.ins().jump(after, &[]);
                self.b.switch_to_block(after);
                self.b.seal_block(after);
                let lower = self.b.ins().iadd_imm_s(q, -size);
                self.b.def_var(p, lower);
                let more = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, lower, home);
                self.b.ins().brif(more, head, &[], done, &[]);
                self.b.seal_block(head);
                self.b.switch_to_block(done);
                self.b.seal_block(done);
                let bp = self.b.ins().load(I64, f, home, fl.bp);
                let stack = self.reg(REGS_STACK);
                let bp8 = self.b.ins().ishl_imm_u(bp, 3);
                let to = self.b.ins().iadd(stack, bp8);
                self.b.ins().store(f, result, to, 0);
                let sp = self.b.ins().iadd_imm_s(bp, 1);
                self.b.ins().store(f, sp, self.regs, REGS_SP);
                let below = self.b.ins().iadd_imm_s(home, -size);
                self.b.ins().store(f, below, self.regs, REGS_FRAME);
                let unwound = self.b.ins().iconst(I64, UNWOUND as i64);
                self.tally();
                self.b.ins().return_(&[unwound]);
                self.b.switch_to_block(slow);
                self.b.seal_block(slow);
                self.b.set_cold_block(slow);
                self.step(ip, d, None)?;
            }
            // The helper's: sends, arrays and the rest.
            _ => {
                let expected = match flow {
                    Flow::Next => Some(next),
                    Flow::Closure { after, .. } => Some(after),
                    Flow::Leave => None,
                    Flow::Jump(_) | Flow::Branch(_) => return None,
                };
                self.step(ip, d, expected)?;
            }
        }
        Some(())
    }

    /// A closure of the frame the variables name, made here: the one the
    /// instruction at `ip` makes, holding `held` and taking `arity`
    /// arguments. The frame's activation makes it, and is made first if
    /// the frame has none. Nothing is read from the frame's slots or
    /// written to them. With no room in the nursery, or no leave to
    /// allocate, to `slow`, nothing changed.
    fn make(&mut self, ip: usize, held: &[ir::Value], arity: usize, slow: ir::Block) -> ir::Value {
        let u = self.u;
        let next = ip + 4;
        let (f, o, fl) = (Self::flags(), u.object, u.frame);
        let word = |k: usize| o.slots + 8 * k as i32;
        let activation_header = self.reg(REGS_ACTIVATION_HEADER);
        self.guard(activation_header, slow);
        let closure_header = self.reg(REGS_CLOSURE_HEADER);
        self.guard(closure_header, slow);
        let copied = held.len();
        let closure_words = 2 + o.closure_copied + copied;
        let most = 8 * (2 + o.activation_words + closure_words) as i64;
        let most = self.b.ins().iconst(I64, most);
        self.reserve(most, 2, slow);
        let frame = self.b.use_var(self.frame);
        let have = self.b.ins().load(I64, f, frame, fl.activation);
        let (make, made) = (self.b.create_block(), self.b.create_block());
        self.b.append_block_param(made, I64);
        self.b.ins().brif(have, made, &[have.into()], make, &[]);
        self.b.switch_to_block(make);
        self.b.seal_block(make);
        let bytes_a = self
            .b
            .ins()
            .iconst(I64, 8 * (2 + o.activation_words) as i64);
        let a = self.take(bytes_a);
        self.b.ins().store(f, activation_header, a, o.header);
        let size = self.b.ins().iconst(I64, o.activation_words as i64);
        self.b.ins().store(f, size, a, o.size);
        let serial = self.b.ins().load(I64, f, frame, fl.serial);
        let serial = self.b.ins().ishl_imm_u(serial, 1);
        let method = self.b.ins().load(I64, f, frame, fl.method);
        let receiver = self.b.ins().load(I64, f, frame, fl.receiver);
        let closure = self.b.ins().load(I64, f, frame, fl.closure);
        let nil = self.reg(REGS_NIL);
        let closure = self.b.ins().select(closure, closure, nil);
        let zero = self.b.ins().iconst(I64, 0);
        for k in 0..o.activation_words {
            let v = if k == o.activation_frame {
                serial
            } else if k == o.activation_method {
                method
            } else if k == o.activation_receiver {
                receiver
            } else if k == o.activation_closure {
                closure
            } else {
                zero
            };
            self.b.ins().store(f, v, a, word(k));
        }
        self.b.ins().store(f, a, frame, fl.activation);
        self.b.ins().jump(made, &[a.into()]);
        self.b.switch_to_block(made);
        self.b.seal_block(made);
        let defining = self.b.block_params(made)[0];
        let bytes_c = self.b.ins().iconst(I64, 8 * closure_words as i64);
        let c = self.take(bytes_c);
        self.b.ins().store(f, closure_header, c, o.header);
        let size = self.b.ins().iconst(I64, (o.closure_copied + copied) as i64);
        self.b.ins().store(f, size, c, o.size);
        self.b.ins().store(f, defining, c, word(o.closure_defining));
        let start = self.b.ins().iconst(I64, (next as i64) << 1);
        self.b.ins().store(f, start, c, word(o.closure_initial_ip));
        let count = self.b.ins().iconst(I64, (arity as i64) << 1);
        self.b.ins().store(f, count, c, word(o.closure_num_args));
        for (k, &v) in held.iter().enumerate() {
            self.b.ins().store(f, v, c, word(o.closure_copied + k));
        }
        c
    }

    /// Makes a closure in line: the instruction at `ip` of the method of
    /// `scope`, whose frame the variables name and whose stack holds its
    /// `d` slots. The closure holds the top `copied` of them, takes
    /// `arity` arguments, and its body ends before `after`, where the
    /// code goes on from the stack. The frame's activation makes the
    /// closure, and is made first if the frame has none. With no room in
    /// the nursery, the helper's.
    ///
    /// For an inlined scope the frame is the one [`Emitter::record`]
    /// wrote, not yet pushed: it is pushed only for the helper.
    fn closure(
        &mut self,
        scope: usize,
        ip: usize,
        d: usize,
        copied: usize,
        arity: usize,
        after: usize,
    ) -> Option<()> {
        let u = self.u;
        let f = Self::flags();
        if copied > d {
            return None;
        }
        let slow = self.b.create_block();
        let frame = self.b.use_var(self.frame);
        let held: Vec<ir::Value> = (0..copied)
            .map(|k| self.load_slot(d - copied + k))
            .collect();
        let c = self.make(ip, &held, arity, slow);
        self.store_slot(d - copied, c);
        if scope == 0 {
            self.next(after)?;
        } else {
            // The frame compiled is still the top one.
            self.reload();
            let on = self.graph.block_at(scope, after)?;
            let stub = (*self.stubs.get(on)?)?;
            self.b.ins().jump(stub, &[]);
        }
        self.b.switch_to_block(slow);
        self.b.seal_block(slow);
        self.b.set_cold_block(slow);
        if scope == 0 {
            return self.step(ip, d, Some(after));
        }
        self.b.ins().store(f, frame, self.regs, REGS_FRAME);
        let helper = self.b.ins().iconst(I64, u.step as usize as i64);
        let at = self.b.ins().iconst(I64, ip as i64);
        let depth = self.b.ins().iconst(I64, d as i64);
        let expected = self.b.ins().iconst(I64, after as i64);
        self.tally();
        let call = self.b.ins().call_indirect(
            self.step_signature,
            helper,
            &[self.regs, at, depth, expected],
        );
        let status = self.b.inst_results(call)[0];
        let on = self.b.create_block();
        self.b.ins().brif(status, self.leave, &[], on, &[]);
        self.b.switch_to_block(on);
        self.b.seal_block(on);
        self.back(scope, after)
    }

    /// Goes on if compiled code may allocate `objects` objects of `bytes`
    /// bytes in all here; else to `slow`. Nothing is changed.
    fn reserve(&mut self, bytes: ir::Value, objects: i64, slow: ir::Block) {
        self.tally();
        let allowance = self.reg(REGS_ALLOWANCE);
        let may = self
            .b
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, allowance, objects);
        self.guard(may, slow);
        let at = self.reg(REGS_ALLOC);
        let limit = self.reg(REGS_ALLOC_LIMIT);
        let end = self.b.ins().iadd(at, bytes);
        let fits = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, end, limit);
        self.guard(fits, slow);
    }

    /// Allocates an object of `bytes` bytes, for which [`Emitter::reserve`]
    /// found room, and answers the reference to it. The caller writes its
    /// every word.
    fn take(&mut self, bytes: ir::Value) -> ir::Value {
        let f = Self::flags();
        let at = self.reg(REGS_ALLOC);
        let end = self.b.ins().iadd(at, bytes);
        self.b.ins().store(f, end, self.regs, REGS_ALLOC);
        let allowance = self.reg(REGS_ALLOWANCE);
        let less = self.b.ins().iadd_imm_s(allowance, -1);
        self.b.ins().store(f, less, self.regs, REGS_ALLOWANCE);
        // A reference is the header's address, tagged.
        self.b
            .ins()
            .iadd_imm_s(at, -i64::from(self.u.object.header))
    }

    /// Fills the `bytes` bytes of slots of the fresh object `key` with nil.
    fn fill(&mut self, key: ir::Value, bytes: ir::Value) {
        let f = Self::flags();
        let nil = self.reg(REGS_NIL);
        let (head, body, done) = (
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
        );
        let at = self.b.declare_var(I64);
        let zero = self.b.ins().iconst(I64, 0);
        self.b.def_var(at, zero);
        self.b.ins().jump(head, &[]);
        self.b.switch_to_block(head);
        let i = self.b.use_var(at);
        let more = self.b.ins().icmp(IntCC::UnsignedLessThan, i, bytes);
        self.b.ins().brif(more, body, &[], done, &[]);
        self.b.switch_to_block(body);
        self.b.seal_block(body);
        let to = self.b.ins().iadd(key, i);
        self.b.ins().store(f, nil, to, self.u.object.slots);
        let after = self.b.ins().iadd_imm_s(i, 8);
        self.b.def_var(at, after);
        self.b.ins().jump(head, &[]);
        self.b.seal_block(head);
        self.b.switch_to_block(done);
        self.b.seal_block(done);
    }

    /// Goes on if `condition` holds; else to `slow`.
    fn guard(&mut self, condition: ir::Value, slow: ir::Block) {
        let on = self.b.create_block();
        self.b.ins().brif(condition, on, &[], slow, &[]);
        self.b.switch_to_block(on);
        self.b.seal_block(on);
    }

    /// The send being generated, from its site's feedback: the receiver's
    /// lineage picks a case, whose action happens in line, on values where
    /// it needs no frame ([`Emitter::answer`]); no case, or an action that
    /// finds what it does not cover, and the helper sends.
    fn site(&mut self, s: &Site, d: usize, next: usize) -> Option<()> {
        let o = self.u.object;
        let f = Self::flags();
        let n = s.args;
        // A receiver that is a Float kept as a number: the case that is
        // for a Float, if it works on the number; no dispatch (the word
        // beside the number may be 0).
        if s.ordinary {
            let send = self.send?;
            let state = self.graph.nodes[send.node].state.as_ref()?;
            let v = *state.slots.get(d.checked_sub(1 + n)?)?;
            // A receiver that is a closure not made: the send calls it,
            // and its body is inlined.
            if self.graph.virt(send.block, v).is_some() {
                let &(case, edge, scope) = self.graph.blocks[send.block].inlined.first()?;
                self.send.as_mut()?.case = case;
                let slow = self.b.create_block();
                self.enter(edge, scope, slow)?;
                self.b.switch_to_block(slow);
                self.b.seal_block(slow);
                self.b.set_cold_block(slow);
                let framed = self.frame()?;
                self.b.ins().jump(framed, &[]);
                return Some(());
            }
            if self.graph.float(send.block, v) {
                let (raw, shadow) = (self.raw(v)?, self.val(v)?);
                let slow = self.b.create_block();
                let case = s.cases.iter().position(|c| {
                    c.lineage != SMALL
                        && c.path.is_none()
                        && matches!(
                            c.action,
                            Action::Float(_)
                                | Action::Compare(_)
                                | Action::Sqrt
                                | Action::Truncate
                                | Action::FloatItself
                        )
                });
                match case {
                    Some(k) if s.mega == 0 => {
                        self.send.as_mut()?.case = k;
                        self.fkey = Some(raw);
                        let done = self.action(s.cases[k].action, s, shadow, None, d, next, slow);
                        self.fkey = None;
                        done?;
                    }
                    _ => {
                        self.b.ins().jump(slow, &[]);
                    }
                }
                self.b.switch_to_block(slow);
                self.b.seal_block(slow);
                self.b.set_cold_block(slow);
                let framed = self.frame()?;
                self.b.ins().jump(framed, &[]);
                return Some(());
            }
        }
        let key = if s.ordinary {
            self.operand(d.checked_sub(1 + n)?)?
        } else {
            // The receiver of the frame; of an inlined method, the value
            // its frame would have as its receiver.
            d.checked_sub(n)?;
            let send = self.send?;
            let scope = self.graph.blocks[send.block].scope;
            // (A closure's body has the receiver of the frame compiled.)
            let home = self.graph.scopes[scope].home;
            if home == 0 {
                self.frame_field(self.u.frame.receiver)
            } else {
                self.operand(self.graph.scopes[home].bp)?
            }
        };
        let slow = self.b.create_block();
        // Every case is for false or true: each is one object. (Another
        // of its lineage is the helper's.)
        let booleans = self.u.booleans;
        if s.ordinary
            && s.mega == 0
            && s.cases
                .iter()
                .all(|c| c.lineage != SMALL && c.path.is_none() && booleans.contains(&c.lineage))
        {
            for (k, c) in s.cases.iter().enumerate() {
                let it = self.reg(if c.lineage == booleans[0] {
                    REGS_FALSE
                } else {
                    REGS_TRUE
                });
                let same = self.b.ins().icmp(IntCC::Equal, key, it);
                let (hit, miss) = (self.b.create_block(), self.b.create_block());
                self.b.ins().brif(same, hit, &[], miss, &[]);
                self.b.switch_to_block(hit);
                self.b.seal_block(hit);
                let header = self.b.ins().load(I64, f, key, o.header);
                self.send.as_mut()?.case = k;
                self.action(c.action, s, key, Some(header), d, next, slow)?;
                self.b.switch_to_block(miss);
                self.b.seal_block(miss);
            }
            self.b.ins().jump(slow, &[]);
            self.b.switch_to_block(slow);
            self.b.seal_block(slow);
            self.b.set_cold_block(slow);
            let framed = self.frame()?;
            self.b.ins().jump(framed, &[]);
            return Some(());
        }
        let (object, small) = (self.b.create_block(), self.b.create_block());
        let tag = self.b.ins().band_imm_u(key, 1);
        self.b.ins().brif(tag, object, &[], small, &[]);
        self.b.switch_to_block(small);
        self.b.seal_block(small);
        match s.cases.iter().enumerate().find(|(_, c)| c.lineage == SMALL) {
            Some((k, c)) => {
                self.send.as_mut()?.case = k;
                self.action(c.action, s, key, None, d, next, slow)?;
            }
            None => {
                self.b.ins().jump(slow, &[]);
            }
        }
        self.b.switch_to_block(object);
        self.b.seal_block(object);
        let header = self.b.ins().load(I64, f, key, o.header);
        let lineage = self.b.ins().ushr_imm_u(header, i64::from(o.lineage_shift));
        for (k, c) in s
            .cases
            .iter()
            .enumerate()
            .filter(|(_, c)| c.lineage != SMALL)
        {
            let same = self
                .b
                .ins()
                .icmp_imm_u(IntCC::Equal, lineage, i64::from(c.lineage));
            let (hit, miss) = (self.b.create_block(), self.b.create_block());
            self.b.ins().brif(same, hit, &[], miss, &[]);
            self.b.switch_to_block(hit);
            self.b.seal_block(hit);
            let (key, header) = match &c.path {
                Some(path) => self.enclosing(key, header, path, slow),
                None => (key, header),
            };
            self.send.as_mut()?.case = k;
            self.action(c.action, s, key, Some(header), d, next, slow)?;
            self.b.switch_to_block(miss);
            self.b.seal_block(miss);
        }
        if s.mega != 0 {
            self.mega(s, key, header, lineage, d, next, slow)?;
        } else {
            self.b.ins().jump(slow, &[]);
        }
        self.b.switch_to_block(slow);
        self.b.seal_block(slow);
        self.b.set_cold_block(slow);
        let framed = self.frame()?;
        self.b.ins().jump(framed, &[]);
        Some(())
    }

    /// A megamorphic site, for a receiver `key` (an object, of the header
    /// and lineage given) that no case is for: the table of [`Mega`]s
    /// says what the site ran for the lineage, and that happens in line;
    /// no entry, and the helper sends (and makes one).
    #[allow(clippy::too_many_arguments)]
    fn mega(
        &mut self,
        s: &Site,
        key: ir::Value,
        header: ir::Value,
        lineage: ir::Value,
        d: usize,
        next: usize,
        slow: ir::Block,
    ) -> Option<()> {
        let o = self.u.object;
        let f = Self::flags();
        let n = s.args;
        let megas = self.reg(REGS_MEGAS);
        let at = self
            .b
            .ins()
            .iadd_imm_s(lineage, i64::from(mega_spread(s.mega)));
        let at = self.b.ins().band_imm_u(at, MEGAS as i64 - 1);
        let at = self.b.ins().ishl_imm_u(at, MEGA_SIZE_SHIFT);
        let entry = self.b.ins().iadd(megas, at);
        let found = self.b.ins().load(I64, f, entry, MEGA_KEY);
        let key_bits = self.b.ins().iconst(I64, mega_key(s.mega, 0) as i64);
        let want = self.b.ins().bor(lineage, key_bits);
        let same = self.b.ins().icmp(IntCC::Equal, found, want);
        self.guard(same, slow);
        let word = self.b.ins().load(I64, f, entry, MEGA_KIND);
        let kind = self.b.ins().band_imm_u(word, 0xff);
        let a = self.b.ins().load(I64, f, entry, MEGA_A);
        // The object the send runs with: the receiver, or (a send to the
        // frame's receiver) the object enclosing it that the entry gives
        // the way to.
        let (key, header) = if s.ordinary {
            (key, header)
        } else {
            let (object, first) = (self.b.declare_var(I64), self.b.declare_var(I64));
            self.b.def_var(object, key);
            self.b.def_var(first, header);
            let path = self.b.ins().load(I64, f, entry, MEGA_PATH);
            let (out, on) = (self.b.create_block(), self.b.create_block());
            self.b.ins().brif(path, out, &[], on, &[]);
            self.b.switch_to_block(out);
            self.b.seal_block(out);
            let slot = |k: usize| o.slots + 8 * k as i32;
            let classes = self.reg(REGS_CLASSES);
            let id = self.b.ins().ushr_imm_u(header, i64::from(o.class_shift));
            let id = self.b.ins().band_imm_u(id, o.id_mask as i64);
            let at = self.b.ins().ishl_imm_u(id, 3);
            let at = self.b.ins().iadd(classes, at);
            let class = self.b.ins().load(I64, f, at, -8);
            let (up, left) = (self.b.declare_var(I64), self.b.declare_var(I64));
            let hops = self.b.ins().ushr_imm_u(path, 32);
            let hops = self.b.ins().band_imm_u(hops, 0xff);
            self.b.def_var(up, class);
            self.b.def_var(left, hops);
            let (head, body, done) = (
                self.b.create_block(),
                self.b.create_block(),
                self.b.create_block(),
            );
            self.b.ins().jump(head, &[]);
            self.b.switch_to_block(head);
            let more = self.b.use_var(left);
            self.b.ins().brif(more, body, &[], done, &[]);
            self.b.switch_to_block(body);
            self.b.seal_block(body);
            let class = self.b.use_var(up);
            let above = self
                .b
                .ins()
                .load(I64, f, class, slot(o.behavior_superclass));
            self.b.def_var(up, above);
            let fewer = self.b.ins().iadd_imm_s(more, -1);
            self.b.def_var(left, fewer);
            self.b.ins().jump(head, &[]);
            self.b.seal_block(head);
            self.b.switch_to_block(done);
            self.b.seal_block(done);
            let class = self.b.use_var(up);
            let outer = self.b.ins().load(I64, f, class, slot(o.behavior_enclosing));
            let tag = self.b.ins().band_imm_u(outer, 1);
            self.guard(tag, slow);
            let outer_header = self.b.ins().load(I64, f, outer, o.header);
            let lineage = self
                .b
                .ins()
                .ushr_imm_u(outer_header, i64::from(o.lineage_shift));
            let want = self.b.ins().band_imm_u(path, 0xffff_ffff);
            let same = self.b.ins().icmp(IntCC::Equal, lineage, want);
            self.guard(same, slow);
            self.b.def_var(object, outer);
            self.b.def_var(first, outer_header);
            self.b.ins().jump(on, &[]);
            self.b.switch_to_block(on);
            self.b.seal_block(on);
            (self.b.use_var(object), self.b.use_var(first))
        };
        // A method that answers its receiver, whatever the arguments.
        {
            let is = self
                .b
                .ins()
                .icmp_imm_u(IntCC::Equal, kind, MEGA_ITSELF as i64);
            let (hit, miss) = (self.b.create_block(), self.b.create_block());
            self.b.ins().brif(is, hit, &[], miss, &[]);
            self.b.switch_to_block(hit);
            self.b.seal_block(hit);
            self.answer(key)?;
            self.b.switch_to_block(miss);
            self.b.seal_block(miss);
        }
        // An accessor, if the send has an accessor's arguments.
        if n <= 1 {
            let (accessor, setter) = if n == 0 {
                (MEGA_GET, false)
            } else {
                (MEGA_SET, true)
            };
            let is = self.b.ins().icmp_imm_u(IntCC::Equal, kind, accessor as i64);
            let (hit, miss) = (self.b.create_block(), self.b.create_block());
            self.b.ins().brif(is, hit, &[], miss, &[]);
            self.b.switch_to_block(hit);
            self.b.seal_block(hit);
            let mask = if setter {
                o.writable_mask
            } else {
                o.regular_mask
            };
            let bits = self.b.ins().band_imm_u(header, mask as i64);
            let plain = self.b.ins().icmp_imm_u(IntCC::Equal, bits, 0);
            self.guard(plain, slow);
            let size = self.b.ins().load(ir::types::I32, f, key, o.size);
            let size = self.b.ins().uextend(I64, size);
            let has = self.b.ins().icmp(IntCC::UnsignedGreaterThan, size, a);
            self.guard(has, slow);
            let offset = self.b.ins().ishl_imm_u(a, 3);
            let slot = self.b.ins().iadd(key, offset);
            if setter {
                let value = self.operand(d - 1)?;
                self.barrier(key)?;
                self.b.ins().store(f, value, slot, o.slots);
                self.answer(key)?;
            } else {
                let v = self.b.ins().load(I64, f, slot, o.slots);
                self.answer(v)?;
            }
            self.b.switch_to_block(miss);
            self.b.seal_block(miss);
        }
        let is = self
            .b
            .ins()
            .icmp_imm_u(IntCC::Equal, kind, MEGA_CALL as i64);
        self.guard(is, slow);
        let locals = self.b.ins().ushr_imm_u(word, 8);
        let targets = self.reg(REGS_TARGETS);
        let offset = self.b.ins().imul_imm_s(a, TARGET_SIZE);
        let target = self.b.ins().iadd(targets, offset);
        let site_code = self.b.ins().iadd_imm_s(a, 1);
        let site_code = self.b.ins().ireduce(ir::types::I32, site_code);
        self.calling(d, |e, d, slow| {
            e.call_at(s, key, target, site_code, Err(locals), d, next, slow)
        })
    }

    /// The object enclosing `key` (whose first header word is `header`)
    /// that `path` leads to, and its first header word; to `slow` if an
    /// object on the way has not the lineage the path gives.
    fn enclosing(
        &mut self,
        key: ir::Value,
        header: ir::Value,
        path: &Path,
        slow: ir::Block,
    ) -> (ir::Value, ir::Value) {
        let o = self.u.object;
        let f = Self::flags();
        let word = |k: usize| o.slots + 8 * k as i32;
        let classes = self.reg(REGS_CLASSES);
        let (mut key, mut header) = (key, header);
        for k in 0..path.n {
            let id = self.b.ins().ushr_imm_u(header, i64::from(o.class_shift));
            let id = self.b.ins().band_imm_u(id, o.id_mask as i64);
            let at = self.b.ins().ishl_imm_u(id, 3);
            let at = self.b.ins().iadd(classes, at);
            let mut class = self.b.ins().load(I64, f, at, -8);
            for _ in 0..path.hops[k] {
                class = self
                    .b
                    .ins()
                    .load(I64, f, class, word(o.behavior_superclass));
            }
            key = self.b.ins().load(I64, f, class, word(o.behavior_enclosing));
            let tag = self.b.ins().band_imm_u(key, 1);
            self.guard(tag, slow);
            header = self.b.ins().load(I64, f, key, o.header);
            let lineage = self.b.ins().ushr_imm_u(header, i64::from(o.lineage_shift));
            let same = self
                .b
                .ins()
                .icmp_imm_u(IntCC::Equal, lineage, i64::from(path.lineages[k]));
            self.guard(same, slow);
        }
        (key, header)
    }

    /// The index an `at:` or `at:put:` names, from zero, if `index` is a
    /// SmallInteger within the Array `key`; else to `slow`. Answers the
    /// element's address less the slots' offset.
    fn element(&mut self, key: ir::Value, index: ir::Value, slow: ir::Block) -> ir::Value {
        let o = self.u.object;
        let tag = self.b.ins().band_imm_u(index, 1);
        let small = self.b.ins().icmp_imm_u(IntCC::Equal, tag, 0);
        self.guard(small, slow);
        // SmallInteger i is 2i: 2i - 2 is twice the index from zero.
        let twice = self.b.ins().iadd_imm_s(index, -2);
        let size = self
            .b
            .ins()
            .load(ir::types::I32, Self::flags(), key, o.size);
        let size = self.b.ins().uextend(I64, size);
        let limit = self.b.ins().ishl_imm_u(size, 1);
        let within = self.b.ins().icmp(IntCC::UnsignedLessThan, twice, limit);
        self.guard(within, slow);
        let offset = self.b.ins().ishl_imm_u(twice, 2);
        self.b.ins().iadd(key, offset)
    }

    /// The write barrier: marks the card of object `key`.
    fn barrier(&mut self, key: ir::Value) -> Option<()> {
        let o = self.u.object;
        let address = self.b.ins().iadd_imm_s(key, i64::from(o.header));
        let chunk = self.b.ins().band_imm_u(address, !(o.chunk - 1) as i64);
        let within = self.b.ins().isub(address, chunk);
        let card = self.b.ins().ushr_imm_u(within, i64::from(o.card_shift));
        let cards = self.b.ins().iadd(chunk, card);
        let one = self.b.ins().iconst(ir::types::I8, 1);
        self.b
            .ins()
            .store(Self::flags(), one, cards, i32::try_from(o.cards).ok()?);
        Some(())
    }

    /// One case of a site, for the receiver `key` (with its first header
    /// word, if it is an object). Ends the block: on at `next`, or to
    /// `slow` with nothing changed.
    #[allow(clippy::too_many_arguments)]
    fn action(
        &mut self,
        action: Action,
        s: &Site,
        key: ir::Value,
        header: Option<ir::Value>,
        d: usize,
        next: usize,
        slow: ir::Block,
    ) -> Option<()> {
        let o = self.u.object;
        let f = Self::flags();
        let n = s.args;
        // Where the answer goes: in place of the receiver, or of the
        // first argument, or on top.
        let result = if s.ordinary { d - 1 - n } else { d - n };
        if action.on_frame() {
            let send = self.send?;
            let from = &self.graph.blocks[send.block];
            // A method inlined for this case: to its blocks.
            if let Some(&(_, edge, scope)) = from.inlined.iter().find(|i| i.0 == send.case) {
                return self.enter(edge, scope, slow);
            }
        }
        let masked = |e: &mut Self, mask: u64, want: u64| {
            // A receiver kept as a number is a Float.
            if e.fkey.is_some() && want == o.float {
                return Some(());
            }
            let header = header?;
            let bits = e.b.ins().band_imm_u(header, mask as i64);
            let same = e.b.ins().icmp_imm_u(IntCC::Equal, bits, want as i64);
            e.guard(same, slow);
            Some(())
        };
        match action {
            Action::Get(slot) | Action::Set(slot) => {
                let setter = action == Action::Set(slot);
                if n != usize::from(setter) {
                    return None;
                }
                let mask = if setter {
                    o.writable_mask
                } else {
                    o.regular_mask
                };
                masked(self, mask, 0)?;
                let size = self.b.ins().load(ir::types::I32, f, key, o.size);
                let has = self
                    .b
                    .ins()
                    .icmp_imm_u(IntCC::UnsignedGreaterThan, size, slot as i64);
                self.guard(has, slow);
                let offset = i32::try_from(i64::from(o.slots) + 8 * slot as i64).ok()?;
                if setter {
                    let value = self.operand(d - 1)?;
                    self.barrier(key)?;
                    self.b.ins().store(f, value, key, offset);
                    // The answer is the receiver.
                    self.answer(key)
                } else {
                    let v = self.b.ins().load(I64, f, key, offset);
                    self.answer(v)
                }
            }
            Action::Itself => self.answer(key),
            // The Float and its number: the answer is the receiver.
            Action::FloatItself => {
                let send = self.send?;
                if self.graph.floats[send.node] == 0 {
                    return self.answer(key);
                }
                let raw = self.receiver_number(key);
                self.count_unmade(0, slow)?;
                self.b.ins().jump(send.done, &[key.into(), raw.into()]);
                Some(())
            }
            Action::Size => {
                if n != 0 {
                    return None;
                }
                // An Array's elements, or the bytes of a String or
                // ByteArray: the size is their number.
                let bits = self.b.ins().band_imm_u(header?, o.array_mask as i64);
                let from = self.b.ins().iadd_imm_s(bits, -(o.bytes as i64));
                let sized = self.b.ins().icmp_imm_u(
                    IntCC::UnsignedLessThanOrEqual,
                    from,
                    (o.array - o.bytes) as i64,
                );
                self.guard(sized, slow);
                let size = self.b.ins().load(ir::types::I32, f, key, o.size);
                let size = self.b.ins().uextend(I64, size);
                let v = self.b.ins().ishl_imm_u(size, 1);
                self.answer(v)
            }
            Action::At => {
                if n != 1 {
                    return None;
                }
                let bits = self.b.ins().band_imm_u(header?, o.array_mask as i64);
                let array = self.b.ins().icmp_imm_u(IntCC::Equal, bits, o.array as i64);
                let (elements, bytes) = (self.b.create_block(), self.b.create_block());
                self.b.ins().brif(array, elements, &[], bytes, &[]);
                self.b.switch_to_block(elements);
                self.b.seal_block(elements);
                let index = self.operand(d - 1)?;
                let at = self.element(key, index, slow);
                let v = self.b.ins().load(I64, f, at, o.slots);
                self.answer(v)?;
                // A String or ByteArray: the byte, as a SmallInteger.
                self.b.switch_to_block(bytes);
                self.b.seal_block(bytes);
                let from = self.b.ins().iadd_imm_s(bits, -(o.bytes as i64));
                let has = self.b.ins().icmp_imm_u(
                    IntCC::UnsignedLessThanOrEqual,
                    from,
                    (o.string - o.bytes) as i64,
                );
                self.guard(has, slow);
                let index = self.operand(d - 1)?;
                // `element` answers the address for words: an eighth of
                // the way there is the byte's.
                let at = self.element(key, index, slow);
                let offset = self.b.ins().isub(at, key);
                let offset = self.b.ins().ushr_imm_u(offset, 3);
                let at = self.b.ins().iadd(key, offset);
                let byte = self.b.ins().uload8(I64, f, at, o.slots);
                let v = self.b.ins().ishl_imm_u(byte, 1);
                self.answer(v)
            }
            Action::AtPut => {
                if n != 2 {
                    return None;
                }
                masked(self, o.array_writable_mask, o.array)?;
                let index = self.operand(d - 2)?;
                let value = self.operand(d - 1)?;
                let at = self.element(key, index, slow);
                self.barrier(key)?;
                self.b.ins().store(f, value, at, o.slots);
                // The answer is the value.
                self.answer(value)
            }
            Action::Identical => {
                if n != 1 {
                    return None;
                }
                let other = self.operand(d - 1)?;
                let same = self.b.ins().icmp(IntCC::Equal, key, other);
                let truth = self.reg(REGS_TRUE);
                let falsity = self.reg(REGS_FALSE);
                let v = self.b.ins().select(same, truth, falsity);
                self.answer(v)
            }
            Action::BitAnd | Action::BitOr | Action::BitXor => {
                // Of two SmallIntegers, whose tags are zero: so is the
                // result's.
                if n != 1 || header.is_some() {
                    return None;
                }
                let other = self.operand(d - 1)?;
                let tag = self.b.ins().band_imm_u(other, 1);
                let small = self.b.ins().icmp_imm_u(IntCC::Equal, tag, 0);
                self.guard(small, slow);
                let v = match action {
                    Action::BitAnd => self.b.ins().band(key, other),
                    Action::BitOr => self.b.ins().bor(key, other),
                    _ => self.b.ins().bxor(key, other),
                };
                self.answer(v)
            }
            Action::Quo | Action::Rem => {
                // Of two SmallIntegers, the divisor not 0 or -1 (whose
                // quotient may not be a SmallInteger).
                if n != 1 || header.is_some() {
                    return None;
                }
                let other = self.operand(d - 1)?;
                let tag = self.b.ins().band_imm_u(other, 1);
                let small = self.b.ins().icmp_imm_u(IntCC::Equal, tag, 0);
                self.guard(small, slow);
                let zero = self.b.ins().icmp_imm_u(IntCC::NotEqual, other, 0);
                self.guard(zero, slow);
                let minus = self.b.ins().icmp_imm_s(IntCC::NotEqual, other, -2);
                self.guard(minus, slow);
                let v = if action == Action::Quo {
                    let q = self.b.ins().sdiv(key, other);
                    self.b.ins().ishl_imm_u(q, 1)
                } else {
                    self.b.ins().srem(key, other)
                };
                self.answer(v)
            }
            Action::Concatenate => {
                if n != 1 {
                    return None;
                }
                masked(self, o.code_mask, o.string)?;
                let other = self.operand(d - 1)?;
                let tag = self.b.ins().band_imm_u(other, 1);
                self.guard(tag, slow);
                let its = self.b.ins().load(I64, f, other, o.header);
                let bits = self.b.ins().band_imm_u(its, o.code_mask as i64);
                let string = self.b.ins().icmp_imm_u(IntCC::Equal, bits, o.string as i64);
                self.guard(string, slow);
                let first = self.reg(REGS_STRING_HEADER);
                self.guard(first, slow);
                let la = self.b.ins().load(ir::types::I32, f, key, o.size);
                let la = self.b.ins().uextend(I64, la);
                let lb = self.b.ins().load(ir::types::I32, f, other, o.size);
                let lb = self.b.ins().uextend(I64, lb);
                let total = self.b.ins().iadd(la, lb);
                let short =
                    self.b
                        .ins()
                        .icmp_imm_u(IntCC::UnsignedLessThanOrEqual, total, MAX_NEW_BYTES);
                self.guard(short, slow);
                let padded = self.b.ins().iadd_imm_s(total, 7);
                let padded = self.b.ins().band_imm_s(padded, -8);
                let bytes = self.b.ins().iadd_imm_s(padded, 16);
                self.reserve(bytes, 1, slow);
                let fresh = self.take(bytes);
                self.b.ins().store(f, first, fresh, o.header);
                self.b.ins().store(f, total, fresh, o.size);
                let slots = i64::from(o.slots);
                let to = self.b.ins().iadd_imm_s(fresh, slots);
                let a = self.b.ins().iadd_imm_s(key, slots);
                let b = self.b.ins().iadd_imm_s(other, slots);
                let join = self.b.ins().iconst(I64, join as *const () as usize as i64);
                self.tally();
                self.b
                    .ins()
                    .call_indirect(self.resume_signature, join, &[to, a, la, b, lb]);
                self.answer(fresh)
            }
            Action::Float(operation) => {
                // IEEE 754 arithmetic: a zero divisor gives an infinity
                // or NaN. The operand is a Float or a SmallInteger.
                if n != 1 {
                    return None;
                }
                masked(self, o.code_mask, o.float)?;
                let y = self.number_at(d - 1, slow)?;
                let x = self.receiver_number(key);
                let v = match operation {
                    Arithmetic::Add => self.b.ins().fadd(x, y),
                    Arithmetic::Subtract => self.b.ins().fsub(x, y),
                    Arithmetic::Multiply => self.b.ins().fmul(x, y),
                    Arithmetic::Divide => self.b.ins().fdiv(x, y),
                };
                self.answer_float(v, slow)
            }
            Action::AsFloat => {
                if n != 0 || header.is_some() {
                    return None;
                }
                let integer = self.b.ins().sshr_imm_u(key, 1);
                let v = self.b.ins().fcvt_from_sint(ir::types::F64, integer);
                self.answer_float(v, slow)
            }
            Action::SmallFloat(operation) => {
                if n != 1 || header.is_some() {
                    return None;
                }
                let send = self.send?;
                let state = self.graph.nodes[send.node].state.as_ref()?;
                let argument = *state.slots.get(d - 1)?;
                let y = if self.graph.float(send.block, argument) {
                    self.raw(argument)?
                } else {
                    let other = self.operand(d - 1)?;
                    let tag = self.b.ins().band_imm_u(other, 1);
                    self.guard(tag, slow);
                    let its = self.b.ins().load(I64, f, other, o.header);
                    let bits = self.b.ins().band_imm_u(its, o.code_mask as i64);
                    let float = self.b.ins().icmp_imm_u(IntCC::Equal, bits, o.float as i64);
                    self.guard(float, slow);
                    self.b.ins().load(ir::types::F64, f, other, o.slots)
                };
                // Both Floats are counted, and there is room for both,
                // before either is made.
                let first = self.reg(REGS_FLOAT_HEADER);
                self.guard(first, slow);
                let kept = self.graph.floats[send.node] == 1;
                if kept {
                    self.count_unmade(2, slow)?;
                } else {
                    let bytes = self.b.ins().iconst(I64, 2 * 24);
                    self.reserve(bytes, 2, slow);
                }
                // The method's frame is not pushed; it takes its serial
                // number all the same.
                let serials = self.reg(REGS_SERIAL);
                let serial = self.b.ins().load(I64, f, serials, 0);
                let after = self.b.ins().iadd_imm_s(serial, 1);
                self.b.ins().store(f, after, serials, 0);
                let integer = self.b.ins().sshr_imm_u(key, 1);
                let x = self.b.ins().fcvt_from_sint(ir::types::F64, integer);
                let v = match operation {
                    Arithmetic::Add => self.b.ins().fadd(x, y),
                    Arithmetic::Subtract => self.b.ins().fsub(x, y),
                    Arithmetic::Multiply => self.b.ins().fmul(x, y),
                    Arithmetic::Divide => return None,
                };
                if kept {
                    // Neither is made: the first nothing ever sees, the
                    // second is kept as its number.
                    let zero = self.b.ins().iconst(I64, 0);
                    self.b.ins().jump(send.done, &[zero.into(), v.into()]);
                    return Some(());
                }
                self.fresh_float(x);
                let fresh = self.fresh_float(v);
                if self.graph.floats[send.node] != 0 {
                    self.b.ins().jump(send.done, &[fresh.into(), v.into()]);
                    return Some(());
                }
                self.answer(fresh)
            }
            Action::SmallCompare(comparison) => {
                // Of two SmallIntegers, whose tags are zero: as they
                // are, signed.
                if n != 1 || header.is_some() {
                    return None;
                }
                let other = self.operand(d - 1)?;
                let tag = self.b.ins().band_imm_u(other, 1);
                let small = self.b.ins().icmp_imm_u(IntCC::Equal, tag, 0);
                self.guard(small, slow);
                let condition = match comparison {
                    Comparison::Less => IntCC::SignedLessThan,
                    Comparison::Greater => IntCC::SignedGreaterThan,
                    Comparison::LessEqual => IntCC::SignedLessThanOrEqual,
                    Comparison::GreaterEqual => IntCC::SignedGreaterThanOrEqual,
                    Comparison::Equal => IntCC::Equal,
                };
                let test = self.b.ins().icmp(condition, key, other);
                let truth = self.reg(REGS_TRUE);
                let falsity = self.reg(REGS_FALSE);
                let v = self.b.ins().select(test, truth, falsity);
                self.answer(v)
            }
            Action::Sqrt => {
                // IEEE 754: correctly rounded, as the runtime's is.
                if n != 0 {
                    return None;
                }
                masked(self, o.code_mask, o.float)?;
                let x = self.receiver_number(key);
                let v = self.b.ins().sqrt(x);
                self.answer_float(v, slow)
            }
            Action::Truncate => {
                // Toward zero. A whole part that is no SmallInteger, and
                // what is not a number, are the helper's.
                if n != 0 {
                    return None;
                }
                masked(self, o.code_mask, o.float)?;
                let x = self.receiver_number(key);
                let least = self.b.ins().f64const(-((1u64 << 62) as f64));
                let most = self.b.ins().f64const((1u64 << 62) as f64);
                let above = self.b.ins().fcmp(FloatCC::GreaterThan, x, least);
                let below = self.b.ins().fcmp(FloatCC::LessThan, x, most);
                let within = self.b.ins().band(above, below);
                self.guard(within, slow);
                let whole = self.b.ins().fcvt_to_sint(I64, x);
                let v = self.b.ins().ishl_imm_u(whole, 1);
                self.answer(v)
            }
            Action::Sine | Action::Cosine => {
                if n != 0 {
                    return None;
                }
                masked(self, o.code_mask, o.float)?;
                let x = self.b.ins().load(I64, f, key, o.slots);
                let function = if action == Action::Sine {
                    sine as *const () as usize
                } else {
                    cosine as *const () as usize
                };
                let function = self.b.ins().iconst(I64, function as i64);
                let zero = self.b.ins().iconst(I64, 0);
                self.tally();
                let call = self.b.ins().call_indirect(
                    self.resume_signature,
                    function,
                    &[x, zero, zero, zero, zero],
                );
                let bits = self.b.inst_results(call)[0];
                let v = self
                    .b
                    .ins()
                    .bitcast(ir::types::F64, MemFlagsData::new(), bits);
                self.answer_float(v, slow)
            }
            Action::CopyString => {
                // The bytes from the first position to the last, counted
                // from one: 1 <= first, first - 1 <= last <= size. The
                // operands are tagged, as twice what they are.
                if n != 2 {
                    return None;
                }
                masked(self, o.code_mask, o.string)?;
                let from = self.operand(d - 2)?;
                let to = self.operand(d - 1)?;
                let tags = self.b.ins().bor(from, to);
                let tags = self.b.ins().band_imm_u(tags, 1);
                let small = self.b.ins().icmp_imm_u(IntCC::Equal, tags, 0);
                self.guard(small, slow);
                let first = self.reg(REGS_STRING_HEADER);
                self.guard(first, slow);
                let size = self.b.ins().load(ir::types::I32, f, key, o.size);
                let size = self.b.ins().uextend(I64, size);
                let from = self.b.ins().sshr_imm_u(from, 1);
                let to = self.b.ins().sshr_imm_u(to, 1);
                let positive = self
                    .b
                    .ins()
                    .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, from, 1);
                self.guard(positive, slow);
                let within = self.b.ins().icmp(IntCC::SignedLessThanOrEqual, to, size);
                self.guard(within, slow);
                let before = self.b.ins().iadd_imm_s(from, -1);
                let total = self.b.ins().isub(to, before);
                let short =
                    self.b
                        .ins()
                        .icmp_imm_u(IntCC::UnsignedLessThanOrEqual, total, MAX_NEW_BYTES);
                self.guard(short, slow);
                let padded = self.b.ins().iadd_imm_s(total, 7);
                let padded = self.b.ins().band_imm_s(padded, -8);
                let bytes = self.b.ins().iadd_imm_s(padded, 16);
                self.reserve(bytes, 1, slow);
                let fresh = self.take(bytes);
                self.b.ins().store(f, first, fresh, o.header);
                self.b.ins().store(f, total, fresh, o.size);
                let slots = i64::from(o.slots);
                let target = self.b.ins().iadd_imm_s(fresh, slots);
                let a = self.b.ins().iadd_imm_s(key, slots);
                let a = self.b.ins().iadd(a, before);
                let zero = self.b.ins().iconst(I64, 0);
                let join = self.b.ins().iconst(I64, join as *const () as usize as i64);
                self.tally();
                self.b.ins().call_indirect(
                    self.resume_signature,
                    join,
                    &[target, a, total, a, zero],
                );
                self.answer(fresh)
            }
            Action::StringEquals => {
                // With another String: the same object, or as many bytes
                // and the same ones. With anything else, the helper's.
                if n != 1 {
                    return None;
                }
                masked(self, o.code_mask, o.string)?;
                let other = self.operand(d - 1)?;
                let tag = self.b.ins().band_imm_u(other, 1);
                self.guard(tag, slow);
                let its = self.b.ins().load(I64, f, other, o.header);
                let bits = self.b.ins().band_imm_u(its, o.code_mask as i64);
                let string = self.b.ins().icmp_imm_u(IntCC::Equal, bits, o.string as i64);
                self.guard(string, slow);
                let truth = self.reg(REGS_TRUE);
                let falsity = self.reg(REGS_FALSE);
                let (differ, bytes, done) = (
                    self.b.create_block(),
                    self.b.create_block(),
                    self.b.create_block(),
                );
                self.b.append_block_param(done, I64);
                let identical = self.b.ins().icmp(IntCC::Equal, key, other);
                self.b
                    .ins()
                    .brif(identical, done, &[truth.into()], differ, &[]);
                self.b.switch_to_block(differ);
                self.b.seal_block(differ);
                let la = self.b.ins().load(ir::types::I32, f, key, o.size);
                let la = self.b.ins().uextend(I64, la);
                let lb = self.b.ins().load(ir::types::I32, f, other, o.size);
                let lb = self.b.ins().uextend(I64, lb);
                let long = self.b.ins().icmp(IntCC::Equal, la, lb);
                self.b.ins().brif(long, bytes, &[], done, &[falsity.into()]);
                self.b.switch_to_block(bytes);
                self.b.seal_block(bytes);
                let slots = i64::from(o.slots);
                let a = self.b.ins().iadd_imm_s(key, slots);
                let b = self.b.ins().iadd_imm_s(other, slots);
                let zero = self.b.ins().iconst(I64, 0);
                let same = self
                    .b
                    .ins()
                    .iconst(I64, same_bytes as *const () as usize as i64);
                self.tally();
                let call = self.b.ins().call_indirect(
                    self.resume_signature,
                    same,
                    &[a, b, la, zero, zero],
                );
                let equal = self.b.inst_results(call)[0];
                let v = self.b.ins().select(equal, truth, falsity);
                self.b.ins().jump(done, &[v.into()]);
                self.b.switch_to_block(done);
                self.b.seal_block(done);
                let v = self.b.block_params(done)[0];
                self.answer(v)
            }
            Action::Compare(comparison) => {
                // With a Float, or a SmallInteger as the Float nearest
                // it: false if either is not a number.
                if n != 1 {
                    return None;
                }
                masked(self, o.code_mask, o.float)?;
                let y = self.number_at(d - 1, slow)?;
                let x = self.receiver_number(key);
                let condition = match comparison {
                    Comparison::Less => FloatCC::LessThan,
                    Comparison::Greater => FloatCC::GreaterThan,
                    Comparison::LessEqual => FloatCC::LessThanOrEqual,
                    Comparison::GreaterEqual => FloatCC::GreaterThanOrEqual,
                    Comparison::Equal => FloatCC::Equal,
                };
                let test = self.b.ins().fcmp(condition, x, y);
                let truth = self.reg(REGS_TRUE);
                let falsity = self.reg(REGS_FALSE);
                let v = self.b.ins().select(test, truth, falsity);
                self.answer(v)
            }
            Action::Value => {
                let header = header?;
                if !s.ordinary {
                    return None;
                }
                self.calling(d, |e, d, slow| {
                    e.value(s, key, header, d, next, slow, false)
                })
            }
            Action::ValueWithArguments => {
                let header = header?;
                if n != 1 {
                    return None;
                }
                self.calling(d, |e, d, slow| e.value(s, key, header, d, next, slow, true))
            }
            Action::NumArgs => {
                if n != 0 {
                    return None;
                }
                masked(self, o.code_mask, o.closure)?;
                let offset = o.slots + 8 * o.closure_num_args as i32;
                let v = self.b.ins().load(I64, f, key, offset);
                self.answer(v)
            }
            Action::New => {
                // The receiver is a class. One the table has: an object
                // of its slots, all nil. One it has not: the runtime is
                // told, for the next time.
                if n != 0 || header.is_none() {
                    return None;
                }
                let news = self.reg(REGS_NEWS);
                let index = self.b.ins().ushr_imm_u(key, 4);
                let index = self.b.ins().band_imm_u(index, NEWS as i64 - 1);
                let offset = self.b.ins().imul_imm_s(index, NEW_SIZE);
                let entry = self.b.ins().iadd(news, offset);
                let class = self.b.ins().load(I64, f, entry, NEW_CLASS);
                let known = self.b.ins().icmp(IntCC::Equal, class, key);
                let (hit, miss) = (self.b.create_block(), self.b.create_block());
                self.b.ins().brif(known, hit, &[], miss, &[]);
                self.b.switch_to_block(miss);
                self.b.seal_block(miss);
                self.b.set_cold_block(miss);
                let learn = self.b.ins().iconst(I64, self.u.learn as usize as i64);
                self.tally();
                self.b
                    .ins()
                    .call_indirect(self.entry_signature, learn, &[self.regs, key]);
                self.b.ins().jump(slow, &[]);
                self.b.switch_to_block(hit);
                self.b.seal_block(hit);
                let slots = self.b.ins().load(I64, f, entry, NEW_SLOTS);
                let slot_bytes = self.b.ins().ishl_imm_u(slots, 3);
                let bytes = self.b.ins().iadd_imm_s(slot_bytes, 16);
                self.reserve(bytes, 1, slow);
                let fresh = self.take(bytes);
                let first = self.b.ins().load(I64, f, entry, NEW_HEADER);
                self.b.ins().store(f, first, fresh, o.header);
                self.b.ins().store(f, slots, fresh, o.size);
                self.fill(fresh, slot_bytes);
                self.max_depth = self.max_depth.max(result + 1);
                self.answer(fresh)
            }
            Action::NewArray => {
                if n != 1 || header.is_none() {
                    return None;
                }
                let class = self.reg(REGS_ARRAY_CLASS);
                let array = self.b.ins().icmp(IntCC::Equal, class, key);
                self.guard(array, slow);
                let first = self.reg(REGS_ARRAY_HEADER);
                self.guard(first, slow);
                // A SmallInteger from 0 to the most made here: its tag
                // is zero, and it is twice the count.
                let twice = self.operand(d - 1)?;
                let tag = self.b.ins().band_imm_u(twice, 1);
                let small = self.b.ins().icmp_imm_u(IntCC::Equal, tag, 0);
                self.guard(small, slow);
                let few = self.b.ins().icmp_imm_u(
                    IntCC::UnsignedLessThanOrEqual,
                    twice,
                    2 * MAX_NEW_ELEMENTS,
                );
                self.guard(few, slow);
                let element_bytes = self.b.ins().ishl_imm_u(twice, 2);
                let bytes = self.b.ins().iadd_imm_s(element_bytes, 16);
                self.reserve(bytes, 1, slow);
                let fresh = self.take(bytes);
                self.b.ins().store(f, first, fresh, o.header);
                let count = self.b.ins().ushr_imm_u(twice, 1);
                self.b.ins().store(f, count, fresh, o.size);
                self.fill(fresh, element_bytes);
                self.answer(fresh)
            }
            Action::Call { code, locals } => {
                self.calling(d, |e, d, slow| e.call(s, key, code, locals, d, next, slow))
            }
        }
    }

    /// The receiver of a Float's native as a number: what it was kept as,
    /// or the value of the Float `key`.
    fn receiver_number(&mut self, key: ir::Value) -> ir::Value {
        match self.fkey {
            Some(raw) => raw,
            None => self
                .b
                .ins()
                .load(ir::types::F64, Self::flags(), key, self.u.object.slots),
        }
    }

    /// [`Emitter::number`] of slot `k` of the frame before the send being
    /// generated: what it was kept as, if it is a Float kept as a number.
    fn number_at(&mut self, k: usize, slow: ir::Block) -> Option<ir::Value> {
        let send = self.send?;
        let state = self.graph.nodes[send.node].state.as_ref()?;
        let v = *state.slots.get(k)?;
        if self.graph.float(send.block, v) {
            return self.raw(v);
        }
        let other = self.val(v)?;
        Some(self.number(other, slow))
    }

    /// Counts the allocations of `n` Floats that the send being
    /// generated does not make (none, if it answers a Float it was
    /// given), if the clock allows them and those the rest of its run
    /// may count ([`Graph::runs`]); else to `slow`, nothing counted. A
    /// send that is not its run's first does not look: the first did.
    /// They are counted in a register: the VM's clock has them when it
    /// is next looked at ([`Emitter::tally`]).
    fn count_unmade(&mut self, n: i64, slow: ir::Block) -> Option<()> {
        debug_assert!(n <= i64::from(crate::graph::RUN_COUNTS));
        let node = self.send?.node;
        let owed = self.b.use_var(self.owed);
        if !self.graph.covered[node] {
            let all = n + i64::from(self.graph.ahead[node]);
            if all == 0 {
                return Some(());
            }
            let allowance = self.reg(REGS_ALLOWANCE);
            let with = self.b.ins().iadd_imm_s(owed, all);
            let may = self
                .b
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, allowance, with);
            self.guard(may, slow);
        }
        if n != 0 {
            let more = self.b.ins().iadd_imm_s(owed, n);
            self.b.def_var(self.owed, more);
        }
        Some(())
    }

    /// Counts a closure of the frame of `scope` that is not made
    /// ([`Graph::lazy`]), and the frame's activation with it if the
    /// frame has none, made or counted: as the interpreter counts them
    /// where it makes them. To `slow`, nothing done, if the clock does
    /// not allow two allocations.
    ///
    /// What the method's code says of the frame's activation is not asked
    /// when it runs ([`Graph::turns`]).
    fn count_closure(&mut self, scope: usize, ip: usize, slow: ir::Block) -> Option<()> {
        let (f, fl) = (Self::flags(), self.u.frame);
        let turn = *self.turns.get(scope)?.as_ref()?.get(ip)?;
        let owed = self.b.use_var(self.owed);
        let allowance = self.reg(REGS_ALLOWANCE);
        let with = self.b.ins().iadd_imm_s(owed, 2);
        let may = self
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, allowance, with);
        self.guard(may, slow);
        let var = *self.pends.get(scope)?;
        if turn == Turn::Later {
            let more = self.b.ins().iadd_imm_s(owed, 1);
            self.b.def_var(self.owed, more);
            return Some(());
        }
        let (one, two) = (self.b.ins().iconst(I64, 1), self.b.ins().iconst(I64, 2));
        let frame = self.b.use_var(self.home_frame);
        // An inlined method's frame has one only once it is written; the
        // first closure, where it is not, gives it one.
        let done = (scope != 0 && turn == Turn::First).then(|| self.b.create_block());
        let have = if scope == 0 {
            self.b.ins().load(I64, f, frame, fl.activation)
        } else {
            let level = i32::try_from(self.graph.scopes.get(scope)?.level).ok()?;
            let written = self.b.use_var(*self.written.get(scope)?);
            if let Some(done) = done {
                let (fresh, cold) = (self.b.create_block(), self.b.create_block());
                self.b.ins().brif(written, cold, &[], fresh, &[]);
                self.b.switch_to_block(fresh);
                self.b.seal_block(fresh);
                let more = self.b.ins().iadd_imm_s(owed, 2);
                self.b.def_var(self.owed, more);
                if !self.plain[scope] {
                    self.b.def_var(var, one);
                }
                self.b.ins().jump(done, &[]);
                self.b.switch_to_block(cold);
                self.b.seal_block(cold);
                self.b.set_cold_block(cold);
            }
            let its = self
                .b
                .ins()
                .load(I64, f, frame, level * fl.size + fl.activation);
            let none = self.b.ins().iconst(I64, 0);
            self.b.ins().select(written, its, none)
        };
        let pend = if turn == Turn::First {
            self.b.ins().iconst(I64, 0)
        } else {
            self.b.use_var(var)
        };
        let either = self.b.ins().bor(have, pend);
        let n = self.b.ins().select(either, one, two);
        let more = self.b.ins().iadd(owed, n);
        self.b.def_var(self.owed, more);
        if !self.plain[scope] {
            let pend = self.b.ins().select(have, pend, one);
            self.b.def_var(var, pend);
        }
        if let Some(done) = done {
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(done);
            self.b.seal_block(done);
        }
        Some(())
    }

    /// Puts on the VM's clock the allocations counted in a register
    /// ([`Emitter::count_unmade`]), and gives the frame compiled the
    /// activation that was counted for it and not made, if there is
    /// one. Before anything looks at the clock or may look at the frame:
    /// an allocation in line, any call, leaving the code.
    fn tally(&mut self) {
        self.tally_clock();
        if !self.virtual_closures || self.turns[0].is_none() {
            return;
        }
        let var = self.pends[0];
        let plain = self.plain[0];
        let pend = if plain {
            if self.place.and_then(|at| self.turn(0, at)) != Some(Turn::Later) {
                return;
            }
            let frame = self.b.use_var(self.home_frame);
            let its = self
                .b
                .ins()
                .load(I64, Self::flags(), frame, self.u.frame.activation);
            self.b.ins().icmp_imm_u(IntCC::Equal, its, 0)
        } else {
            self.b.use_var(var)
        };
        let (make, done) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(pend, make, &[], done, &[]);
        self.b.switch_to_block(make);
        self.b.seal_block(make);
        self.b.set_cold_block(make);
        let frame = self.b.use_var(self.home_frame);
        let zero = self.b.ins().iconst(I64, 0);
        let helper = self
            .b
            .ins()
            .iconst(I64, self.u.make_closure as usize as i64);
        self.b
            .ins()
            .call_indirect(self.step_signature, helper, &[self.regs, frame, zero, zero]);
        if !plain {
            self.b.def_var(var, zero);
        }
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        self.b.seal_block(done);
    }

    /// Puts on the VM's clock the allocations counted in a register
    /// ([`Emitter::count_unmade`]).
    fn tally_clock(&mut self) {
        if !self.lazy {
            return;
        }
        let f = Self::flags();
        let owed = self.b.use_var(self.owed);
        let allowance = self.reg(REGS_ALLOWANCE);
        let less = self.b.ins().isub(allowance, owed);
        self.b.ins().store(f, less, self.regs, REGS_ALLOWANCE);
        let elided = self.reg(REGS_ELIDED);
        let more = self.b.ins().iadd(elided, owed);
        self.b.ins().store(f, more, self.regs, REGS_ELIDED);
        let none = self.b.ins().iconst(I64, 0);
        self.b.def_var(self.owed, none);
    }

    /// The send being generated answers the Float of the number `v`: a
    /// fresh one, or, where the answer is kept as a number, the number,
    /// its allocation counted and no Float made; to `slow`, nothing
    /// done, where that cannot be done here.
    fn answer_float(&mut self, v: ir::Value, slow: ir::Block) -> Option<()> {
        let send = self.send?;
        match self.graph.floats[send.node] {
            0 => {
                let fresh = self.float(v, slow);
                self.answer(fresh)
            }
            1 => {
                self.count_unmade(1, slow)?;
                let zero = self.b.ins().iconst(I64, 0);
                self.b.ins().jump(send.done, &[zero.into(), v.into()]);
                Some(())
            }
            _ => {
                let fresh = self.float(v, slow);
                self.b.ins().jump(send.done, &[fresh.into(), v.into()]);
                Some(())
            }
        }
    }

    /// The operand of a Float's native as a float: a Float's value, or a
    /// SmallInteger as the Float nearest it; to `slow` with anything else.
    fn number(&mut self, other: ir::Value, slow: ir::Block) -> ir::Value {
        let o = self.u.object;
        let f = Self::flags();
        let y = self.b.declare_var(ir::types::F64);
        let (object, small, both) = (
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
        );
        let tag = self.b.ins().band_imm_u(other, 1);
        self.b.ins().brif(tag, object, &[], small, &[]);
        self.b.switch_to_block(small);
        self.b.seal_block(small);
        let integer = self.b.ins().sshr_imm_u(other, 1);
        let v = self.b.ins().fcvt_from_sint(ir::types::F64, integer);
        self.b.def_var(y, v);
        self.b.ins().jump(both, &[]);
        self.b.switch_to_block(object);
        self.b.seal_block(object);
        let its = self.b.ins().load(I64, f, other, o.header);
        let bits = self.b.ins().band_imm_u(its, o.code_mask as i64);
        let float = self.b.ins().icmp_imm_u(IntCC::Equal, bits, o.float as i64);
        self.guard(float, slow);
        let v = self.b.ins().load(ir::types::F64, f, other, o.slots);
        self.b.def_var(y, v);
        self.b.ins().jump(both, &[]);
        self.b.switch_to_block(both);
        self.b.seal_block(both);
        self.b.use_var(y)
    }

    /// A fresh Float of the value given, NaN made canonical; to `slow`,
    /// nothing done, if one cannot be made here.
    fn float(&mut self, v: ir::Value, slow: ir::Block) -> ir::Value {
        let first = self.reg(REGS_FLOAT_HEADER);
        self.guard(first, slow);
        let bytes = self.b.ins().iconst(I64, 24);
        self.reserve(bytes, 1, slow);
        self.fresh_float(v)
    }

    /// A fresh Float of the value given, NaN made canonical, where there
    /// is room for it ([`Emitter::reserve`]) and Float's header is known.
    fn fresh_float(&mut self, v: ir::Value) -> ir::Value {
        let o = self.u.object;
        let f = Self::flags();
        let first = self.reg(REGS_FLOAT_HEADER);
        let bytes = self.b.ins().iconst(I64, 24);
        let fresh = self.take(bytes);
        self.b.ins().store(f, first, fresh, o.header);
        let zero = self.b.ins().iconst(I64, 0);
        self.b.ins().store(f, zero, fresh, o.size);
        let nan = self.b.ins().fcmp(FloatCC::Unordered, v, v);
        let canonical = self.b.ins().f64const(f64::NAN);
        let v = self.b.ins().select(nan, canonical, v);
        self.b.ins().store(f, v, fresh, o.slots);
        fresh
    }

    /// A send in line to an ordinary method, for a receiver of the case's
    /// lineage: if the method is compiled, and there is room for its
    /// frame, its operands and one more level of the machine's stack, the
    /// frame is pushed here as the interpreter would push it, and the
    /// method's code is called. Otherwise to `slow`.
    #[allow(clippy::too_many_arguments)]
    fn call(
        &mut self,
        s: &Site,
        key: ir::Value,
        index: usize,
        local_count: usize,
        d: usize,
        next: usize,
        slow: ir::Block,
    ) -> Option<()> {
        if local_count > MAX_INLINE_LOCALS {
            self.b.ins().jump(slow, &[]);
            return Some(());
        }
        let targets = self.reg(REGS_TARGETS);
        let offset = i64::try_from(index).ok()?.checked_mul(TARGET_SIZE)?;
        let target = self.b.ins().iadd_imm_s(targets, offset);
        let site_code = self
            .b
            .ins()
            .iconst(ir::types::I32, i64::try_from(index + 1).ok()?);
        self.call_at(s, key, target, site_code, Ok(local_count), d, next, slow)
    }

    /// [`Emitter::call`], of the method whose entry in the table of
    /// targets is at `target` (`site_code` is the index of its code and
    /// one), with the locals given: a number, or a value that is one.
    #[allow(clippy::too_many_arguments)]
    fn call_at(
        &mut self,
        s: &Site,
        key: ir::Value,
        target: ir::Value,
        site_code: ir::Value,
        local_count: Result<usize, ir::Value>,
        d: usize,
        next: usize,
        slow: ir::Block,
    ) -> Option<()> {
        if let Ok(count) = local_count {
            return self.invoke(s, key, target, site_code, count, d, next, slow);
        }
        let fl = self.u.frame;
        let f = Self::flags();
        let n = s.args;
        let targets = target;
        let at = |field: i64| i32::try_from(field).ok();
        // The method is compiled.
        let code = self.b.ins().load(I64, f, targets, at(TARGET_CODE)?);
        self.guard(code, slow);
        // Room for a frame.
        let frame = self.b.use_var(self.frame);
        let callee = self.b.ins().iadd_imm_s(frame, i64::from(fl.size));
        let limit = self.reg(REGS_FRAMES_LIMIT);
        let fits = self.b.ins().icmp(IntCC::UnsignedLessThan, callee, limit);
        self.guard(fits, slow);
        // For a level of the machine's stack.
        let room = self.reg(REGS_ROOM);
        self.guard(room, slow);
        // And for the method's operands.
        let present = usize::from(s.ordinary);
        let base = self.b.use_var(self.base);
        let locals = self.b.ins().iadd_imm_s(base, 8 * (d + 1 - present) as i64);
        let need = self.b.ins().load(I64, f, targets, at(TARGET_NEED)?);
        let need8 = self.b.ins().ishl_imm_u(need, 3);
        let top = self.b.ins().iadd(locals, need8);
        let limit = self.reg(REGS_STACK_LIMIT);
        let fits = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, top, limit);
        self.guard(fits, slow);
        // From here the send happens. A receiver that is not on the stack
        // goes below the arguments.
        if !s.ordinary {
            for i in (d - n..d).rev() {
                let v = self.load_slot(i);
                self.store_slot(i + 1, v);
            }
            self.store_slot(d - n, key);
        }
        self.max_depth = self.max_depth.max(d + 2);
        let next_ip = self.b.ins().iconst(I64, next as i64);
        self.b.ins().store(f, next_ip, frame, fl.ip);
        match local_count {
            Ok(count) => {
                let nil = self.reg(REGS_NIL);
                for i in 0..count {
                    self.b.ins().store(f, nil, locals, (8 * i) as i32);
                }
            }
            Err(count) => {
                let bytes = self.b.ins().ishl_imm_u(count, 3);
                let below = self
                    .b
                    .ins()
                    .iadd_imm_s(locals, -i64::from(self.u.object.slots));
                self.fill(below, bytes);
            }
        }
        let serials = self.reg(REGS_SERIAL);
        let serial = self.b.ins().load(I64, f, serials, 0);
        let after = self.b.ins().iadd_imm_s(serial, 1);
        self.b.ins().store(f, after, serials, 0);
        let lp = self.b.ins().load(I64, f, frame, fl.lp);
        let own = self.b.ins().load(I64, f, frame, fl.serial);
        let bp = self.b.ins().iadd_imm_s(lp, (d - n - present) as i64);
        let callee_lp = self.b.ins().iadd_imm_s(lp, (d + 1 - present) as i64);
        let method = self.b.ins().load(I64, f, targets, at(TARGET_METHOD)?);
        let literals = self.b.ins().load(I64, f, targets, at(TARGET_LITERALS)?);
        let mixin = self.b.ins().load(I64, f, targets, at(TARGET_MIXIN)?);
        let zero = self.b.ins().iconst(I64, 0);
        let zero32 = self.b.ins().iconst(ir::types::I32, 0);
        let count = self.b.ins().iconst(I64, n as i64);
        for (v, offset) in [
            (serial, fl.serial),
            (method, fl.method),
            (literals, fl.literals),
            (mixin, fl.mixin),
            (key, fl.receiver),
            (zero, fl.activation),
            (zero, fl.closure),
            (zero32, fl.code),
            (site_code, fl.site_code),
            (bp, fl.bp),
            (count, fl.arg_count),
            (callee_lp, fl.lp),
            (zero, fl.ip),
        ] {
            self.b.ins().store(f, v, callee, offset);
        }
        self.b.ins().store(f, callee, self.regs, REGS_FRAME);
        let less = self.b.ins().iadd_imm_s(room, -1);
        self.b.ins().store(f, less, self.regs, REGS_ROOM);
        self.tally();
        let call = self
            .b
            .ins()
            .call_indirect(self.entry_signature, code, &[self.regs, zero]);
        let status = self.b.inst_results(call)[0];
        self.b.ins().store(f, room, self.regs, REGS_ROOM);
        let returned = self
            .b
            .ins()
            .icmp_imm_u(IntCC::Equal, status, RETURNED as i64);
        let (on, other) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(returned, on, &[], other, &[]);
        self.b.switch_to_block(other);
        self.b.seal_block(other);
        self.b.set_cold_block(other);
        self.unwound(status, frame, on)?;
        self.resume(own, next, on)?;
        self.b.switch_to_block(on);
        self.b.seal_block(on);
        let scope = self.graph.blocks[self.send?.block].scope;
        self.back(scope, next)
    }

    /// [`Emitter::call_at`] with a number of locals: the runtime pushes
    /// the frame and calls ([`Invoke`]), one call here for what is
    /// otherwise sixty instructions at every such send.
    #[allow(clippy::too_many_arguments)]
    fn invoke(
        &mut self,
        s: &Site,
        key: ir::Value,
        target: ir::Value,
        site_code: ir::Value,
        count: usize,
        d: usize,
        next: usize,
        slow: ir::Block,
    ) -> Option<()> {
        let (f, fl) = (Self::flags(), self.u.frame);
        let (n, present) = (s.args, usize::from(s.ordinary));
        if d >= 1 << 16 || n >= 1 << 8 || count >= 1 << 7 || next >= 1 << 31 {
            return None;
        }
        self.max_depth = self.max_depth.max(d + 2);
        let frame = self.b.use_var(self.frame);
        let base = self.b.use_var(self.base);
        let shape = (d | n << 16 | count << 24 | present << 31 | next << 32) as i64;
        let shape = self.b.ins().iconst(I64, shape);
        let helper = self.b.ins().iconst(I64, self.u.invoke as usize as i64);
        self.tally();
        let call = self.b.ins().call_indirect(
            self.invoke_signature,
            helper,
            &[self.regs, target, key, frame, base, site_code, shape],
        );
        let status = self.b.inst_results(call)[0];
        let returned = self
            .b
            .ins()
            .icmp_imm_u(IntCC::Equal, status, RETURNED as i64);
        let (on, other) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(returned, on, &[], other, &[]);
        self.b.switch_to_block(other);
        self.b.seal_block(other);
        self.b.set_cold_block(other);
        let called = self
            .b
            .ins()
            .icmp_imm_u(IntCC::NotEqual, status, NOT_CALLED as i64);
        self.guard(called, slow);
        let own = self.b.ins().load(I64, f, frame, fl.serial);
        self.unwound(status, frame, on)?;
        self.resume(own, next, on)?;
        self.b.switch_to_block(on);
        self.b.seal_block(on);
        let scope = self.graph.blocks[self.send?.block].scope;
        self.back(scope, next)
    }

    /// After code called in line answered `status`: if that is a non-local
    /// return in line ([`UNWOUND`]), goes to `on` if it came down to this
    /// frame (`frame`, so that the frame is on top again with the result
    /// pushed, as after an ordinary return); goes on in this code if it
    /// came down to a frame this code pushed for an inlined scope; and
    /// else passes it on to this code's caller, this frame being gone.
    fn unwound(&mut self, status: ir::Value, frame: ir::Value, on: ir::Block) -> Option<()> {
        let is = self
            .b
            .ins()
            .icmp_imm_u(IntCC::Equal, status, UNWOUND as i64);
        let (cut, pass, other) = (
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
        );
        self.b.ins().brif(is, cut, &[], other, &[]);
        self.b.switch_to_block(cut);
        self.b.seal_block(cut);
        self.b.set_cold_block(cut);
        let top = self.reg(REGS_FRAME);
        let here = self.b.ins().icmp(IntCC::Equal, top, frame);
        self.b.ins().brif(here, on, &[], pass, &[]);
        self.b.switch_to_block(pass);
        self.b.seal_block(pass);
        self.b.set_cold_block(pass);
        // The call was made from an inlined scope, whose frame and those
        // of the scopes it is inlined in were pushed for it: the return
        // may have come down to one of those. The scope above it has
        // returned then, and the code goes on after that scope's send,
        // from the stack, the frames left taken off again.
        let (graph, fl) = (self.graph, self.u.frame);
        let chain = graph.chain(graph.blocks[self.send?.block].scope);
        let levels = i64::try_from(chain.len()).ok()?;
        let outer = self.b.ins().iadd_imm_s(frame, -levels * i64::from(fl.size));
        for (k, &returned) in chain.iter().enumerate() {
            let scope = &graph.scopes[returned];
            // Only a frame that made a closure is a home to return to.
            // (One that something else took hold of may be too: the
            // return is passed on then, and the interpreter goes on.)
            if !self.homes(scope.parent) {
                continue;
            }
            let at = self
                .b
                .ins()
                .iadd_imm_s(outer, i64::try_from(k).ok()? * i64::from(fl.size));
            let landed = self.b.ins().icmp(IntCC::Equal, top, at);
            let (land, miss) = (self.b.create_block(), self.b.create_block());
            self.b.ins().brif(landed, land, &[], miss, &[]);
            self.b.switch_to_block(land);
            self.b.seal_block(land);
            self.b.set_cold_block(land);
            self.b
                .ins()
                .store(Self::flags(), outer, self.regs, REGS_FRAME);
            self.reload();
            let to = if scope.parent == 0 {
                self.block(scope.next)?
            } else {
                (*self.stubs.get(graph.block_at(scope.parent, scope.next)?)?)?
            };
            self.b.ins().jump(to, &[]);
            self.b.switch_to_block(miss);
            self.b.seal_block(miss);
            self.b.set_cold_block(miss);
        }
        let unwound = self.b.ins().iconst(I64, UNWOUND as i64);
        self.tally();
        self.b.ins().return_(&[unwound]);
        self.b.switch_to_block(other);
        self.b.seal_block(other);
        Some(())
    }

    /// After code called in line left: asks the runtime whether this
    /// frame (serial number `own`) may go on at `next` all the same; to
    /// `on` if so, else leaves.
    fn resume(&mut self, own: ir::Value, next: usize, on: ir::Block) -> Option<()> {
        let helper = self.b.ins().iconst(I64, self.u.resume as usize as i64);
        let next_ip = self.b.ins().iconst(I64, next as i64);
        let scope = self.graph.blocks[self.send?.block].scope;
        let depth = self.depth_at(scope, next)?;
        let depth = self.b.ins().iconst(I64, i64::from(depth));
        let epoch = self.b.ins().iconst(I64, self.u.epoch as i64);
        self.tally();
        let call = self.b.ins().call_indirect(
            self.resume_signature,
            helper,
            &[self.regs, own, next_ip, depth, epoch],
        );
        let status = self.b.inst_results(call)[0];
        self.b.ins().brif(status, self.leave, &[], on, &[]);
        Some(())
    }

    /// A closure's `value` in line: if `key` is a closure of the send's
    /// arity whose method is compiled, and there is room, its frame is
    /// pushed as the interpreter would push it (the values it copied are
    /// its first locals) and the method's code is called at the closure's
    /// body. Otherwise to `slow`.
    ///
    /// With `spread`, the send is `valueWithArguments:`: its one operand
    /// is an Array, whose elements are the arguments. The closure goes
    /// where the send's answer will (it is already there if the send has
    /// its receiver on the stack) and the elements above it, which is the
    /// stack as the interpreter leaves it for the closure's frame.
    #[allow(clippy::too_many_arguments)]
    fn value(
        &mut self,
        s: &Site,
        key: ir::Value,
        header: ir::Value,
        d: usize,
        next: usize,
        slow: ir::Block,
        spread: bool,
    ) -> Option<()> {
        let (o, fl) = (self.u.object, self.u.frame);
        let f = Self::flags();
        let n = s.args;
        // Where the closure is when its frame runs, which is where the
        // answer goes; and the operands the send found above it.
        let below = if s.ordinary { d - n - 1 } else { d - n };
        let word = |i: usize| o.slots + 8 * i as i32;
        let is = |e: &mut Self, header: ir::Value, code: u64| {
            let bits = e.b.ins().band_imm_u(header, o.code_mask as i64);
            let same = e.b.ins().icmp_imm_u(IntCC::Equal, bits, code as i64);
            e.guard(same, slow);
        };
        let object = |e: &mut Self, v: ir::Value, code: u64| {
            let tag = e.b.ins().band_imm_u(v, 1);
            e.guard(tag, slow);
            let header = e.b.ins().load(I64, f, v, o.header);
            is(e, header, code);
        };
        // A closure of this many arguments.
        is(self, header, o.closure);
        let arity = self.b.ins().load(I64, f, key, word(o.closure_num_args));
        // The arguments: the operands, or the elements of the Array that
        // is the operand. Their count, and eight times it.
        let array = self.load_slot(d - 1);
        let (count, args8) = if spread {
            object(self, array, o.array);
            let size = self.b.ins().load(ir::types::I32, f, array, o.size);
            let size = self.b.ins().uextend(I64, size);
            let twice = self.b.ins().ishl_imm_u(size, 1);
            let same = self.b.ins().icmp(IntCC::Equal, arity, twice);
            self.guard(same, slow);
            (size, self.b.ins().ishl_imm_u(size, 3))
        } else {
            let same = self
                .b
                .ins()
                .icmp_imm_u(IntCC::Equal, arity, (n as i64) << 1);
            self.guard(same, slow);
            (
                self.b.ins().iconst(I64, n as i64),
                self.b.ins().iconst(I64, 8 * n as i64),
            )
        };
        // Made by an activation of a method that is compiled.
        let defining = self.b.ins().load(I64, f, key, word(o.closure_defining));
        object(self, defining, o.activation);
        let method = self
            .b
            .ins()
            .load(I64, f, defining, word(o.activation_method));
        let receiver = self
            .b
            .ins()
            .load(I64, f, defining, word(o.activation_receiver));
        object(self, method, o.method);
        // The index of its code, a SmallInteger: twice the index.
        let index2 = self.b.ins().load(I64, f, method, word(o.method_code));
        let targets = self.reg(REGS_TARGETS);
        let scaled = self.b.ins().imul_imm_s(index2, TARGET_SIZE / 2);
        let target = self.b.ins().iadd(targets, scaled);
        let code = self.b.ins().load(I64, f, target, TARGET_CODE as i32);
        self.guard(code, slow);
        let compiled = self.b.ins().load(I64, f, target, TARGET_METHOD as i32);
        let same = self.b.ins().icmp(IntCC::Equal, compiled, method);
        self.guard(same, slow);
        // Room for a frame, a level of the machine's stack, and the
        // method's operands, of which the copied values are the first.
        let frame = self.b.use_var(self.frame);
        let callee = self.b.ins().iadd_imm_s(frame, i64::from(fl.size));
        let limit = self.reg(REGS_FRAMES_LIMIT);
        let fits = self.b.ins().icmp(IntCC::UnsignedLessThan, callee, limit);
        self.guard(fits, slow);
        let room = self.reg(REGS_ROOM);
        self.guard(room, slow);
        let size = self.b.ins().load(ir::types::I32, f, key, o.size);
        let size = self.b.ins().uextend(I64, size);
        let copied = self.b.ins().iadd_imm_s(size, -(o.closure_copied as i64));
        let need = self.b.ins().load(I64, f, target, TARGET_NEED as i32);
        let fits = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, copied, need);
        self.guard(fits, slow);
        let base = self.b.use_var(self.base);
        let first = self.b.ins().iadd_imm_s(base, 8 * (below + 1) as i64);
        let locals = self.b.ins().iadd(first, args8);
        let need8 = self.b.ins().ishl_imm_u(need, 3);
        let top = self.b.ins().iadd(locals, need8);
        let limit = self.reg(REGS_STACK_LIMIT);
        let fits = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, top, limit);
        self.guard(fits, slow);
        // From here the send happens, unless the method's code has no
        // entry where the closure's body starts (below).
        let next_ip = self.b.ins().iconst(I64, next as i64);
        self.b.ins().store(f, next_ip, frame, fl.ip);
        if spread {
            self.store_slot(below, key);
            self.copy(array, o.slots, first, args8);
        }
        // The copied values, onto the stack.
        let copied8 = self.b.ins().ishl_imm_u(copied, 3);
        self.copy(key, word(o.closure_copied), locals, copied8);
        let zero = self.b.ins().iconst(I64, 0);
        self.max_depth = self.max_depth.max(d + 1);
        let serials = self.reg(REGS_SERIAL);
        let serial = self.b.ins().load(I64, f, serials, 0);
        let after = self.b.ins().iadd_imm_s(serial, 1);
        self.b.ins().store(f, after, serials, 0);
        let lp = self.b.ins().load(I64, f, frame, fl.lp);
        let own = self.b.ins().load(I64, f, frame, fl.serial);
        let bp = self.b.ins().iadd_imm_s(lp, below as i64);
        let callee_lp = self.b.ins().iadd_imm_s(lp, (below + 1) as i64);
        let callee_lp = self.b.ins().iadd(callee_lp, count);
        let literals = self.b.ins().load(I64, f, target, TARGET_LITERALS as i32);
        let mixin = self.b.ins().load(I64, f, target, TARGET_MIXIN as i32);
        let start2 = self.b.ins().load(I64, f, key, word(o.closure_initial_ip));
        let start = self.b.ins().sshr_imm_u(start2, 1);
        let zero32 = self.b.ins().iconst(ir::types::I32, 0);
        let index = self.b.ins().ushr_imm_u(index2, 1);
        let site_code = self.b.ins().iadd_imm_s(index, 1);
        let site_code = self.b.ins().ireduce(ir::types::I32, site_code);
        for (v, offset) in [
            (serial, fl.serial),
            (method, fl.method),
            (literals, fl.literals),
            (mixin, fl.mixin),
            (receiver, fl.receiver),
            (zero, fl.activation),
            (key, fl.closure),
            (zero32, fl.code),
            (site_code, fl.site_code),
            (bp, fl.bp),
            (count, fl.arg_count),
            (callee_lp, fl.lp),
            (start, fl.ip),
        ] {
            self.b.ins().store(f, v, callee, offset);
        }
        self.b.ins().store(f, callee, self.regs, REGS_FRAME);
        let less = self.b.ins().iadd_imm_s(room, -1);
        self.b.ins().store(f, less, self.regs, REGS_ROOM);
        self.tally();
        let call = self
            .b
            .ins()
            .call_indirect(self.entry_signature, code, &[self.regs, start]);
        let status = self.b.inst_results(call)[0];
        self.b.ins().store(f, room, self.regs, REGS_ROOM);
        let returned = self
            .b
            .ins()
            .icmp_imm_u(IntCC::Equal, status, RETURNED as i64);
        let (on, other) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(returned, on, &[], other, &[]);
        self.b.switch_to_block(other);
        self.b.seal_block(other);
        self.b.set_cold_block(other);
        // No entry there: the code did nothing. Take the frame and its
        // serial number back, and let the helper send.
        let absent = self
            .b
            .ins()
            .icmp_imm_u(IntCC::Equal, status, NO_SUCH_ENTRY as i64);
        let (undo, left) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(absent, undo, &[], left, &[]);
        self.b.switch_to_block(undo);
        self.b.seal_block(undo);
        self.b.ins().store(f, frame, self.regs, REGS_FRAME);
        self.b.ins().store(f, serial, serials, 0);
        if spread {
            // The operands as the send found them.
            if !s.ordinary {
                self.store_slot(below, array);
            }
            self.store_slot(d - 1, array);
        }
        self.b.ins().jump(slow, &[]);
        self.b.switch_to_block(left);
        self.b.seal_block(left);
        self.unwound(status, frame, on)?;
        self.resume(own, next, on)?;
        self.b.switch_to_block(on);
        self.b.seal_block(on);
        let scope = self.graph.blocks[self.send?.block].scope;
        self.back(scope, next)
    }

    /// Copies `bytes` bytes of words from `offset` past `from` to `to`.
    fn copy(&mut self, from: ir::Value, offset: i32, to: ir::Value, bytes: ir::Value) {
        let f = Self::flags();
        let (head, body, done) = (
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
        );
        let at = self.b.declare_var(I64);
        let zero = self.b.ins().iconst(I64, 0);
        self.b.def_var(at, zero);
        self.b.ins().jump(head, &[]);
        self.b.switch_to_block(head);
        let i = self.b.use_var(at);
        let more = self.b.ins().icmp(IntCC::UnsignedLessThan, i, bytes);
        self.b.ins().brif(more, body, &[], done, &[]);
        self.b.switch_to_block(body);
        self.b.seal_block(body);
        let source = self.b.ins().iadd(from, i);
        let v = self.b.ins().load(I64, f, source, offset);
        let target = self.b.ins().iadd(to, i);
        self.b.ins().store(f, v, target, 0);
        let after = self.b.ins().iadd_imm_s(i, 8);
        self.b.def_var(at, after);
        self.b.ins().jump(head, &[]);
        self.b.seal_block(head);
        self.b.switch_to_block(done);
        self.b.seal_block(done);
    }

    /// Whether the code of scope `index` makes a closure: its frame then
    /// has an activation of the code's own making.
    fn makes(&self, index: usize) -> bool {
        self.graph.blocks.iter().any(|b| {
            b.scope == index
                && (matches!(b.end, End::Closure { .. })
                    || b.nodes
                        .clone()
                        .any(|id| matches!(self.graph.nodes[id].op, Op::Made { .. })))
        })
    }

    /// Whether a closure may have the frame of scope `index` as its home:
    /// the scope's code makes one. For the frame compiled, in the code
    /// compiled as it stands.
    fn homes(&self, index: usize) -> bool {
        if index != 0 {
            return self.makes(index);
        }
        let bytes = self.u.bytes;
        self.graph.blocks.iter().any(|b| {
            b.scope == 0
                && (matches!(&b.end, End::Out { state, .. }
                    if bytes.get(state.ip) == Some(&op::PUSH_CLOSURE))
                    || b.nodes
                        .clone()
                        .any(|id| matches!(self.graph.nodes[id].op, Op::Made { .. })))
        })
    }

    /// The inlined scope `index` returns: if its frame was written and
    /// has an activation (it made a closure, or something took hold of
    /// it while it was pushed), the activation is told the frame is gone.
    fn retire(&mut self, index: usize) -> Option<()> {
        if !self.makes(index) {
            return Some(());
        }
        let (f, o, fl) = (Self::flags(), self.u.object, self.u.frame);
        let flag = self.b.use_var(*self.written.get(index)?);
        let (check, gone, done) = (
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
        );
        self.b.ins().brif(flag, check, &[], done, &[]);
        self.b.switch_to_block(check);
        self.b.seal_block(check);
        let level = i32::try_from(self.graph.scopes.get(index)?.level).ok()?;
        let frame = self.b.use_var(self.frame);
        let activation = self
            .b
            .ins()
            .load(I64, f, frame, level * fl.size + fl.activation);
        self.b.ins().brif(activation, gone, &[], done, &[]);
        self.b.switch_to_block(gone);
        self.b.seal_block(gone);
        self.b.set_cold_block(gone);
        // SmallInteger -1.
        let minus = self.b.ins().iconst(I64, -2);
        let at = o.slots + 8 * o.activation_frame as i32;
        self.b.ins().store(f, minus, activation, at);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        self.b.seal_block(done);
        Some(())
    }

    /// The send being generated calls: `call` generates the call, given
    /// the operand depth and where to go with nothing done if it cannot
    /// be made. The frame is written first ([`Emitter::frame`]). In an
    /// inlined method, the method's frame is then pushed, and it is the
    /// frame `call` calls from, with the method's own depth.
    fn calling(
        &mut self,
        d: usize,
        call: impl FnOnce(&mut Self, usize, ir::Block) -> Option<()>,
    ) -> Option<()> {
        self.calling = true;
        let slow = self.frame();
        self.calling = false;
        let slow = slow?;
        let send = self.send?;
        let index = self.graph.blocks[send.block].scope;
        if index == 0 {
            return call(self, d, slow);
        }
        let scope = &self.graph.scopes[index];
        let state = self.graph.nodes[send.node].state.as_ref()?;
        let callee = self.record(index, state, state.ip)?;
        self.max_depth = self.max_depth.max(d + 2);
        let outer = self.b.use_var(self.frame);
        let base = self.b.use_var(self.base);
        let locals = self.b.ins().iadd_imm_s(base, 8 * scope.base as i64);
        self.b.def_var(self.frame, callee);
        self.b.def_var(self.base, locals);
        let undo = self.b.create_block();
        call(self, d.checked_sub(scope.base)?, undo)?;
        // The call was not made: the frame is the one compiled again.
        self.b.switch_to_block(undo);
        self.b.seal_block(undo);
        self.b.set_cold_block(undo);
        self.b
            .ins()
            .store(Self::flags(), outer, self.regs, REGS_FRAME);
        self.reload();
        self.b.ins().jump(slow, &[]);
        Some(())
    }

    /// The operand depth at instruction `next` of the method of `scope`.
    fn depth_at(&self, scope: usize, next: usize) -> Option<u16> {
        let depth = if scope == 0 {
            *self.depth.get(next)?
        } else {
            *self.inner.get(scope)?.get(next)?
        };
        (depth != NO_ENTRY).then_some(depth)
    }

    /// After a send in the method of scope `index` called and the call
    /// returned: the frame that called is on top, with the answer pushed. The code goes
    /// on at `next` from what the stack holds. In an inlined method, the
    /// method's frame is taken off first (and those of the methods it is
    /// inlined in); if the code of one of them is gone, the frames stay
    /// and the interpreter goes on. A frame that has an activation by now
    /// is taken off all the same: nothing looks for it until it is pushed
    /// again, and the activation is told when the scope returns
    /// ([`Emitter::retire`]).
    fn back(&mut self, index: usize, next: usize) -> Option<()> {
        if index == 0 {
            self.reload();
            return self.next(next);
        }
        let (f, fl) = (Self::flags(), self.u.frame);
        let top = self.reg(REGS_FRAME);
        // Every inlined method's frame down to the frame compiled.
        let chain = self.graph.chain(index);
        let levels = i64::try_from(chain.len()).ok()?;
        let mut plain = self.b.ins().iconst(I64, 1);
        for (k, &s) in chain.iter().rev().enumerate() {
            let zero = self.b.ins().iconst(I64, 0);
            if self.graph.scopes[s].closure.is_none() {
                let there = self.target(s, TARGET_CODE)?;
                plain = self.b.ins().select(there, plain, zero);
            }
            // An activation not of this code's making: something took
            // hold of the frame.
            if !self.makes(s) {
                let offset = i32::try_from(k).ok()? * -fl.size + fl.activation;
                let activation = self.b.ins().load(I64, f, top, offset);
                plain = self.b.ins().select(activation, zero, plain);
            }
        }
        let (pop, stay) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(plain, pop, &[], stay, &[]);
        self.b.switch_to_block(stay);
        self.b.seal_block(stay);
        self.b.set_cold_block(stay);
        let helper = self.b.ins().iconst(I64, self.u.step as usize as i64);
        let ip = self.b.ins().iconst(I64, next as i64);
        let depth = self.depth_at(index, next)?;
        let depth = self.b.ins().iconst(I64, i64::from(depth));
        let never = self.b.ins().iconst(I64, -1);
        self.tally();
        self.b
            .ins()
            .call_indirect(self.step_signature, helper, &[self.regs, ip, depth, never]);
        self.b.ins().jump(self.leave, &[]);
        self.b.switch_to_block(pop);
        self.b.seal_block(pop);
        let outer = self.b.ins().iadd_imm_s(top, -levels * i64::from(fl.size));
        self.b.ins().store(f, outer, self.regs, REGS_FRAME);
        self.reload();
        let after = self.graph.block_at(index, next)?;
        let stub = (*self.stubs.get(after)?)?;
        self.b.ins().jump(stub, &[]);
        Some(())
    }

    fn next(&mut self, next: usize) -> Option<()> {
        let target = self.block(next)?;
        self.b.ins().jump(target, &[]);
        Some(())
    }
}

/// Executable memory: regions the system maps, filled from the bottom.
/// Code that a program change makes stale is retired with its region, and
/// unmapped once no frame can be running in it.
#[derive(Default)]
struct Memory {
    region: Option<(*mut u8, usize)>,
    used: usize,
    retired: Vec<(*mut u8, usize)>,
    /// What the code holds the addresses of ([`Pushed`]), and that of
    /// the code retired.
    tables: Vec<Box<[Pushed]>>,
    retired_tables: Vec<Box<[Pushed]>>,
}

const REGION: usize = 4 << 20;

impl Memory {
    fn retire(&mut self) {
        self.retired.extend(self.region.take());
        self.retired_tables.append(&mut self.tables);
        self.used = 0;
    }

    fn release(&mut self) {
        self.retired_tables.clear();
        for (start, len) in self.retired.drain(..) {
            // SAFETY: a region `map` answered, which nothing runs in or
            // refers to any more (the caller's condition).
            unsafe { libc::munmap(start.cast(), len) };
        }
    }

    fn install(&mut self, code: &[u8]) -> Option<*const u8> {
        let size = code.len().next_multiple_of(16);
        if size > REGION {
            return None;
        }
        if self.region.is_none_or(|(_, len)| self.used + size > len) {
            self.region = Some((map(REGION)?, REGION));
            self.used = 0;
        }
        let (start, _) = self.region?;
        // SAFETY: `used + size` is within the region.
        let at = unsafe { start.add(self.used) };
        self.used += size;
        // SAFETY: `at` is in a region mapped for this, and nothing runs
        // these bytes until they are written and the cache is flushed.
        unsafe {
            writable(true);
            core::ptr::copy_nonoverlapping(code.as_ptr(), at, code.len());
            writable(false);
            flush(at, code.len());
        }
        Some(at)
    }
}

fn map(len: usize) -> Option<*mut u8> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let extra = libc::MAP_JIT;
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let extra = 0;
    // SAFETY: an anonymous private mapping, checked below.
    let p = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANON | extra,
            -1,
            0,
        )
    };
    (p != libc::MAP_FAILED).then_some(p.cast())
}

/// On Apple silicon a thread sees its code regions either writable or
/// executable.
unsafe fn writable(_on: bool) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    // SAFETY: changes this thread's view of its own MAP_JIT regions.
    unsafe {
        libc::pthread_jit_write_protect_np(i32::from(!_on));
    }
}

unsafe fn flush(_at: *mut u8, _len: usize) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        unsafe extern "C" {
            fn sys_icache_invalidate(start: *mut core::ffi::c_void, len: usize);
        }
        // SAFETY: the range was just written.
        unsafe { sys_icache_invalidate(_at.cast(), _len) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" fn never(_: *mut Regs, _: u64, _: u64, _: u64) -> u64 {
        1
    }

    extern "C" fn never_trap(_: *mut Regs, _: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
        1
    }

    extern "C" fn invoking(
        regs: *mut Regs,
        target: *const Target,
        key: u64,
        frame: *mut u8,
        base: *mut u64,
        site_code: u32,
        shape: u64,
    ) -> u64 {
        // SAFETY: compiled code's call.
        unsafe { invoke(regs, &LAYOUT, target, key, frame, base, site_code, shape) }
    }

    extern "C" fn never_made(_: *mut Regs, _: *mut u8, _: u64, _: *const u64) -> u64 {
        unreachable!("no closure is made late here")
    }

    extern "C" fn never_learn(_: *mut Regs, _: u64) -> u64 {
        0
    }

    extern "C" fn never_resume(_: *mut Regs, _: u64, _: u64, _: u64, _: u64) -> u64 {
        1
    }

    const LAYOUT: FrameLayout = FrameLayout {
        receiver: 0,
        literals: 8,
        mixin: 16,
        bp: 24,
        arg_count: 32,
        lp: 40,
        serial: 48,
        method: 56,
        activation: 64,
        closure: 72,
        code: 80,
        site_code: 84,
        ip: 88,
        size: 96,
    };

    fn unit(bytes: &[u8], locals: usize) -> Unit<'_> {
        Unit {
            bytes,
            local_count: locals,
            literal_count: 0,
            common_arity: [Some(1); 32],
            small_fast: [true; 14],
            literal_base: 15,
            frame: LAYOUT,
            index: 0,
            inlines: &[],
            trap: never_trap,
            step: never,
            resume: never_resume,
            invoke: invoking,
            learn: never_learn,
            make_float: never_learn,
            make_closure: never_made,
            not_float: never_learn,
            speculate: false,
            booleans: [0; 2],
            epoch: 0,
            sites: &[],
            object: ObjectLayout {
                header: -1,
                size: 7,
                slots: 15,
                writable_mask: 31 | 3 << 5,
                regular_mask: 31,
                lineage_shift: 40,
                chunk: 1 << 18,
                cards: 128,
                card_shift: 9,
                array_writable_mask: 31 | 1 << 5,
                array_mask: 31,
                array: 3,
                code_mask: 31,
                closure: 13,
                activation: 14,
                method: 9,
                float: 6,
                bytes: 1,
                string: 2,
                closure_defining: 0,
                closure_initial_ip: 1,
                closure_num_args: 2,
                closure_copied: 3,
                activation_frame: 0,
                activation_method: 1,
                activation_receiver: 2,
                activation_closure: 3,
                activation_words: 8,
                method_code: 7,
                simulation_root: 1 << 9,
                class_shift: 16,
                id_mask: 0xff_ffff,
                behavior_superclass: 1,
                behavior_enclosing: 2,
            },
        }
    }

    fn regs(stack: &mut [u64], frame: &mut [u64]) -> Regs {
        Regs {
            stack: stack.as_mut_ptr(),
            frame: frame.as_mut_ptr().cast(),
            nil: 101,
            truth: 103,
            falsity: 105,
            vm: core::ptr::null_mut(),
            stack_limit: core::ptr::null_mut(),
            frames_limit: core::ptr::null_mut(),
            targets: core::ptr::null_mut(),
            serial: core::ptr::null_mut(),
            room: 0,
            sp: 0,
            alloc: core::ptr::null_mut(),
            alloc_limit: core::ptr::null_mut(),
            allowance: 0,
            activation_header: 0,
            closure_header: 0,
            array_header: 0,
            array_class: 0,
            news: core::ptr::null(),
            frames: core::ptr::null_mut(),
            ensure: 0,
            simulation_root: 0,
            callback_dispatch: 0,
            classes: core::ptr::null(),
            megas: core::ptr::null(),
            string_header: 0,
            float_header: 0,
            elided: 0,
        }
    }

    #[test]
    fn depths_follow_the_instructions() {
        // push 1; push 2; +; return top
        let u = unit(&[162, 163, 176, op::RETURN_TOP], 0);
        assert_eq!(depths(&u), Some(vec![0, 1, 2, 1]));
        // A pop below the locals is declined.
        assert_eq!(depths(&unit(&[op::POP], 0)), None);
        // A closure's body starts with what it copied.
        let u = unit(
            &[
                162,
                op::PUSH_CLOSURE,
                1 << 4,
                1,
                0,
                op::RETURN_TOP,
                op::RETURN_TOP,
            ],
            0,
        );
        assert_eq!(
            depths(&u),
            Some(vec![0, 1, NO_ENTRY, NO_ENTRY, NO_ENTRY, 1, 1])
        );
    }

    #[test]
    fn the_graph_ends_a_block_where_the_frame_is_needed() {
        // local 0 + local 1, returned.
        let u = unit(&[120, 121, 176, op::RETURN_TOP], 2);
        let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
        assert_eq!(g.blocks.len(), 2);
        // The sum is of the two locals as the block found them; nothing
        // is pushed.
        let (x, y) = (Value::Param(0), Value::Param(1));
        assert_eq!(g.nodes.len(), 1);
        assert_eq!(g.nodes[0].op, Op::Small { k: 0, x, y });
        // Operands that are not SmallIntegers: the send happens on the
        // frame, which must be given the two operands.
        let state = g.nodes[0].state.as_ref().expect("a state");
        assert_eq!((state.ip, &state.slots[..]), (2, &[x, y, x, y][..]));
        let first = &g.blocks[0];
        let dirty: Vec<bool> = (0..4).map(|k| first.dirty(k, state.slots[k])).collect();
        assert_eq!(dirty, [false, false, true, true]);
        assert_eq!(first.live, [true, true]);
        // The return takes the sum, in a register or from the frame, and
        // neither local.
        let last = &g.blocks[1];
        assert_eq!((last.ip, &last.live[..]), (3, &[false, false, true][..]));
        assert_eq!(last.clean, [true, true, false]);
        assert!(matches!(
            last.end,
            End::Return(Answer::Value(Value::Param(2)))
        ));
        // The pushes are not entries; the blocks' first instructions are.
        let entries: Vec<bool> = (0..4).map(|ip| g.entry(ip)).collect();
        assert_eq!(entries, [true, false, false, true]);
    }

    #[test]
    fn the_graph_carries_a_local_around_a_loop() {
        // local 0 := local 0 + 1, for ever.
        let u = unit(&[120, 162, 176, 128, 5], 1);
        let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
        assert_eq!(g.blocks.len(), 2);
        // The loop's head takes the local, which the frame does not hold
        // once the loop has turned: the store was to a register.
        assert_eq!(g.blocks[0].live, [true]);
        assert_eq!(g.blocks[0].clean, [false]);
        // The store takes the sum and passes it on as the local.
        assert_eq!(g.blocks[1].live, [false, true]);
        assert_eq!(g.blocks[1].edges[0].slots, [Value::Param(1)]);
        assert!(matches!(g.blocks[1].end, End::Jump(0)));
    }

    /// A site at instruction 1 that has seen lineage 5 do `action`.
    fn site(action: Action) -> [Site; 1] {
        [Site {
            ip: 1,
            args: 0,
            ordinary: true,
            cases: vec![Case {
                lineage: 5,
                path: None,
                action,
            }],
            mega: 0,
        }]
    }

    #[test]
    fn a_send_in_the_graph_passes_its_answer_on_only_if_a_case_can_give_one() {
        // local 0 foo, returned.
        let code = [120, 64, op::RETURN_TOP];
        let getter = site(Action::Get(0));
        let mut u = unit(&code, 1);
        u.sites = &getter;
        let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
        // The send starts a block, and takes the local as its receiver.
        let send = &g.blocks[g.block_at(0, 1).expect("a block")];
        let taken = Op::Send { site: 0, taken: 1 };
        assert_eq!(g.nodes[send.nodes.start].op, taken);
        assert_eq!(send.live, [false, true]);
        // A getter answers without the frame: the answer is passed on.
        assert!(matches!(send.end, End::Jump(2)));
        assert_eq!(g.blocks[2].live, [false, true]);
        // A method is called on the frame, where the next block finds the
        // answer.
        let call = site(Action::Call { code: 0, locals: 0 });
        u.sites = &call;
        let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
        assert!(matches!(g.blocks[1].end, End::Framed(2)));
        assert_eq!(g.blocks[2].clean, [true, true]);
    }

    #[test]
    fn a_getter_runs_without_the_frame() {
        let Some(mut jit) = Jit::new() else { return };
        let _one = one();
        // local 0 foo, returned, where foo reads slot 0 of an object of
        // lineage 5.
        let code = [120, 64, op::RETURN_TOP];
        let getter = site(Action::Get(0));
        let mut u = unit(&code, 1);
        u.sites = &getter;
        u.step = noting;
        let c = jit.compile(&u).expect("compiles");
        // An object of one slot: its header, its size, the slot.
        let object = [5u64 << 40, 1, 777];
        let reference = object.as_ptr() as u64 + 1;
        let mut stack = [0u64; 16];
        let mut frame = [0u64; 12];
        frame[5] = 2;
        stack[2] = reference;
        let mut regs = regs(&mut stack, &mut frame);
        FIRST.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
        assert_eq!((c.entry)(&mut regs, 0), RETURNED);
        assert_eq!(stack[0], 777);
        // The receiver was never pushed, and the helper never called.
        assert_eq!(stack[3], 0);
        assert_eq!(FIRST.load(core::sync::atomic::Ordering::Relaxed), u64::MAX);
        // A receiver of another lineage: the helper sends, and finds the
        // receiver on the frame.
        let other = [6u64 << 40, 1, 777];
        let mut stack = [0u64; 16];
        stack[2] = other.as_ptr() as u64 + 1;
        let mut regs = self::regs(&mut stack, &mut frame);
        (c.entry)(&mut regs, 0);
        assert_eq!(FIRST.load(core::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(stack[3], stack[2]);
    }

    #[test]
    fn a_shared_local_is_read_where_it_is_kept() {
        let _one = one();
        let Some(mut jit) = Jit::new() else { return };
        // Element 1 of the Array in local 0, returned.
        let code = [op::PUSH_INDIRECT_LOCAL, 1, 0, op::RETURN_TOP];
        let mut u = unit(&code, 1);
        u.step = noting;
        let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
        // The read is a node of the one block, which the frame is not
        // written for.
        assert_eq!(g.blocks.len(), 1);
        assert!(g.out.iter().all(|&out| !out));
        let read = Op::Indirect {
            vector: Value::Param(0),
            index: 1,
        };
        assert_eq!(g.nodes[0].op, read);
        let c = jit.compile(&u).expect("compiles");
        // An Array of two elements: its header, its size, the elements.
        let array = [3u64, 2, 555, 777];
        let mut stack = [0u64; 16];
        let mut frame = [0u64; 12];
        frame[5] = 2;
        stack[2] = array.as_ptr() as u64 + 1;
        let mut regs = regs(&mut stack, &mut frame);
        FIRST.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
        assert_eq!((c.entry)(&mut regs, 0), RETURNED);
        assert_eq!(stack[0], 777);
        assert_eq!(stack[3], 0);
        assert_eq!(FIRST.load(core::sync::atomic::Ordering::Relaxed), u64::MAX);
        // An Array too short: the interpreter's, at that instruction.
        let short = [3u64, 1, 555, 777];
        let mut stack = [0u64; 16];
        stack[2] = short.as_ptr() as u64 + 1;
        let mut regs = self::regs(&mut stack, &mut frame);
        assert_eq!((c.entry)(&mut regs, 0), 0);
        assert_eq!(FIRST.load(core::sync::atomic::Ordering::Relaxed), 0);
    }

    /// Runs, from the send on, a method that makes a closure holding
    /// its local 0 and sends it `value`: the closure's body answers that
    /// value plus one. The closure holds `held`, and is not made unless
    /// the code leaves with it ([`making`] then makes it).
    /// Answers as [`inlined`] does.
    #[allow(clippy::type_complexity)]
    fn closed(held: u64) -> Option<(u64, [u64; 16], [u64; 24], u64, usize, u64)> {
        let _one = one();
        let mut jit = Jit::new()?;
        let code = [
            120,
            op::PUSH_CLOSURE,
            1 << 4,
            4,
            0,
            // The body: the value held, 1, +, returned.
            120,
            162,
            176,
            op::RETURN_TOP,
            // value, and the answer returned.
            64,
            op::RETURN_TOP,
        ];
        let mut value = site(Action::Value);
        value[0].ip = 9;
        let mut u = unit(&code, 1);
        u.sites = &value;
        (u.trap, u.step) = (trapping, leaving);
        u.make_closure = making;
        let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
        // The slot above the local holds the closure made at 1, and its
        // body is inlined at the send: the closure need not be made.
        assert!(g.lazy.contains(&true));
        let send = g.block_at(0, 9).expect("a block");
        assert_eq!(g.blocks[send].known, [None, Some((0, 1))]);
        assert_eq!(g.scopes.len(), 2, "the body is inlined");
        assert_eq!(g.scopes[1].closure, Some((5, 9, 1)));
        assert_eq!((g.scopes[1].bp, g.scopes[1].base), (1, 2));
        let c = jit.compile(&u).expect("compiles");
        let mut stack = [0u64; 16];
        let mut frames = [0u64; 24];
        (frames[0], frames[5], frames[7]) = (333, 2, 9001);
        // The local the closure holds.
        stack[2] = held;
        let mut serial = 40u64;
        let mut regs = regs(&mut stack, &mut frames);
        regs.frames_limit = usize::MAX as *mut u8;
        regs.serial = &raw mut serial;
        // The clock allows the closure and its activation.
        regs.allowance = 8;
        LEFT.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
        MADE.store(0, core::sync::atomic::Ordering::Relaxed);
        let status = (c.entry)(&mut regs, 0);
        let left = LEFT.load(core::sync::atomic::Ordering::Relaxed);
        let top = (regs.frame as usize).wrapping_sub(frames.as_ptr() as usize);
        Some((status, stack, frames, serial, top, left))
    }

    #[test]
    fn a_closure_s_body_is_inlined_where_the_closure_is_called() {
        let Some((status, stack, frames, serial, top, left)) = closed(40 << 1) else {
            return;
        };
        assert_eq!(status, RETURNED);
        assert_eq!(stack[0], 41 << 1);
        // No frame was pushed, but its serial number was taken; nothing
        // was written to the stack; the code did not leave.
        assert_eq!(serial, 41);
        assert!(frames[12..].iter().all(|&w| w == 0));
        assert_eq!(stack[4..], [0; 12]);
        assert_eq!(left, u64::MAX);
        assert_eq!(top as isize, -96);
        // The closure was never made.
        assert_eq!(stack[3], 0);
        assert_eq!(MADE.load(core::sync::atomic::Ordering::Relaxed), 0);
    }

    #[test]
    fn the_code_says_whether_a_frame_has_made_a_closure() {
        // Two closures one after the other; then a loop back to the
        // second, or a branch over the first.
        let closure = [op::PUSH_CLOSURE, 0, 1, 0, 171, op::POP];
        let turns = |code: &[u8]| {
            let u = unit(code, 0);
            let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
            g.turns(&u, 0).expect("turns")
        };
        let mut code = [closure, closure].concat();
        code.push(op::RETURN_SELF);
        let straight = turns(&code);
        assert_eq!((straight[0], straight[6]), (Turn::First, Turn::Later));
        // In the second one's body: another frame, which has made none.
        assert_eq!(straight[10], Turn::First);
        assert_eq!(straight[12], Turn::Later);
        // A closure made at every turn of a loop.
        let mut code = closure.to_vec();
        code.extend([op::BRANCH_BACK, 0, 0]);
        let back = code.len() as u16;
        let around = (1..=back).find_map(|offset| {
            let [low, high] = offset.to_le_bytes();
            (code[7], code[8]) = (low, high);
            let u = unit(&code, 0);
            match effect(&u, 6)?.2 {
                Flow::Jump(0) => Some(turns(&code)),
                _ => None,
            }
        });
        let around = around.expect("a loop");
        assert_eq!((around[0], around[6]), (Turn::Either, Turn::Later));
        // The first is branched over: the second may be the first.
        let mut code = vec![op::PUSH_TRUE, 32];
        code.extend(closure);
        code.extend(closure);
        code.push(op::RETURN_SELF);
        let over = (32..48).find_map(|branch| {
            code[1] = branch;
            let u = unit(&code, 0);
            match effect(&u, 1)?.2 {
                Flow::Branch(8) => Some(turns(&code)),
                _ => None,
            }
        });
        let over = over.expect("a branch");
        assert_eq!((over[2], over[8]), (Turn::First, Turn::Either));
        assert_eq!(over[14], Turn::Later);
    }

    #[test]
    fn a_branch_passed_by_is_still_come_to_in_the_interpreter() {
        // One way to B makes a closure in local 1 and tests local 0, the
        // other puts 1 there and tests false: that jump goes past B, but
        // the interpreter comes to B and the code may be entered there.
        let code = |x: u8, y: u8| {
            [
                120,
                x, // to 12 if false
                120,
                op::PUSH_CLOSURE,
                1 << 4,
                1,
                0,
                171,
                129, // local 1 := a closure that holds local 0
                120,
                16 + 4, // to 15
                op::RETURN_NIL,
                162, // 12
                129, // local 1 := 1
                op::PUSH_FALSE,
                y, // B, 15: to 17 if true
                op::RETURN_SELF,
                120, // 17
                162,
                176,
                op::RETURN_TOP,
            ]
        };
        let mut seen = 0;
        for x in 32..64 {
            for y in 32..64 {
                let code = code(x, y);
                let u = unit(&code, 2);
                let (Some((_, _, Flow::Branch(12))), Some((_, _, Flow::Branch(17)))) =
                    (effect(&u, 1), effect(&u, 15))
                else {
                    continue;
                };
                let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
                let b = g.block_at(0, 15).expect("B");
                let other = g.block_at(0, 12).expect("a block");
                assert!(matches!(g.blocks[other].end, End::Jump(t) if t != b));
                assert!(g.entry(15));
                assert_eq!(g.blocks[b].known[1], None, "a closure or 1");
                assert_eq!(g.blocks[b].virt[1], None);
                seen += 1;
            }
        }
        assert!(seen > 0);
    }

    #[test]
    fn an_answer_of_false_goes_where_the_branch_on_it_goes() {
        // foo (code 7) answers false; it is inlined in `local 0 foo`,
        // which is branched on.
        let foo = [op::RETURN_FALSE];
        let inlines = [Inline {
            code: 7,
            args: 0,
            bytes: &foo,
            local_count: 0,
            literal_count: 0,
            sites: &[],
        }];
        let mut code = [120, 64, 32, op::RETURN_NIL, op::RETURN_NIL, op::RETURN_SELF];
        let calls_foo = site(Action::Call { code: 7, locals: 0 });
        let mut seen = [0; 2];
        for branch in 32..64 {
            code[2] = branch;
            let mut u = unit(&code, 1);
            u.sites = &calls_foo;
            u.inlines = &inlines;
            let Some((_, _, Flow::Branch(5))) = effect(&u, 2) else {
                continue;
            };
            let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
            let body = &g.blocks[g.block_at(1, 0).expect("a block")];
            let to = if branch < 48 { 3 } else { 5 };
            assert!(matches!(body.end, End::Jump(t) if Some(t) == g.block_at(0, to)));
            assert_eq!(body.edges[0].slots.len(), 1, "the boolean is gone");
            seen[usize::from(branch >= 48)] += 1;
        }
        assert_eq!(seen, [1, 1], "a branch on true and one on false");
    }

    #[test]
    fn a_non_local_return_in_an_inlined_body_returns_from_the_frame() {
        let _one = one();
        let Some(mut jit) = Jit::new() else { return };
        // A closure whose body returns 2 non-locally is sent `value`;
        // after it the method would return 1.
        let code = [
            op::PUSH_CLOSURE,
            0,
            2,
            0,
            163,
            175,
            64,
            158,
            162,
            op::RETURN_TOP,
        ];
        let mut value = site(Action::Value);
        value[0].ip = 6;
        let mut u = unit(&code, 0);
        u.sites = &value;
        (u.trap, u.step) = (trapping, leaving);
        let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
        assert_eq!(g.scopes.len(), 2, "the body is inlined");
        let body = &g.blocks[g.block_at(1, 4).expect("a block")];
        assert!(matches!(body.end, End::Home { .. }));
        let c = jit.compile(&u).expect("compiles");
        let closure = [5u64 << 40, 3, 0, 0, 0];
        let run = |own: u64| {
            let mut stack = [0u64; 16];
            let mut frames = [0u64; 24];
            (frames[5], frames[7], frames[9]) = (2, 9001, own);
            stack[2] = closure.as_ptr() as u64 + 1;
            let mut serial = 40u64;
            let mut regs = regs(&mut stack, &mut frames);
            regs.frames_limit = usize::MAX as *mut u8;
            regs.serial = &raw mut serial;
            (regs.ensure, regs.simulation_root, regs.callback_dispatch) = (1, 3, 5);
            LEFT.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
            let status = (c.entry)(&mut regs, 6);
            let top = (regs.frame as usize).wrapping_sub(frames.as_ptr() as usize);
            let left = LEFT.load(core::sync::atomic::Ordering::Relaxed);
            (status, stack[0], top as isize, left)
        };
        // A method's frame is the closure's home: it returns 2.
        assert_eq!(run(0), (RETURNED, 2 << 1, -96, u64::MAX));
        // A closure's frame is not: the interpreter's, in the body's
        // frame, at the return with its one operand.
        assert_eq!(run(7), (0, 0, 96, 5 << 8 | 1));
    }

    #[test]
    fn a_closure_made_by_an_inlined_method_has_that_method_as_its_home() {
        // foo (code 7) makes a closure whose body returns 2 non-locally,
        // and sends it `value`; it is inlined in `local 0 foo`.
        let foo = [op::PUSH_CLOSURE, 0, 2, 0, 163, 175, 64, op::RETURN_TOP];
        let mut value = site(Action::Value);
        value[0].ip = 6;
        let inlines = [Inline {
            code: 7,
            args: 0,
            bytes: &foo,
            local_count: 0,
            literal_count: 0,
            sites: &value,
        }];
        let code = [120, 64, op::RETURN_TOP];
        let calls_foo = site(Action::Call { code: 7, locals: 0 });
        let mut u = unit(&code, 1);
        u.sites = &calls_foo;
        u.inlines = &inlines;
        let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
        // foo, and in it the closure's body, whose code is foo's.
        assert_eq!(g.scopes.len(), 3);
        assert_eq!((g.scopes[1].home, g.scopes[1].closure), (1, None));
        assert_eq!((g.scopes[2].home, g.scopes[2].parent), (1, 1));
        assert_eq!(g.scopes[2].closure, Some((4, 6, 0)));
        assert_eq!(g.scopes[2].inline, g.scopes[1].inline);
        // foo makes the closure in line, and the slot is known to hold it.
        let makes = &g.blocks[g.block_at(1, 0).expect("a block")];
        assert!(matches!(makes.end, End::Closure { next: 6, .. }));
        let send = &g.blocks[g.block_at(1, 6).expect("a block")];
        assert_eq!(send.known.last(), Some(&Some((1, 0))));
        // The body's non-local return is a return from foo: on in the
        // method compiled, after its send of foo.
        let body = &g.blocks[g.block_at(2, 4).expect("a block")];
        assert!(matches!(body.end, End::Home { .. }));
        assert_eq!(body.edges.len(), 1);
        assert_eq!(Some(body.edges[0].to), g.block_at(0, 2));
        // And it all compiles.
        let Some(mut jit) = Jit::new() else { return };
        jit.compile(&u).expect("compiles");
    }

    #[test]
    fn a_method_that_makes_a_closure_nothing_inlined_calls_is_not_inlined() {
        // foo (code 7) answers the closure it makes: its frame would be
        // written for the closure all the same.
        let foo = [op::PUSH_CLOSURE, 0, 2, 0, 163, 175, op::RETURN_TOP];
        let inlines = [Inline {
            code: 7,
            args: 0,
            bytes: &foo,
            local_count: 0,
            literal_count: 0,
            sites: &[],
        }];
        let code = [120, 64, op::RETURN_TOP];
        let calls_foo = site(Action::Call { code: 7, locals: 0 });
        let mut u = unit(&code, 1);
        u.sites = &calls_foo;
        u.inlines = &inlines;
        let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
        assert_eq!(g.scopes.len(), 1);
        assert!(
            g.blocks
                .iter()
                .all(|b| b.scope == 0 && b.inlined.is_empty())
        );
        let Some(mut jit) = Jit::new() else { return };
        jit.compile(&u).expect("compiles");
    }

    #[test]
    fn leaving_an_inlined_closure_s_body_pushes_a_closure_s_frame() {
        // What the closure holds is no SmallInteger: the send of `+` is
        // the helper's, in the frame of the closure's body.
        let Some((status, stack, frames, serial, top, left)) = closed(103) else {
            return;
        };
        assert_eq!(status, 0);
        assert_eq!(left, 7 << 8 | 3);
        assert_eq!((serial, top), (41, 96));
        // The caller is at the instruction after its send.
        assert_eq!(frames[11], 10);
        let body = &frames[12..24];
        // The frame compiled's receiver and method, and the closure; the
        // answer goes where the closure is, and the locals follow.
        assert_eq!((body[0], body[7], body[9]), (333, 9001, stack[3]));
        // The closure was made on the way out, by the frame compiled:
        // its body starts at 5, it takes no argument and holds one value.
        assert_eq!(stack[3], 7001);
        assert_eq!(
            MADE.load(core::sync::atomic::Ordering::Relaxed),
            5 | 1 << 40
        );
        assert_eq!((body[6], body[3], body[5], body[11]), (40, 3, 4, 7));
        // The stack: the value held is the first local, then the operands.
        assert_eq!(stack[4..7], [103, 103, 1 << 1]);
    }

    /// One at a time: the tests that note what the helpers were called
    /// with share where it is noted.
    fn one() -> std::sync::MutexGuard<'static, ()> {
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        ONE.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Where the helper for leaving an inlined method was last called:
    /// the instruction and the depth.
    static LEFT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
    static MADE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
    /// Which inlined frames it was told were written, and which to give
    /// an activation.
    static WRITTEN: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

    /// As the runtime's [`MakeClosure`]: notes the shape, gives the frame
    /// an activation, and answers a word that stands for the closure.
    extern "C" fn making(_: *mut Regs, frame: *mut u8, shape: u64, _: *const u64) -> u64 {
        MADE.store(shape, core::sync::atomic::Ordering::Relaxed);
        // SAFETY: a frame of the test's, or above it with room.
        unsafe {
            frame
                .offset(LAYOUT.activation as isize)
                .cast::<u64>()
                .write(8001);
        }
        7001
    }

    extern "C" fn leaving(_: *mut Regs, ip: u64, depth: u64, _: u64) -> u64 {
        LEFT.store(ip << 8 | depth, core::sync::atomic::Ordering::Relaxed);
        1
    }

    /// As the runtime's: the frames are pushed, and the code leaves.
    extern "C" fn trapping(
        regs: *mut Regs,
        ip: u64,
        depths: u64,
        _: u64,
        frames: u64,
        written: u64,
    ) -> u64 {
        // SAFETY: the code compiled passes its table and the registers
        // it was entered with, which the test made with room.
        unsafe {
            let chain =
                core::slice::from_raw_parts(frames as *const Pushed, (written >> 32) as usize);
            push_inlined(regs, &LAYOUT, chain, written & 0xffff_ffff, ip);
        }
        WRITTEN.store(written & 0xffff_ffff, core::sync::atomic::Ordering::Relaxed);
        LEFT.store(
            ip << 8 | depths & 0xffff_ffff,
            core::sync::atomic::Ordering::Relaxed,
        );
        1
    }

    /// Runs `local 0 foo` returned, with foo (the method of code 7, whose
    /// bytecode is given) inlined for receivers of lineage 5, on such a
    /// receiver. Answers the status, the stack, the two frames, the next
    /// serial number (it was 40), how far the top frame is from the
    /// first, and what [`LEFT`] then holds.
    #[allow(clippy::type_complexity)]
    fn inlined(callee: &[u8]) -> Option<(u64, [u64; 16], [u64; 24], u64, usize, u64)> {
        inlined_with(callee, &[])
    }

    /// As [`inlined`], the callee's sends compiled from the sites given.
    #[allow(clippy::type_complexity)]
    fn inlined_with(
        callee: &[u8],
        sites: &[Site],
    ) -> Option<(u64, [u64; 16], [u64; 24], u64, usize, u64)> {
        let _one = one();
        let mut jit = Jit::new()?;
        let code = [120, 64, op::RETURN_TOP];
        let call = site(Action::Call { code: 7, locals: 0 });
        let inlines = [Inline {
            code: 7,
            args: 0,
            bytes: callee,
            local_count: 0,
            literal_count: 0,
            sites,
        }];
        let mut u = unit(&code, 1);
        u.sites = &call;
        u.inlines = &inlines;
        (u.trap, u.step) = (trapping, leaving);
        let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
        assert_eq!(
            g.scopes.len(),
            2 + sites.len(),
            "the method is inlined, and the bodies of the closures it calls"
        );
        let c = jit.compile(&u).expect("compiles");
        let object = [5u64 << 40, 1, 777];
        let mut stack = [0u64; 16];
        let mut frames = [0u64; 24];
        frames[5] = 2;
        stack[2] = object.as_ptr() as u64 + 1;
        let mut targets = [Target::NONE; 8];
        (targets[7].code, targets[7].method) = (1, 9001);
        let mut serial = 40u64;
        let mut regs = regs(&mut stack, &mut frames);
        regs.targets = targets.as_mut_ptr();
        regs.frames_limit = usize::MAX as *mut u8;
        regs.serial = &raw mut serial;
        regs.allowance = 8;
        LEFT.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
        let status = (c.entry)(&mut regs, 0);
        let left = LEFT.load(core::sync::atomic::Ordering::Relaxed);
        let top = (regs.frame as usize).wrapping_sub(frames.as_ptr() as usize);
        Some((status, stack, frames, serial, top, left))
    }

    #[test]
    fn an_inlined_method_runs_without_a_frame() {
        // foo answers 1 + 2.
        let Some((status, stack, frames, serial, top, left)) =
            inlined(&[162, 163, 176, op::RETURN_TOP])
        else {
            return;
        };
        assert_eq!(status, RETURNED);
        assert_eq!(stack[0], 3 << 1);
        // No frame was pushed, but its serial number was taken; nothing
        // was written to the stack; the code did not leave.
        assert_eq!(serial, 41);
        assert!(frames[12..].iter().all(|&w| w == 0));
        assert_eq!(stack[3..], [0; 13]);
        assert_eq!(left, u64::MAX);
        // The frame popped is the caller's.
        assert_eq!(top as isize, -96);
    }

    #[test]
    fn an_inlined_method_that_calls_pushes_its_frame_for_the_call() {
        let _one = one();
        let Some(mut jit) = Jit::new() else { return };
        // bar (code 8) answers 2, and is compiled.
        let bar = jit
            .compile(&unit(&[163, op::RETURN_TOP], 0))
            .expect("compiles");
        // foo (code 7) answers self bar, and is inlined in `local 0 foo`.
        let foo = [op::PUSH_SELF, 64, op::RETURN_TOP];
        let calls_bar = site(Action::Call { code: 8, locals: 0 });
        let inlines = [Inline {
            code: 7,
            args: 0,
            bytes: &foo,
            local_count: 0,
            literal_count: 0,
            sites: &calls_bar,
        }];
        let code = [120, 64, op::RETURN_TOP];
        let calls_foo = site(Action::Call { code: 7, locals: 0 });
        let mut u = unit(&code, 1);
        u.sites = &calls_foo;
        u.inlines = &inlines;
        u.trap = trapping;
        u.step = leaving;
        let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
        assert_eq!(g.scopes.len(), 2, "the method is inlined");
        let c = jit.compile(&u).expect("compiles");
        let object = [5u64 << 40, 1, 777];
        let mut stack = [0u64; 16];
        let mut frames = [0u64; 36];
        frames[5] = 2;
        stack[2] = object.as_ptr() as u64 + 1;
        let mut targets = [Target::NONE; 9];
        (targets[7].code, targets[7].method) = (1, 9001);
        (targets[8].code, targets[8].method) = (bar.entry as usize, 9002);
        targets[8].need = 1;
        let mut serial = 40u64;
        let mut regs = regs(&mut stack, &mut frames);
        regs.targets = targets.as_mut_ptr();
        regs.frames_limit = usize::MAX as *mut u8;
        regs.stack_limit = stack.as_mut_ptr().wrapping_add(16);
        regs.room = 4;
        regs.serial = &raw mut serial;
        LEFT.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
        assert_eq!((c.entry)(&mut regs, 0), RETURNED);
        // The answer came back through foo; no helper was called.
        assert_eq!(stack[0], 2 << 1);
        assert_eq!(LEFT.load(core::sync::atomic::Ordering::Relaxed), u64::MAX);
        // foo's frame was pushed for the call, with the serial number it
        // took when the code went to it, then bar's above it.
        assert_eq!(serial, 42);
        assert_eq!((frames[12 + 6], frames[12 + 7]), (40, 9001));
        assert_eq!((frames[24 + 6], frames[24 + 7]), (41, 9002));
        // foo's frame: its receiver, where its answer goes, its locals.
        assert_eq!(
            (frames[12], frames[12 + 3], frames[12 + 5]),
            (stack[2], 3, 4)
        );
        assert_eq!(stack[3], stack[2]);
        // Both are gone again, and the caller's with them.
        let top = regs.frame as isize - frames.as_ptr() as isize;
        assert_eq!(top, -96);
        assert_eq!(regs.room, 4);
    }

    /// Runs `local 0 foo` returned, where foo (code 7) answers
    /// `self bar` and bar (code 8) has the bytecode given, both inlined
    /// for receivers of lineage 5, on such a receiver. Answers as
    /// [`inlined`] does, with three frames.
    #[allow(clippy::type_complexity)]
    fn nested(bar: &[u8]) -> Option<(u64, [u64; 16], [u64; 36], u64, usize, u64)> {
        let _one = one();
        let mut jit = Jit::new()?;
        let foo = [op::PUSH_SELF, 64, op::RETURN_TOP];
        let calls_bar = site(Action::Call { code: 8, locals: 0 });
        let inlines = [
            Inline {
                code: 7,
                args: 0,
                bytes: &foo,
                local_count: 0,
                literal_count: 0,
                sites: &calls_bar,
            },
            Inline {
                code: 8,
                args: 0,
                bytes: bar,
                local_count: 0,
                literal_count: 0,
                sites: &[],
            },
        ];
        let code = [120, 64, op::RETURN_TOP];
        let calls_foo = site(Action::Call { code: 7, locals: 0 });
        let mut u = unit(&code, 1);
        u.sites = &calls_foo;
        u.inlines = &inlines;
        (u.trap, u.step) = (trapping, leaving);
        let g = Graph::build(&u, &depths(&u).expect("depths")).expect("a graph");
        assert_eq!(g.scopes.len(), 3, "both methods are inlined");
        assert_eq!((g.scopes[2].parent, g.scopes[2].level), (1, 2));
        let c = jit.compile(&u).expect("compiles");
        let object = [5u64 << 40, 1, 777];
        let mut stack = [0u64; 16];
        let mut frames = [0u64; 36];
        frames[5] = 2;
        stack[2] = object.as_ptr() as u64 + 1;
        let mut targets = [Target::NONE; 9];
        (targets[7].code, targets[7].method) = (1, 9001);
        (targets[8].code, targets[8].method) = (1, 9002);
        let mut serial = 40u64;
        let mut regs = regs(&mut stack, &mut frames);
        regs.targets = targets.as_mut_ptr();
        regs.frames_limit = usize::MAX as *mut u8;
        regs.serial = &raw mut serial;
        LEFT.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
        let status = (c.entry)(&mut regs, 0);
        let left = LEFT.load(core::sync::atomic::Ordering::Relaxed);
        let top = (regs.frame as usize).wrapping_sub(frames.as_ptr() as usize);
        Some((status, stack, frames, serial, top, left))
    }

    #[test]
    fn a_method_is_inlined_in_an_inlined_method() {
        // bar answers 1 + 2.
        let Some((status, stack, frames, serial, top, left)) =
            nested(&[162, 163, 176, op::RETURN_TOP])
        else {
            return;
        };
        assert_eq!(status, RETURNED);
        assert_eq!(stack[0], 3 << 1);
        // No frame was pushed, but two serial numbers were taken; nothing
        // was written to the stack; the code did not leave.
        assert_eq!(serial, 42);
        assert!(frames[12..].iter().all(|&w| w == 0));
        assert_eq!(stack[3..], [0; 13]);
        assert_eq!(left, u64::MAX);
        assert_eq!(top as isize, -96);
    }

    #[test]
    fn leaving_a_method_inlined_in_another_pushes_both_frames() {
        // bar answers 1 + self, and self is no SmallInteger: the send of
        // `+` is the helper's, in bar's frame, above foo's.
        let Some((status, stack, frames, serial, top, left)) =
            nested(&[162, op::PUSH_SELF, 176, op::RETURN_TOP])
        else {
            return;
        };
        // The helper was called at the send with two operands, and said
        // to leave.
        assert_eq!(status, 0);
        assert_eq!(left, 2 << 8 | 2);
        assert_eq!(serial, 42);
        assert_eq!(top, 2 * 96);
        // The caller is at the instruction after its send; foo's frame is
        // at the one after its own; bar's at the send.
        assert_eq!(frames[11], 2);
        let (foo, bar) = (&frames[12..24], &frames[24..36]);
        assert_eq!((foo[6], foo[7], foo[11]), (40, 9001, 2));
        assert_eq!((bar[6], bar[7], bar[11]), (41, 9002, 2));
        // Each with its receiver, where its answer goes and its locals.
        assert_eq!((foo[0], foo[3], foo[5]), (stack[2], 3, 4));
        assert_eq!((bar[0], bar[3], bar[5]), (stack[2], 4, 5));
        // And the stack: the receiver twice, then bar's operands.
        assert_eq!(stack[3..7], [stack[2], stack[2], 1 << 1, stack[2]]);
    }

    #[test]
    fn an_inlined_method_that_leaves_after_a_closure_gets_its_activation() {
        // foo sends `value` to a closure that answers 1, or not, and then
        // leaves as in the test after this one.
        let leaves = [162, op::PUSH_SELF, 176, op::RETURN_TOP];
        let mut code = vec![op::PUSH_CLOSURE, 0, 2, 0, 162, op::RETURN_TOP, 64, op::POP];
        code.extend(leaves);
        let mut value = site(Action::Value);
        value[0].ip = 6;
        let told = || WRITTEN.load(core::sync::atomic::Ordering::Relaxed);
        let Some((status, _, _, serial, _, left)) = inlined_with(&code, &value) else {
            return;
        };
        assert_eq!((status, left), (0, 10 << 8 | 2));
        assert_eq!(serial, 42, "foo's and the body's");
        // The closure and foo's activation were counted and not made: the
        // runtime makes the activation (bit 16, the first frame's).
        assert_eq!(told(), 1 << 16);
        inlined(&leaves);
        assert_eq!(told(), 0);
    }

    #[test]
    fn an_inlined_method_that_leaves_pushes_its_frame() {
        // foo answers 1 + self, and self is no SmallInteger: the send of
        // `+` is the interpreter's, in foo's frame.
        let Some((status, stack, frames, serial, top, left)) =
            inlined(&[162, op::PUSH_SELF, 176, op::RETURN_TOP])
        else {
            return;
        };
        assert_eq!(status, 0);
        // It leaves at instruction 2 with two operands.
        assert_eq!(left, 2 << 8 | 2);
        // The stack as the interpreter would have it: the caller's local,
        // the receiver, and foo's operands.
        assert_eq!(stack[2..6], [stack[2], stack[2], 1 << 1, stack[2]]);
        // The caller is at the instruction after the send; foo's frame
        // is on top, with the serial number taken at the send.
        assert_eq!(frames[11], 2);
        assert_eq!(top, 96);
        let foo = &frames[12..];
        assert_eq!((foo[0], foo[6], foo[7]), (stack[2], 40, 9001));
        // Its receiver's slot, its arguments, its first local, where it
        // is.
        assert_eq!((foo[3], foo[4], foo[5], foo[11]), (3, 0, 4, 2));
        // Not a closure's, no activation, and the code is number 7.
        assert_eq!((foo[8], foo[9], foo[10]), (0, 0, 8 << 32));
        assert_eq!(serial, 41);
    }

    #[test]
    fn a_job_is_compiled_on_the_compiler_s_thread() {
        let Some(mut jit) = Jit::new() else { return };
        // 3 + 4, returned to where the frame's receiver was.
        let code = [
            op::PUSH_INTEGER,
            3,
            0,
            op::PUSH_INTEGER,
            4,
            0,
            176,
            op::RETURN_TOP,
        ];
        assert!(jit.poll(true).is_none());
        for token in [7, 8] {
            jit.request(Job {
                unit: Unit {
                    epoch: token,
                    ..unit(&[], 1)
                },
                bytes: code.to_vec(),
                sites: Vec::new(),
                callees: Vec::new(),
            });
        }
        assert!(jit.outstanding());
        // In the order asked for.
        let first = jit.poll(true).expect("done");
        let second = jit.poll(true).expect("done");
        assert_eq!((first.token, second.token), (7, 8));
        assert!(!jit.outstanding() && jit.poll(false).is_none());
        let c = jit
            .install(second.generated.expect("compiles"))
            .expect("installs");
        let mut stack = [0u64; 16];
        let mut frame = [0u64; 12];
        frame[5] = 2;
        let mut regs = regs(&mut stack, &mut frame);
        assert_eq!((c.entry)(&mut regs, 0), RETURNED);
        assert_eq!(stack[0], 7 << 1);
        assert_eq!(jit.compiled, 1);
    }

    #[test]
    fn straight_line_code_runs() {
        let Some(mut jit) = Jit::new() else { return };
        // local0 := 3 + 4; then (local0 < 10) is returned to where the
        // frame's receiver was: word 0 of the stack. The local is never
        // written to the frame, which nothing reads after the return.
        let code = [
            op::PUSH_INTEGER,
            3,
            0,
            op::PUSH_INTEGER,
            4,
            0,
            176,
            128,
            120,
            op::PUSH_INTEGER,
            10,
            0,
            185,
            op::RETURN_TOP,
        ];
        let c = jit.compile(&unit(&code, 1)).expect("compiles");
        // A frame with its first local at word 2 of the stack.
        let mut stack = [0u64; 16];
        let mut frame = [0u64; 12];
        frame[5] = 2;
        let mut regs = regs(&mut stack, &mut frame);
        assert_eq!((c.entry)(&mut regs, 0), RETURNED);
        assert_eq!(stack[0], 103);
        assert_eq!(stack[2], 0);
    }

    /// The instruction the helper was first called at.
    static FIRST: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

    extern "C" fn noting(_: *mut Regs, ip: u64, _: u64, _: u64) -> u64 {
        FIRST.store(ip, core::sync::atomic::Ordering::Relaxed);
        1
    }

    /// What common send `k` of SmallIntegers `a` and `b` answers without
    /// a send, as the interpreter computes it.
    fn expected(k: usize, a: i64, b: i64) -> Option<i64> {
        let n = match k {
            2 => a.checked_mul(b)?,
            3 if b != 0 => {
                let q = a.checked_div(b)?;
                if a % b != 0 && ((a < 0) != (b < 0)) {
                    q - 1
                } else {
                    q
                }
            }
            4 if b != 0 => {
                let r = a.checked_rem(b)?;
                if r != 0 && ((r < 0) != (b < 0)) {
                    r + b
                } else {
                    r
                }
            }
            5 if (0..=62).contains(&b) => {
                let r = a << b;
                if r >> b != a {
                    return None;
                }
                r
            }
            6 if a >= 0 && (0..=63).contains(&b) => a >> b,
            7 => a & b,
            8 => a | b,
            _ => return None,
        };
        (-(1 << 62)..1 << 62).contains(&n).then_some(n)
    }

    #[test]
    fn small_integer_operations_agree_with_the_interpreter() {
        let _one = one();
        let Some(mut jit) = Jit::new() else { return };
        let most = (1i64 << 62) - 1;
        let values = [
            0,
            1,
            -1,
            2,
            -2,
            3,
            -3,
            7,
            -7,
            10,
            61,
            62,
            63,
            64,
            -64,
            1 << 31,
            -(1 << 31),
            3_037_000_499,
            -3_037_000_500,
            1 << 61,
            -(1 << 61),
            most,
            most - 1,
            -most,
            -most - 1,
        ];
        for k in 2..=8usize {
            // local 0, local 1, the send, and the answer returned.
            let code = [120, 121, 176 + k as u8, op::RETURN_TOP];
            let mut u = unit(&code, 2);
            u.step = noting;
            let c = jit.compile(&u).expect("compiles");
            for a in values {
                for b in values {
                    let mut stack = [0u64; 16];
                    let mut frame = [0u64; 12];
                    frame[5] = 2;
                    stack[2] = (a << 1) as u64;
                    stack[3] = (b << 1) as u64;
                    let mut regs = regs(&mut stack, &mut frame);
                    FIRST.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
                    (c.entry)(&mut regs, 0);
                    let at = FIRST.load(core::sync::atomic::Ordering::Relaxed);
                    match expected(k, a, b) {
                        // In line (a divisor of -1 is not): the frame
                        // returns the answer to where its receiver was.
                        Some(n) if at == u64::MAX => {
                            assert_eq!(stack[0] as i64, n << 1, "{k}: {a} {b}");
                        }
                        Some(_) => assert!(matches!(k, 3 | 4) && b == -1, "{k}: {a} {b}"),
                        // Left to the helper, the operands as they were.
                        None => {
                            assert_eq!(at, 2, "{k}: {a} {b}");
                            assert_eq!(stack[4] as i64, a << 1);
                            assert_eq!(stack[5] as i64, b << 1);
                        }
                    }
                }
            }
        }
    }
}
