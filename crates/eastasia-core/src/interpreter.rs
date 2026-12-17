// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! The V5 interpreter.
//!
//! Frames live on a Rust-managed stack (implementation plan, section 2.4).
//! The operand stack holds, for each frame, the message receiver, then the
//! arguments, then the locals, then the frame's operands.
//!
//! Send lookup follows psoup exactly (`interpreter.cc`: `OrdinarySendMiss`,
//! `LexicalSend`, `ProtectedSend`, `ImplicitReceiverSendMiss`,
//! `OuterSendMiss`, `SuperSendMiss`, `DNUSend`), which is also the lookup of
//! the formal semantics.
//!
//! M1 scope: sends, lookup, DNU, natives with their three outcomes, the
//! failure path, local returns, branches, literals, parameters, locals and
//! arrays. Closures, non-local return, eventual sends and
//! `nonBooleanReceiver:` arrive in M2 and are reported as unimplemented.

// Errors are built lazily (`ok_or_else`) on the hot paths: building one
// eagerly and dropping it cost about a fifth of the run time
// (EURASIA_PERFORMANCE_2026-11-19.md).
#![allow(clippy::unnecessary_lazy_evaluations)]

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::feedback::{Case, Feedback, How, Levels, UNKNOWN_LINEAGE};
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::bytecode::{SendKind, instruction_length, op};
use crate::gc;
use crate::host::{Clock, Host};
use crate::host::{HostCallbacks, HostError, HostValue};
use crate::machine::{ActorState, FrameState, MachineState};
use crate::natives::{self, Native, NativeContext, Outcome, Reason};
use crate::object::{
    Access, Body, FROZEN, Format, Heap, MethodHeader, MethodKind, PromiseRecord, SHARED, Space,
    VALUE, VALUE_CLASS,
};
use crate::roles::{Role, Roles};
use crate::value::Value;
use eurasia_core::object::Heap as EurasiaHeap;

/// The deepest frame stack M1 allows. Exceeding it is an error in M1; in M2
/// it becomes the failure `#exhausted: #stack` (operation list, section 0).
pub const MAX_FRAMES: usize = 100_000;

/// How deep compiled code may nest on the machine's stack before it goes
/// back to the loop (each level is a compiled activation and the helper).
const MAX_JIT_DEPTH: usize = 2_000;

/// How deep compiled code may nest by its own calls (a send in line),
/// each level a compiled activation alone.
const JIT_ROOM: u64 = 10_000;

/// [`crate::jit::Step`]: the helper compiled code calls.
extern "C" fn jit_step(regs: *mut crate::jit::Regs, ip: u64, depth: u64, expected: u64) -> u64 {
    // SAFETY: compiled code passes the registers it was entered with,
    // whose `vm` is the VM that entered it and is not otherwise in use
    // while its compiled code runs.
    let vm = unsafe { &mut *(*regs).vm.cast::<Vm>() };
    vm.jit_step(ip as usize, depth as usize, expected)
}

/// [`crate::jit::Trap`]: what a method inlined in the code `index` calls
/// to leave.
extern "C" fn jit_trap(
    regs: *mut crate::jit::Regs,
    ip: u64,
    depths: u64,
    index: u64,
    frames: u64,
    written: u64,
) -> u64 {
    const LOW: u64 = 0xffff_ffff;
    let fl = frame_layout();
    // SAFETY: compiled code passes where its code's table of the frames
    // is, which lives as long as the code may run, and how many they are.
    let chain = unsafe {
        core::slice::from_raw_parts(
            frames as *const crate::jit::Pushed,
            (written >> 32) as usize,
        )
    };
    // SAFETY: the registers compiled code runs with, the stack as the
    // inlined method's frame has it, and room for the frames (the code
    // checked when it went to each inlined method).
    unsafe { crate::jit::push_inlined(regs, &fl, chain, written & LOW, ip) };
    let expected = (index >> 32).checked_sub(1).unwrap_or(u64::MAX);
    // SAFETY: as in `jit_step`.
    let vm = unsafe { &mut *(*regs).vm.cast::<Vm>() };
    // A frame whose activation was counted and not made gets it now
    // (bit 16 + k of `written`).
    for k in 0..chain.len() {
        if written >> (16 + k) & 1 != 0 {
            // SAFETY: the frames just pushed, the last of which is on top.
            unsafe {
                let frame = (*regs)
                    .frame
                    .offset(-((chain.len() - 1 - k) as isize) * fl.size as isize);
                vm.jit_make_closure(frame, 0, core::ptr::null());
            }
        }
    }
    let status = vm.jit_trap(
        ip as usize,
        (depths & LOW) as usize,
        (index & LOW) as usize,
        expected,
    );
    if status != 0 || expected == u64::MAX {
        return 1;
    }
    // SAFETY: the helper let the code go on, so the frames pushed are on
    // top again.
    if unsafe { crate::jit::pop_inlined(regs, &fl, chain) } {
        return 0;
    }
    // The frames stay, and the interpreter goes on.
    // SAFETY: as in `jit_step`.
    let vm = unsafe { &mut *(*regs).vm.cast::<Vm>() };
    vm.jit_step(expected as usize, (depths >> 32) as usize, u64::MAX);
    1
}

/// Where a frame's fields are.
fn frame_layout() -> crate::jit::FrameLayout {
    crate::jit::FrameLayout {
        receiver: core::mem::offset_of!(Frame, receiver) as i32,
        literals: core::mem::offset_of!(Frame, literals) as i32,
        mixin: core::mem::offset_of!(Frame, mixin) as i32,
        bp: core::mem::offset_of!(Frame, bp) as i32,
        arg_count: core::mem::offset_of!(Frame, arg_count) as i32,
        lp: core::mem::offset_of!(Frame, lp) as i32,
        serial: core::mem::offset_of!(Frame, serial) as i32,
        method: core::mem::offset_of!(Frame, method) as i32,
        activation: core::mem::offset_of!(Frame, activation) as i32,
        closure: core::mem::offset_of!(Frame, closure) as i32,
        code: core::mem::offset_of!(Frame, code) as i32,
        site_code: core::mem::offset_of!(Frame, site_code) as i32,
        ip: core::mem::offset_of!(Frame, ip) as i32,
        size: core::mem::size_of::<Frame>() as i32,
    }
}

/// [`crate::jit::Learn`].
extern "C" fn jit_learn(regs: *mut crate::jit::Regs, class: u64) -> u64 {
    // SAFETY: as in `jit_step`.
    let vm = unsafe { &mut *(*regs).vm.cast::<Vm>() };
    vm.jit_learn(Value::from_bits(class));
    0
}

/// [`crate::jit::MakeFloat`].
extern "C" fn jit_make_float(regs: *mut crate::jit::Regs, bits: u64) -> u64 {
    // SAFETY: as in `jit_step`.
    let vm = unsafe { &mut *(*regs).vm.cast::<Vm>() };
    vm.jit_make_float(bits)
}

/// [`crate::jit::MakeClosure`].
extern "C" fn jit_make_closure(
    regs: *mut crate::jit::Regs,
    frame: *mut u8,
    shape: u64,
    held: *const u64,
) -> u64 {
    // SAFETY: as in `jit_step`.
    let vm = unsafe { &mut *(*regs).vm.cast::<Vm>() };
    // SAFETY: compiled code's call: a frame it wrote, and the values.
    unsafe { vm.jit_make_closure(frame, shape, held) }
}

/// What compiled code calls when an arithmetic send it compiled for
/// Floats alone (its feedback had nothing else) meets two SmallIntegers:
/// `(regs, the code's index)`. The code is discarded, and compiled again
/// without that guess.
extern "C" fn jit_not_float(regs: *mut crate::jit::Regs, index: u64) -> u64 {
    // SAFETY: as in `jit_step`.
    let vm = unsafe { &mut *(*regs).vm.cast::<Vm>() };
    vm.jit_not_float(index as usize);
    0
}

/// [`crate::jit::Invoke`].
extern "C" fn jit_invoke(
    regs: *mut crate::jit::Regs,
    target: *const crate::jit::Target,
    key: u64,
    frame: *mut u8,
    base: *mut u64,
    site_code: u32,
    shape: u64,
) -> u64 {
    // SAFETY: compiled code's call.
    unsafe {
        crate::jit::invoke(
            regs,
            &frame_layout(),
            target,
            key,
            frame,
            base,
            site_code,
            shape,
        )
    }
}

/// [`crate::jit::Resume`].
extern "C" fn jit_resume(
    regs: *mut crate::jit::Regs,
    serial: u64,
    next: u64,
    depth: u64,
    epoch: u64,
) -> u64 {
    // SAFETY: as in `jit_step`.
    let vm = unsafe { &mut *(*regs).vm.cast::<Vm>() };
    vm.jit_resume(serial, next, depth, epoch)
}

/// Why execution stopped abnormally. These are VM-level errors, not Newspeak
/// exceptions: a correct image never causes one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VmError {
    /// A value that should be an object of some kind is not.
    Malformed(&'static str),
    /// Bytecode that does not decode, or an operand out of range.
    InvalidBytecode {
        /// The method's selector.
        selector: String,
        /// The zero-based bytecode index.
        index: usize,
    },
    /// An instruction or feature that a later milestone implements.
    Unimplemented {
        /// What is missing.
        what: &'static str,
        /// The method's selector.
        selector: String,
    },
    /// A method's class chain does not contain the mixin it was compiled in.
    MixinApplicationNotFound,
    /// No `doesNotUnderstand:` method anywhere in the class chain.
    RecursiveDoesNotUnderstand,
    /// A method header names an unknown native, or the wrong arity.
    BadNative(u32),
    /// The frame stack exceeded [`MAX_FRAMES`]; the innermost frames and
    /// the outermost few, innermost first, as `Class>>selector` (the
    /// receiver's class).
    StackExhausted(Vec<String>),
    /// A getter or setter ran on an object without that slot.
    BadSlotAccess {
        /// The accessor's selector.
        selector: String,
        /// The receiver's class name, if it has one.
        receiver_class: String,
    },
    /// The step limit set by [`Vm::set_step_limit`] was reached.
    StepLimitReached,
    /// The image has no method for a VM upcall (named by its role).
    MissingUpcall(&'static str),
    /// The host asked the VM to stop ([`Host::interrupted`]): a replay that
    /// diverged.
    Interrupted,
}

impl fmt::Display for VmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VmError::Malformed(what) => write!(f, "malformed image: {what}"),
            VmError::InvalidBytecode { selector, index } => {
                write!(f, "invalid bytecode in {selector} at index {index}")
            }
            VmError::Unimplemented { what, selector } => {
                write!(f, "{what} is not implemented yet (in {selector})")
            }
            VmError::MixinApplicationNotFound => write!(f, "cannot find mixin application"),
            VmError::RecursiveDoesNotUnderstand => write!(f, "recursive #doesNotUnderstand:"),
            VmError::BadNative(id) => write!(f, "bad native method (catalog id {id})"),
            VmError::StackExhausted(top) => {
                write!(f, "stack exhausted; innermost frames: {}", top.join(" < "))
            }
            VmError::BadSlotAccess {
                selector,
                receiver_class,
            } => write!(
                f,
                "accessor {selector} on an instance of {receiver_class}, which has no such slot"
            ),
            VmError::StepLimitReached => write!(f, "step limit reached"),
            VmError::MissingUpcall(role) => write!(f, "the image has no method for {role}"),
            VmError::Interrupted => write!(f, "interrupted by the host"),
        }
    }
}

/// How a run ended normally.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Completion {
    /// The entry send returned this value.
    Returned(Value),
    /// The program sent `vm exit:` with this code.
    Exited(i32),
    /// Nothing can run before this monotonic time (in nanoseconds), the next
    /// timer, and the host does not block ([`Host::blocks`]): it calls
    /// [`Vm::resume`] once that time has come.
    Waiting(u64),
    /// The top frame is at an entry of a compiled method: the host calls
    /// compiled function `.0` with the VM's address and the entry's block
    /// `.1`, then [`Vm::continue_after_compiled`] with its status
    /// (newspeak/EURASIA_COMPILER_DESIGN_2026-11-19.md).
    Compiled(u32, u32),
}

/// A frame: a plain record of integers (every bit pattern is one), which
/// compiled code can also push and pop: its layout is fixed (`#[repr(C)]`;
/// on wasm32, `crate::compiler`'s `FRAME_` offsets, checked below).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    /// A number unique to this frame for the life of the VM.
    serial: u64,
    method: Value,
    /// The method's literal array and mixin, so that a send does not look
    /// the method up; reloaded whenever the lookup cache is cleared.
    literals: Value,
    mixin: Value,
    receiver: Value,
    /// The frame's activation handle, once something has asked for it.
    activation: OptValue,
    /// For a closure frame, the closure.
    closure: OptValue,
    /// The frame's bytecode: 0, its method's; else `k`, the VM's pinned
    /// code `k - 1`. A method's bytecode can change only while it is
    /// unfrozen (`Method>>bytecode:`); a frame keeps the code it began
    /// with, pinned when its method's is replaced.
    code: u32,
    /// One more than the index of the method's entry in the heap's code
    /// table, where what the interpreter learns at the frame's send sites
    /// is kept (design, section 6); 0 for a frame whose code is pinned or
    /// whose method is not a method.
    site_code: u32,
    /// Index of the message receiver; the arguments follow it.
    bp: usize,
    arg_count: usize,
    /// Index of the first local.
    lp: usize,
    ip: usize,
}

#[cfg(target_pointer_width = "32")]
const _: () = {
    use crate::compiler as c;
    use core::mem::{offset_of, size_of};
    assert!(size_of::<Frame>() == c::FRAME_SIZE as usize);
    assert!(offset_of!(Frame, serial) == c::FRAME_SERIAL as usize);
    assert!(offset_of!(Frame, method) == c::FRAME_METHOD as usize);
    assert!(offset_of!(Frame, literals) == c::FRAME_LITERALS as usize);
    assert!(offset_of!(Frame, mixin) == c::FRAME_MIXIN as usize);
    assert!(offset_of!(Frame, receiver) == c::FRAME_RECEIVER as usize);
    assert!(offset_of!(Frame, activation) == c::FRAME_ACTIVATION as usize);
    assert!(offset_of!(Frame, closure) == c::FRAME_CLOSURE as usize);
    assert!(offset_of!(Frame, code) == c::FRAME_CODE as usize);
    assert!(offset_of!(Frame, bp) == c::FRAME_BP as usize);
    assert!(offset_of!(Frame, arg_count) == c::FRAME_ARG_COUNT as usize);
    assert!(offset_of!(Frame, lp) == c::FRAME_LP as usize);
    assert!(offset_of!(Frame, ip) == c::FRAME_IP as usize);
    assert!(size_of::<TargetEntry>() == c::TARGET_SIZE as usize);
    assert!(offset_of!(TargetEntry, method) == c::TARGET_METHOD as usize);
    assert!(offset_of!(TargetEntry, literals) == c::TARGET_LITERALS as usize);
    assert!(offset_of!(TargetEntry, mixin) == c::TARGET_MIXIN as usize);
    assert!(offset_of!(TargetEntry, fixed) == c::TARGET_FIXED as usize);
    assert!(offset_of!(TargetEntry, function) == c::TARGET_FUNCTION as usize);
    assert!(offset_of!(TargetEntry, literal_offset) == c::TARGET_LITERAL_OFFSET as usize);
    assert!(offset_of!(TargetEntry, literal_count) == c::TARGET_LITERAL_COUNT as usize);
    assert!(offset_of!(TargetEntry, locals) == c::TARGET_LOCALS as usize);
    assert!(offset_of!(TargetEntry, receiver_kind) == c::TARGET_RECEIVER_KIND as usize);
    assert!(size_of::<ClosureTarget>() == c::CTARGET_SIZE as usize);
    assert!(offset_of!(ClosureTarget, method) == c::CTARGET_METHOD as usize);
    assert!(offset_of!(ClosureTarget, literals) == c::CTARGET_LITERALS as usize);
    assert!(offset_of!(ClosureTarget, mixin) == c::CTARGET_MIXIN as usize);
    assert!(offset_of!(ClosureTarget, initial_ip) == c::CTARGET_INITIAL_IP as usize);
    assert!(offset_of!(ClosureTarget, function) == c::CTARGET_FUNCTION as usize);
    assert!(offset_of!(ClosureTarget, block) == c::CTARGET_BLOCK as usize);
    assert!(offset_of!(ClosureTarget, literal_offset) == c::CTARGET_LITERAL_OFFSET as usize);
    assert!(offset_of!(ClosureTarget, literal_count) == c::CTARGET_LITERAL_COUNT as usize);
    assert!(offset_of!(ClosureTarget, args) == c::CTARGET_ARGS as usize);
};

/// An optional Value in one word: 0 (SmallInteger 0, never an activation
/// or a closure) is none.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OptValue(u64);

impl OptValue {
    const NONE: OptValue = OptValue(0);
    fn get(self) -> Option<Value> {
        (self.0 != 0).then(|| Value::from_bits(self.0))
    }
    fn is_some(self) -> bool {
        self.0 != 0
    }
    fn map(self, f: impl FnOnce(Value) -> Value) -> OptValue {
        self.get().map(f).into()
    }
    fn unwrap_or(self, v: Value) -> Value {
        self.get().unwrap_or(v)
    }
    fn expect(self, why: &str) -> Value {
        self.get().expect(why)
    }
}

impl From<Option<Value>> for OptValue {
    fn from(v: Option<Value>) -> OptValue {
        v.map_or(OptValue::NONE, |v| OptValue(v.to_bits()))
    }
}

impl IntoIterator for OptValue {
    type Item = Value;
    type IntoIter = core::option::IntoIter<Value>;
    fn into_iter(self) -> Self::IntoIter {
        self.get().into_iter()
    }
}

enum Step {
    Continue,
    Done(Completion),
}

/// How a send looks its method up: the key of the lookup cache besides the
/// receiver's lineage and the selector (and, for every rule but `Ordinary`,
/// the sending method's mixin).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Ordinary,
    SelfSend,
    Super,
    ImplicitReceiver,
    /// An outer send this many levels out.
    Outer(usize),
}

impl Rule {
    fn code(self) -> u64 {
        match self {
            Rule::Ordinary => 0,
            Rule::SelfSend => 1,
            Rule::Super => 2,
            Rule::ImplicitReceiver => 3,
            Rule::Outer(depth) => 4 + depth as u64,
        }
    }
}

/// Where a send's receiver comes from, once its method is found.
#[derive(Clone, Copy, Debug)]
enum TargetReceiver {
    /// Already on the stack, below the arguments (an ordinary send).
    Present,
    /// The sending frame's receiver, inserted below the arguments.
    Frame,
    /// An enclosing object, inserted below the arguments; this one, for
    /// receivers of the class the cache entry is guarded by.
    Fixed(Value),
    /// An enclosing object, inserted below the arguments, found from the
    /// sending frame's receiver (Eastasia design, section 5.3).
    Enclosing(Levels),
}

/// What a send runs: the method and its header (so that activating an
/// accessor or a native does not look the method up), its receiver and,
/// for an accessor, the absolute index of its slot in that receiver.
#[derive(Clone, Copy, Debug)]
struct Target {
    method: Value,
    header: MethodHeader,
    receiver: TargetReceiver,
    slot: Option<usize>,
}

/// An entry of the lookup cache: a send's key and what it runs. The key is
/// the receiver's lineage, which is in its header, and not its class: every
/// class that applies the same mixins in the same order finds the same
/// method (Eastasia design, section 5.3). `guard`, if any, is the one class
/// the entry is for all the same. An
/// ordinary send that finds no method is cached too (`dnu`): its target is
/// the #doesNotUnderstand: method the receiver's class answers, which the
/// send runs with the message, unless `alien` says what that method would
/// do. (Every change to the program flushes the cache, so a method added
/// later is found.)
#[derive(Clone, Copy, Debug)]
struct CacheEntry {
    lineage: u32,
    /// For a target with an enclosing object found by lineage: the class
    /// id of the last receiver, and the object found for it. A class's
    /// enclosing objects do not change, and the cache does not outlive the
    /// class id (it is flushed at every collection).
    memo_class: u32,
    memo_object: Value,
    guard: OptValue,
    selector: Value,
    mixin: Value,
    rule: Rule,
    target: Target,
    dnu: bool,
    alien: AlienSend,
}

/// What `Alien>>doesNotUnderstand:` (the kernel's) does with a message,
/// decided once per selector for a send the lookup cache holds: the host
/// call `perform: name withArguments: arguments` (`Call`: the name, the
/// selector's first keyword; the target, the `perform:withArguments:`
/// method), or `false` (`isKindOf…`, no arguments). `None`: the method
/// itself runs (`isDead`, `new`, any other class). `Unasked`: the method
/// runs, and the send is not cached, because the kernel has not yet asked
/// the host how it names methods; once it has, the decision is made for
/// good. So which way a send goes depends only on the program's state,
/// never on what the cache holds or evicts: the two ways allocate
/// differently, and the allocation clock is part of the contract (Eastasia
/// design, section 3.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AlienSend {
    None,
    Call(Value),
    False,
    Unasked,
}

/// A hit in the lookup cache: what the send runs, and the object it runs
/// with (the receiver, or an object enclosing it).
#[derive(Clone, Copy)]
struct Hit {
    method: Value,
    header: MethodHeader,
    slot: Option<usize>,
    object: Value,
    /// Whether the object is already on the stack, below the arguments.
    present: bool,
    dnu: bool,
    alien: AlienSend,
    /// The index of the lookup cache's entry.
    index: u32,
}

/// How [`Vm::run_simple`]'s inner loop ends.
enum Exit {
    /// At the instruction where the event loop polls the host.
    Polls,
    /// At an instruction for `step`.
    Step,
    /// After a send it made itself.
    Sent(Option<Completion>),
}

/// The common selectors (0 to 13: `+` to `=`) with SmallInteger fast paths.
const SMALL_INTEGER_FAST_PATHS: usize = 14;

/// The lookup cache's size, a power of two. It is direct-mapped.
const LOOKUP_CACHE_SIZE: usize = 4096;

/// The lookup cache slot of a key.
fn cache_index(lineage: u32, selector: Value, mixin: Value, rule: Rule) -> usize {
    let h =
        (u64::from(lineage) ^ selector.to_bits().rotate_left(21) ^ mixin.to_bits().rotate_left(42))
            .wrapping_add(rule.code())
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> (64 - LOOKUP_CACHE_SIZE.trailing_zeros())) as usize
}

/// A VM: a heap, its roles, and the execution state of its one actor (M1).
pub struct Vm {
    /// The heap.
    pub heap: Heap,
    /// The roles.
    pub roles: Roles,
    stack: Vec<Value>,
    frames: Vec<Frame>,
    /// Code a frame keeps after its method's bytecode was replaced
    /// ([`Frame::code`] `k` is `pinned_codes[k - 1]`).
    pinned_codes: Vec<Rc<[u8]>>,
    /// The code of a frame whose method is not a method (none).
    no_code: Rc<[u8]>,
    symbols: BTreeMap<&'static str, Value>,
    step_limit: Option<u64>,
    snapshot_writer: Option<SnapshotWriter>,
    /// The allocation counter after the last collection.
    gc_counter: u64,
    /// Allocations after which the next safepoint collects.
    gc_budget: u64,
    /// Stress testing: collect after this many allocations, whatever the
    /// live size.
    gc_stress: Option<u64>,
    /// Collections so far.
    collections: u64,
    /// Set when a turn ends with `finish:`: the next timer's time (0: none).
    finished_turn: Option<u64>,
    /// Whether the image runs a message loop (the MessageLoop role is set).
    has_loop: bool,
    /// The cohort's actors (`EURASIA_ACTORS_DESIGN_2026-11-17.md` section
    /// 5); actor 0 runs the image's own platform.
    actors: Vec<Actor>,
    /// The running actor.
    current: usize,
    /// Expats (operation list, section 10): closures the host may call, with
    /// their owning actors; a host function names one by its index. A
    /// released expat (`vm releaseExpat:`) is a tombstone, nil owned by
    /// [`RELEASED_EXPAT`], and its number is never reused while the host
    /// may still name it (`EURASIA_EXPAT_LIFETIME_DESIGN_2026-12-02.md`,
    /// section 3), as on Eurasia.
    expats: Vec<(Value, u32)>,
    /// Each live expat's number, by its object (bits) and owner, so that an
    /// object crossing again crosses as the same expat (section 3.2).
    /// Rebuilt whenever objects move ([`Vm::rebuild_expat_index`]).
    expat_index: alloc::collections::BTreeMap<(u64, u32), u32>,
    /// The free expat numbers (those the host dropped), lowest first,
    /// rebuilt with the index.
    free_expats: BTreeSet<u32>,
    /// The program's clock: the host's, shifted after a restore into a new
    /// host so that time goes on ([`Clock`]).
    clock: Clock,
    /// Callbacks now running, nested.
    callback_depth: usize,
    /// Whether the innermost callback runs with no turn under it (see
    /// [`Vm::run_callback_frames`]).
    callback_idle: bool,
    /// The frames the fast loop must not run: those under the callback it
    /// is running (0 outside one, and for a callback with none under it).
    /// [`Vm::run_simple`] goes back to its caller when no frame is left
    /// above this many; compiled code never runs a frame under the one it
    /// was entered for.
    frame_floor: usize,
    /// Callbacks run by `step`, one instruction at a time and never
    /// compiled, as they did before 2026-12-09 (a measurement).
    step_callbacks: bool,
    /// Commits so far (`vm programVersion`).
    program_version: u64,
    /// The checkpoint policy (`vm checkpointPolicy:`): a checkpoint at the
    /// first safepoint after this many allocations; 0 is none.
    checkpoint_every: u64,
    /// The allocation counter at the last checkpoint.
    last_checkpoint: u64,
    /// `vm checkpointNow` asked for one at the next safepoint.
    checkpoint_pending: bool,
    /// `saveImage:` asked for the checkpoint at the next safepoint to be
    /// saved under this name.
    save_pending: Option<String>,
    /// Steps until the event loop next asks the host whether to stop.
    interrupt_countdown: u32,
    /// The allocation count at which the next collection or checkpoint can
    /// be due, so that a safepoint costs one comparison until then. Any
    /// change to what decides that sets it to 0, which makes the next
    /// safepoint check in full and compute it again.
    safepoint_at: u64,
    /// Restored into a new host: the next [`Vm::continue_run`] begins a new
    /// incarnation.
    incarnation_pending: bool,
    /// The host references given to the VM (as Aliens) since the last
    /// report of those released (FFI design, section 6), and those then
    /// still held: at a full clearing point, those no Alien holds go to
    /// [`Host::released`]. Not part of a checkpoint: a restore kills every
    /// Alien.
    host_references: alloc::collections::BTreeSet<u32>,
    /// The receivers, arguments and fixed answers of the host calls under
    /// way, innermost last. A call may run callbacks, and so collections:
    /// these are roots until it returns, so that they move with their
    /// objects, and an Alien among them keeps its reference from being
    /// reported released while the host is using the object. Empty
    /// outside a host call, so no checkpoint sees it.
    in_flight: Vec<Value>,
    /// The global lookup cache. It holds references, so it is cleared
    /// whenever objects move or are forwarded (a collection, a commit) and
    /// whenever a method or mixin is written; like psoup's, it is not
    /// cleared when an element of a mixin's (unfrozen) method array is.
    lookup_cache: Vec<Option<CacheEntry>>,
    /// The lineage of SmallIntegers ([`UNKNOWN_LINEAGE`] until asked for).
    small_lineage: u32,
    /// What feedback must be stamped with to be believed: it moves on
    /// when the program changes.
    feedback_epoch: u32,
    /// The instruction of the top frame that is sending, if a send
    /// instruction is: [`Vm::send`] notes at its site what the send ran.
    sending_at: Option<u32>,
    /// How many collections there have been of any kind: what a class id
    /// or an object noted before is good for ([`Case::memo_stamp`]).
    moves: u32,
    /// If set, a collection of the VM's own every so many allocations,
    /// between clearing points ([`Vm::set_extra_collections`]), and the
    /// allocation count at the last.
    extra_every: Option<u64>,
    last_extra: u64,
    /// If set, the allocations between scheduled collections, whatever
    /// the heap's size ([`Vm::set_nursery_budget`]).
    nursery_budget: Option<u64>,
    /// The instruction [`Vm::step`] is running.
    stepping_at: Option<u32>,
    /// The next frame serial number.
    next_serial: u64,
    /// For each arithmetic or comparison common selector (0 to 13), whether
    /// SmallInteger's method for it is the native the fast path computes:
    /// 0 not yet known, 1 yes, 2 no. Cleared with the lookup cache.
    small_integer_fast: [u8; SMALL_INTEGER_FAST_PATHS],
    /// The compiler (design, section 7; [`crate::jit`]): a method is
    /// compiled when it has been activated, or its loops have gone round,
    /// this many times; 0: never.
    jit_threshold: u32,
    jit: Option<alloc::boxed::Box<crate::jit::Jit>>,
    /// The compiled methods; a code table entry's `jit` is one more than
    /// its index here. A method being compiled has its place already
    /// (the entry's `pending`), empty.
    jit_codes: Vec<Option<crate::jit::Compiled>>,
    /// Whether the VM waits for a method's code once it has asked for it,
    /// rather than run on while the compiler's thread makes it.
    jit_wait: bool,
    /// For testing what happens between asking for code and getting it:
    /// if not 0, what the compiler's thread has done is taken only at
    /// every so many looks for compiled code, and then all of it, waited
    /// for. With `jit_lagged`, the looks since.
    jit_lag: u32,
    jit_lagged: u32,
    /// Code the compiler's thread made that was not used: made before
    /// all compiled code was discarded, for a method since gone or no
    /// longer wanting it, and from what has changed since.
    jit_dropped: [u64; 3],
    /// Code made for methods that had none: each with its place in
    /// `jit_codes` and the index of its method's code, to be installed
    /// when the method is next at an entry.
    jit_ready: Vec<(usize, usize, crate::jit::Generated)>,
    /// For each of `jit_codes`: the index of its method's code, the
    /// lineages its sends in line rely on (sorted), and whether it still
    /// holds: a commit that changes one of those lineages ends that.
    jit_about: Vec<(usize, Vec<u32>, bool)>,
    /// Advanced whenever any compiled code is discarded.
    jit_changes: u64,
    /// For each entry of the code table, what a send in line needs of its
    /// method while it is compiled.
    jit_targets: Vec<crate::jit::Target>,
    jit_profile: Option<BTreeMap<String, u64>>,
    /// What compiled code reads, at a fixed address.
    jit_regs: alloc::boxed::Box<crate::jit::Regs>,
    /// The host of the run that entered compiled code, for the helper.
    jit_host: Option<*mut dyn Host>,
    /// What stopped the run inside the helper.
    jit_stop: Option<Result<Completion, VmError>>,
    /// How many compiled activations are on the machine's stack.
    jit_depth: usize,
    /// Advanced when compiled code is discarded: code entered before then
    /// must not go on.
    jit_epoch: u64,
    /// The heap's `lineage_releases` when released ids were last seen to.
    jit_releases: u64,
    /// Entries into compiled code from the loop, and helper calls.
    jit_entries: u64,
    jit_steps: u64,
    jit_resumes: u64,
    jit_recompiles: u64,
    /// How often a method inlined in compiled code left to the
    /// interpreter.
    jit_traps: u64,
    /// While compiled code may allocate by itself: the space, and how
    /// many objects it was allowed ([`Vm::jit_publish`]).
    jit_window: Option<(Space, u64)>,
    /// The classes `basicNew` instantiates in line.
    jit_news: alloc::boxed::Box<[crate::jit::New]>,
    /// What megamorphic sites of compiled code ran, by site and lineage,
    /// and the number of the last such site.
    jit_megas: alloc::boxed::Box<[crate::jit::Mega]>,
    jit_mega_sites: u32,
    /// Whether `jit_news` and the headers in the registers are current.
    jit_fresh: bool,
    /// Per cause of a discard of compiled code: how often, and how many
    /// methods' code went.
    jit_causes: [(u64, u64); 6],
}

/// Which collection [`Vm::collect`] runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Collection {
    /// The nursery only.
    Minor,
    /// Everything, clearing weak references to garbage.
    Full,
    /// Everything not reachable at all, weakly or strongly (a checkpoint's).
    KeepingWeak,
}

/// A VM actor: its message loop (in its platform), its mailbox of packets
/// (Arrays in its heap), and its next timer. Its heap is the objects of
/// space `Actor(n)`. Turns run to completion, so an actor that is not
/// running has no stack (until pausing, M6).
struct Actor {
    message_loop: Value,
    mailbox: VecDeque<Value>,
    /// The monotonic time of its next timer, in nanoseconds; 0: none.
    wakeup: u64,
    /// A callback ran while the VM was idle: its message loop must run (to
    /// drain the sends the callback queued) even with no packet or timer.
    poked: bool,
}

/// How deeply callbacks may nest (design doc section 4; psoup's limit).
const MAX_CALLBACK_NESTING: usize = 64;

/// The fewest allocations between scheduled collections.
const MIN_GC_BUDGET: u64 = 1 << 20;

/// Serializes a heap and its roles (the snapshot format's writer). The core
/// cannot depend on `eurasia-snapshot`, which depends on it, so the embedder
/// supplies the writer; `vm snapshot` fails with `unsupported` without one.
/// Given a machine state, it writes a checkpoint (M7), which a VM restores
/// to continue where it was taken; without one, a snapshot to start afresh.
pub type SnapshotWriter = fn(&EurasiaHeap, &Roles, Option<&MachineState>) -> Vec<u8>;

/// How often the event loop asks the host whether to stop.
const INTERRUPT_INTERVAL: u32 = 1024;

impl Vm {
    /// A VM over a loaded heap.
    pub fn new(heap: Heap, roles: Roles) -> Vm {
        Vm {
            heap,
            roles,
            stack: Vec::new(),
            frames: Vec::new(),
            pinned_codes: Vec::new(),
            no_code: Rc::from([]),
            symbols: BTreeMap::new(),
            step_limit: None,
            snapshot_writer: None,
            gc_counter: 0,
            gc_budget: MIN_GC_BUDGET,
            gc_stress: None,
            collections: 0,
            finished_turn: None,
            has_loop: false,
            actors: Vec::new(),
            current: 0,
            expats: Vec::new(),
            expat_index: alloc::collections::BTreeMap::new(),
            free_expats: BTreeSet::new(),
            clock: Clock::default(),
            callback_depth: 0,
            callback_idle: false,
            frame_floor: 0,
            step_callbacks: false,
            program_version: 0,
            checkpoint_every: 0,
            last_checkpoint: 0,
            checkpoint_pending: false,
            save_pending: None,
            interrupt_countdown: INTERRUPT_INTERVAL,
            safepoint_at: 0,
            incarnation_pending: false,
            host_references: alloc::collections::BTreeSet::new(),
            in_flight: Vec::new(),
            lookup_cache: alloc::vec![None; LOOKUP_CACHE_SIZE],
            small_lineage: UNKNOWN_LINEAGE,
            feedback_epoch: 0,
            sending_at: None,
            stepping_at: None,
            nursery_budget: None,
            moves: 0,
            extra_every: None,
            last_extra: 0,
            next_serial: 0,
            small_integer_fast: [0; SMALL_INTEGER_FAST_PATHS],
            jit_threshold: 0,
            jit: None,
            jit_codes: Vec::new(),
            jit_wait: false,
            jit_lag: 0,
            jit_lagged: 0,
            jit_dropped: [0; 3],
            jit_ready: Vec::new(),
            jit_about: Vec::new(),
            jit_changes: 0,
            jit_targets: Vec::new(),
            jit_profile: None,
            jit_regs: alloc::boxed::Box::new(crate::jit::Regs {
                stack: core::ptr::null_mut(),
                frame: core::ptr::null_mut(),
                nil: 0,
                truth: 0,
                falsity: 0,
                vm: core::ptr::null_mut(),
                stack_limit: core::ptr::null_mut(),
                frames_limit: core::ptr::null_mut(),
                targets: core::ptr::null_mut(),
                serial: core::ptr::null_mut(),
                room: JIT_ROOM,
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
            }),
            jit_host: None,
            jit_stop: None,
            jit_depth: 0,
            jit_epoch: 0,
            jit_releases: 0,
            jit_entries: 0,
            jit_steps: 0,
            jit_resumes: 0,
            jit_recompiles: 0,
            jit_traps: 0,
            jit_window: None,
            jit_news: alloc::vec![crate::jit::New::NONE; crate::jit::NEWS].into_boxed_slice(),
            jit_megas: alloc::vec![crate::jit::Mega::NONE; crate::jit::MEGAS].into_boxed_slice(),
            jit_mega_sites: 0,
            jit_fresh: false,
            jit_causes: [(0, 0); 6],
        }
    }

    /// Clears the lookup cache, after anything that moves, forwards or
    /// changes program objects, and reloads what each frame keeps of its
    /// method (its literals and mixin), which such a change may also move.
    /// The program changed: what was looked up or learned may be wrong.
    fn program_changed(&mut self, why: usize) {
        self.feedback_epoch += 1;
        self.jit_discard(why);
        self.flush_lookup_cache();
    }

    /// After a commit that changed what the lineages `touched` (sorted)
    /// answer and nothing else: forgets what was learned and compiled for
    /// them, and keeps the rest. The lookup cache goes whole; it is cheap
    /// to fill.
    fn lineages_changed(&mut self, touched: &[u32]) {
        let gone = |id: u32| touched.binary_search(&id).is_ok();
        let epoch = self.feedback_epoch;
        for entry in &mut self.heap.codes {
            if let Some(feedback) = &mut entry.feedback
                && feedback.epoch == epoch
            {
                feedback.forget(gone);
            }
        }
        self.jit_invalidate(touched, 0);
        // Objects were forwarded: what a site noted for a class is void.
        self.moves = self.moves.wrapping_add(1);
        self.flush_lookup_cache();
    }

    /// Discards the compiled code that relies on one of the lineages
    /// `gone` (sorted), for cause `why`, and what megamorphic sites noted.
    fn jit_invalidate(&mut self, gone: &[u32], why: usize) {
        self.jit_causes[why].0 += 1;
        self.jit_megas.fill(crate::jit::Mega::NONE);
        let mut any = false;
        for i in 0..self.jit_about.len() {
            let (index, deps, valid) = &mut self.jit_about[i];
            if !*valid || !deps.iter().any(|d| gone.binary_search(d).is_ok()) {
                continue;
            }
            *valid = false;
            any = true;
            self.jit_causes[why].1 += 1;
            let entry = &mut self.heap.codes[*index];
            if entry.jit == i as i64 + 1 {
                entry.jit = 0;
                (entry.stale, entry.misses, entry.recompiles) = (false, 0, 0);
                self.jit_targets[*index] = crate::jit::Target::NONE;
            }
        }
        if any {
            self.jit_changes += 1;
        }
    }

    /// After a collection released lineage ids, which may come to name
    /// other lineages: the compiled code that names one goes. (The heap
    /// has cleaned the feedback, and the lookup cache is flushed.)
    fn lineages_released(&mut self) {
        if self.heap.lineage_releases != self.jit_releases {
            self.jit_releases = self.heap.lineage_releases;
            let gone = self.heap.take_released_lineages();
            self.jit_invalidate(&gone, 5);
        }
    }

    /// Whether the compiled code that was given `token` when it was
    /// compiled still holds.
    fn jit_current(&self, token: u64) -> bool {
        token >> 32 == self.jit_epoch
            && self
                .jit_about
                .get(token as u32 as usize)
                .is_some_and(|a| a.2)
    }

    /// Whether a change to the method or mixin `v` may be one that
    /// something looked up, learned or compiled depends on. It is not
    /// while `v` is being built: unfrozen, and
    /// - a mixin in no lineage: lookups read the mixins of the classes of
    ///   the objects they meet, which are all in lineages;
    /// - a method that is not among the methods of such a mixin, has not
    ///   run, has no compiled code and is in no frame.
    fn program_knows(&self, v: Value) -> bool {
        if self.heap.flags(v) & FROZEN != 0 || self.heap.lineages_stale() {
            return true;
        }
        match self.heap.format(v) {
            Some(Format::Mixin) => self.heap.mixin_in_lineage(v),
            Some(Format::Method) => {
                let untouched = self
                    .heap
                    .method(v)
                    .and_then(|m| self.heap.codes.get(m.code_index() as usize))
                    .is_some_and(|e| {
                        e.jit == 0
                            && e.feedback.is_none()
                            && e.invocations == 0
                            && e.back_edges == 0
                    });
                !untouched
                    || self.frames.iter().any(|f| f.method == v)
                    || self.heap.method_in_lineage(v)
            }
            _ => true,
        }
    }

    /// Brings the lineages in headers up to date. A lineage is its chain
    /// of mixins, whichever classes have it, so what was looked up,
    /// learned or compiled for a lineage stays right; only what is kept
    /// by class goes (the headers of fresh objects).
    fn lineages_refreshed(&mut self) {
        self.heap.refresh_lineages();
        self.jit_causes[1].0 += 1;
        self.small_lineage = UNKNOWN_LINEAGE;
        self.jit_fresh = false;
    }

    fn flush_lookup_cache(&mut self) {
        self.small_lineage = UNKNOWN_LINEAGE;
        self.lookup_cache.fill(None);
        self.small_integer_fast = [0; SMALL_INTEGER_FAST_PATHS];
        let nil = self.nil();
        for f in &mut self.frames {
            (f.literals, f.mixin) = self
                .heap
                .method(f.method)
                .map_or((nil, nil), |m| (m.literals(), m.mixin()));
        }
        for index in 0..self.jit_targets.len() {
            self.jit_reload_target(index);
        }
        self.jit_fresh = false;
    }

    /// Common send `k` (0 to 13) to two SmallIntegers, computed without a
    /// send when SmallInteger's method for it is the expected native and
    /// that native would answer: `None` otherwise (overflow, a zero
    /// divisor, a shift out of range), and the send happens as usual.
    fn small_integer_fast_path(&mut self, k: usize) -> Option<Value> {
        let len = self.stack.len();
        if k >= SMALL_INTEGER_FAST_PATHS || len < self.frames.last()?.lp + 2 {
            return None;
        }
        let a = self.stack[len - 2].as_small_integer()?;
        let b = self.stack[len - 1].as_small_integer()?;
        self.small_integer_op(k, a, b)
    }

    /// Common send `k` (below [`SMALL_INTEGER_FAST_PATHS`]) of SmallIntegers
    /// `a` and `b`, as [`Vm::small_integer_fast_path`] computes it.
    #[inline(always)]
    fn small_integer_op(&mut self, k: usize, a: i64, b: i64) -> Option<Value> {
        if self.small_integer_fast[k] == 0 {
            self.small_integer_fast[k] = if self.small_integer_native_is(k) {
                1
            } else {
                2
            };
        }
        if self.small_integer_fast[k] != 1 {
            return None;
        }
        let boolean =
            |vm: &Vm, t: bool| Some(vm.roles.get(if t { Role::True } else { Role::False }));
        let n = match k {
            0 => a.checked_add(b)?,
            1 => a.checked_sub(b)?,
            2 => a.checked_mul(b)?,
            3 => {
                if b == 0 {
                    return None;
                }
                let q = a.checked_div(b)?;
                if a % b != 0 && ((a < 0) != (b < 0)) {
                    q - 1
                } else {
                    q
                }
            }
            4 => {
                if b == 0 {
                    return None;
                }
                let r = a.checked_rem(b)?;
                if r != 0 && ((r < 0) != (b < 0)) {
                    r + b
                } else {
                    r
                }
            }
            5 => {
                if !(0..=62).contains(&b) {
                    return None;
                }
                let r = a << b;
                if r >> b != a {
                    return None;
                }
                r
            }
            6 => {
                if a < 0 || !(0..=63).contains(&b) {
                    return None;
                }
                a >> b
            }
            7 => a & b,
            8 => a | b,
            9 => return boolean(self, a < b),
            10 => return boolean(self, a > b),
            11 => return boolean(self, a <= b),
            12 => return boolean(self, a >= b),
            _ => return boolean(self, a == b),
        };
        Value::small_integer(n)
    }

    /// Whether SmallInteger's method for common selector `k` is the native
    /// [`Vm::small_integer_fast_path`] computes.
    fn small_integer_native_is(&self, k: usize) -> bool {
        let expected = [
            Native::IntegerAdd,
            Native::IntegerSubtract,
            Native::IntegerMultiply,
            Native::NumberFloorDivide,
            Native::NumberFloorModulo,
            Native::IntegerShiftLeft,
            Native::IntegerShiftRight,
            Native::IntegerBitAnd,
            Native::IntegerBitOr,
            Native::IntegerLess,
            Native::IntegerGreater,
            Native::IntegerLessEqual,
            Native::IntegerGreaterEqual,
            Native::NumberEqual,
        ][k];
        let table = self.roles.get(Role::CommonSelectors);
        let Some(&selector) = self.heap.array_elements(table).and_then(|e| e.get(2 * k)) else {
            return false;
        };
        let class = self.roles.get(Role::SmallIntegerClass);
        let Some(sel) = self.heap.string_bytes(selector) else {
            return false;
        };
        let Ok(Some(m)) = self.lookup_ordinary(class, sel) else {
            return false;
        };
        self.heap.method(m).is_some_and(|m| {
            m.header().kind == MethodKind::Native
                && Native::from_id(m.header().native) == Some(expected)
        })
    }

    /// Stress mode: with `Some(n)`, collect at the first safepoint after
    /// every `n` allocations (`n` = 1: after every allocation), so that a
    /// reference the VM holds across a safepoint without rooting it shows up
    /// at once (implementation plan, M3). `None` is normal scheduling.
    pub fn set_gc_stress(&mut self, interval: Option<u64>) {
        self.gc_stress = interval.map(|n| n.max(1));
        if let Some(n) = self.gc_stress {
            self.gc_budget = n;
        }
        self.safepoint_at = 0;
    }

    /// The allocations from the last clearing point to the next scheduled
    /// one (Eastasia design, section 3.2).
    pub fn clearing_budget(&self) -> u64 {
        self.gc_budget
    }

    /// Sets [`Vm::clearing_budget`]: a replay from a log's start sets what
    /// the recording began with.
    pub fn set_clearing_budget(&mut self, allocations: u64) {
        self.gc_budget = allocations.max(1);
        self.safepoint_at = 0;
    }

    /// The number of collections so far.
    pub fn collections(&self) -> u64 {
        self.collections
    }

    /// Schedules a collection every `allocations` allocations, whatever
    /// the heap's size, from the next collection on (Eastasia's own; with
    /// `None`, Eurasia's rule: as many allocations as there are live
    /// objects, a million at least).
    pub fn set_nursery_budget(&mut self, allocations: Option<u64>) {
        self.nursery_budget = allocations.map(|n| n.max(1));
        if let Some(n) = self.nursery_budget {
            self.gc_budget = n;
            self.safepoint_at = 0;
        }
    }

    /// What the interpreter has learned (design, section 6), for
    /// measurement: the methods with feedback, their send sites by the
    /// number of lineages seen, and the methods and loops run most.
    pub fn feedback_report(&self) -> String {
        let (mut methods, mut census) = (0, [0usize; 4]);
        let (mut invocations, mut back_edges) = (0u64, 0u64);
        for entry in &self.heap.codes {
            invocations += u64::from(entry.invocations);
            back_edges += u64::from(entry.back_edges);
            if let Some(feedback) = &entry.feedback {
                methods += 1;
                for (total, n) in census.iter_mut().zip(feedback.census()) {
                    *total += n;
                }
            }
        }
        alloc::format!(
            "{methods} methods with feedback; send sites: {} not reached, {} with one lineage, \
             {} with several, {} megamorphic; {invocations} activations, {back_edges} loop turns",
            census[0],
            census[1],
            census[2],
            census[3],
        )
    }

    /// Has every collection check the heap, and panic if it is unsound
    /// (Eastasia's own: for testing the collector).
    pub fn set_heap_verification(&mut self, on: bool) {
        self.heap.set_verifying(on);
    }

    /// What the collector has done so far, and the memory the heap holds,
    /// for measurement (Eastasia's own; Eurasia has no such report).
    pub fn collector_report(&self) -> String {
        let t = self.heap.collector_totals();
        let (held, used) = self.heap.memory_words();
        let ms = |ns: u64| ns as f64 / 1e6;
        alloc::format!(
            "{} minor collections in {:.1} ms, {} objects promoted; {} full collections, \
             {:.1} ms marking and {:.1} ms compacting; {} objects, {:.1} MB held, {:.1} MB in use; \
             {} allocations counted",
            t.minor.0,
            ms(t.minor.1),
            t.promoted,
            t.full.0,
            ms(t.full.1),
            ms(t.full.2),
            self.heap.len(),
            held as f64 * 8.0 / 1e6,
            used as f64 * 8.0 / 1e6,
            self.heap.allocation_counter(),
        )
    }

    fn gc_due(&self) -> bool {
        let allocated = self.heap.allocation_counter() - self.gc_counter;
        allocated >= self.gc_budget
    }

    /// A full collection at a safepoint. The roots are the roles, the
    /// operand stack, the frames and the VM's own selector strings; every
    /// reference the VM holds is rewritten. The next scheduled collection
    /// comes after as many allocations as there are live objects (at least
    /// [`MIN_GC_BUDGET`]), so the heap stays within about twice its live size.
    ///
    /// This is the embedder's collection: it clears weak references and
    /// tells no host, so a recorded run must not use it. The program's
    /// collections are clearing points ([`Vm::clearing_point`]).
    pub fn collect_garbage(&mut self) -> gc::Statistics {
        let statistics = self.collect(Collection::Full);
        self.heap.take_cleared();
        self.clearing_point_passed(statistics);
        statistics
    }

    /// The clearing clock after a clearing point at which the VM's own
    /// collector decided: the next scheduled one comes after as many
    /// allocations as the VM likes (here: its stress interval, else as
    /// many as there are objects, [`MIN_GC_BUDGET`] at least). Only a
    /// clearing point moves the clock: a checkpoint's collection, or any
    /// other the VM makes for itself, does not.
    fn clearing_point_passed(&mut self, statistics: gc::Statistics) {
        self.gc_counter = self.heap.allocation_counter();
        self.gc_budget = match self.gc_stress.or(self.nursery_budget) {
            Some(n) => n,
            None => MIN_GC_BUDGET.max(statistics.after as u64),
        };
        self.safepoint_at = 0;
    }

    /// A **clearing point** (Eastasia design, section 3.2): the only place
    /// weak references clear and ephemerons are mourned. If the host says
    /// what to clear (a replay), that is cleared, and the collection that
    /// follows clears nothing more. Otherwise the collector decides (a
    /// full collection with `full`, else a minor one), and the host is
    /// told what it cleared (a recording logs it). Either way the host
    /// and the VM agree on when the next scheduled clearing point is.
    fn clearing_point(&mut self, full: bool, host: &mut dyn Host) -> gc::Statistics {
        match host.weak_clearing() {
            Some(clearing) => {
                self.drop_expats(&clearing.dropped);
                self.apply_clearing(&clearing.cleared);
                let statistics = self.collect(Collection::KeepingWeak);
                self.gc_counter = self.heap.allocation_counter();
                self.gc_budget = clearing.next.max(1);
                self.safepoint_at = 0;
                statistics
            }
            None => {
                // What the host can no longer call is freed before the
                // collection, which may then clear what it kept alive.
                let dropped = host.dropped_expats();
                self.drop_expats(&dropped);
                let statistics = self.collect(if full {
                    Collection::Full
                } else {
                    Collection::Minor
                });
                self.clearing_point_passed(statistics);
                host.weak_cleared(&crate::host::Clearing {
                    cleared: self.heap.take_cleared(),
                    next: self.gc_budget,
                    dropped,
                });
                if full {
                    self.report_released(host);
                }
                statistics
            }
        }
    }

    /// After a full collection: tells the host which of the references it
    /// gave are held by no Alien now (FFI design, section 6). Only a full
    /// collection knows that of old Aliens; a replay's clearing points
    /// report nothing, since its host has no objects.
    fn report_released(&mut self, host: &mut dyn Host) {
        if self.host_references.is_empty() {
            return;
        }
        let mut live = alloc::collections::BTreeSet::new();
        for v in self.heap.objects() {
            if let Some(r) = natives::alien_reference_in(&self.heap, &self.roles, v) {
                live.insert(r);
            }
        }
        let released: Vec<u32> = self
            .host_references
            .iter()
            .copied()
            .filter(|r| !live.contains(r))
            .collect();
        if released.is_empty() {
            return;
        }
        for r in &released {
            self.host_references.remove(r);
        }
        host.released(&released);
    }

    /// Clears what a log says was cleared: elements of WeakArrays, and
    /// Ephemerons, named by their hash numbers ([`crate::host::Clearing`]).
    fn apply_clearing(&mut self, cleared: &[(u64, u32)]) {
        if cleared.is_empty() {
            return;
        }
        let nil = self.nil();
        let mut wanted: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
        for &(number, index) in cleared {
            wanted.entry(number).or_default().push(index);
        }
        for v in self.heap.objects() {
            if !matches!(
                self.heap.format(v),
                Some(Format::WeakArray | Format::Ephemeron)
            ) {
                continue;
            }
            let Some(number) = self.heap.hash_word(v).and_then(|w| w.checked_sub(1)) else {
                continue;
            };
            let Some(indices) = wanted.get(&number) else {
                continue;
            };
            for &index in indices {
                if index == crate::host::MOURNED {
                    for i in 0..3 {
                        self.heap.set_ephemeron_field(v, i, nil);
                    }
                } else if let Some(e) = self
                    .heap
                    .fields_mut(v)
                    .and_then(|f| f.get_mut(index as usize))
                {
                    *e = nil;
                }
            }
        }
    }

    /// A collection the allocation budget schedules: minor, unless a full
    /// one is due (EURASIA_NURSERY_DESIGN_2026-11-19.md section 2). Under
    /// stress, every fourth is full, so that both kinds run.
    fn scheduled_collection(&mut self, host: &mut dyn Host) -> gc::Statistics {
        let full = self.heap.full_collection_due()
            || (self.gc_stress.is_some() && self.collections % 4 == 3);
        self.clearing_point(full, host)
    }

    fn collect(&mut self, kind: Collection) -> gc::Statistics {
        let roots = self.roots();
        let nil = self.roles.get(Role::Nil);
        let (fwd, statistics) = match kind {
            Collection::Full => self.heap.collect(&roots, nil),
            Collection::Minor => self.heap.collect_minor(&roots, nil),
            Collection::KeepingWeak => self.heap.collect_keeping_weak(&roots, nil),
        };
        for e in &mut self.expats {
            e.0 = fwd.forward(e.0);
        }
        self.rebuild_expat_index();
        for a in &mut self.actors {
            a.message_loop = fwd.forward(a.message_loop);
            for v in a.mailbox.iter_mut() {
                *v = fwd.forward(*v);
            }
        }
        let pairs: Vec<(Role, Value)> = self.roles.pairs().collect();
        for (role, v) in pairs {
            self.roles.set(role, fwd.forward(v));
        }
        for v in &mut self.stack {
            *v = fwd.forward(*v);
        }
        for v in &mut self.in_flight {
            *v = fwd.forward(*v);
        }
        for f in &mut self.frames {
            f.method = fwd.forward(f.method);
            f.receiver = fwd.forward(f.receiver);
            f.activation = f.activation.map(|v| fwd.forward(v));
            f.closure = f.closure.map(|v| fwd.forward(v));
        }
        for v in self.symbols.values_mut() {
            *v = fwd.forward(*v);
        }
        self.jit_forward_targets(&fwd);
        self.lineages_released();
        // Pinned code goes once no frame runs any of it.
        if !self.pinned_codes.is_empty() && self.frames.iter().all(|f| f.code == 0) {
            self.pinned_codes.clear();
        }
        if matches!(kind, Collection::Minor) {
            // Only young objects moved or died, and no lineage id is given
            // out again before a full collection: the lookup cache's
            // entries follow what moved, and those that name something
            // dead go. Class ids are given out again, so the memos go.
            for slot in &mut self.lookup_cache {
                let Some(e) = slot else { continue };
                let mut refs = [e.selector, e.mixin, e.target.method];
                let mut live = refs.iter().all(|&v| fwd.survived(v));
                refs.iter_mut().for_each(|v| *v = fwd.forward(*v));
                [e.selector, e.mixin, e.target.method] = refs;
                e.memo_class = 0;
                if let Some(guard) = e.guard.get() {
                    live &= fwd.survived(guard);
                    e.guard = Some(fwd.forward(guard)).into();
                }
                if let TargetReceiver::Fixed(r) = &mut e.target.receiver {
                    live &= fwd.survived(*r);
                    *r = fwd.forward(*r);
                }
                if let AlienSend::Call(name) = &mut e.alien {
                    live &= fwd.survived(*name);
                    *name = fwd.forward(*name);
                }
                if !live {
                    *slot = None;
                }
            }
            // What a frame keeps of its method may have moved with it: a
            // method made since the last collection is young, and so are
            // its literals and its mixin.
            let nil = self.nil();
            for f in &mut self.frames {
                (f.literals, f.mixin) = self
                    .heap
                    .method(f.method)
                    .map_or((nil, nil), |m| (m.literals(), m.mixin()));
            }
        } else {
            self.flush_lookup_cache();
        }
        // What was learned at send sites is the heap's to keep right
        // (`Heap::compact`): a minor collection moves and frees nothing
        // it names.
        if self.heap.verifying {
            // What a frame keeps of its method is the method's.
            let nil = self.nil();
            for f in &self.frames {
                let kept = self
                    .heap
                    .method(f.method)
                    .map_or((nil, nil), |m| (m.literals(), m.mixin()));
                assert!(
                    kept == (f.literals, f.mixin),
                    "after collection {}, a frame of {} keeps literals or a mixin that are not its method's",
                    self.collections,
                    self.method_selector(f.method),
                );
            }
        }
        self.safepoint_at = 0;
        self.collections += 1;
        self.moves = self.moves.wrapping_add(1);
        statistics
    }

    /// Has the VM collect on its own every `allocations` allocations,
    /// besides the clearing points (Eastasia's own). Such a collection
    /// clears no weak reference and is no part of the state a checkpoint
    /// saves, so a run with them must be the run without: it is how a
    /// collector that works between clearing points is tested, in a
    /// recording or in a replay.
    pub fn set_extra_collections(&mut self, allocations: Option<u64>) {
        self.extra_every = allocations.map(|n| n.max(1));
        self.last_extra = self.heap.allocation_counter();
        self.safepoint_at = 0;
    }

    fn extra_due(&self) -> bool {
        self.extra_every
            .is_some_and(|n| self.heap.allocation_counter() - self.last_extra >= n)
    }

    /// A collection of the VM's own, between clearing points.
    fn extra_collection(&mut self) {
        let collections = self.collections;
        self.collect(Collection::KeepingWeak);
        self.collections = collections;
        self.last_extra = self.heap.allocation_counter();
    }

    /// The heap and roles a snapshot saves: what the roles reach, collected
    /// into a copy. A saved image has no frames (snapshot format, section
    /// 5), so objects only the running program's frames reach are not
    /// saved; the running program is not disturbed.
    ///
    /// The copy is Eurasia's description of the heap (`image::to_eurasia`),
    /// which its snapshot writer takes, collected by Eurasia's collector.
    fn snapshot_heap(&self) -> (EurasiaHeap, Roles) {
        let (mut heap, held, _) = crate::image::to_eurasia(&self.heap, &self.roles);
        let roots: Vec<Value> = held.pairs().map(|(_, v)| v).collect();
        let (fwd, _) = heap.collect(&roots, held.get(Role::Nil));
        let mut roles = held.clone();
        let pairs: Vec<(Role, Value)> = held.pairs().collect();
        for (role, v) in pairs {
            roles.set(role, fwd.forward(v));
        }
        (heap, roles)
    }

    /// The heap and roles of a genesis image of what `root` reaches
    /// (`genesisImageFrom:replacing:keepingSources:`; build and deploy design,
    /// section 4.3), collected into a copy; the running program is not
    /// disturbed. In the copy, every reference to the first object of a pair
    /// becomes one to the second (the kernel module, which the classes it
    /// encloses refer to, becomes the copy the entry is in). The roles are
    /// the running ones, so reached through the same objects, except that
    /// `root` is the entry and there is no message loop, platform template,
    /// restore handler, incarnation or lineage: genesis makes those. Objects
    /// keep their sequence numbers, so identity hashes are unchanged. Without
    /// `keep_sources`, methods (and lazy slots' metadata) and class headers
    /// have no sources.
    fn genesis_heap(
        &self,
        root: Value,
        pairs: &[(Value, Value)],
        keep_sources: bool,
    ) -> (EurasiaHeap, Roles) {
        // In the copy's terms from here on: Eurasia's description of the
        // heap, as for a snapshot.
        let (mut heap, held, place) = crate::image::to_eurasia(&self.heap, &self.roles);
        let there = |v: Value| place.get(&v.to_bits()).copied().unwrap_or(v);
        let root = there(root);
        let map: BTreeMap<u64, Value> = pairs
            .iter()
            .filter(|(o, n)| o != n)
            .map(|(o, n)| (there(*o), there(*n)))
            .filter_map(|(o, n)| o.as_reference().map(|i| (i, n)))
            .collect();
        let forward = |v: Value| match v.as_reference() {
            Some(i) => map.get(&i).copied().unwrap_or(v),
            None => v,
        };
        if !map.is_empty() {
            heap.forward_identities(&forward);
        }
        let nil = held.get(Role::Nil);
        let mut roles = held.clone();
        let running: Vec<(Role, Value)> = held.pairs().collect();
        for (role, v) in running {
            roles.set(role, forward(v));
        }
        roles.set(Role::Entry, forward(root));
        for role in [
            Role::MessageLoop,
            Role::PlatformTemplate,
            Role::RestoreHandler,
            Role::Incarnation,
            Role::Lineage,
        ] {
            roles.set(role, nil);
        }
        // Sources go before the collection, so that the cut strings die
        // with it, and so that the nil written is the copy's: the collection
        // slides objects down, and the image writer puts every program
        // object before nil, so nil moves whenever one of them dies (an
        // application that reaches less than the running program).
        if !keep_sources {
            for v in heap.objects() {
                if let Some(m) = heap.method(v) {
                    let source = m.source();
                    if heap.string_bytes(source).is_some() {
                        heap.set_method_field(v, 3, nil);
                    } else if let Some(slots) = heap.regular_slots_mut(source) {
                        // A lazy slot's metadata: {source. isLazy}.
                        if let Some(s) = slots.first_mut() {
                            *s = nil;
                        }
                    }
                } else if let Some(m) = heap.mixin(v) {
                    // The library field: {nested mixins. access. factory. header source}.
                    let library = m.library();
                    if let Some(fields) = heap.array_elements_mut(library)
                        && fields.len() == 4
                    {
                        fields[3] = nil;
                    }
                }
            }
        }
        let roots: Vec<Value> = roles.pairs().map(|(_, v)| v).collect();
        let (fwd, _) = heap.collect(&roots, nil);
        let held: Vec<(Role, Value)> = roles.pairs().collect();
        for (role, v) in held {
            roles.set(role, fwd.forward(v));
        }
        (heap, roles)
    }

    /// Every value the VM holds outside the heap: the roots of a collection.
    fn roots(&self) -> Vec<Value> {
        // The order is that of the canonical walk (`allInstancesOf:`): the
        // roles, then the machine state as a checkpoint writes it.
        let mut roots: Vec<Value> = self.roles.pairs().map(|(_, v)| v).collect();
        roots.extend(self.stack.iter().copied());
        for f in &self.frames {
            roots.extend([f.method, f.receiver]);
            roots.extend(f.activation);
            roots.extend(f.closure);
        }
        for a in &self.actors {
            roots.push(a.message_loop);
            roots.extend(a.mailbox.iter().copied());
        }
        roots.extend(self.expats.iter().map(|&(c, _)| c));
        roots.extend(self.symbols.values().copied());
        roots.extend(self.in_flight.iter().copied());
        roots
    }

    /// The VM as a checkpoint saves it (M7 design, section 3.2): a copy of
    /// the heap holding everything the VM's roots reach, weakly or strongly
    /// (so that weak observations clear at the same collections as in the
    /// uninterrupted run), its roles, and the machine state, all in the
    /// copy's terms. The running VM is not disturbed.
    ///
    /// The copy is Eurasia's description of the heap, as for a snapshot.
    pub fn checkpoint_image(&self) -> (EurasiaHeap, Roles, MachineState) {
        let (mut heap, held, place) = crate::image::to_eurasia(&self.heap, &self.roles);
        let there = |v: Value| place.get(&v.to_bits()).copied().unwrap_or(v);
        let roots: Vec<Value> = self.roots().into_iter().map(there).collect();
        let (fwd, _) = heap.collect_keeping_weak(&roots, held.get(Role::Nil));
        let f = |v: Value| fwd.forward(there(v));
        let mut roles = held.clone();
        let pairs: Vec<(Role, Value)> = self.roles.pairs().collect();
        for (role, v) in pairs {
            roles.set(role, f(v));
        }
        let state = MachineState {
            stack: self.stack.iter().map(|&v| f(v)).collect(),
            frames: self
                .frames
                .iter()
                .map(|fr| FrameState {
                    serial: fr.serial,
                    method: f(fr.method),
                    receiver: f(fr.receiver),
                    bp: fr.bp as u64,
                    arg_count: fr.arg_count as u64,
                    lp: fr.lp as u64,
                    ip: fr.ip as u64,
                    activation: fr.activation.get().map(f),
                    closure: fr.closure.get().map(f),
                })
                .collect(),
            actors: self
                .actors
                .iter()
                .map(|a| ActorState {
                    message_loop: f(a.message_loop),
                    mailbox: a.mailbox.iter().map(|&v| f(v)).collect(),
                    wakeup: a.wakeup,
                    poked: a.poked,
                })
                .collect(),
            current: self.current as u64,
            expats: self.expats.iter().map(|&(c, o)| (f(c), o)).collect(),
            symbols: self
                .symbols
                .iter()
                .map(|(&k, &v)| (String::from(k), f(v)))
                .collect(),
            next_serial: self.next_serial,
            gc_counter: self.gc_counter,
            gc_budget: self.gc_budget,
            collections: self.collections,
            finished_turn: self.finished_turn,
            has_loop: self.has_loop,
            program_version: self.program_version,
            checkpoint_every: self.checkpoint_every,
            last_checkpoint: self.last_checkpoint,
            clock: self.clock,
        };
        (heap, roles, state)
    }

    /// A VM restored from a checkpoint (`checkpoint_image`, or a loaded
    /// one): [`Vm::continue_run`] continues it.
    pub fn restore(heap: Heap, roles: Roles, state: MachineState) -> Vm {
        let mut vm = Vm::new(heap, roles);
        let nil = vm.nil();
        vm.stack = state.stack;
        vm.frames = state
            .frames
            .into_iter()
            .map(|fr| Frame {
                serial: fr.serial,
                method: fr.method,
                code: 0,
                site_code: vm.heap.method(fr.method).map_or(0, |m| m.code_index() + 1),
                literals: vm.heap.method(fr.method).map_or(nil, |m| m.literals()),
                mixin: vm.heap.method(fr.method).map_or(nil, |m| m.mixin()),
                receiver: fr.receiver,
                bp: fr.bp as usize,
                arg_count: fr.arg_count as usize,
                lp: fr.lp as usize,
                ip: fr.ip as usize,
                activation: fr.activation.into(),
                closure: fr.closure.into(),
            })
            .collect();
        vm.actors = state
            .actors
            .into_iter()
            .map(|a| Actor {
                message_loop: a.message_loop,
                mailbox: a.mailbox.into_iter().collect(),
                wakeup: a.wakeup,
                poked: a.poked,
            })
            .collect();
        vm.current = state.current as usize;
        vm.expats = state.expats;
        vm.rebuild_expat_index();
        // The VM's selector names are static strings; a restored VM's are
        // the checkpoint's, kept for its life.
        vm.symbols = state
            .symbols
            .into_iter()
            .map(|(k, v)| (&*alloc::boxed::Box::leak(k.into_boxed_str()), v))
            .collect();
        vm.next_serial = state.next_serial;
        vm.gc_counter = state.gc_counter;
        vm.gc_budget = state.gc_budget;
        vm.collections = state.collections;
        vm.finished_turn = state.finished_turn;
        vm.has_loop = state.has_loop;
        vm.program_version = state.program_version;
        vm.checkpoint_every = state.checkpoint_every;
        vm.last_checkpoint = state.last_checkpoint;
        vm.clock = state.clock;
        vm
    }

    /// Continues a restored VM: the turn under way when the checkpoint was
    /// taken, or, for a checkpoint taken while idle (at a resume), that
    /// resume. Answers as [`Vm::run`] does.
    pub fn continue_run(&mut self, host: &mut dyn Host) -> Result<Completion, VmError> {
        if self.incarnation_pending {
            self.incarnation_pending = false;
            self.begin_incarnation(host);
            // Time goes on from the last reading the image had seen.
            self.clock.restart(host.monotonic_nanos());
        }
        if self.frames.is_empty()
            && let Some(done) = self.next_turn(host)?
        {
            return Ok(done);
        }
        self.event_loop(host)
    }

    /// Sets the checkpoint policy: a checkpoint at the first safepoint after
    /// every `allocations` allocations; 0 is none (`vm checkpointPolicy:`).
    pub fn set_checkpoint_policy(&mut self, allocations: u64) {
        self.checkpoint_every = allocations;
        self.last_checkpoint = self.heap.allocation_counter();
        self.safepoint_at = 0;
    }

    /// The allocation count at which [`Vm::gc_due`] or
    /// [`Vm::checkpoint_due`] can next be true, if nothing else changes.
    fn next_safepoint(&self) -> u64 {
        if self.checkpoint_pending {
            return 0;
        }
        let gc = self.gc_counter.saturating_add(self.gc_budget);
        let gc = match self.extra_every {
            Some(n) => gc.min(self.last_extra.saturating_add(n)),
            None => gc,
        };
        let checkpoint = if self.checkpoint_every == 0 {
            u64::MAX
        } else {
            self.last_checkpoint.saturating_add(self.checkpoint_every)
        };
        gc.min(checkpoint)
    }

    fn checkpoint_due(&self) -> bool {
        self.checkpoint_pending
            || (self.checkpoint_every != 0
                && self.heap.allocation_counter() - self.last_checkpoint >= self.checkpoint_every)
    }

    /// Takes a checkpoint and hands it to the host (M7 design, section 3.3),
    /// at a safepoint with no host operation under way. The counters are
    /// updated whether or not the host wants it, so that recording does not
    /// change the run.
    ///
    /// A checkpoint that `saveImage:` asked for is also handed to the host
    /// to save, and the restore handler is then told, in a turn of its own:
    /// the image is taken first, so a restore of it is not told.
    fn take_checkpoint(&mut self, host: &mut dyn Host) {
        // The running heap becomes what a restore of this checkpoint has: the
        // checkpoint's collection, everything old after it. Whether or not
        // anyone records, so that recording does not change the run.
        self.collect(Collection::KeepingWeak);
        self.checkpoint_pending = false;
        self.last_checkpoint = self.heap.allocation_counter();
        self.safepoint_at = 0;
        let save = self.save_pending.take();
        let wanted = host.wants_checkpoints();
        if let Some(write) = self.snapshot_writer
            && (wanted || save.is_some())
        {
            let (heap, roles, state) = self.checkpoint_image();
            let bytes = write(&heap, &roles, Some(&state));
            match save {
                Some(name) => {
                    if wanted {
                        host.checkpoint(bytes.clone());
                    }
                    host.save_image(&name, bytes);
                    self.notify_restore_handler("imageSaved");
                }
                None => host.checkpoint(bytes),
            }
        }
    }

    /// Queues a turn that sends `selector` to the restore handler (role 40),
    /// if the program set one.
    fn notify_restore_handler(&mut self, selector: &'static str) {
        let nil = self.nil();
        let handler = self.roles.get(Role::RestoreHandler);
        if handler != nil && !self.actors.is_empty() {
            let selector = self.symbol(selector);
            let array_class = self.roles.get(Role::ArrayClass);
            let space = Space::Actor(0);
            // A packet: receiver, selector, resolver, then the arguments.
            let packet = self.heap.allocate(
                array_class,
                space,
                Body::Array(alloc::vec![handler, selector, nil]),
            );
            self.actors[0].mailbox.push_back(packet);
        }
    }

    /// After a restore into a new host (M7 design, section 3.4; contract
    /// design, section 6): every Alien but the host's undefined and global
    /// objects is dead, and lazy slots holding a dead Alien are reset, so
    /// that their next read looks the host object up again. Then the
    /// restore handler, if the program set one, is sent `restored` in a turn
    /// of its own, after the turn under way.
    pub fn restored_into_new_host(&mut self) {
        self.incarnation_pending = true;
        self.host_references.clear();
        let alien_class = self.roles.get(Role::AlienClass);
        let nil = self.nil();
        let dead = Value::small_integer(-1).expect("small");
        let mut dead_aliens = alloc::collections::BTreeSet::new();
        for v in self.heap.objects() {
            if self.heap.class(v) == Some(alien_class)
                && let Some(slots) = self.heap.regular_slots_mut(v)
                && slots.len() == 1
                && slots[0]
                    .as_small_integer()
                    .is_some_and(|r| r > crate::host::HOST_GLOBAL as i64)
            {
                slots[0] = dead;
                dead_aliens.insert(v.as_reference().expect("an object"));
            }
        }
        // Each class's lazy cache slots (psoup names them x`cache`slot).
        let mut lazy: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for v in self.heap.objects() {
            let class = match self.heap.format(v) {
                Some(Format::Regular) => self.heap.class(v).expect("an object"),
                _ => continue,
            };
            let key = class.as_reference().unwrap_or(u64::MAX);
            let slots = match lazy.get(&key) {
                Some(s) => s.clone(),
                None => {
                    let s = self.lazy_slot_indices(class);
                    lazy.insert(key, s.clone());
                    s
                }
            };
            if slots.is_empty() {
                continue;
            }
            if let Some(values) = self.heap.regular_slots_mut(v) {
                for &j in &slots {
                    if j < values.len()
                        && values[j]
                            .as_reference()
                            .is_some_and(|r| dead_aliens.contains(&r))
                    {
                        values[j] = nil;
                    }
                }
            }
        }
        // The kernel asks the new host how it names methods.
        if let Some((kernel, i)) = self.host_names_slot() {
            let kernel_class = self.heap.class(kernel).expect("an object");
            let kernels: Vec<Value> = self
                .heap
                .objects()
                .filter(|&v| self.heap.class(v) == Some(kernel_class))
                .collect();
            for k in kernels {
                if let Some(values) = self.heap.regular_slots_mut(k)
                    && i < values.len()
                {
                    values[i] = nil;
                }
            }
            // A cached decision was made for the old host.
            self.flush_lookup_cache();
        }
        self.notify_restore_handler("restored");
    }

    /// The kernel's slot `hostNamesFully` (the answer `hostNamesMethodsFully`
    /// keeps: nil until the host is asked, then whether it names methods by
    /// whole selectors): the kernel module holding it, which encloses the
    /// Alien class, and the slot's index; `None` for a kernel without it.
    fn host_names_slot(&self) -> Option<(Value, usize)> {
        let alien_class = self.roles.get(Role::AlienClass);
        let kernel = self.heap.behavior(alien_class)?.enclosing_object();
        let class = self.heap.class(kernel)?;
        let mixin = self.heap.mixin(self.heap.behavior(class)?.mixin())?;
        let names = self.heap.array_elements(mixin.slot_names())?;
        // A slot's name, or a triple {name. isMutable. access}, as in
        // `lazy_slot_indices`.
        let k = names.iter().position(|&declaration| {
            let name = match self.heap.array_elements(declaration) {
                Some(triple) if !triple.is_empty() => triple[0],
                _ => declaration,
            };
            self.heap.string_bytes(name) == Some(&b"hostNamesFully"[..])
        })?;
        let slots = self.heap.regular_slots(kernel)?;
        let index = slots.len().checked_sub(names.len())? + k;
        Some((kernel, index))
    }

    /// Begins an incarnation (contract design, section 6): every start, a
    /// cold one or a restore into a new host, mints a fresh id from host
    /// entropy (an input, so a replay reproduces it), and the id the image
    /// was saved with becomes the lineage. A replay continuing from a
    /// checkpoint is the same incarnation, and keeps both.
    fn begin_incarnation(&mut self, host: &mut dyn Host) {
        let saver = self.roles.get(Role::Incarnation);
        self.roles.set(Role::Lineage, saver);
        let mut id = [0u8; 16];
        host.random_bytes(&mut id);
        let class = self.roles.get(Role::ByteArrayClass);
        let v = self
            .heap
            .allocate(class, Space::Actor(0), Body::Bytes(id.to_vec()));
        self.roles.set(Role::Incarnation, v);
    }

    /// The indices of a class's lazy cache slots, in its instances.
    fn lazy_slot_indices(&self, class: Value) -> Vec<usize> {
        let mut chain = Vec::new();
        let mut c = class;
        while let Some(b) = self.heap.behavior(c) {
            chain.push(b.mixin());
            c = b.superclass();
        }
        let mut indices = Vec::new();
        let mut index = 0;
        for &mixin in chain.iter().rev() {
            let Some(m) = self.heap.mixin(mixin) else {
                return Vec::new();
            };
            let names = self.heap.array_elements(m.slot_names()).unwrap_or(&[]);
            for &declaration in names {
                // A slot's name, or since M6 a triple {name. isMutable.
                // access}.
                let name = match self.heap.array_elements(declaration) {
                    Some(triple) if !triple.is_empty() => triple[0],
                    _ => declaration,
                };
                if self
                    .heap
                    .string_bytes(name)
                    .is_some_and(|b| b.ends_with(b"`cache`slot"))
                {
                    indices.push(index);
                }
                index += 1;
            }
        }
        indices
    }

    /// Supplies the snapshot writer that `vm snapshot` uses.
    pub fn set_snapshot_writer(&mut self, writer: SnapshotWriter) {
        self.snapshot_writer = Some(writer);
    }

    /// Limits a run to `limit` instructions; `None` (the default) is no
    /// limit. A watchdog for embedders and for tests of untrusted images.
    pub fn set_step_limit(&mut self, limit: Option<u64>) {
        self.step_limit = limit;
    }

    fn nil(&self) -> Value {
        self.roles.get(Role::Nil)
    }

    /// Runs the program with an Array of the argument strings.
    ///
    /// An image with a message loop (the MessageLoop role is not nil) runs
    /// as psoup's do: the VM delivers the arguments as the startup message,
    /// `messageLoop dispatchMessage: args port: nil`, and every turn ends
    /// with `finish:`, naming the next timer. The VM then waits for that
    /// time and dispatches again (`dispatchMessage: nil port: nil`); with no
    /// timer (and, until ports, M4, nothing else to wait for) the run is over.
    /// An image without one (first light) sends the entry `main:args:` with
    /// the VM mirror, and the run is over when that returns.
    pub fn run(&mut self, host: &mut dyn Host, args: &[&str]) -> Result<Completion, VmError> {
        self.begin_incarnation(host);
        let strings: Vec<Value> = args.iter().map(|a| self.new_string(a)).collect();
        let array_class = self.roles.get(Role::ArrayClass);
        let args_array = self.heap.allocate(
            array_class,
            Space::Actor(self.current as u32),
            Body::Array(strings),
        );
        self.stack.clear();
        self.frames.clear();
        let message_loop = self.roles.get(Role::MessageLoop);
        let has_loop = message_loop != self.nil();
        self.actors = alloc::vec![Actor {
            message_loop,
            mailbox: VecDeque::new(),
            wakeup: 0,
            poked: false,
        }];
        self.current = 0;
        self.has_loop = has_loop;
        if has_loop {
            if let Some(done) = self.dispatch(args_array, host)? {
                return Ok(done);
            }
        } else {
            let entry = self.roles.get(Role::Entry);
            let vm_mirror = self.roles.get(Role::VmMirror);
            self.stack.extend([entry, vm_mirror, args_array]);
            let selector = self.symbol("main:args:");
            if let Some(done) = self.ordinary_send(selector, 2, host)? {
                return Ok(done);
            }
        }
        self.event_loop(host)
    }

    /// Continues a run that answered [`Completion::Waiting`], once the time
    /// it named has come (a host that does not block calls it from a timer).
    pub fn resume(&mut self, host: &mut dyn Host) -> Result<Completion, VmError> {
        // Idle: a checkpoint due since an idle callback is taken here.
        if self.checkpoint_due() {
            self.take_checkpoint(host);
        }
        if let Some(done) = self.next_turn(host)? {
            return Ok(done);
        }
        self.event_loop(host)
    }

    /// Runs steps and turns until the run is over, or, for a host that does
    /// not block, until nothing can run before the next timer.
    fn event_loop(&mut self, host: &mut dyn Host) -> Result<Completion, VmError> {
        let has_loop = self.has_loop;
        let mut steps: u64 = 0;
        loop {
            if let Some(limit) = self.step_limit {
                if steps >= limit {
                    return Err(VmError::StepLimitReached);
                }
                steps += 1;
            }
            if self.frames.is_empty() {
                match self.finished_turn.take() {
                    // The event loop: the next turn of some actor.
                    Some(wakeup) => {
                        self.actors[self.current].wakeup = wakeup;
                        if let Some(done) = self.next_turn(host)? {
                            return Ok(done);
                        }
                        continue;
                    }
                    None if has_loop => {
                        return Err(VmError::Malformed("a turn returned without finish:"));
                    }
                    None => {
                        let result = self
                            .stack
                            .pop()
                            .ok_or_else(|| VmError::Malformed("empty stack"))?;
                        return Ok(Completion::Returned(result));
                    }
                }
            }
            // A safepoint: every value the VM holds is in the roots, and no
            // host operation is under way.
            if self.heap.allocation_counter() >= self.safepoint_at {
                if self.gc_due() {
                    self.scheduled_collection(host);
                }
                if self.extra_due() {
                    self.extra_collection();
                }
                if self.checkpoint_due() {
                    self.take_checkpoint(host);
                }
                self.safepoint_at = self.next_safepoint();
            }
            self.interrupt_countdown -= 1;
            if self.interrupt_countdown == 0 {
                self.interrupt_countdown = INTERRUPT_INTERVAL;
                if host.interrupted() {
                    return Err(VmError::Interrupted);
                }
            }
            // The top frame at an instruction of a compiled method: the
            // compiled code runs it, and what it calls, until it must leave.
            if self.jit_threshold != 0
                && self.step_limit.is_none()
                && let Some((code, ip, depth)) = self.compiled_entry()
            {
                self.enter_compiled(code, ip, depth, host);
                if let Some(stop) = self.jit_stop.take() {
                    return stop;
                }
                continue;
            }
            let next = if self.step_limit.is_none() {
                self.run_simple(host, false)?
            } else {
                self.step(host)?
            };
            if let Step::Done(done) = next {
                return Ok(done);
            }
        }
    }

    // ----- The compiler's runtime (crate::jit) -----

    /// Turns the compiler on: a method is compiled at its `threshold`th
    /// activation or loop turn (0: off). Without a back end for this
    /// machine it stays off.
    pub fn set_jit_threshold(&mut self, threshold: u32) {
        if threshold != 0 && self.jit.is_none() {
            self.jit = crate::jit::Jit::new().map(alloc::boxed::Box::new);
        }
        self.jit_threshold = if self.jit.is_some() { threshold } else { 0 };
    }

    /// Whether callbacks run by `step` (a measurement: how they ran
    /// before they ran as turns do).
    pub fn set_step_callbacks(&mut self, step: bool) {
        self.step_callbacks = step;
    }

    /// Whether the VM waits for each method's code where it asks for it
    /// (as if it compiled there), rather than run on meanwhile.
    pub fn set_jit_wait(&mut self, wait: bool) {
        self.jit_wait = wait;
    }

    /// Code compiled and not used, for a report: made before all compiled
    /// code was discarded, for a method since gone or no longer wanting
    /// it, and from what has changed since.
    pub fn jit_dropped(&self) -> [u64; 3] {
        self.jit_dropped
    }

    /// For testing: what the compiler's thread has done is taken only at
    /// every `lag`th look for compiled code (0: at every one), so that
    /// much happens between asking for a method's code and getting it,
    /// and the same in every run.
    pub fn set_jit_lag(&mut self, lag: u32) {
        self.jit_lag = lag;
    }

    /// How often compiled code was discarded and how many methods' code
    /// went, by cause: a commit, lineages refreshed, a method's header
    /// set, its bytecode set, a slot of a method or mixin stored, a
    /// lineage released.
    pub fn jit_causes(&self) -> [(u64, u64); 6] {
        self.jit_causes
    }

    /// What the compiler did, for a report: methods compiled, bytes of
    /// code, methods declined, entries from the loop, helper calls,
    /// callers that went on after their callee left, and methods compiled
    /// again (they count as compiled each time).
    pub fn jit_report(&self) -> Option<(usize, usize, usize, u64, u64, u64, u64)> {
        self.jit.as_ref().map(|j| {
            (
                j.compiled,
                j.bytes,
                j.declined,
                self.jit_entries,
                self.jit_steps,
                self.jit_resumes,
                self.jit_recompiles,
            )
        })
    }

    /// Inlining, for a report: methods inlined (each time one is),
    /// closures' bodies inlined, and how often inlined code left to the
    /// interpreter.
    pub fn jit_inlining(&self) -> Option<(usize, usize, u64)> {
        self.jit
            .as_ref()
            .map(|j| (j.inlined, j.bodies, self.jit_traps))
    }

    /// The time the compiler has taken, for a report.
    pub fn jit_spent(&self) -> std::time::Duration {
        self.jit.as_ref().map_or_else(Default::default, |j| j.spent)
    }

    /// Discards every compiled method (the program changed). Their code
    /// stays mapped: frames may be in it, and they leave at their next
    /// call out, by the epoch.
    fn jit_discard(&mut self, why: usize) {
        self.jit_causes[why].0 += 1;
        self.jit_causes[why].1 += self.jit_codes.len() as u64;
        self.jit_fresh = false;
        // Lineages and the indexes of code may now mean something else.
        self.jit_megas.fill(crate::jit::Mega::NONE);
        if self.jit_codes.is_empty() {
            return;
        }
        self.jit_epoch += 1;
        self.jit_changes += 1;
        self.jit_codes.clear();
        self.jit_about.clear();
        // What the compiler's thread is still making is of the old epoch,
        // and dropped when it comes.
        self.jit_ready.clear();
        self.jit_targets.fill(crate::jit::Target::NONE);
        if let Some(jit) = &mut self.jit {
            jit.retire();
        }
        for entry in &mut self.heap.codes {
            (entry.jit, entry.pending) = (0, 0);
            (entry.stale, entry.misses, entry.recompiles) = (false, 0, 0);
            (entry.traps, entry.flat, entry.retries) = (0, false, 0);
            entry.plain = false;
        }
    }

    /// If the top frame is at an entry of a compiled method (compiling it
    /// now if it is due): the code, the instruction and the method's
    /// greatest operand depth.
    fn compiled_entry(&mut self) -> Option<(crate::jit::Entry, usize, usize)> {
        // Compiled code tests lineages in headers and holds lineage ids.
        if self.heap.lineages_stale() {
            return None;
        }
        self.lineages_released();
        if self.jit.as_ref().is_some_and(|j| j.outstanding()) {
            if self.jit_lag == 0 {
                self.jit_collect(None, false);
            } else {
                self.jit_lagged += 1;
                if self.jit_lagged >= self.jit_lag {
                    self.jit_lagged = 0;
                    self.jit_collect(None, true);
                }
            }
        }
        let f = self.frames.last()?;
        if f.code != 0 || f.site_code == 0 {
            return None;
        }
        let (index, ip, lp, method) = (f.site_code as usize - 1, f.ip, f.lp, f.method);
        let entry = &self.heap.codes[index];
        if entry.jit < 0 {
            return None;
        }
        if entry.jit == 0 {
            if entry.pending == 0 {
                if entry.invocations.max(entry.back_edges) < self.jit_threshold {
                    return None;
                }
                let Some(slot) = self.jit_request(method, index) else {
                    self.heap.codes[index].jit = -1;
                    return None;
                };
                if !self.jit_wait {
                    return None;
                }
                self.jit_collect(Some(slot), false);
            }
            // Its code has come: this is where it is installed.
            let slot = (self.heap.codes[index].pending as usize).checked_sub(1)?;
            let k = self.jit_ready.iter().position(|r| r.0 == slot)?;
            let (_, _, generated) = self.jit_ready.swap_remove(k);
            self.jit_finish(slot, index, method, generated);
            if self.heap.codes[index].jit <= 0 {
                return None;
            }
        }
        let c = self.jit_codes[self.heap.codes[index].jit as usize - 1].as_ref()?;
        let depth = *c.depth.get(ip)?;
        // The frame must have exactly the operands the compiler assumed.
        if depth == crate::jit::NO_ENTRY || self.stack.len() != lp + depth as usize {
            return None;
        }
        Some((c.entry, ip, c.max_depth))
    }

    /// Takes what the compiler's thread has done. Code for a method that
    /// is running compiled code (it was compiled again) is installed at
    /// once; code for a method that has none waits in `jit_ready` for
    /// the method to be at an entry; and what was made for code since
    /// discarded, or for a method since gone, is dropped. With `until`,
    /// waits for the job with that place; with `all`, for every job.
    fn jit_collect(&mut self, until: Option<usize>, all: bool) {
        let mut waiting = all || until.is_some();
        while let Some(done) = self.jit.as_mut().and_then(|j| j.poll(waiting)) {
            let slot = done.token as u32 as usize;
            if until == Some(slot) && done.token >> 32 == self.jit_epoch {
                waiting = all;
            }
            if done.token >> 32 != self.jit_epoch || slot >= self.jit_about.len() {
                self.jit_dropped[0] += 1;
                continue;
            }
            let (index, _, valid) = &mut self.jit_about[slot];
            let (index, held) = (*index, *valid);
            let Some(entry) = self
                .heap
                .codes
                .get_mut(index)
                .filter(|e| e.pending as usize == slot + 1)
            else {
                *valid = false;
                self.jit_dropped[1] += 1;
                continue;
            };
            let done_made = done.generated.is_some();
            let Some(generated) = done.generated.filter(|_| held) else {
                // Declined, or what it was compiled from has changed.
                entry.pending = 0;
                if held && entry.jit == 0 {
                    entry.jit = -1;
                }
                if !held && done_made {
                    self.jit_dropped[2] += 1;
                }
                *valid = false;
                continue;
            };
            let running = entry.jit > 0;
            match self
                .jit_targets
                .get(index)
                .filter(|t| running && t.code != 0)
            {
                Some(t) => {
                    let method = Value::from_bits(t.method);
                    self.jit_finish(slot, index, method, generated);
                    self.jit_recompiles += 1;
                }
                None => self.jit_ready.push((slot, index, generated)),
            }
        }
    }

    /// Installs the code made for `method`, whose code has index `index`
    /// and whose place among the compiled methods is `slot`, unless what
    /// it was compiled from has changed since.
    fn jit_finish(
        &mut self,
        slot: usize,
        index: usize,
        method: Value,
        generated: crate::jit::Generated,
    ) {
        self.heap.codes[index].pending = 0;
        if !self.jit_about[slot].2 {
            self.jit_dropped[2] += 1;
            return;
        }
        match self.jit.as_mut().and_then(|j| j.install(generated)) {
            Some(c) => self.jit_install(slot, method, index, c),
            None => {
                self.jit_about[slot].2 = false;
                let entry = &mut self.heap.codes[index];
                if entry.jit == 0 {
                    entry.jit = -1;
                }
            }
        }
    }

    /// Makes `c` the compiled code of `method`, whose code has index
    /// `index`, in its place `slot`.
    fn jit_install(&mut self, slot: usize, method: Value, index: usize, c: crate::jit::Compiled) {
        let target = crate::jit::Target {
            code: c.entry as usize,
            method: method.to_bits(),
            literals: 0,
            mixin: 0,
            need: c.max_depth as u64,
        };
        self.jit_codes[slot] = Some(c);
        self.heap.codes[index].jit = slot as i64 + 1;
        if self.jit_targets.len() <= index {
            self.jit_targets
                .resize(self.heap.codes.len(), crate::jit::Target::NONE);
        }
        self.jit_targets[index] = target;
        self.jit_reload_target(index);
    }

    /// Whether SmallInteger's `+`, `-` and `*` of a Float (`opcode` 176,
    /// 177, 178) are what the kernel makes them: the native sends the
    /// Float `selector`, which is `^x asFloat op self` and nothing else,
    /// where `asFloat` of a SmallInteger and `op` of a Float are the
    /// natives, and the VM has the selector as a symbol already (the
    /// native's first send of it makes the symbol, an object the heap
    /// keeps). Compiled code then does the same in line
    /// ([`crate::jit::Action::SmallFloat`]); it relies on SmallInteger's
    /// lineage and Float's.
    fn float_from_integer(&self, opcode: u8, selector: &'static str, operation: Native) -> bool {
        if !self.symbols.contains_key(selector) {
            return false;
        }
        let selector = selector.as_bytes();
        let found = |class: Role, selector: &[u8]| {
            let method = self
                .lookup_ordinary(self.roles.get(class), selector)
                .ok()??;
            self.heap.method(method)
        };
        let native = |class: Role, selector: &[u8], native: Native| {
            found(class, selector).is_some_and(|m| {
                let header = m.header();
                header.kind == MethodKind::Native && Native::from_id(header.native) == Some(native)
            })
        };
        let common: &[u8] = match opcode {
            176 => b"+",
            177 => b"-",
            _ => b"*",
        };
        let Some(method) = found(Role::FloatClass, selector) else {
            return false;
        };
        let first = self
            .heap
            .array_elements(method.literals())
            .and_then(|literals| literals.first().copied())
            .and_then(|v| self.heap.string_bytes(v));
        // The parameter (the last, numbered 1), `asFloat` (the first literal) sent to it, the
        // receiver, the common send, and the answer.
        method.header().kind == MethodKind::Ordinary
            && method.bytecode()[..] == [113, 64, op::PUSH_SELF, opcode, op::RETURN_TOP]
            && first == Some(&b"asFloat"[..])
            && native(Role::SmallIntegerClass, b"asFloat", Native::NumberAsFloat)
            && native(Role::FloatClass, common, operation)
    }

    /// The send sites of the code `index` (of `len` bytes), from what the
    /// interpreter learned at them; the lineages they rely on, with
    /// SmallInteger's and Float's; and the ordinary methods their cases
    /// call for the receiver itself, each with the index of its code and
    /// the send's arguments. With `numbered`, megamorphic sites get their
    /// numbers; without, `None` if a site is megamorphic or the code has
    /// no current feedback.
    #[allow(clippy::type_complexity)]
    fn jit_sites(
        &mut self,
        index: usize,
        len: usize,
        numbered: bool,
    ) -> Option<(Vec<crate::jit::Site>, Vec<u32>, Vec<(usize, Value, usize)>)> {
        let mut calls = Vec::new();
        // The send sites, from what the interpreter learned at them: for
        // each lineage a site saw, what the send did, where compiled code
        // can do the same in line.
        // The lineage a site records for a SmallInteger.
        let small_class = self.roles.get(Role::SmallIntegerClass);
        let small_lineage = self.heap.class_lineage(small_class);
        let float_class = self.roles.get(Role::FloatClass);
        let float_lineage = self.heap.class_lineage(float_class);
        let string_class = self.roles.get(Role::StringClass);
        let string_lineage = self.heap.class_lineage(string_class);
        let comparison = |native: Option<Native>| {
            use crate::jit::Comparison;
            Some(match native? {
                Native::IntegerLess => Comparison::Less,
                Native::IntegerGreater => Comparison::Greater,
                Native::IntegerLessEqual => Comparison::LessEqual,
                Native::IntegerGreaterEqual => Comparison::GreaterEqual,
                Native::NumberEqual => Comparison::Equal,
                _ => return None,
            })
        };
        let arithmetic = |native: Option<Native>| {
            use crate::jit::Arithmetic;
            Some(match native? {
                Native::FloatAdd => Arithmetic::Add,
                Native::FloatSubtract => Arithmetic::Subtract,
                Native::FloatMultiply => Arithmetic::Multiply,
                Native::FloatDivide => Arithmetic::Divide,
                _ => return None,
            })
        };
        // SmallInteger's `+`, `-` and `*` of a Float.
        let mixed = {
            use crate::jit::Arithmetic;
            [
                (
                    Native::IntegerAdd,
                    Arithmetic::Add,
                    self.float_from_integer(176, "addFromInteger:", Native::FloatAdd),
                ),
                (
                    Native::IntegerSubtract,
                    Arithmetic::Subtract,
                    self.float_from_integer(177, "subtractFromInteger:", Native::FloatSubtract),
                ),
                (
                    Native::IntegerMultiply,
                    Arithmetic::Multiply,
                    self.float_from_integer(178, "multiplyFromInteger:", Native::FloatMultiply),
                ),
            ]
        };
        let mut sites = Vec::new();
        let mut deps = alloc::vec![small_lineage, float_lineage];
        // A megamorphic site gets a number, under which the table has
        // what it runs for the lineages it has no case for: a new one each
        // time, so that nothing noted for code compiled before is found.
        if !numbered {
            // A method to inline: one whose sites are not megamorphic. One
            // with no feedback has run no send of its own, and most such
            // have none (`isNil`, a method that answers a literal): it is
            // inlined with no sites.
            if let Some(feedback) = self.heap.codes[index].feedback.as_deref()
                && (feedback.epoch != self.feedback_epoch
                    || feedback.sites.iter().any(|site| site.megamorphic))
            {
                return None;
            }
        } else if let Some(feedback) = self.heap.codes[index].feedback.as_deref_mut()
            && feedback.epoch == self.feedback_epoch
        {
            for site in &mut feedback.sites {
                if site.megamorphic && site.args != u8::MAX {
                    site.mega = if self.jit_mega_sites < u32::MAX {
                        self.jit_mega_sites += 1;
                        self.jit_mega_sites
                    } else {
                        0
                    };
                }
            }
        }
        if let Some(feedback) = self.heap.codes[index].feedback.as_deref()
            && feedback.epoch == self.feedback_epoch
        {
            use crate::jit::{Action, Case, SMALL};
            for ip in 0..len {
                let Some(site) = feedback.site_at(ip).map(|k| &feedback.sites[k]) else {
                    continue;
                };
                let args = site.args as usize;
                let mut cases = Vec::new();
                for case in &site.cases[..site.n as usize] {
                    deps.push(case.lineage);
                    if let How::Enclosing(levels) = case.how {
                        deps.extend_from_slice(&levels.lineages[..levels.n as usize]);
                    }
                    let small = case.lineage == small_lineage;
                    let id = |l: u32| l != 0 && l <= crate::object::raw::MAX_ID;
                    // A send that runs with an enclosing object: the way
                    // there from the frame's receiver.
                    let path = match case.how {
                        How::Enclosing(levels) => Some(crate::jit::Path {
                            n: levels.n as usize,
                            hops: levels.hops,
                            lineages: levels.lineages,
                        }),
                        How::Present | How::Frame => None,
                    };
                    if site.ordinary != matches!(case.how, How::Present)
                        || (!small && !id(case.lineage))
                        || path.is_some_and(|p| small || !p.lineages[..p.n].iter().all(|&l| id(l)))
                    {
                        continue;
                    }
                    let native = Native::from_id(case.header.native);
                    let action = match (case.header.kind, args, small) {
                        (MethodKind::Getter, 0, false) => case.slot.map(Action::Get),
                        (MethodKind::Setter, 1, false) => case.slot.map(Action::Set),
                        (MethodKind::ReturnSelf, _, false) if case.lineage == float_lineage => {
                            Some(Action::FloatItself)
                        }
                        (MethodKind::ReturnSelf, _, _) => Some(Action::Itself),
                        (MethodKind::Ordinary, _, _) => self.heap.method(case.method).map(|m| {
                            let code = m.code_index() as usize;
                            if path.is_none() {
                                calls.push((code, case.method, args));
                            }
                            Action::Call {
                                code,
                                locals: case.header.local_count as usize,
                            }
                        }),
                        (MethodKind::Native, 1, _) if native == Some(Native::ObjectIdentical) => {
                            Some(Action::Identical)
                        }
                        (MethodKind::Native, 1, false)
                            if case.lineage == float_lineage && comparison(native).is_some() =>
                        {
                            comparison(native).map(Action::Compare)
                        }
                        (MethodKind::Native, 1, false)
                            if case.lineage == float_lineage && arithmetic(native).is_some() =>
                        {
                            arithmetic(native).map(Action::Float)
                        }
                        (MethodKind::Native, 0, true) if native == Some(Native::NumberAsFloat) => {
                            Some(Action::AsFloat)
                        }
                        (MethodKind::Native, 0, false)
                            if case.lineage == float_lineage
                                && native == Some(Native::FloatSqrt) =>
                        {
                            Some(Action::Sqrt)
                        }
                        (MethodKind::Native, 0, false) if case.lineage == float_lineage => {
                            match native {
                                Some(Native::NumberAsInteger) => Some(Action::Truncate),
                                Some(Native::FloatSin) => Some(Action::Sine),
                                Some(Native::FloatCos) => Some(Action::Cosine),
                                _ => None,
                            }
                        }
                        (MethodKind::Native, 2, false)
                            if case.lineage == string_lineage
                                && native == Some(Native::CopyFromTo) =>
                        {
                            Some(Action::CopyString)
                        }
                        (MethodKind::Native, n, false) => match (native, n) {
                            (Some(Native::StringConcatenate), 1) => Some(Action::Concatenate),
                            (Some(Native::StringEquals), 1) => Some(Action::StringEquals),
                            (Some(Native::ClosureNumArgs), 0) => Some(Action::NumArgs),
                            (Some(Native::ClosureValueWithArguments), 1) => {
                                Some(Action::ValueWithArguments)
                            }
                            (Some(Native::ClassBasicNew), 0) => Some(Action::New),
                            (Some(Native::IndexedNew), 1) => Some(Action::NewArray),
                            (Some(Native::IndexedAt), 1) => Some(Action::At),
                            (Some(Native::IndexedAtPut), 2) => Some(Action::AtPut),
                            (Some(Native::IndexedSize), 0) => Some(Action::Size),
                            (Some(Native::ClosureValue), 0)
                            | (Some(Native::ClosureValue1), 1)
                            | (Some(Native::ClosureValue2), 2)
                            | (Some(Native::ClosureValue3), 3)
                                if site.ordinary =>
                            {
                                Some(Action::Value)
                            }
                            _ => None,
                        },
                        (MethodKind::Native, 1, true) => match native {
                            Some(Native::NumberQuo) => Some(Action::Quo),
                            Some(Native::NumberRem) => Some(Action::Rem),
                            Some(Native::IntegerBitAnd) => Some(Action::BitAnd),
                            Some(Native::IntegerBitOr) => Some(Action::BitOr),
                            Some(Native::IntegerBitXor) => Some(Action::BitXor),
                            _ => comparison(native).map(Action::SmallCompare).or_else(|| {
                                mixed
                                    .iter()
                                    .find(|m| Some(m.0) == native && m.2)
                                    .map(|m| Action::SmallFloat(m.1))
                            }),
                        },
                        _ => None,
                    };
                    // With an enclosing object: accessors and methods.
                    let action = action.filter(|a| {
                        path.is_none()
                            || matches!(
                                a,
                                Action::Get(_)
                                    | Action::Set(_)
                                    | Action::Itself
                                    | Action::FloatItself
                                    | Action::Call { .. }
                            )
                    });
                    if let Some(action) = action {
                        cases.push(Case {
                            path,
                            lineage: if small { SMALL } else { case.lineage },
                            action,
                        });
                    }
                }
                let mega = if site.megamorphic { site.mega } else { 0 };
                if !cases.is_empty() || mega != 0 {
                    sites.push(crate::jit::Site {
                        ip,
                        args,
                        ordinary: site.ordinary,
                        cases,
                        mega,
                    });
                }
            }
        }
        Some((sites, deps, calls))
    }

    /// Asks for `method`, whose code has index `index`, to be compiled:
    /// gathers what the compiler reads, notes the lineages the code will
    /// rely on (what each answers to the sends compiled in line, and
    /// SmallInteger's for arithmetic), and gives the code its place among
    /// the compiled methods, which is the answer. `None` if the method
    /// is not one the compiler takes.
    fn jit_request(&mut self, method: Value, index: usize) -> Option<usize> {
        let (bytes, header, literals) = {
            let m = self.heap.method(method)?;
            (m.bytecode().clone(), m.header(), m.literals())
        };
        if header.kind != MethodKind::Ordinary {
            return None;
        }
        // Where a literal array's elements are from its reference.
        let (literal_count, literal_base) = match self.heap.array_elements(literals) {
            Some(e) => (
                e.len(),
                (e.as_ptr() as u64).wrapping_sub(literals.to_bits()) as i64,
            ),
            None => (0, 0),
        };
        let mut common_arity = [None; 32];
        let table = self.roles.get(Role::CommonSelectors);
        if let Some(e) = self.heap.array_elements(table) {
            for (k, arity) in common_arity.iter_mut().enumerate() {
                *arity = e
                    .get(2 * k + 1)
                    .and_then(|v| v.as_small_integer())
                    .and_then(|n| usize::try_from(n).ok());
            }
        }
        let mut small_fast = [false; 14];
        for (k, fast) in small_fast.iter_mut().enumerate() {
            *fast = self.small_integer_native_is(k);
        }
        let (sites, mut deps, calls) = self.jit_sites(index, bytes.len(), true)?;
        // The methods to inline: short ordinary ones those sites call,
        // unless methods inlined in this one have left too often.
        const MAX_INLINES: usize = 8;
        use crate::jit::Callee;
        let mut callees: Vec<Callee> = Vec::new();
        if !self.heap.codes[index].flat {
            // What those call in turn is offered too.
            let mut calls: alloc::collections::VecDeque<_> = calls.into();
            while let Some((code, callee, args)) = calls.pop_front() {
                if code == index
                    || callees.len() >= MAX_INLINES
                    || callees.iter().any(|c| c.code == code)
                {
                    continue;
                }
                let Some((callee_bytes, callee_header, callee_literals)) = self
                    .heap
                    .method(callee)
                    .map(|m| (m.bytecode().clone(), m.header(), m.literals()))
                else {
                    continue;
                };
                if callee_header.kind != MethodKind::Ordinary
                    || callee_header.arg_count as usize != args
                    || callee_bytes.len() > crate::graph::MAX_INLINE_BYTES
                {
                    continue;
                }
                let count = self
                    .heap
                    .array_elements(callee_literals)
                    .map_or(0, <[Value]>::len);
                let Some((callee_sites, callee_deps, callee_calls)) =
                    self.jit_sites(code, callee_bytes.len(), false)
                else {
                    continue;
                };
                deps.extend(callee_deps);
                calls.extend(callee_calls);
                callees.push(Callee {
                    code,
                    args,
                    bytes: callee_bytes.to_vec(),
                    local_count: callee_header.local_count as usize,
                    literal_count: count,
                    sites: callee_sites,
                });
            }
        }
        let booleans = [Role::False, Role::True].map(|role| {
            let class = self.class_of(self.roles.get(role));
            self.heap.class_lineage(class)
        });
        let slot = self.jit_codes.len();
        let unit = crate::jit::Unit {
            sites: &[],
            index,
            inlines: &[],
            trap: jit_trap,
            booleans,
            object: crate::object::raw::layout(),
            bytes: &[],
            local_count: header.local_count as usize,
            literal_count,
            common_arity,
            small_fast,
            literal_base,
            frame: frame_layout(),
            step: jit_step,
            resume: jit_resume,
            invoke: jit_invoke,
            learn: jit_learn,
            make_float: jit_make_float,
            make_closure: jit_make_closure,
            not_float: jit_not_float,
            speculate: !self.heap.codes[index].plain,
            epoch: self.jit_epoch << 32 | slot as u64,
        };
        deps.sort_unstable();
        deps.dedup();
        self.jit.as_mut()?.request(crate::jit::Job {
            unit,
            bytes: bytes.to_vec(),
            sites,
            callees,
        });
        self.jit_codes.push(None);
        self.jit_about.push((index, deps, true));
        // What a site sees from here on, the code will not know.
        let entry = &mut self.heap.codes[index];
        (entry.pending, entry.stale, entry.misses) = (slot as u32 + 1, false, 0);
        Some(slot)
    }

    /// Fills what compiled code reads, with room on the stack for `room`
    /// more operands than the top frame's locals, and for the frames and
    /// operands of sends in line.
    fn jit_publish(&mut self, room: usize) {
        const SPARE_WORDS: usize = 4096;
        const SPARE_FRAMES: usize = 256;
        if let Some(f) = self.frames.last() {
            let need = (f.lp + room).saturating_sub(self.stack.len());
            if self.stack.capacity() - self.stack.len() < need + SPARE_WORDS {
                self.stack
                    .reserve(need + self.stack.len().max(4 * SPARE_WORDS));
            }
        }
        if self.frames.capacity() - self.frames.len() < SPARE_FRAMES {
            self.frames.reserve(self.frames.len().max(4 * SPARE_FRAMES));
        }
        if self.jit_targets.len() < self.heap.codes.len() {
            self.jit_targets
                .resize(self.heap.codes.len(), crate::jit::Target::NONE);
        }
        let vm: *mut Vm = self;
        let size = core::mem::size_of::<Frame>();
        let frames: *mut u8 = self.frames.as_mut_ptr().cast();
        let r = &mut *self.jit_regs;
        r.stack = self.stack.as_mut_ptr().cast();
        r.stack_limit = r.stack.wrapping_add(self.stack.capacity());
        // The top frame; with none, one frame before the first.
        r.frame = frames
            .wrapping_add(self.frames.len() * size)
            .wrapping_sub(size);
        r.frames_limit = frames.wrapping_add(self.frames.capacity().min(MAX_FRAMES) * size);
        r.targets = self.jit_targets.as_mut_ptr();
        r.serial = &raw mut self.next_serial;
        r.nil = self.roles.get(Role::Nil).to_bits();
        r.truth = self.roles.get(Role::True).to_bits();
        r.falsity = self.roles.get(Role::False).to_bits();
        r.vm = vm.cast();
        r.frames = frames;
        r.classes = self.heap.class_table();
        r.megas = self.jit_megas.as_ptr();
        r.ensure = self.roles.get(Role::EnsureMethod).to_bits();
        r.simulation_root = self.roles.get(Role::SimulationRootMethod).to_bits();
        r.callback_dispatch = self.roles.get(Role::CallbackDispatchMethod).to_bits();
        // What allocation in line needs: the headers of fresh objects...
        if !self.jit_fresh {
            self.jit_news.fill(crate::jit::New::NONE);
            let array = self.roles.get(Role::ArrayClass);
            let header = |heap: &Heap, role: Role, code: crate::object::Code| {
                heap.fresh_header(self.roles.get(role), code, 0)
                    .unwrap_or(0)
            };
            r.activation_header = header(
                &self.heap,
                Role::ActivationClass,
                crate::object::Code::Activation,
            );
            r.closure_header = header(&self.heap, Role::ClosureClass, crate::object::Code::Closure);
            r.array_header = header(&self.heap, Role::ArrayClass, crate::object::Code::Array);
            r.string_header = self
                .heap
                .fresh_header(
                    self.roles.get(Role::StringClass),
                    crate::object::Code::String,
                    crate::object::VALUE,
                )
                .unwrap_or(0);
            r.float_header = self
                .heap
                .fresh_header(
                    self.roles.get(Role::FloatClass),
                    crate::object::Code::Float,
                    crate::object::VALUE,
                )
                .unwrap_or(0);
            r.array_class = array.to_bits();
            r.news = self.jit_news.as_ptr();
            self.jit_fresh = !self.heap.lineages_stale();
        }
        // ... and the nursery's room, as far as the allocation clock lets
        // the code go before the loop has something to do.
        debug_assert!(self.jit_window.is_none());
        let space = Space::Actor(self.current as u32);
        let (at, end) = self.heap.nursery_window(space);
        let allowance = self
            .safepoint_at
            .saturating_sub(self.heap.allocation_counter().saturating_add(1));
        r.alloc = at as *mut u64;
        r.alloc_limit = end as *mut u64;
        r.allowance = allowance;
        r.elided = 0;
        self.jit_window = Some((space, allowance));
    }

    /// See [`jit_not_float`]. The code running goes on as it is: it is
    /// unmapped only when no frame can be in it.
    fn jit_not_float(&mut self, index: usize) {
        let Some(e) = self.heap.codes.get_mut(index) else {
            return;
        };
        if e.plain {
            return;
        }
        e.plain = true;
        if e.jit > 0 {
            let slot = e.jit as usize - 1;
            (e.jit, e.pending) = (0, 0);
            (e.stale, e.misses, e.recompiles) = (false, 0, 0);
            if let Some(about) = self.jit_about.get_mut(slot) {
                about.2 = false;
            }
            self.jit_targets[index] = crate::jit::Target::NONE;
            self.jit_changes += 1;
        }
    }

    /// [`crate::jit::MakeFloat`]: the Float of the number whose bits are
    /// `bits`, a NaN made canonical. Its allocation is not counted
    /// (compiled code counted it when it computed the number), and
    /// nothing is collected or moved.
    fn jit_make_float(&mut self, bits: u64) -> u64 {
        let open = self.jit_window.is_some();
        self.jit_take_window();
        let f = f64::from_bits(bits);
        let f = if f.is_nan() { f64::NAN } else { f };
        let class = self.roles.get(Role::FloatClass);
        let v = self.heap.allocate_uncounted(
            class,
            Space::Actor(self.current as u32),
            crate::object::Body::Float(f),
        );
        if open {
            self.jit_open_again(Space::Actor(self.current as u32));
        }
        v.to_bits()
    }

    /// [`crate::jit::MakeClosure`]: the activation of the frame at
    /// `frame`, made if the frame has none, and the closure of `shape`
    /// it makes, holding the values at `held`. Their allocations are not
    /// counted (compiled code counted them where the interpreter makes
    /// them), and nothing is collected or moved.
    ///
    /// # Safety
    ///
    /// `frame` is a frame compiled code wrote, on the stack of frames or
    /// just above it; `held` has the values the shape says.
    unsafe fn jit_make_closure(&mut self, frame: *mut u8, shape: u64, held: *const u64) -> u64 {
        if shape == 0 && self.jit_window.is_some() {
            // SAFETY: the caller's condition.
            let f = unsafe { &mut *frame.cast::<Frame>() };
            if let Some(a) = f.activation.get() {
                return a.to_bits();
            }
            // SAFETY: the window is open.
            if let Some(a) = unsafe { self.jit_make_activation(f) } {
                f.activation = Some(a).into();
                return a.to_bits();
            }
        }
        let open = self.jit_window.is_some();
        self.jit_take_window();
        let space = Space::Actor(self.current as u32);
        // SAFETY: the caller's condition.
        let f = unsafe { &mut *frame.cast::<Frame>() };
        let defining = match f.activation.get() {
            Some(a) => a,
            None => {
                let nil = self.nil();
                let class = self.roles.get(Role::ActivationClass);
                let a = self.heap.allocate_live_activation(
                    class,
                    space,
                    f.serial,
                    f.method,
                    f.receiver,
                    f.closure.get().unwrap_or(nil),
                );
                self.heap.uncount();
                f.activation = Some(a).into();
                a
            }
        };
        let made = if shape == 0 {
            defining
        } else {
            let (start, arity) = (shape as u32, (shape >> 32 & 0xff) as u32);
            let copied: Vec<Value> = (0..(shape >> 40 & 0xff) as usize)
                // SAFETY: the caller's condition.
                .map(|k| Value::from_bits(unsafe { held.add(k).read() }))
                .collect();
            let class = self.roles.get(Role::ClosureClass);
            let c = self
                .heap
                .allocate_closure(class, space, defining, start, arity, &copied);
            self.heap.uncount();
            c
        };
        if open {
            self.jit_open_again(space);
        }
        made.to_bits()
    }

    /// The activation of `f`, which has none, counted on the clock
    /// already: allocated where compiled code allocates, which goes on as
    /// it was; `None` if there is no room.
    ///
    /// # Safety
    ///
    /// Compiled code has its window ([`Vm::jit_publish`]).
    unsafe fn jit_make_activation(&mut self, f: &Frame) -> Option<Value> {
        let o = crate::object::raw::layout();
        let nil = self.nil().to_bits();
        let r = &mut *self.jit_regs;
        let words = o.activation_words;
        let end = (r.alloc as usize).checked_add(8 * (2 + words))?;
        if r.activation_header == 0 || end > r.alloc_limit as usize {
            return None;
        }
        let at = r.alloc.cast::<u8>();
        let key = (at as u64).wrapping_sub(i64::from(o.header) as u64);
        let word = |offset: i32| (key as i64 + i64::from(offset)) as usize as *mut u64;
        // SAFETY: the words from `at` to `end` are the window's, and free.
        unsafe {
            word(o.header).write(r.activation_header);
            word(o.size).write(words as u64);
            for k in 0..words {
                let v = if k == o.activation_frame {
                    f.serial << 1
                } else if k == o.activation_method {
                    f.method.to_bits()
                } else if k == o.activation_receiver {
                    f.receiver.to_bits()
                } else if k == o.activation_closure {
                    f.closure.get().map_or(nil, Value::to_bits)
                } else {
                    0
                };
                word(o.slots + 8 * k as i32).write(v);
            }
        }
        r.alloc = end as *mut u64;
        // An object more of those counted.
        r.elided -= 1;
        Some(Value::from_bits(key))
    }

    /// Gives compiled code its window again after the runtime allocated
    /// for it, the clock where it was.
    fn jit_open_again(&mut self, space: Space) {
        let (at, end) = self.heap.nursery_window(space);
        let allowance = self
            .safepoint_at
            .saturating_sub(self.heap.allocation_counter().saturating_add(1));
        let r = &mut *self.jit_regs;
        r.alloc = at as *mut u64;
        r.alloc_limit = end as *mut u64;
        r.allowance = allowance;
        r.elided = 0;
        self.jit_window = Some((space, allowance));
    }

    /// Takes over the objects compiled code allocated by itself since
    /// [`Vm::jit_publish`]. Until that is called again, it allocates none.
    fn jit_take_window(&mut self) {
        if let Some((space, allowance)) = self.jit_window.take() {
            let r = &mut *self.jit_regs;
            // Compiled code counts some allocations late (those of Floats
            // it keeps as numbers): never past what the clock allowed.
            assert!(
                !self.heap.verifying || r.allowance <= allowance,
                "compiled code allocated past a safepoint"
            );
            let counted = allowance - r.allowance;
            let objects = (counted as i64 - r.elided) as usize;
            self.heap
                .nursery_take(space, r.alloc as usize, counted as usize, objects);
            (r.alloc, r.alloc_limit, r.allowance, r.elided) =
                (core::ptr::null_mut(), core::ptr::null_mut(), 0, 0);
        }
    }

    /// [`crate::jit::Learn`]: enters `class` in the table of classes that
    /// `basicNew` instantiates in line, if its instances are plain objects
    /// (what `Native::ClassBasicNew` makes of the class, by the same
    /// tests) and one has been made before.
    fn jit_learn(&mut self, class: Value) {
        if !self.jit_fresh || self.heap.lineages_stale() {
            return;
        }
        let special = [
            Role::ArrayClass,
            Role::WeakArrayClass,
            Role::ByteArrayClass,
            Role::StringClass,
            Role::FloatClass,
            Role::LargeIntegerClass,
            Role::SmallIntegerClass,
            Role::ClosureClass,
            Role::ActivationClass,
            Role::EphemeronClass,
            Role::MethodClass,
            Role::InstanceMixinClass,
            Role::ClassMixinClass,
        ];
        if special.iter().any(|&r| self.roles.get(r) == class) {
            return;
        }
        let nil = self.nil();
        let (mut slots, mut c) = (0usize, class);
        while c != nil {
            let Some(b) = self.heap.behavior(c) else {
                return;
            };
            let Some(m) = self.heap.mixin(b.mixin()) else {
                return;
            };
            slots += m.slot_count() as usize;
            if slots > crate::jit::MAX_NEW_SLOTS {
                return;
            }
            c = b.superclass();
        }
        let flags = if self.heap.flags(class) & crate::object::VALUE_CLASS != 0 {
            crate::object::VALUE
        } else {
            0
        };
        if let Some(header) = self
            .heap
            .fresh_header(class, crate::object::Code::Regular, flags)
        {
            self.jit_news[crate::jit::news_index(class.to_bits())] = crate::jit::New {
                class: class.to_bits(),
                header,
                slots: slots as u64,
            };
        }
    }

    /// Takes the frame count from what compiled code left in its
    /// registers: it pushes and pops frames itself.
    fn jit_sync_frames(&mut self) {
        self.jit_take_window();
        let size = core::mem::size_of::<Frame>();
        let base = self.frames.as_ptr() as usize;
        let top = (self.jit_regs.frame as usize).wrapping_add(size);
        let len = top.wrapping_sub(base) / size;
        debug_assert!(len <= self.frames.capacity());
        // SAFETY: compiled code wrote every field of each frame it pushed,
        // below the limit `jit_publish` gave it, which is within the
        // capacity; a frame is plain integers.
        unsafe { self.frames.set_len(len) };
    }

    /// Calls compiled code for the top frame, and takes over what it left
    /// if its frame returned in line.
    fn jit_call(&mut self, code: crate::jit::Entry, ip: usize, max_depth: usize) {
        self.jit_depth += 1;
        self.jit_publish(max_depth);
        let regs: *mut crate::jit::Regs = &mut *self.jit_regs;
        let status = code(regs, ip as u64);
        self.jit_depth -= 1;
        self.jit_take_window();
        // Its frame returned in line, or a non-local return in line popped
        // it and others.
        if status == crate::jit::RETURNED || status == crate::jit::UNWOUND {
            self.jit_sync_frames();
            // SAFETY: the result is at the popped frame's receiver, the
            // last word below this length, and everything below it was
            // on the stack before.
            unsafe { self.stack.set_len(self.jit_regs.sp as usize) };
        }
    }

    /// Reads again what a send in line takes from the method of code
    /// `index`.
    fn jit_reload_target(&mut self, index: usize) {
        let t = &mut self.jit_targets[index];
        if t.code == 0 {
            return;
        }
        match self.heap.method(Value::from_bits(t.method)) {
            Some(m) => (t.literals, t.mixin) = (m.literals().to_bits(), m.mixin().to_bits()),
            None => *t = crate::jit::Target::NONE,
        }
    }

    /// After a collection: the compiled methods that survived, where they
    /// are now. (The table holds nothing alive.)
    fn jit_forward_targets(&mut self, fwd: &gc::Forwarding) {
        // Classes moved, and the mark bit of a fresh header may differ.
        self.jit_fresh = false;
        let codes = &self.heap.codes;
        self.jit_ready.retain(|r| {
            codes
                .get(r.1)
                .is_some_and(|e| e.pending as usize == r.0 + 1)
        });
        for index in 0..self.jit_targets.len() {
            let t = &mut self.jit_targets[index];
            if t.code == 0 {
                continue;
            }
            let method = Value::from_bits(t.method);
            if self.heap.codes[index].jit <= 0 || !fwd.survived(method) {
                *t = crate::jit::Target::NONE;
                continue;
            }
            t.method = fwd.forward(method).to_bits();
            self.jit_reload_target(index);
        }
    }

    /// Runs compiled code for the top frame from instruction `ip`.
    fn enter_compiled(
        &mut self,
        code: crate::jit::Entry,
        ip: usize,
        max_depth: usize,
        host: &mut dyn Host,
    ) {
        // SAFETY: the pointer is used only by the helper, during this
        // call, while `host` is borrowed here.
        let host: *mut dyn Host = unsafe {
            core::mem::transmute::<*mut (dyn Host + '_), *mut (dyn Host + 'static)>(host)
        };
        let saved = self.jit_host.replace(host);
        if self.jit_depth == 0
            && let Some(jit) = &mut self.jit
        {
            jit.release();
        }
        self.jit_entries += 1;
        self.jit_call(code, ip, max_depth);
        self.jit_host = saved;
    }

    /// [`crate::jit::Resume`]: after code that compiled code called left
    /// (a non-local return through it, an exception, anything the loop
    /// must see), whether the caller may go on all the same: its frame,
    /// `serial`, is on top at instruction `next` with `depth` operands,
    /// its code is current, and nothing is due that the loop does before
    /// an instruction.
    fn jit_resume(&mut self, serial: u64, next: u64, depth: u64, epoch: u64) -> u64 {
        const LEAVE: u64 = 1;
        self.jit_take_window();
        if self.jit_stop.is_some()
            || self.jit_host.is_none()
            || !self.jit_current(epoch)
            || self.heap.lineages_stale()
            || self.heap.lineage_releases != self.jit_releases
            || self.heap.allocation_counter() >= self.safepoint_at
            || self.interrupt_countdown <= 1
            || self.step_limit.is_some()
        {
            return LEAVE;
        }
        match self.frames.last() {
            Some(f)
                if f.serial == serial
                    && f.ip as u64 == next
                    && f.code == 0
                    && self.stack.len() as u64 == f.lp as u64 + depth =>
            {
                self.interrupt_countdown -= 1;
                self.jit_resumes += 1;
                self.jit_publish(0);
                0
            }
            _ => LEAVE,
        }
    }

    /// Counts the helper's calls by what they were for (a measurement).
    pub fn set_jit_profile(&mut self, on: bool) {
        self.jit_profile = on.then(BTreeMap::new);
    }

    /// The helper's calls by kind, most frequent first.
    pub fn jit_profile(&self) -> Vec<(String, u64)> {
        let mut all: Vec<(String, u64)> = self
            .jit_profile
            .iter()
            .flatten()
            .map(|(k, &n)| (k.clone(), n))
            .collect();
        all.sort_by_key(|e| core::cmp::Reverse(e.1));
        all
    }

    /// What the top frame's instruction at `ip` is, for the profile.
    fn jit_describe(&mut self, ip: usize) -> String {
        let kinds = [
            (Role::SmallIntegerClass, "SmallInteger"),
            (Role::FloatClass, "Float"),
            (Role::LargeIntegerClass, "LargeInteger"),
            (Role::StringClass, "String"),
            (Role::ArrayClass, "Array"),
        ]
        .map(|(role, name)| {
            let class = self.roles.get(role);
            (self.heap.class_lineage(class), name)
        });
        let f = self.frames.last().expect("a frame");
        let code = self.frame_code(f);
        let opcode = code[ip];
        let send = matches!(opcode, 64..=111 | 176..=207)
            || matches!(
                opcode,
                op::ORDINARY_SEND
                    | op::SELF_SEND
                    | op::SUPER_SEND
                    | op::IMPLICIT_RECEIVER_SEND
                    | op::OUTER_SEND
            );
        if !send {
            return alloc::format!("instruction {opcode}");
        }
        let ci = f.site_code.wrapping_sub(1) as usize;
        let site = self
            .heap
            .codes
            .get(ci)
            .and_then(|e| e.feedback.as_deref())
            .filter(|fb| fb.epoch == self.feedback_epoch)
            .and_then(|fb| fb.site_at(ip).map(|k| &fb.sites[k]));
        let Some(site) = site else {
            return alloc::format!("send: no feedback, instruction {opcode}");
        };
        if site.megamorphic {
            let kinds: Vec<String> = site.cases[..site.n as usize]
                .iter()
                .map(|c| match c.header.kind {
                    MethodKind::Native => alloc::format!(
                        "native {}",
                        Native::from_id(c.header.native).map_or("?", |n| n.name())
                    ),
                    kind => alloc::format!("{kind:?}"),
                })
                .collect();
            return alloc::format!(
                "send: megamorphic, {}, {} arguments, {}; cases {kinds:?}",
                if site.mega == 0 {
                    "not numbered"
                } else {
                    "numbered"
                },
                site.args,
                if site.ordinary {
                    "ordinary"
                } else {
                    "not ordinary"
                },
            );
        }
        if site.other {
            return String::from("send: other");
        }
        let case = &site.cases[0];
        let what = match case.header.kind {
            MethodKind::Native => alloc::format!(
                "native {}",
                Native::from_id(case.header.native).map_or("?", |n| n.name())
            ),
            kind => alloc::format!("{kind:?}"),
        };
        let receiver = kinds
            .iter()
            .find(|k| k.0 == case.lineage)
            .map_or("object", |k| k.1);
        alloc::format!(
            "send: {} lineages, {:?}, first {what} of {receiver}, instruction {opcode}",
            site.n,
            case.how
        )
    }

    /// A method inlined in the code `index` goes to the interpreter at
    /// its instruction `ip`, its frame pushed by the compiled code: the
    /// helper runs the instruction, and the code goes on only if the
    /// frame is then at `expected`. Counted: what the inlined method's
    /// sites learn does not reach the code it is inlined in, so code that
    /// does this often is discarded and compiled again, with what has
    /// been learned since; after a few times, with nothing inlined.
    fn jit_trap(&mut self, ip: usize, depth: usize, index: usize, expected: u64) -> u64 {
        const TOO_OFTEN: u32 = 1000;
        const AGAIN: u8 = 3;
        self.jit_traps += 1;
        if let Some(e) = self.heap.codes.get_mut(index) {
            e.traps = e.traps.saturating_add(1);
            if e.traps >= TOO_OFTEN && !e.flat && e.jit > 0 {
                if e.retries < AGAIN {
                    (e.retries, e.traps) = (e.retries + 1, 0);
                } else {
                    e.flat = true;
                }
                let slot = e.jit as usize - 1;
                // Code being made for it has the same methods in line.
                (e.jit, e.pending) = (0, 0);
                (e.stale, e.misses, e.recompiles) = (false, 0, 0);
                if let Some(about) = self.jit_about.get_mut(slot) {
                    about.2 = false;
                }
                self.jit_targets[index] = crate::jit::Target::NONE;
                self.jit_changes += 1;
            }
        }
        self.jit_step(ip, depth, expected)
    }

    /// The helper's work ([`crate::jit::Step`]).
    fn jit_step(&mut self, ip: usize, depth: usize, expected: u64) -> u64 {
        const LEAVE: u64 = 1;
        self.jit_steps += 1;
        let Some(host) = self.jit_host else {
            return LEAVE;
        };
        // SAFETY: set by `enter_compiled`, whose borrow of the host
        // outlives the compiled code that called here.
        let host: &mut dyn Host = unsafe { &mut *host };
        self.jit_sync_frames();
        if self.jit_profile.is_some() {
            let key = self.jit_describe(ip);
            if let Some(profile) = &mut self.jit_profile {
                *profile.entry(key).or_insert(0) += 1;
            }
        }
        let (base, serial, lp) = {
            let base = self.frames.len();
            let f = self.frames.last_mut().expect("a frame");
            f.ip = ip;
            (base, f.serial, f.lp)
        };
        // SAFETY: the compiled code wrote the operands up to `depth`, within
        // the capacity `jit_publish` reserved for its greatest depth.
        unsafe { self.stack.set_len(lp + depth) };
        let epoch = self.jit_changes;
        // A send takes the loop's fast path, which knows the site; any
        // other instruction is `step`'s at once.
        let opcode = {
            let f = self.frames.last().expect("a frame");
            self.frame_code(f).get(ip).copied()
        };
        let send = matches!(
            opcode,
            Some(
                64..=111
                | 176..=207
                | op::ORDINARY_SEND
                | op::SELF_SEND
                | op::IMPLICIT_RECEIVER_SEND,
            )
        );
        let sender = self.frames.last().map_or(0, |f| f.site_code as usize);
        let ran = if send {
            self.run_simple(host, true)
        } else {
            self.step(host)
        };
        let refreshed = sender != 0 && self.jit_changes == epoch && self.jit_refresh(sender - 1);
        match ran {
            Ok(Step::Continue) => {}
            Ok(Step::Done(done)) => {
                self.jit_stop = Some(Ok(done));
                return LEAVE;
            }
            Err(e) => {
                self.jit_stop = Some(Err(e));
                return LEAVE;
            }
        }
        // Compiled again: this frame goes on in the new code, which the
        // loop enters.
        if refreshed {
            return LEAVE;
        }
        loop {
            // What the loop checks before every instruction: leave it to
            // the loop when any of it is due.
            if self.jit_changes != epoch
                || self.heap.lineages_stale()
                || self.heap.lineage_releases != self.jit_releases
                || self.heap.allocation_counter() >= self.safepoint_at
                || self.interrupt_countdown <= 1
                || self.step_limit.is_some()
            {
                return LEAVE;
            }
            self.interrupt_countdown -= 1;
            if self.frames.len() <= base {
                break;
            }
            // A frame the instruction pushed: run it compiled if it is,
            // natively, while the machine's stack has room.
            if self.jit_depth >= MAX_JIT_DEPTH || self.jit_regs.room == 0 {
                return LEAVE;
            }
            let Some((code, at, max_depth)) = self.compiled_entry() else {
                return LEAVE;
            };
            self.jit_call(code, at, max_depth);
            if self.jit_stop.is_some() {
                return LEAVE;
            }
        }
        match self.frames.last() {
            Some(f)
                if self.frames.len() == base
                    && f.serial == serial
                    && f.ip as u64 == expected
                    && f.code == 0 =>
            {
                self.jit_publish(0);
                0
            }
            _ => LEAVE,
        }
    }

    // ----- Heap helpers -----

    fn new_string(&mut self, s: &str) -> Value {
        let class = self.roles.get(Role::StringClass);
        self.heap.allocate(
            class,
            Space::Actor(self.current as u32),
            Body::String(s.as_bytes().to_vec()),
        )
    }

    /// A String of the VM's own (a selector it sends itself, the name an
    /// alien send calls), off the allocation clock: whether and when the VM
    /// makes one depends on its caches, which no program may observe, and
    /// the clock is the program's (Eastasia design, section 3.4).
    fn private_string(&mut self, s: &str) -> Value {
        let clock = self.heap.allocation_counter();
        let v = self.new_string(s);
        self.heap.set_allocation_counter(clock);
        v
    }

    /// A String for a selector the VM sends itself, allocated once.
    fn symbol(&mut self, s: &'static str) -> Value {
        if let Some(&v) = self.symbols.get(s) {
            return v;
        }
        let v = self.private_string(s);
        self.symbols.insert(s, v);
        v
    }

    fn class_of(&self, v: Value) -> Value {
        match self.heap.class(v) {
            Some(c) => c,
            None => self.roles.get(Role::SmallIntegerClass),
        }
    }

    fn superclass(&self, class: Value) -> Result<Option<Value>, VmError> {
        let b = self
            .heap
            .behavior(class)
            .ok_or_else(|| VmError::Malformed("class expected"))?;
        Ok(if b.superclass() == self.nil() {
            None
        } else {
            Some(b.superclass())
        })
    }

    /// The method `selector` defined by `class`'s own mixin, if any.
    fn method_at(&self, class: Value, selector: &[u8]) -> Result<Option<Value>, VmError> {
        let b = self
            .heap
            .behavior(class)
            .ok_or_else(|| VmError::Malformed("class expected"))?;
        let mixin = self
            .heap
            .mixin(b.mixin())
            .ok_or_else(|| VmError::Malformed("mixin expected"))?;
        let methods = self
            .heap
            .array_elements(mixin.methods())
            .ok_or_else(|| VmError::Malformed("method array expected"))?;
        for &m in methods {
            let method = self
                .heap
                .method(m)
                .ok_or_else(|| VmError::Malformed("method expected"))?;
            if self.heap.string_bytes(method.selector()) == Some(selector) {
                return Ok(Some(m));
            }
        }
        Ok(None)
    }

    fn access(&self, method: Value) -> Access {
        self.heap.method(method).expect("method").header().access
    }

    fn find_application_of(&self, mixin: Value, mut class: Value) -> Result<Value, VmError> {
        loop {
            let b = self
                .heap
                .behavior(class)
                .ok_or_else(|| VmError::MixinApplicationNotFound)?;
            if b.mixin() == mixin {
                return Ok(class);
            }
            class = self
                .superclass(class)?
                .ok_or_else(|| VmError::MixinApplicationNotFound)?;
        }
    }

    /// The number of slots an instance of `class` has: the slot declarations
    /// of every mixin application in its chain.
    fn instance_slot_count(&self, class: Value) -> Result<usize, VmError> {
        let mut total = 0usize;
        let mut c = Some(class);
        let mut guard = 0usize;
        while let Some(k) = c {
            guard += 1;
            if guard > MAX_FRAMES {
                return Err(VmError::Malformed("cyclic superclass chain"));
            }
            let b = self
                .heap
                .behavior(k)
                .ok_or_else(|| VmError::Malformed("class expected"))?;
            let mixin = self
                .heap
                .mixin(b.mixin())
                .ok_or_else(|| VmError::Malformed("mixin expected"))?;
            total += mixin.slot_count() as usize;
            c = self.superclass(k)?;
        }
        Ok(total)
    }

    /// The absolute index of slot `relative` of `method`'s mixin in
    /// `receiver`: the slots of the application's superclasses come first
    /// (the application-qualified slot `(C, j)` of the formal semantics).
    fn slot_index(&self, method: Value, receiver: Value, relative: u32) -> Result<usize, VmError> {
        let mixin = self
            .heap
            .method(method)
            .ok_or_else(|| VmError::Malformed("method expected"))?
            .mixin();
        let application = self.find_application_of(mixin, self.class_of(receiver))?;
        let above = match self.superclass(application)? {
            Some(s) => self.instance_slot_count(s)?,
            None => 0,
        };
        Ok(above + relative as usize)
    }

    fn selector_bytes(&self, selector: Value) -> Result<Vec<u8>, VmError> {
        self.heap
            .string_bytes(selector)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| VmError::Malformed("selector must be a String"))
    }

    // ----- Sends -----

    /// An ordinary send: the receiver is below `n` arguments on the stack.
    fn ordinary_send(
        &mut self,
        selector: Value,
        n: usize,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let receiver = self.stack[self.stack.len() - 1 - n];
        let nil = self.nil();
        self.send(Rule::Ordinary, selector, n, receiver, nil, host)
    }

    /// The lineage of `v`: an object's is in its header; a SmallInteger's
    /// is its class's ([`UNKNOWN_LINEAGE`] until [`Vm::send`] has asked).
    #[inline(always)]
    fn lineage_key(&self, v: Value) -> u32 {
        match self.heap.lineage(v) {
            Some(lineage) => lineage,
            None => self.small_lineage,
        }
    }

    /// The enclosing object `levels` lead to from `receiver`, if the
    /// objects on the way have the lineages they ask for.
    #[inline]
    fn enclosing_by(&self, receiver: Value, levels: &Levels) -> Option<Value> {
        let mut r = receiver;
        for k in 0..levels.n as usize {
            let mut class = self.class_of(r);
            for _ in 0..levels.hops[k] {
                class = self.heap.behavior(class)?.superclass();
            }
            r = self.heap.behavior(class)?.enclosing_object();
            if self.lineage_key(r) != levels.lineages[k] {
                return None;
            }
        }
        Some(r)
    }

    /// The lookup cache's entry for a send, if it has one that holds, and
    /// the object its target runs with: `key` (the receiver on the stack,
    /// for an ordinary send; else the sending frame's receiver) or an
    /// object enclosing it.
    #[inline(always)]
    fn cached(&mut self, rule: Rule, selector: Value, key: Value, mixin: Value) -> Option<Hit> {
        let lineage = self.lineage_key(key);
        let i = cache_index(lineage, selector, mixin, rule);
        let e = self.lookup_cache[i].as_ref()?;
        if e.lineage != lineage || e.selector != selector || e.mixin != mixin || e.rule != rule {
            return None;
        }
        if let Some(class) = e.guard.get()
            && self.class_of(key) != class
        {
            return None;
        }
        let object = match e.target.receiver {
            TargetReceiver::Present | TargetReceiver::Frame => key,
            TargetReceiver::Fixed(r) => r,
            TargetReceiver::Enclosing(levels) => {
                let id = self.heap.class_id(key);
                if id != 0 && id == e.memo_class {
                    e.memo_object
                } else {
                    let found = self.enclosing_by(key, &levels)?;
                    if id != 0 {
                        let e = self.lookup_cache[i].as_mut().expect("an entry");
                        (e.memo_class, e.memo_object) = (id, found);
                    }
                    found
                }
            }
        };
        let e = self.lookup_cache[i].as_ref().expect("an entry");
        Some(Hit {
            method: e.target.method,
            header: e.target.header,
            slot: e.target.slot,
            object,
            present: matches!(e.target.receiver, TargetReceiver::Present),
            dnu: e.dnu,
            alien: e.alien,
            index: i as u32,
        })
    }

    /// The send at instruction `ip` of the code `site_code` names, if a
    /// case of its site says what it runs for the receiver it now has
    /// (design, section 6): the site is the interpreter's inline cache.
    /// `len` is the stack's length, `lp` and `receiver` the sending
    /// frame's. Also answers the send's argument count and whether its
    /// receiver is on the stack.
    #[inline(always)]
    fn site_hit(
        &mut self,
        site_code: u32,
        ip: usize,
        len: usize,
        lp: usize,
        receiver: Value,
    ) -> Option<(Hit, usize, bool)> {
        let ci = site_code.wrapping_sub(1) as usize;
        let feedback = self.heap.codes.get(ci)?.feedback.as_deref()?;
        if feedback.epoch != self.feedback_epoch {
            return None;
        }
        let k = feedback.site_at(ip)?;
        let site = &feedback.sites[k];
        let (n, ordinary) = (site.args as usize, site.ordinary);
        if len < lp + n + usize::from(ordinary) {
            return None;
        }
        let key = if ordinary {
            self.stack[len - 1 - n]
        } else {
            receiver
        };
        let i = site.case_for(self.lineage_key(key))?;
        let case = &site.cases[i];
        let stamp = self.moves;
        let object = match case.how {
            How::Present | How::Frame => key,
            How::Enclosing(levels) => {
                let id = self.heap.class_id(key);
                if id != 0 && id == case.memo_class && case.memo_stamp == stamp {
                    case.memo_object
                } else {
                    let found = self.enclosing_by(key, &levels)?;
                    if id != 0 {
                        let feedback = self.heap.codes[ci].feedback.as_deref_mut()?;
                        let case = &mut feedback.sites[k].cases[i];
                        (case.memo_class, case.memo_stamp, case.memo_object) = (id, stamp, found);
                    }
                    found
                }
            }
        };
        let case = &self.heap.codes[ci].feedback.as_deref()?.sites[k].cases[i];
        let hit = Hit {
            method: case.method,
            header: case.header,
            slot: case.slot,
            object,
            present: matches!(case.how, How::Present),
            dnu: false,
            alien: AlienSend::None,
            index: 0,
        };
        Some((hit, n, ordinary))
    }

    /// Notes, at the site of the send at instruction `ip` of the code
    /// `site_code` names, that a send of `n` arguments to a receiver of
    /// `lineage` ran `target` (or, with `dnu`, found nothing).
    #[allow(clippy::too_many_arguments)]
    fn record_site(
        &mut self,
        site_code: u32,
        ip: usize,
        ordinary: bool,
        n: usize,
        lineage: u32,
        target: &Target,
        dnu: bool,
    ) {
        // A minor collection must not have to look at feedback.
        let young = self.heap.is_young(target.method);
        let epoch = self.feedback_epoch;
        let Some(entry) = self.heap.codes.get_mut(site_code.wrapping_sub(1) as usize) else {
            return;
        };
        let feedback = entry
            .feedback
            .get_or_insert_with(|| Box::new(Feedback::new(&entry.bytes, epoch)));
        if feedback.epoch != epoch {
            feedback.reset(epoch);
        }
        let Some(site) = feedback.site_to_record(ip, target.header) else {
            return;
        };
        if site.megamorphic {
            // Compiled code looks up what the site runs for this lineage.
            let id = site.mega;
            if id != 0 && site.args as usize == n && site.ordinary == ordinary && !dnu {
                self.jit_note_mega(id, ordinary, n, lineage, target);
            }
            return;
        }
        let how = match target.receiver {
            TargetReceiver::Present => How::Present,
            TargetReceiver::Frame => How::Frame,
            TargetReceiver::Enclosing(levels) => How::Enclosing(levels),
            TargetReceiver::Fixed(_) => {
                site.other = true;
                return;
            }
        };
        if dnu || young || lineage == 0 || lineage == UNKNOWN_LINEAGE {
            site.other = true;
            return;
        }
        let news = site.record(
            n,
            ordinary,
            Case {
                lineage,
                memo_class: 0,
                memo_stamp: 0,
                memo_object: target.method,
                method: target.method,
                header: target.header,
                slot: target.slot,
                how,
            },
        );
        // Code compiled from the site does not know this lineage.
        if news && (entry.jit > 0 || entry.pending != 0) {
            entry.stale = true;
        }
    }

    /// Notes, in the table compiled code looks megamorphic sites up in,
    /// that at site `id` a send of `n` arguments to a receiver of
    /// `lineage` ran `target`, if that is something the code does in line.
    fn jit_note_mega(&mut self, id: u32, ordinary: bool, n: usize, lineage: u32, target: &Target) {
        use crate::jit::{MEGA_CALL, MEGA_GET, MEGA_ITSELF, MEGA_OUT, MEGA_SET};
        let known = |l: u32| l != 0 && l <= crate::object::raw::MAX_ID;
        let (here, path) = match target.receiver {
            TargetReceiver::Present => (ordinary, 0),
            TargetReceiver::Frame => (!ordinary, 0),
            TargetReceiver::Enclosing(levels) if levels.n == 1 && known(levels.lineages[0]) => (
                !ordinary,
                MEGA_OUT | u64::from(levels.hops[0]) << 32 | u64::from(levels.lineages[0]),
            ),
            _ => (false, 0),
        };
        if !here || !known(lineage) {
            return;
        }
        let (kind, a) = match (target.header.kind, n, target.slot) {
            (MethodKind::Getter, 0, Some(slot)) => (MEGA_GET, slot as u64),
            (MethodKind::Setter, 1, Some(slot)) => (MEGA_SET, slot as u64),
            (MethodKind::ReturnSelf, _, _) => (MEGA_ITSELF, 0),
            (MethodKind::Ordinary, _, _) => {
                let Some(code) = self.heap.method(target.method).map(|m| m.code_index()) else {
                    return;
                };
                (
                    MEGA_CALL | u64::from(target.header.local_count) << 8,
                    code as u64,
                )
            }
            _ => return,
        };
        self.jit_megas[crate::jit::mega_index(id, lineage)] = crate::jit::Mega {
            key: crate::jit::mega_key(id, lineage),
            kind,
            a,
            path,
        };
    }

    /// After compiled code of the method whose code has index `index`
    /// left an instruction to the helper: if its sites have seen lineages
    /// since it was compiled, and it has left to the helper often enough
    /// since, the method is compiled again, from what the sites now know,
    /// and the answer is true. (Frames running the old code may go on in
    /// it.)
    fn jit_refresh(&mut self, index: usize) -> bool {
        const MAX_RECOMPILES: u8 = 4;
        // Compiling again costs as much as compiling: not for a few sends.
        const AT_LEAST: u32 = 100;
        let threshold = self.jit_threshold.max(AT_LEAST);
        let Some(e) = self.heap.codes.get_mut(index) else {
            return false;
        };
        if !e.stale || e.jit <= 0 || e.pending != 0 {
            return false;
        }
        e.misses = e.misses.saturating_add(1);
        if e.misses < threshold || e.recompiles >= MAX_RECOMPILES {
            return false;
        }
        (e.stale, e.misses, e.recompiles) = (false, 0, e.recompiles + 1);
        if self.heap.lineages_stale() || self.heap.lineage_releases != self.jit_releases {
            return false;
        }
        let Some(t) = self.jit_targets.get(index).filter(|t| t.code != 0) else {
            return false;
        };
        let method = Value::from_bits(t.method);
        let Some(slot) = self.jit_request(method, index) else {
            return false;
        };
        // The old code runs on until the new has come.
        if !self.jit_wait {
            return false;
        }
        self.jit_collect(Some(slot), false);
        self.heap.codes[index].jit as usize == slot + 1
    }

    /// [`Vm::record_site`], for the send instruction the top frame is at
    /// ([`Vm::sending_at`]).
    fn record_sending(
        &mut self,
        at: Option<u32>,
        rule: Rule,
        n: usize,
        lineage: u32,
        target: &Target,
        dnu: bool,
    ) {
        if let Some(ip) = at
            && let Some(site_code) = self.frames.last().map(|f| f.site_code)
        {
            let ordinary = rule == Rule::Ordinary;
            self.record_site(site_code, ip as usize, ordinary, n, lineage, target, dnu);
        }
    }

    /// Counts a loop of the code `site_code` names going round.
    #[inline(always)]
    fn count_back_edge(&mut self, site_code: u32) {
        if let Some(entry) = self.heap.codes.get_mut(site_code.wrapping_sub(1) as usize) {
            entry.back_edges = entry.back_edges.saturating_add(1);
        }
    }

    /// A send through the lookup cache. For an ordinary send `receiver` is
    /// the one on the stack and `mixin` is unused; for the others they are
    /// the sending frame's receiver and its method's mixin.
    fn send(
        &mut self,
        rule: Rule,
        selector: Value,
        n: usize,
        receiver: Value,
        mixin: Value,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let at = self.sending_at.take();
        // Headers must say what the classes now are.
        if self.heap.lineages_stale() {
            self.lineages_refreshed();
        }
        let hit = match self.cached(rule, selector, receiver, mixin) {
            Some(e) => {
                let target = self.lookup_cache[e.index as usize]
                    .as_ref()
                    .expect("an entry")
                    .target;
                let lineage = self.lineage_key(receiver);
                self.record_sending(at, rule, n, lineage, &target, e.dnu);
                if e.dnu {
                    return match e.alien {
                        AlienSend::None | AlienSend::Unasked => self
                            .send_does_not_understand(e.method, selector, n, receiver, true, host),
                        AlienSend::False => {
                            let len = self.stack.len();
                            self.stack[len - 1] = self.roles.get(Role::False);
                            Ok(None)
                        }
                        AlienSend::Call(name) => self.alien_call(e.method, e.header, name, n, host),
                    };
                }
                e
            }
            None => {
                // The lineage of SmallIntegers must be known.
                if self.small_lineage == UNKNOWN_LINEAGE {
                    let class = self.roles.get(Role::SmallIntegerClass);
                    self.small_lineage = self.heap.class_lineage(class);
                }
                let class = self.class_of(receiver);
                let lineage = self.lineage_key(receiver);
                let i = cache_index(lineage, selector, mixin, rule);
                match self.resolve(rule, selector, receiver, class, mixin)? {
                    Some((target, object)) => {
                        // An enclosing object found by its lineage serves
                        // every class of the receiver's lineage; one that
                        // is not, the receiver's class alone. No lineage:
                        // no entry.
                        let guard = match target.receiver {
                            TargetReceiver::Fixed(_) => Some(class),
                            _ => None,
                        };
                        self.record_sending(at, rule, n, lineage, &target, false);
                        if lineage != 0 {
                            self.lookup_cache[i] = Some(CacheEntry {
                                lineage,
                                memo_class: 0,
                                memo_object: object,
                                guard: guard.into(),
                                selector,
                                mixin,
                                rule,
                                target,
                                dnu: false,
                                alien: AlienSend::None,
                            });
                        }
                        Hit {
                            method: target.method,
                            header: target.header,
                            slot: target.slot,
                            object,
                            present: matches!(target.receiver, TargetReceiver::Present),
                            dnu: false,
                            alien: AlienSend::None,
                            index: i as u32,
                        }
                    }
                    // Not found: an ordinary send's #doesNotUnderstand:,
                    // cached; the others' by the full lookup.
                    None if rule == Rule::Ordinary && lineage != 0 => {
                        let found = self.alien_send(class, selector, n)?;
                        // What an Alien does is the Alien class's alone,
                        // whatever other class has its lineage.
                        let alien_class = self.roles.get(Role::AlienClass);
                        let guard =
                            (self.heap.class_lineage(alien_class) == lineage).then_some(class);
                        let (alien, method) = match found {
                            Some(found) => found,
                            None => (AlienSend::None, self.does_not_understand_method(class)?),
                        };
                        if alien == AlienSend::Unasked {
                            return self.send_does_not_understand(
                                method, selector, n, receiver, true, host,
                            );
                        }
                        let header = self.method_header(method)?;
                        self.lookup_cache[i] = Some(CacheEntry {
                            lineage,
                            memo_class: 0,
                            memo_object: receiver,
                            guard: guard.into(),
                            selector,
                            mixin,
                            rule,
                            target: Target {
                                method,
                                header,
                                receiver: TargetReceiver::Present,
                                slot: None,
                            },
                            dnu: true,
                            alien,
                        });
                        // Now a hit.
                        return self.send(rule, selector, n, receiver, mixin, host);
                    }
                    None => return self.uncached_send(rule, selector, n, receiver, mixin, host),
                }
            }
        };
        if !hit.present {
            self.insert_receiver(hit.object, n);
        }
        self.activate_with(hit.method, hit.header, n, host, hit.slot)
    }

    /// What a send runs, as [`Vm::uncached_send`] finds it, and the object
    /// it runs with; `None` when that would be a #doesNotUnderstand:.
    fn resolve(
        &self,
        rule: Rule,
        selector: Value,
        receiver: Value,
        class: Value,
        mixin: Value,
    ) -> Result<Option<(Target, Value)>, VmError> {
        let sel = self
            .heap
            .string_bytes(selector)
            .ok_or_else(|| VmError::Malformed("selector must be a String"))?;
        // An enclosing object `levels` lead to, or the object itself if
        // they do not reach.
        let enclosing = |levels: Option<Levels>, r: Value| match levels {
            Some(levels) if levels.n == 0 => TargetReceiver::Frame,
            Some(levels) => TargetReceiver::Enclosing(levels),
            None => TargetReceiver::Fixed(r),
        };
        let found = match rule {
            Rule::Ordinary => self
                .lookup_ordinary(class, sel)?
                .map(|m| (m, TargetReceiver::Present, receiver)),
            Rule::SelfSend => self
                .lookup_lexical(class, mixin, sel)?
                .map(|m| (m, TargetReceiver::Frame, receiver)),
            Rule::Super => {
                let application = self.find_application_of(mixin, class)?;
                match self.superclass(application)? {
                    Some(start) => self
                        .lookup_protected(start, sel)?
                        .map(|m| (m, TargetReceiver::Frame, receiver)),
                    None => None,
                }
            }
            Rule::ImplicitReceiver => {
                let mut candidate_receiver = receiver;
                let mut candidate_mixin = mixin;
                let mut levels = Some(Levels::default());
                let mut found = None;
                loop {
                    let candidate_class = self.class_of(candidate_receiver);
                    let (application, hops) =
                        self.find_application_hops(candidate_mixin, candidate_class)?;
                    if self.method_at(application, sel)?.is_some() {
                        let how = enclosing(levels, candidate_receiver);
                        found = Some(
                            self.lookup_lexical(candidate_class, candidate_mixin, sel)?
                                .map(|m| (m, how, candidate_receiver)),
                        );
                        break;
                    }
                    let enclosing_mixin = self
                        .heap
                        .mixin(candidate_mixin)
                        .ok_or_else(|| VmError::Malformed("mixin expected"))?
                        .enclosing_mixin();
                    if enclosing_mixin == self.nil() {
                        break;
                    }
                    candidate_mixin = enclosing_mixin;
                    candidate_receiver = self
                        .heap
                        .behavior(application)
                        .expect("class")
                        .enclosing_object();
                    levels =
                        levels.and_then(|l| l.with(hops, self.lineage_key(candidate_receiver)));
                }
                match found {
                    Some(f) => f,
                    None => self
                        .lookup_protected(class, sel)?
                        .map(|m| (m, TargetReceiver::Frame, receiver)),
                }
            }
            Rule::Outer(depth) => {
                let (mut r, mut m) = (receiver, mixin);
                let mut levels = Some(Levels::default());
                for _ in 0..depth {
                    let (application, hops) = self.find_application_hops(m, self.class_of(r))?;
                    r = self
                        .heap
                        .behavior(application)
                        .expect("class")
                        .enclosing_object();
                    m = self
                        .heap
                        .mixin(m)
                        .ok_or_else(|| VmError::Malformed("mixin expected"))?
                        .enclosing_mixin();
                    levels = levels.and_then(|l| l.with(hops, self.lineage_key(r)));
                }
                let how = enclosing(levels, r);
                self.lookup_lexical(self.class_of(r), m, sel)?
                    .map(|method| (method, how, r))
            }
        };
        let Some((method, how, target_receiver)) = found else {
            return Ok(None);
        };
        let header = self.method_header(method)?;
        // An accessor's slot index, if it has one; if not, activation
        // reports the error.
        let slot = match header.kind {
            MethodKind::Getter | MethodKind::Setter => {
                self.slot_index(method, target_receiver, header.slot).ok()
            }
            _ => None,
        };
        Ok(Some((
            Target {
                method,
                header,
                receiver: how,
                slot,
            },
            target_receiver,
        )))
    }

    /// [`Vm::find_application_of`], and how many superclasses up from
    /// `class` the application is.
    fn find_application_hops(
        &self,
        mixin: Value,
        mut class: Value,
    ) -> Result<(Value, usize), VmError> {
        let mut hops = 0;
        loop {
            let b = self
                .heap
                .behavior(class)
                .ok_or_else(|| VmError::MixinApplicationNotFound)?;
            if b.mixin() == mixin {
                return Ok((class, hops));
            }
            class = self
                .superclass(class)?
                .ok_or_else(|| VmError::MixinApplicationNotFound)?;
            hops += 1;
        }
    }

    fn method_header(&self, method: Value) -> Result<MethodHeader, VmError> {
        Ok(self
            .heap
            .method(method)
            .ok_or_else(|| VmError::Malformed("method expected"))?
            .header())
    }

    /// The method an ordinary send of `sel` to an instance of `class` runs:
    /// the first public one up the chain. A protected one, or none, is a
    /// #doesNotUnderstand:; a private one is passed over.
    fn lookup_ordinary(&self, class: Value, sel: &[u8]) -> Result<Option<Value>, VmError> {
        let mut c = Some(class);
        while let Some(k) = c {
            if let Some(m) = self.method_at(k, sel)? {
                match self.access(m) {
                    Access::Public => return Ok(Some(m)),
                    Access::Protected => return Ok(None),
                    Access::Private => {}
                }
            }
            c = self.superclass(k)?;
        }
        Ok(None)
    }

    /// The first method `sel` that is not private, from `start` up.
    fn lookup_protected(&self, start: Value, sel: &[u8]) -> Result<Option<Value>, VmError> {
        let mut c = Some(start);
        while let Some(k) = c {
            if let Some(m) = self.method_at(k, sel)?
                && self.access(m) != Access::Private
            {
                return Ok(Some(m));
            }
            c = self.superclass(k)?;
        }
        Ok(None)
    }

    /// A lexical send's method: the private `sel` of `mixin`'s application
    /// in `class`, or else the protected lookup from `class`.
    fn lookup_lexical(
        &self,
        class: Value,
        mixin: Value,
        sel: &[u8],
    ) -> Result<Option<Value>, VmError> {
        let application = self.find_application_of(mixin, class)?;
        if let Some(m) = self.method_at(application, sel)?
            && self.access(m) == Access::Private
        {
            return Ok(Some(m));
        }
        self.lookup_protected(class, sel)
    }

    /// The object and mixin `depth` levels out from `receiver` in `mixin`.
    fn enclosing_at(
        &self,
        mut receiver: Value,
        mut mixin: Value,
        depth: usize,
    ) -> Result<(Value, Value), VmError> {
        for _ in 0..depth {
            let application = self.find_application_of(mixin, self.class_of(receiver))?;
            receiver = self
                .heap
                .behavior(application)
                .expect("class")
                .enclosing_object();
            mixin = self
                .heap
                .mixin(mixin)
                .ok_or_else(|| VmError::Malformed("mixin expected"))?
                .enclosing_mixin();
        }
        Ok((receiver, mixin))
    }

    /// A send by the full lookup: every rule, #doesNotUnderstand: included.
    fn uncached_send(
        &mut self,
        rule: Rule,
        selector: Value,
        n: usize,
        receiver: Value,
        mixin: Value,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        match rule {
            Rule::Ordinary => self.ordinary_send_uncached(selector, n, receiver, host),
            Rule::SelfSend => self.lexical_send(selector, n, receiver, mixin, host),
            Rule::Super => {
                let class = self.class_of(receiver);
                let application = self.find_application_of(mixin, class)?;
                match self.superclass(application)? {
                    Some(start) => self.protected_send(selector, n, receiver, start, host),
                    None => {
                        self.does_not_understand(selector, n, receiver, application, false, host)
                    }
                }
            }
            Rule::ImplicitReceiver => {
                let sel = self.selector_bytes(selector)?;
                let mut candidate_receiver = receiver;
                let mut candidate_mixin = mixin;
                loop {
                    let application = self
                        .find_application_of(candidate_mixin, self.class_of(candidate_receiver))?;
                    if self.method_at(application, &sel)?.is_some() {
                        return self.lexical_send(
                            selector,
                            n,
                            candidate_receiver,
                            candidate_mixin,
                            host,
                        );
                    }
                    let enclosing = self
                        .heap
                        .mixin(candidate_mixin)
                        .ok_or_else(|| VmError::Malformed("mixin expected"))?
                        .enclosing_mixin();
                    if enclosing == self.nil() {
                        break;
                    }
                    candidate_mixin = enclosing;
                    candidate_receiver = self
                        .heap
                        .behavior(application)
                        .expect("class")
                        .enclosing_object();
                }
                let class = self.class_of(receiver);
                self.protected_send(selector, n, receiver, class, host)
            }
            Rule::Outer(depth) => {
                let (r, m) = self.enclosing_at(receiver, mixin, depth)?;
                self.lexical_send(selector, n, r, m, host)
            }
        }
    }

    fn ordinary_send_uncached(
        &mut self,
        selector: Value,
        n: usize,
        receiver: Value,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let receiver_class = self.class_of(receiver);
        let sel = self.selector_bytes(selector)?;
        let mut class = Some(receiver_class);
        while let Some(c) = class {
            if let Some(m) = self.method_at(c, &sel)? {
                match self.access(m) {
                    Access::Public => return self.activate(m, n, host),
                    Access::Protected => {
                        return self.does_not_understand(
                            selector,
                            n,
                            receiver,
                            receiver_class,
                            true,
                            host,
                        );
                    }
                    Access::Private => {}
                }
            }
            class = self.superclass(c)?;
        }
        self.does_not_understand(selector, n, receiver, receiver_class, true, host)
    }

    /// Inserts an absent receiver below the top `n` arguments.
    fn insert_receiver(&mut self, receiver: Value, n: usize) {
        // By hand: `Vec::insert` is a call to memmove, and `n` is small.
        self.stack.push(receiver);
        let top = self.stack.len() - 1;
        for i in (top - n..top).rev() {
            self.stack[i + 1] = self.stack[i];
        }
        self.stack[top - n] = receiver;
    }

    fn lexical_send(
        &mut self,
        selector: Value,
        n: usize,
        receiver: Value,
        mixin: Value,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let receiver_class = self.class_of(receiver);
        let application = self.find_application_of(mixin, receiver_class)?;
        let sel = self.selector_bytes(selector)?;
        if let Some(m) = self.method_at(application, &sel)?
            && self.access(m) == Access::Private
        {
            self.insert_receiver(receiver, n);
            return self.activate(m, n, host);
        }
        self.protected_send(selector, n, receiver, receiver_class, host)
    }

    fn protected_send(
        &mut self,
        selector: Value,
        n: usize,
        receiver: Value,
        start: Value,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let sel = self.selector_bytes(selector)?;
        let mut class = Some(start);
        while let Some(c) = class {
            if let Some(m) = self.method_at(c, &sel)?
                && self.access(m) != Access::Private
            {
                self.insert_receiver(receiver, n);
                return self.activate(m, n, host);
            }
            class = self.superclass(c)?;
        }
        self.does_not_understand(selector, n, receiver, start, false, host)
    }

    fn does_not_understand(
        &mut self,
        selector: Value,
        n: usize,
        receiver: Value,
        lookup_class: Value,
        present_receiver: bool,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let method = self.does_not_understand_method(lookup_class)?;
        self.send_does_not_understand(method, selector, n, receiver, present_receiver, host)
    }

    /// For a not-understood ordinary send of `selector` with `n` arguments to
    /// an instance of `class`: when `class` is the Alien class, what its
    /// #doesNotUnderstand: would do (see [`AlienSend`]), with the
    /// `perform:withArguments:` method it would send (a call's target), or
    /// `Unasked` with the #doesNotUnderstand: method while the kernel has
    /// not asked the host; `None` where the method itself must run.
    fn alien_send(
        &mut self,
        class: Value,
        selector: Value,
        n: usize,
    ) -> Result<Option<(AlienSend, Value)>, VmError> {
        let alien_class = self.roles.get(Role::AlienClass);
        if class != alien_class || alien_class == self.nil() {
            return Ok(None);
        }
        // The kernel forwards by first keyword on a host it knows to name
        // methods so, and by whole selector on one it knows to name them by
        // whole selectors (hostNamesMethodsFully, Eastasia's FFI design,
        // sections 3 and 10.6); until it knows, its method runs and asks.
        let mut whole = false;
        if let Some((kernel, i)) = self.host_names_slot() {
            let answer = self.heap.regular_slots(kernel).expect("slots")[i];
            if answer == self.roles.get(Role::True) {
                whole = true;
            } else if answer != self.roles.get(Role::False) {
                return Ok(Some((
                    AlienSend::Unasked,
                    self.does_not_understand_method(class)?,
                )));
            }
        }
        let Some(perform) = self.lookup_ordinary(class, b"perform:withArguments:")? else {
            return Ok(None);
        };
        let sel = self.selector_bytes(selector)?;
        if n == 0 && sel.starts_with(b"isKindOf") {
            return Ok(Some((AlienSend::False, perform)));
        }
        if n == 0 && sel == b"isDead" {
            return Ok(None);
        }
        if whole {
            return Ok(Some((AlienSend::Call(selector), perform)));
        }
        let first = match sel.iter().position(|&b| b == b':') {
            None => &sel[..],
            Some(k) => &sel[..k],
        };
        if first == b"new" {
            return Ok(None);
        }
        let name = if first.len() == sel.len() {
            selector
        } else {
            let first = String::from(
                core::str::from_utf8(first)
                    .map_err(|_| VmError::Malformed("a selector must be UTF-8"))?,
            );
            self.private_string(&first)
        };
        Ok(Some((AlienSend::Call(name), perform)))
    }

    /// An alien send as `Alien>>doesNotUnderstand:` makes it: `perform:
    /// name withArguments:` (the method `perform`, its header `header`) the
    /// `n` arguments on the stack, in an Array, to the receiver below them.
    fn alien_call(
        &mut self,
        perform: Value,
        header: MethodHeader,
        name: Value,
        n: usize,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let args = self.stack.split_off(self.stack.len() - n);
        let array_class = self.roles.get(Role::ArrayClass);
        let arguments =
            self.heap
                .allocate_array(array_class, Space::Actor(self.current as u32), &args);
        self.stack.push(name);
        self.stack.push(arguments);
        self.activate_with(perform, header, 2, host, None)
    }

    /// The #doesNotUnderstand: method found from `lookup_class` up.
    fn does_not_understand_method(&self, lookup_class: Value) -> Result<Value, VmError> {
        let dnu_selector = self.roles.get(Role::DoesNotUnderstandSelector);
        let dnu = self.selector_bytes(dnu_selector)?;
        let mut class = Some(lookup_class);
        while let Some(c) = class {
            if let Some(m) = self.method_at(c, &dnu)? {
                return Ok(m);
            }
            class = self.superclass(c)?;
        }
        Err(VmError::RecursiveDoesNotUnderstand)
    }

    /// Sends #doesNotUnderstand: (`method`) with a message of `selector` and
    /// the `n` arguments on the stack to `receiver` (on the stack below them
    /// if `present_receiver`).
    fn send_does_not_understand(
        &mut self,
        method: Value,
        selector: Value,
        n: usize,
        receiver: Value,
        present_receiver: bool,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let args = self.stack.split_off(self.stack.len() - n);
        let array_class = self.roles.get(Role::ArrayClass);
        let arguments = self.heap.allocate(
            array_class,
            Space::Actor(self.current as u32),
            Body::Array(args),
        );
        let message_class = self.roles.get(Role::MessageClass);
        let message = self.heap.allocate(
            message_class,
            Space::Actor(self.current as u32),
            Body::Regular(alloc::vec![selector, arguments]),
        );
        if !present_receiver {
            self.stack.push(receiver);
        }
        self.stack.push(message);
        self.activate(method, 1, host)
    }

    /// Runs `method` with the receiver and `n` arguments on top of the stack.
    fn activate(
        &mut self,
        method: Value,
        n: usize,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        self.activate_at(method, n, host, None)
    }

    /// [`Vm::activate`], given an accessor's slot index if it is known.
    fn activate_at(
        &mut self,
        method: Value,
        n: usize,
        host: &mut dyn Host,
        slot: Option<usize>,
    ) -> Result<Option<Completion>, VmError> {
        let header = self.method_header(method)?;
        self.activate_with(method, header, n, host, slot)
    }

    /// [`Vm::activate_at`], given the method's header.
    fn activate_with(
        &mut self,
        method: Value,
        header: MethodHeader,
        n: usize,
        host: &mut dyn Host,
        slot: Option<usize>,
    ) -> Result<Option<Completion>, VmError> {
        let base = self.stack.len() - 1 - n;
        match header.kind {
            MethodKind::Native => {
                let native = Native::from_id(header.native)
                    .filter(|nat| nat.arity() == n)
                    .ok_or_else(|| VmError::BadNative(header.native))?;
                self.run_native(native, base, n, host)
            }
            MethodKind::Getter => {
                let receiver = self.stack[base];
                let index = match slot {
                    Some(i) => i,
                    None => self.slot_index(method, receiver, header.slot)?,
                };
                // A contract object (class, metaclass, mixin, method) answers
                // its contract field at that position, as `vm slotOf:at:` does.
                let value = match self.heap.regular_slots(receiver) {
                    Some(slots) => slots.get(index).copied(),
                    None => natives::readable_fields(&self.heap, receiver)
                        .and_then(|f| f.get(index).copied()),
                }
                .ok_or_else(|| self.bad_slot_access(method, receiver))?;
                self.stack.truncate(base);
                self.stack.push(value);
                Ok(None)
            }
            MethodKind::Setter => {
                let receiver = self.stack[base];
                let value = self.stack[base + 1];
                let index = match slot {
                    Some(i) => i,
                    None => self.slot_index(method, receiver, header.slot)?,
                };
                // A frozen object is never written; a value only by its init
                // setters, and only with values (design doc section 5).
                let flags = self.heap.flags(receiver);
                let refusal = if flags & FROZEN != 0 {
                    Some(Reason::WrongKind(0))
                } else if flags & VALUE != 0 && !self.is_value(value) {
                    Some(Reason::WrongKind(1))
                } else {
                    None
                };
                if let Some(reason) = refusal {
                    let failure = self.new_failure(
                        Native::SlotStore,
                        receiver,
                        alloc::vec![value],
                        reason,
                        host,
                    );
                    self.stack.truncate(base);
                    self.stack.push(failure);
                    let signal = self.symbol("signal");
                    return self.ordinary_send(signal, 0, host);
                }
                if !self.store_slot(receiver, index, value) {
                    return Err(self.bad_slot_access(method, receiver));
                }
                self.stack.truncate(base + 1);
                Ok(None)
            }
            MethodKind::ReturnSelf => {
                self.stack.truncate(base + 1);
                Ok(None)
            }
            MethodKind::Ordinary => {
                if self.frames.len() >= MAX_FRAMES {
                    return Err(self.stack_exhausted());
                }
                let receiver = self.stack[base];
                let lp = self.stack.len();
                let nil = self.nil();
                self.stack
                    .extend(core::iter::repeat_n(nil, header.local_count as usize));
                let serial = self.take_serial();
                let (literals, mixin, code_index) = {
                    let m = self.heap.method(method).expect("method");
                    (m.literals(), m.mixin(), m.code_index())
                };
                let entry = &mut self.heap.codes[code_index as usize];
                entry.invocations = entry.invocations.saturating_add(1);
                self.frames.push(Frame {
                    serial,
                    method,
                    code: 0,
                    site_code: code_index + 1,
                    literals,
                    mixin,
                    receiver,
                    bp: base,
                    arg_count: n,
                    lp,
                    ip: 0,
                    activation: OptValue::NONE,
                    closure: OptValue::NONE,
                });
                Ok(None)
            }
        }
    }

    fn run_native(
        &mut self,
        native: Native,
        base: usize,
        n: usize,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let receiver = self.stack[base];
        if native == Native::MethodBytecodePut {
            self.pin_code_of(receiver);
        }
        // Setting the bytecode makes the method's entry anew.
        let compiled = native == Native::MethodBytecodePut
            && self
                .heap
                .method(receiver)
                .and_then(|m| self.heap.codes.get(m.code_index() as usize))
                .is_none_or(|e| e.jit != 0);
        let outcome = {
            let mut ctx = NativeContext {
                heap: &mut self.heap,
                roles: &self.roles,
                host,
                clock: &mut self.clock,
                space: Space::Actor(self.current as u32),
            };
            natives::invoke(
                native,
                receiver,
                &self.stack[base + 1..base + 1 + n],
                &mut ctx,
            )
        };
        if native == Native::MethodHeaderPut && self.program_knows(receiver) {
            self.program_changed(2);
        }
        // New bytecode: what was compiled from the old is not the method's.
        if native == Native::MethodBytecodePut && compiled {
            self.jit_discard(3);
        }
        // Rule Native-Answer, the common case, without copying the arguments.
        if let Outcome::Answer(v) = outcome {
            self.stack.truncate(base);
            self.stack.push(v);
            return Ok(None);
        }
        // A closure's `value`: the closure and its arguments are already in
        // place on the stack.
        if let Outcome::ActivateReceiver = outcome {
            self.activate_closure(receiver, n)?;
            return Ok(None);
        }
        let args: Vec<Value> = self.stack[base + 1..base + 1 + n].to_vec();
        self.stack.truncate(base);
        let outcome = match outcome {
            Outcome::Frame(op) => self.frame_native(op, receiver, &args),
            other => other,
        };
        match outcome {
            // Rule Native-Answer.
            Outcome::Answer(v) => {
                self.stack.push(v);
                Ok(None)
            }
            // Rule Native-Tail: an ordinary send in the caller's frame.
            Outcome::TailSend {
                receiver,
                selector,
                args,
            } => {
                let count = args.len();
                self.stack.push(receiver);
                self.stack.extend(args);
                let selector = self.symbol(selector);
                self.ordinary_send(selector, count, host)
            }
            // Rule Native-Fail: allocate the failure exception and send it
            // #signal; its answer is the send's answer.
            Outcome::Fail(reason) => self.native_failure(native, receiver, args, reason, host),
            Outcome::Exit(code) => Ok(Some(Completion::Exited(code))),
            Outcome::ReleaseExpat(object) => {
                let released = self.release_expat(object);
                let answer = self
                    .roles
                    .get(if released { Role::True } else { Role::False });
                self.stack.push(answer);
                Ok(None)
            }
            Outcome::Frame(_) => unreachable!("frame natives are resolved above"),
            Outcome::ActivateReceiver => unreachable!("closure activation is handled above"),
            Outcome::Spawn(mixin) => {
                // The semantics' create-actor: a fresh actor whose heap has
                // the new class, applying the mixin to Object with a nil
                // enclosing object; the answer is a far reference to it.
                let template = self.roles.get(Role::PlatformTemplate);
                let object = self.roles.get(Role::ObjectClass);
                if template == self.nil() || object == self.nil() {
                    let failure =
                        self.new_failure(native, receiver, args, Reason::Unsupported, host);
                    self.stack.push(failure);
                    let signal = self.symbol("signal");
                    return self.ordinary_send(signal, 0, host);
                }
                let id = self.actors.len() as u32;
                let nil = self.nil();
                let applied = {
                    let mut ctx = NativeContext {
                        heap: &mut self.heap,
                        roles: &self.roles,
                        host,
                        clock: &mut self.clock,
                        space: Space::Actor(id),
                    };
                    natives::apply_mixin(mixin, object, nil, &mut ctx)
                };
                let class = match applied {
                    Outcome::Answer(class) => class,
                    Outcome::Fail(reason) => {
                        let failure = self.new_failure(native, receiver, args, reason, host);
                        self.stack.push(failure);
                        let signal = self.symbol("signal");
                        return self.ordinary_send(signal, 0, host);
                    }
                    _ => unreachable!("applyMixin answers or fails"),
                };
                let message_loop = self.heap.clone_graph(template, Space::Actor(id));
                self.actors.push(Actor {
                    message_loop,
                    mailbox: VecDeque::new(),
                    wakeup: 0,
                    poked: false,
                });
                let far_class = self.roles.get(Role::FarReferenceClass);
                let r = self.heap.allocate(
                    far_class,
                    Space::Actor(self.current as u32),
                    Body::FarRef {
                        actor: id,
                        target: class,
                    },
                );
                self.heap.add_flags(r, VALUE);
                self.stack.push(r);
                Ok(None)
            }
            Outcome::NewActor => {
                // A new actor runs a clone of the platform template.
                let template = self.roles.get(Role::PlatformTemplate);
                if template == self.nil() {
                    let failure =
                        self.new_failure(native, receiver, args, Reason::Unsupported, host);
                    self.stack.push(failure);
                    let signal = self.symbol("signal");
                    return self.ordinary_send(signal, 0, host);
                }
                let id = self.actors.len();
                let message_loop = self.heap.clone_graph(template, Space::Actor(id as u32));
                self.actors.push(Actor {
                    message_loop,
                    mailbox: VecDeque::new(),
                    wakeup: 0,
                    poked: false,
                });
                let class = self.roles.get(Role::FarReferenceClass);
                let nil = self.nil();
                let handle = self.heap.allocate(
                    class,
                    Space::Actor(self.current as u32),
                    Body::FarRef {
                        actor: id as u32,
                        target: nil,
                    },
                );
                self.heap.add_flags(handle, VALUE);
                self.stack.push(handle);
                Ok(None)
            }
            Outcome::Post {
                packet,
                far_reference,
            } => {
                let Some((actor, _)) = self.heap.far_ref(far_reference) else {
                    unreachable!("checked by the native")
                };
                let to = actor as usize;
                if to >= self.actors.len() {
                    return Err(VmError::Malformed("a far reference to no actor"));
                }
                let elements = self.heap.array_elements(packet).expect("checked").to_vec();
                let from = self.current;
                let translated: Vec<Value> = elements
                    .into_iter()
                    .map(|v| self.remote_representation(v, from, to))
                    .collect();
                let array_class = self.roles.get(Role::ArrayClass);
                let copy = self.heap.allocate(
                    array_class,
                    Space::Actor(to as u32),
                    Body::Array(translated),
                );
                self.actors[to].mailbox.push_back(copy);
                let nil = self.nil();
                self.stack.push(nil);
                Ok(None)
            }
            Outcome::CurrentMessageLoop => {
                let message_loop = self.actors[self.current].message_loop;
                self.stack.push(message_loop);
                Ok(None)
            }
            Outcome::HostCall {
                op,
                receiver: r,
                args: arguments,
                answer,
            } => {
                let mut host_args = Vec::with_capacity(arguments.len());
                for (v, index) in arguments {
                    match self.marshal_out(v, index) {
                        Ok(h) => host_args.push(h),
                        Err(reason) => {
                            return self.native_failure(native, receiver, args, reason, host);
                        }
                    }
                }
                // The call may run callbacks, which may collect: what it
                // was given stays reachable, and is read back afterwards
                // from where the collector keeps it up to date.
                let mark = self.in_flight.len();
                self.in_flight.push(receiver);
                self.in_flight.extend(args.iter().copied());
                self.in_flight.extend(answer);
                let result = host.host_operation(op, r, &host_args, self);
                let mut held = self.in_flight.split_off(mark).into_iter();
                let receiver = held.next().expect("pushed");
                let args: Vec<Value> = held.by_ref().take(args.len()).collect();
                let answer = answer.and(held.next());
                match result {
                    Ok(v) => {
                        let v = match answer {
                            Some(a) => a,
                            None => self.marshal_in(v, Space::Actor(self.current as u32)),
                        };
                        self.stack.push(v);
                        Ok(None)
                    }
                    Err(e) => {
                        let reason = match e {
                            HostError::Unsupported => Reason::Unsupported,
                            HostError::Dead => Reason::Dead,
                            HostError::Raised(message) => Reason::Host(self.new_string(&message)),
                        };
                        self.native_failure(native, receiver, args, reason, host)
                    }
                }
            }
            Outcome::Settle {
                record,
                state,
                value,
            } => {
                let settled = self.settle(record, state, value);
                let answer = self
                    .roles
                    .get(if settled { Role::True } else { Role::False });
                self.stack.push(answer);
                Ok(None)
            }
            Outcome::PromiseSend { record, message } => {
                let elements = self.heap.array_elements(message).expect("checked").to_vec();
                let current = self.current;
                let mut entry = Vec::with_capacity(elements.len() + 1);
                entry.push(Value::small_integer(current as i64).expect("small"));
                for v in elements {
                    let n = self.neutral(v);
                    entry.push(n);
                }
                let array_class = self.roles.get(Role::ArrayClass);
                let entry = self.heap.allocate(
                    array_class,
                    Space::Actor(current as u32),
                    Body::Array(entry),
                );
                let last = natives::last_promise(&self.heap, record);
                let Some(p) = self.heap.promise(last) else {
                    unreachable!("a chain of promise records ends in one")
                };
                let (state, value) = (p.state(), p.value());
                if state == PromiseRecord::PENDING {
                    let array_class = self.roles.get(Role::ArrayClass);
                    self.heap.push_promise_queue(last, &[entry], array_class);
                } else {
                    self.deliver(entry, state, value);
                }
                let nil = self.nil();
                self.stack.push(nil);
                Ok(None)
            }
            Outcome::AddWaiter { record, waiter } => {
                let last = natives::last_promise(&self.heap, record);
                let current = self.current as u32;
                let class = self.roles.get(Role::FarReferenceClass);
                let far = self.heap.allocate(
                    class,
                    Space::Actor(current),
                    Body::FarRef {
                        actor: current,
                        target: waiter,
                    },
                );
                self.heap.add_flags(far, VALUE);
                let Some(p) = self.heap.promise(last) else {
                    unreachable!("a chain of promise records ends in one")
                };
                let (state, value) = (p.state(), p.value());
                if state == PromiseRecord::PENDING {
                    let array_class = self.roles.get(Role::ArrayClass);
                    self.heap.push_promise_waiter(last, far, array_class);
                } else {
                    self.notify(far, state, value);
                }
                let nil = self.nil();
                self.stack.push(nil);
                Ok(None)
            }
            Outcome::FinishTurn(wakeup) => {
                // The turn's frames leave the stack; the event loop takes
                // over. If something holds an activation of the turn (a
                // debugger's broken thread, from the handler of last resort),
                // the frames become a stack image of detached activations,
                // as psoup's heap activations outlive their turn (decided
                // 2026-11-18: the actor carries on; M6 design section 9).
                // Otherwise they die.
                if self.frames.iter().any(|f| f.activation.is_some()) {
                    self.detach_all_frames();
                } else {
                    let frames = core::mem::take(&mut self.frames);
                    for f in &frames {
                        self.retire(f);
                    }
                }
                self.stack.clear();
                self.finished_turn = Some(wakeup);
                Ok(None)
            }
            Outcome::ContinueAt { activation, value } => {
                match self.continue_at(activation, value) {
                    Ok(()) => Ok(None),
                    Err(reason) => self.native_failure(native, receiver, args, reason, host),
                }
            }
            Outcome::ResumeActivation(top) => match self.resume_activation(top) {
                Ok(()) => Ok(None),
                Err(reason) => self.native_failure(native, receiver, args, reason, host),
            },
            Outcome::RunNative {
                method,
                receiver: r,
                arguments,
            } => match self.run_native_for_simulator(method, r, arguments, host) {
                Ok(v) => {
                    self.stack.push(v);
                    Ok(None)
                }
                Err(reason) => self.native_failure(native, receiver, args, reason, host),
            },
            Outcome::SaveImage(name) => {
                self.save_pending = Some(name);
                self.checkpoint_pending = true;
                self.safepoint_at = 0;
                self.stack.push(receiver);
                Ok(None)
            }
            Outcome::CheckpointNow => {
                self.checkpoint_pending = true;
                self.safepoint_at = 0;
                let nil = self.nil();
                self.stack.push(nil);
                Ok(None)
            }
            Outcome::CheckpointPolicy(n) => {
                self.set_checkpoint_policy(n);
                self.stack.push(receiver);
                Ok(None)
            }
            Outcome::ProgramVersion => {
                let v = Value::small_integer(self.program_version as i64).expect("small");
                self.stack.push(v);
                Ok(None)
            }
            Outcome::Commit(change_set) => match self.commit(change_set) {
                Ok(()) => {
                    let v = Value::small_integer(self.program_version as i64).expect("small");
                    self.stack.push(v);
                    Ok(None)
                }
                Err(index) => {
                    self.native_failure(native, receiver, args, Reason::WrongKind(index), host)
                }
            },
            Outcome::ClassQuery { target, by_mixin } => {
                let found: Vec<Value> = self
                    .reachable_classes(Some(target))
                    .into_iter()
                    .filter(|&v| {
                        self.heap.behavior(v).is_some_and(|b| {
                            if by_mixin {
                                b.mixin() == target
                            } else {
                                b.superclass() == target
                            }
                        })
                    })
                    .collect();
                let array_class = self.roles.get(Role::ArrayClass);
                let answer = self.heap.allocate(
                    array_class,
                    Space::Actor(self.current as u32),
                    Body::Array(found),
                );
                self.stack.push(answer);
                Ok(None)
            }
            Outcome::AllClasses => {
                let found = self.reachable_classes(None);
                let array_class = self.roles.get(Role::ArrayClass);
                let answer = self.heap.allocate(
                    array_class,
                    Space::Actor(self.current as u32),
                    Body::Array(found),
                );
                self.stack.push(answer);
                Ok(None)
            }
            Outcome::AllInstances(class) => {
                // Only the instances the roots strongly reach, in the
                // canonical order (Eastasia design, section 3.3): the
                // order a walk from the roots reaches them, which the
                // object graph determines, whatever the VM. No collection:
                // the answer does not depend on what a collector has
                // cleared.
                let instances: Vec<Value> = self
                    .heap
                    .canonical_order(&self.roots(), true)
                    .into_iter()
                    .filter(|&v| self.heap.class(v) == Some(class))
                    .collect();
                let array_class = self.roles.get(Role::ArrayClass);
                let answer = self.heap.allocate(
                    array_class,
                    Space::Actor(self.current as u32),
                    Body::Array(instances),
                );
                self.stack.push(answer);
                Ok(None)
            }
            Outcome::Reclassify(object, class) => match self.reclassify(object, class) {
                Ok(now) => {
                    self.stack.push(now);
                    Ok(None)
                }
                Err(index) => {
                    self.native_failure(native, receiver, args, Reason::WrongKind(index), host)
                }
            },
            Outcome::Collect => {
                // A safepoint, and a clearing point: the receiver is back
                // on the stack first.
                self.stack.push(receiver);
                self.clearing_point(true, host);
                Ok(None)
            }
            Outcome::Snapshot => match self.snapshot_writer {
                Some(write) => {
                    let (heap, roles) = self.snapshot_heap();
                    let bytes = write(&heap, &roles, None);
                    let class = self.roles.get(Role::ByteArrayClass);
                    let v = self.heap.allocate(
                        class,
                        Space::Actor(self.current as u32),
                        Body::Bytes(bytes),
                    );
                    self.stack.push(v);
                    Ok(None)
                }
                None => {
                    let failure =
                        self.new_failure(native, receiver, args, Reason::Unsupported, host);
                    self.stack.push(failure);
                    let signal = self.symbol("signal");
                    self.ordinary_send(signal, 0, host)
                }
            },
            Outcome::GenesisImage {
                root,
                pairs,
                keep_sources,
            } => match self.snapshot_writer {
                Some(write) => {
                    let (heap, roles) = self.genesis_heap(root, &pairs, keep_sources);
                    let bytes = write(&heap, &roles, None);
                    let class = self.roles.get(Role::ByteArrayClass);
                    let v = self.heap.allocate(
                        class,
                        Space::Actor(self.current as u32),
                        Body::Bytes(bytes),
                    );
                    self.stack.push(v);
                    Ok(None)
                }
                None => {
                    let failure =
                        self.new_failure(native, receiver, args, Reason::Unsupported, host);
                    self.stack.push(failure);
                    let signal = self.symbol("signal");
                    self.ordinary_send(signal, 0, host)
                }
            },
            Outcome::SetRole { role, value } => {
                self.roles.set(role, value);
                self.stack.push(receiver);
                Ok(None)
            }
            Outcome::Perform {
                receiver,
                selector,
                args,
            } => {
                let count = args.len();
                self.stack.push(receiver);
                self.stack.extend(args);
                self.ordinary_send(selector, count, host)
            }
            Outcome::RunMethod {
                method,
                receiver: target,
                args: arguments,
            } => {
                // Its super and lexical sends look for its mixin's
                // application in the receiver's class chain: there must be
                // one.
                let mixin = self
                    .heap
                    .method(method)
                    .ok_or_else(|| VmError::Malformed("method expected"))?
                    .mixin();
                let class = self.class_of(target);
                if self.find_application_of(mixin, class).is_err() {
                    return self.native_failure(native, receiver, args, Reason::WrongKind(2), host);
                }
                let count = arguments.len();
                self.stack.push(target);
                self.stack.extend(arguments);
                self.activate(method, count, host)
            }
            Outcome::ActivateClosure { closure, args } => {
                self.stack.push(closure);
                let n = args.len();
                self.stack.extend(args);
                self.activate_closure(closure, n)?;
                Ok(None)
            }
        }
    }

    /// Pushes a frame running `closure`, which is on the stack below its `n`
    /// arguments. Its method and receiver are its defining activation's; its
    /// copied values become its first locals.
    fn activate_closure(&mut self, closure: Value, n: usize) -> Result<(), VmError> {
        if self.frames.len() >= MAX_FRAMES {
            return Err(self.stack_exhausted());
        }
        let c = self
            .heap
            .closure(closure)
            .ok_or_else(|| VmError::Malformed("closure expected"))?;
        let defining = self
            .heap
            .activation(c.defining())
            .ok_or_else(|| VmError::Malformed("activation expected"))?;
        let (method, receiver) = (defining.method(), defining.receiver());
        let (code, literals, mixin) = {
            let m = self
                .heap
                .method(method)
                .ok_or_else(|| VmError::Malformed("method expected"))?;
            (m.bytecode().len(), m.literals(), m.mixin())
        };
        if c.initial_ip() as usize >= code {
            return Err(VmError::Malformed("closure body outside its method"));
        }
        let base = self.stack.len() - 1 - n;
        let lp = self.stack.len();
        self.stack.extend(c.copied().iter().copied());
        let ip = c.initial_ip() as usize;
        let serial = self.take_serial();
        // A closure's body is its method's code: running it makes the
        // method hot.
        let site_code = self.heap.method(method).map_or(0, |m| m.code_index() + 1);
        if let Some(entry) = self.heap.codes.get_mut(site_code.wrapping_sub(1) as usize) {
            entry.invocations = entry.invocations.saturating_add(1);
        }
        self.frames.push(Frame {
            serial,
            method,
            code: 0,
            site_code,
            literals,
            mixin,
            receiver,
            bp: base,
            arg_count: n,
            lp,
            ip,
            activation: OptValue::NONE,
            closure: Some(closure).into(),
        });
        Ok(())
    }

    /// The activation handle of frame `index`, created on first request.
    fn ensure_activation(&mut self, index: usize) -> Value {
        if let Some(a) = self.frames[index].activation.get() {
            return a;
        }
        let f = self.frames[index];
        let nil = self.nil();
        let class = self.roles.get(Role::ActivationClass);
        let a = self.heap.allocate_live_activation(
            class,
            Space::Actor(self.current as u32),
            f.serial,
            f.method,
            f.receiver,
            f.closure.unwrap_or(nil),
        );
        self.frames[index].activation = Some(a).into();
        a
    }

    /// The index of the live frame an activation handle names.
    fn frame_index(&self, activation: Value) -> Option<usize> {
        let serial = self.heap.activation(activation)?.frame()?;
        self.frames.iter().rposition(|f| f.serial == serial)
    }

    /// The stack range a frame's temps and operands occupy: after its
    /// message receiver, up to the next frame's receiver (or the top).
    fn frame_extent(&self, index: usize) -> core::ops::Range<usize> {
        let start = self.frames[index].bp + 1;
        let end = match self.frames.get(index + 1) {
            Some(above) => above.bp,
            None => self.stack.len(),
        };
        start..end
    }

    /// An activation native (genesis plan, section 2). The current frame is
    /// the one that sent the message; the native's receiver and arguments
    /// are already off the stack.
    fn frame_native(&mut self, native: Native, receiver: Value, args: &[Value]) -> Outcome {
        let nil = self.nil();
        if native == Native::CurrentActivation {
            let top = self.frames.len() - 1;
            return Outcome::Answer(self.ensure_activation(top));
        }
        let Some((method, record_receiver, closure, detached)) =
            self.heap.activation(receiver).map(|a| {
                (
                    a.method(),
                    a.receiver(),
                    a.closure(),
                    a.detached().is_some(),
                )
            })
        else {
            return Outcome::Fail(Reason::WrongKind(0));
        };
        match native {
            Native::ActivationMethod => return Outcome::Answer(method),
            Native::ActivationReceiver => return Outcome::Answer(record_receiver),
            Native::ActivationClosure => return Outcome::Answer(closure),
            _ => {}
        }
        if detached {
            return self.detached_native(native, receiver, args);
        }
        let Some(k) = self.frame_index(receiver) else {
            // A dead activation: no sender, no bci, no temps.
            return match native {
                Native::ActivationSender | Native::ActivationBci => Outcome::Answer(nil),
                Native::ActivationSize => Outcome::Answer(Value::small_integer(0).expect("small")),
                _ => Outcome::Fail(Reason::Dead),
            };
        };
        let extent = self.frame_extent(k);
        let temp = |v: Value| -> Result<usize, Reason> {
            match v.as_small_integer() {
                Some(i) if i >= 1 && (i as u64) <= extent.len() as u64 => {
                    Ok(extent.start + i as usize - 1)
                }
                Some(_) => Err(Reason::OutOfRange(1)),
                None => Err(Reason::WrongKind(1)),
            }
        };
        match native {
            Native::ActivationSender => Outcome::Answer(if k == 0 {
                nil
            } else {
                self.ensure_activation(k - 1)
            }),
            Native::ActivationBci => {
                Outcome::Answer(Value::small_integer(self.frames[k].ip as i64 + 1).expect("small"))
            }
            Native::ActivationSize => {
                Outcome::Answer(Value::small_integer(extent.len() as i64).expect("small"))
            }
            Native::ActivationTempAt => match temp(args[0]) {
                Ok(slot) => Outcome::Answer(self.stack[slot]),
                Err(r) => Outcome::Fail(r),
            },
            Native::ActivationTempAtPut => match temp(args[0]) {
                Ok(slot) => {
                    self.stack[slot] = args[1];
                    Outcome::Answer(args[1])
                }
                Err(r) => Outcome::Fail(r),
            },
            Native::ActivationSetSender => match self.frame_index(args[0]) {
                Some(j) if j < k => {
                    self.cut_back(k, j);
                    Outcome::Answer(receiver)
                }
                _ => Outcome::Fail(Reason::WrongKind(1)),
            },
            _ => Outcome::Fail(Reason::Unsupported),
        }
    }

    /// An activation native on a detached activation (M6 design 4.4): its
    /// fields are the Simulator's to read and write.
    fn detached_native(&mut self, native: Native, receiver: Value, args: &[Value]) -> Outcome {
        let nil = self.nil();
        let is_activation = |vm: &Vm, v: Value| v == nil || vm.heap.activation(v).is_some();
        let arg_ok = match native {
            Native::ActivationSetSender => is_activation(self, args[0]),
            Native::ActivationBciPut => args[0] == nil || args[0].as_small_integer().is_some(),
            Native::ActivationSizePut => args[0]
                .as_small_integer()
                .is_some_and(|n| (0..1 << 16).contains(&n)),
            _ => true,
        };
        if !arg_ok {
            return Outcome::Fail(Reason::WrongKind(1));
        }
        let d = self
            .heap
            .activation(receiver)
            .and_then(|a| a.detached())
            .expect("checked by the caller");
        // A copy: the arms below write the activation (the Simulator's path).
        let (sender, bci, temps) = (d.sender(), d.bci(), d.temps().to_vec());
        let index = |v: Value, len: usize| -> Result<usize, Reason> {
            match v.as_small_integer() {
                Some(i) if i >= 1 && i as usize <= len => Ok(i as usize - 1),
                Some(_) => Err(Reason::OutOfRange(1)),
                None => Err(Reason::WrongKind(1)),
            }
        };
        match native {
            Native::ActivationSender => Outcome::Answer(sender),
            Native::ActivationBci => Outcome::Answer(bci),
            Native::ActivationSize => {
                Outcome::Answer(Value::small_integer(temps.len() as i64).expect("small"))
            }
            Native::ActivationTempAt => match index(args[0], temps.len()) {
                Ok(i) => Outcome::Answer(temps[i]),
                Err(r) => Outcome::Fail(r),
            },
            Native::ActivationTempAtPut => match index(args[0], temps.len()) {
                Ok(i) => {
                    self.heap.set_detached_temp(receiver, i, args[1]);
                    Outcome::Answer(args[1])
                }
                Err(r) => Outcome::Fail(r),
            },
            Native::ActivationSetSender => {
                self.heap.set_detached_sender(receiver, args[0]);
                Outcome::Answer(receiver)
            }
            Native::ActivationBciPut => {
                self.heap.set_detached_bci(receiver, args[0]);
                Outcome::Answer(receiver)
            }
            Native::ActivationSizePut => {
                let n = args[0].as_small_integer().expect("checked") as usize;
                let array_class = self.roles.get(Role::ArrayClass);
                self.heap
                    .resize_detached_temps(receiver, n, nil, array_class);
                Outcome::Answer(receiver)
            }
            Native::ActivationMethodPut => {
                self.heap.set_activation_field(receiver, 0, args[0]);
                Outcome::Answer(receiver)
            }
            Native::ActivationClosurePut => {
                self.heap.set_activation_field(receiver, 2, args[0]);
                Outcome::Answer(receiver)
            }
            Native::ActivationReceiverPut => {
                self.heap.set_activation_field(receiver, 1, args[0]);
                Outcome::Answer(receiver)
            }
            _ => Outcome::Fail(Reason::Unsupported),
        }
    }

    /// Stores `value` in slot `index` (absolute) of `receiver`: a regular
    /// object's slot, an ephemeron's key, value or finalizer, or an unfrozen
    /// method's or mixin's contract field. Answers whether there was one.
    fn store_slot(&mut self, receiver: Value, index: usize, value: Value) -> bool {
        let program = matches!(
            self.heap.format(receiver),
            Some(Format::Method | Format::Mixin)
        );
        let stored = self.store_slot_unflushed(receiver, index, value);
        if stored && program && self.program_knows(receiver) {
            self.program_changed(4);
        }
        stored
    }

    fn store_slot_unflushed(&mut self, receiver: Value, index: usize, value: Value) -> bool {
        if let Some(slots) = self.heap.regular_slots_mut(receiver) {
            return match slots.get_mut(index) {
                Some(slot) => {
                    *slot = value;
                    true
                }
                None => false,
            };
        }
        match self.heap.format(receiver) {
            // The kernel's Ephemeron declares key, value, finalizer.
            Some(Format::Ephemeron) => self.heap.set_ephemeron_field(receiver, index, value),
            // An unfrozen method or mixin built in Newspeak (M6
            // design 4.1): its setters write its contract fields, in
            // `vm slotOf:at:`'s order. A mixin's slot count follows
            // its slot names.
            Some(Format::Method) => self.heap.set_method_field(receiver, index, value),
            Some(Format::Mixin) => {
                let count = self.heap.array_elements(value).map_or(0, <[Value]>::len) as u32;
                self.heap.set_mixin_field(receiver, index, value, count)
            }
            _ => false,
        }
    }

    /// `vm continueAt: a with: v` (M6 design 4.4): the frames above the live
    /// activation `a` leave the stack without unwinding (the library has
    /// unwound), and `a`'s pending send answers `v`. Those frames are not
    /// dead: each becomes a detached activation with its state, the bottom
    /// one's sender `a`, as psoup's heap activations survive a jump, so that
    /// a debugger can still inspect, step or resume the thread they were.
    /// Fails unless `a` is live.
    fn continue_at(&mut self, activation: Value, value: Value) -> Result<(), Reason> {
        let k = self.frame_index(activation).ok_or(Reason::WrongKind(1))?;
        if k + 1 < self.frames.len() {
            self.detach_frames_above(k);
        }
        self.stack.push(value);
        Ok(())
    }

    /// Takes every frame off the stack, each becoming a detached activation
    /// (see [`Vm::detach_frames_above`]); the bottom one has no sender.
    fn detach_all_frames(&mut self) {
        if self.frames.is_empty() {
            return;
        }
        let nil = self.nil();
        self.detach_frames_from(0, nil);
    }

    /// Takes the frames above frame `k` off the stack, each becoming a
    /// detached activation (its handle made if it had none) with its temps
    /// and operands, its bci and its sender's handle.
    fn detach_frames_above(&mut self, k: usize) {
        let below = self.ensure_activation(k);
        self.detach_frames_from(k + 1, below);
    }

    /// Detaches frames `from` and up, the lowest one's sender `below`.
    fn detach_frames_from(&mut self, from: usize, below: Value) {
        for i in from..self.frames.len() {
            self.ensure_activation(i);
        }
        let popped = self.frames.split_off(from);
        let tops: Vec<usize> = popped
            .iter()
            .skip(1)
            .map(|f| f.bp)
            .chain(core::iter::once(self.stack.len()))
            .collect();
        let mut sender = below;
        for (f, top) in popped.iter().zip(tops) {
            let temps = self.stack[f.bp + 1..top].to_vec();
            let handle = f.activation.expect("made above");
            let bci = Value::small_integer(f.ip as i64 + 1).expect("small");
            let array_class = self.roles.get(Role::ArrayClass);
            self.heap
                .detach_activation(handle, sender, bci, temps, array_class);
            sender = handle;
        }
        self.stack.truncate(popped[0].bp);
    }

    /// `vm resumeActivation: top` (M6 design 4.4): the chain of detached
    /// activations from `top` down to the current frame becomes frames, the
    /// bottom one called from the current frame's pending send, and the run
    /// continues at `top`. Each handle keeps its identity and becomes live.
    /// Checked before anything changes; fails if the chain does not end at
    /// the current frame or an activation in it is not runnable.
    fn resume_activation(&mut self, top: Value) -> Result<(), Reason> {
        let current = self
            .frames
            .last()
            .and_then(|f| f.activation.get())
            .ok_or(Reason::WrongKind(1))?;
        let mut chain = Vec::new();
        let mut a = top;
        loop {
            let record = self.heap.activation(a).ok_or(Reason::WrongKind(1))?;
            let Some(d) = &record.detached() else {
                break;
            };
            if chain.len() > MAX_FRAMES {
                return Err(Reason::WrongKind(1));
            }
            let method = self
                .heap
                .method(record.method())
                .ok_or(Reason::WrongKind(1))?;
            let bci = d.bci().as_small_integer().ok_or(Reason::WrongKind(1))?;
            if bci < 1 || bci as usize > method.bytecode().len() {
                return Err(Reason::WrongKind(1));
            }
            let arity = match self.heap.closure(record.closure()) {
                Some(c) => c.num_args() as usize,
                None => method.header().arg_count as usize,
            };
            if d.temps().len() < arity {
                return Err(Reason::WrongKind(1));
            }
            chain.push(a);
            a = d.sender();
        }
        if a != current || chain.is_empty() {
            return Err(Reason::WrongKind(1));
        }
        if self.frames.len() + chain.len() > MAX_FRAMES {
            return Err(Reason::Exhausted(natives::Resource::Stack));
        }
        for &handle in chain.iter().rev() {
            let serial = self.take_serial();
            let (_, bci, temps) = self
                .heap
                .attach_activation(handle, serial)
                .expect("checked above");
            let record = self.heap.activation(handle).expect("checked above");
            let (method, receiver, closure) =
                (record.method(), record.receiver(), record.closure());
            let nil = self.nil();
            let closure = (closure != nil).then_some(closure);
            let arity = match closure.and_then(|c| self.heap.closure(c)) {
                Some(c) => c.num_args() as usize,
                None => {
                    self.heap
                        .method(method)
                        .expect("checked")
                        .header()
                        .arg_count as usize
                }
            };
            let bp = self.stack.len();
            self.stack.push(closure.unwrap_or(receiver));
            self.stack.extend(temps.iter().copied());
            let (literals, mixin) = {
                let m = self.heap.method(method).expect("checked");
                (m.literals(), m.mixin())
            };
            self.frames.push(Frame {
                serial,
                method,
                code: 0,
                site_code: self.heap.method(method).map_or(0, |m| m.code_index() + 1),
                literals,
                mixin,
                receiver,
                bp,
                arg_count: arity,
                lp: bp + 1 + arity,
                ip: bci.as_small_integer().expect("checked") as usize - 1,
                activation: Some(handle).into(),
                closure: closure.into(),
            });
        }
        Ok(())
    }

    /// `vm runNative:receiver:arguments:` (M6 design 4.4): runs a native or
    /// accessor method for the Simulator, which has no frame for it, and
    /// answers what it did: {0. result}, {1. the failure to signal}, {2.
    /// receiver. selector. arguments} or {3. closure. arguments}.
    fn run_native_for_simulator(
        &mut self,
        method: Value,
        receiver: Value,
        arguments: Value,
        host: &mut dyn Host,
    ) -> Result<Value, Reason> {
        let header = self
            .heap
            .method(method)
            .ok_or(Reason::WrongKind(1))?
            .header();
        let args = self
            .heap
            .array_elements(arguments)
            .ok_or(Reason::WrongKind(3))?
            .to_vec();
        if args.len() != header.arg_count as usize {
            return Err(Reason::WrongKind(3));
        }
        let small = |n: i64| Value::small_integer(n).expect("small");
        let parts: Vec<Value> = match header.kind {
            MethodKind::Ordinary => return Err(Reason::WrongKind(1)),
            MethodKind::ReturnSelf => alloc::vec![small(0), receiver],
            MethodKind::Getter => {
                let index = self
                    .slot_index(method, receiver, header.slot)
                    .map_err(|_| Reason::WrongKind(2))?;
                let value = match self.heap.regular_slots(receiver) {
                    Some(slots) => slots.get(index).copied(),
                    None => natives::readable_fields(&self.heap, receiver)
                        .and_then(|f| f.get(index).copied()),
                }
                .ok_or(Reason::WrongKind(2))?;
                alloc::vec![small(0), value]
            }
            MethodKind::Setter => {
                let index = self
                    .slot_index(method, receiver, header.slot)
                    .map_err(|_| Reason::WrongKind(2))?;
                let flags = self.heap.flags(receiver);
                if flags & FROZEN != 0 || (flags & VALUE != 0 && !self.is_value(args[0])) {
                    let failure = self.new_failure(
                        Native::SlotStore,
                        receiver,
                        args,
                        Reason::WrongKind(0),
                        host,
                    );
                    alloc::vec![small(1), failure]
                } else {
                    if !self.store_slot(receiver, index, args[0]) {
                        return Err(Reason::WrongKind(2));
                    }
                    alloc::vec![small(0), receiver]
                }
            }
            MethodKind::Native => {
                let native = Native::from_id(header.native).ok_or(Reason::WrongKind(1))?;
                if native == Native::MethodBytecodePut {
                    self.pin_code_of(receiver);
                }
                let outcome = {
                    let mut ctx = NativeContext {
                        heap: &mut self.heap,
                        roles: &self.roles,
                        host,
                        clock: &mut self.clock,
                        space: Space::Actor(self.current as u32),
                    };
                    natives::invoke(native, receiver, &args, &mut ctx)
                };
                if native == Native::MethodHeaderPut && self.program_knows(receiver) {
                    self.program_changed(2);
                }
                let outcome = match outcome {
                    Outcome::Frame(op) => self.frame_native(op, receiver, &args),
                    other => other,
                };
                match outcome {
                    Outcome::Answer(v) => alloc::vec![small(0), v],
                    Outcome::Fail(reason) => {
                        let failure = self.new_failure(native, receiver, args, reason, host);
                        alloc::vec![small(1), failure]
                    }
                    Outcome::TailSend {
                        receiver: r,
                        selector,
                        args: a,
                    } => {
                        let selector = self.symbol(selector);
                        let array_class = self.roles.get(Role::ArrayClass);
                        let a = self.heap.allocate(
                            array_class,
                            Space::Actor(self.current as u32),
                            Body::Array(a),
                        );
                        alloc::vec![small(2), r, selector, a]
                    }
                    Outcome::ActivateClosure { closure, args: a } => {
                        let array_class = self.roles.get(Role::ArrayClass);
                        let a = self.heap.allocate(
                            array_class,
                            Space::Actor(self.current as u32),
                            Body::Array(a),
                        );
                        alloc::vec![small(3), closure, a]
                    }
                    Outcome::ActivateReceiver => {
                        let array_class = self.roles.get(Role::ArrayClass);
                        let a = self.heap.allocate(
                            array_class,
                            Space::Actor(self.current as u32),
                            Body::Array(args.clone()),
                        );
                        alloc::vec![small(3), receiver, a]
                    }
                    // A native that changes the VM's own state (turns,
                    // actors, the heap, the program) is not simulated.
                    _ => {
                        let failure =
                            self.new_failure(native, receiver, args, Reason::Unsupported, host);
                        alloc::vec![small(1), failure]
                    }
                }
            }
        };
        let array_class = self.roles.get(Role::ArrayClass);
        Ok(self.heap.allocate(
            array_class,
            Space::Actor(self.current as u32),
            Body::Array(parts),
        ))
    }

    /// Makes frame `j` the sender of frame `k` (j < k): the frames in between
    /// are retired and their stack contents removed, so a return from `k`
    /// lands in `j`, which receives the answer where its pending send's
    /// receiver was.
    fn cut_back(&mut self, k: usize, j: usize) {
        if j + 1 == k {
            return;
        }
        let from = self.frames[j + 1].bp;
        let to = self.frames[k].bp;
        let removed: Vec<Frame> = self.frames.drain(j + 1..k).collect();
        for f in &removed {
            self.retire(f);
        }
        self.stack.drain(from..to);
        let delta = to - from;
        for f in &mut self.frames[j + 1..] {
            f.bp -= delta;
            f.lp -= delta;
        }
    }

    /// The bytecode `f` runs: its method's, or the code pinned for it.
    #[inline]
    fn frame_code(&self, f: &Frame) -> &Rc<[u8]> {
        if f.code == 0 {
            self.heap
                .method(f.method)
                .map_or(&self.no_code, |m| m.bytecode())
        } else {
            &self.pinned_codes[f.code as usize - 1]
        }
    }

    /// The top frame's bytecode.
    #[inline]
    fn top_code(&self) -> &Rc<[u8]> {
        self.frame_code(self.frames.last().expect("a frame"))
    }

    /// Before `Method>>bytecode:` replaces `method`'s bytecode: every frame
    /// that runs it keeps the code it began with.
    fn pin_code_of(&mut self, method: Value) {
        let Some(code) = self.heap.method(method).map(|m| m.bytecode().clone()) else {
            return;
        };
        if !self
            .frames
            .iter()
            .any(|f| f.code == 0 && f.method == method)
        {
            return;
        }
        self.pinned_codes.push(code);
        let k = self.pinned_codes.len() as u32;
        for f in &mut self.frames {
            if f.code == 0 && f.method == method {
                f.code = k;
                // Its send sites are not the new code's.
                f.site_code = 0;
            }
        }
    }

    /// Marks the handle of a frame that has returned or been unwound as dead.
    fn retire(&mut self, frame: &Frame) {
        if let Some(a) = frame.activation.get() {
            self.heap.set_activation_frame(a, None);
        }
    }

    /// Starts the next turn: round robin, the first actor after the current
    /// one with a packet in its mailbox, which it delivers with
    /// `messageLoop dispatchPacket: packet`; failing that, the actor with the
    /// earliest timer, after waiting for it, with `messageLoop
    /// dispatchMessage: nil port: nil`. With neither, the run is over.
    fn next_turn(&mut self, host: &mut dyn Host) -> Result<Option<Completion>, VmError> {
        let n = self.actors.len();
        for k in 1..=n {
            let a = (self.current + k) % n;
            if let Some(packet) = self.actors[a].mailbox.pop_front() {
                self.current = a;
                let selector = self.symbol("dispatchPacket:");
                return self.dispatch_to_loop(selector, &[packet], host);
            }
        }
        // An actor a callback ran in while idle: its loop drains the sends
        // the callback queued.
        if let Some(a) = (0..n).find(|&a| self.actors[a].poked) {
            self.actors[a].poked = false;
            self.current = a;
            let nil = self.nil();
            return self.dispatch(nil, host);
        }
        let earliest = (0..n)
            .filter(|&a| self.actors[a].wakeup > 0)
            .min_by_key(|&a| (self.actors[a].wakeup, a));
        match earliest {
            Some(a) if !host.blocks() && self.clock.now(host) < self.actors[a].wakeup => Ok(Some(
                Completion::Waiting(self.clock.host(self.actors[a].wakeup)),
            )),
            Some(a) => {
                host.wait_until(self.clock.host(self.actors[a].wakeup));
                self.actors[a].wakeup = 0;
                self.current = a;
                let nil = self.nil();
                self.dispatch(nil, host)
            }
            None => Ok(Some(Completion::Returned(self.nil()))),
        }
    }

    /// Starts a turn: `messageLoop dispatchMessage: message port: nil`.
    fn dispatch(
        &mut self,
        message: Value,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let selector = self.roles.get(Role::DispatchMessageSelector);
        let nil = self.nil();
        self.dispatch_to_loop(selector, &[message, nil], host)
    }

    /// Sends the running actor's message loop `selector` with `args`,
    /// whatever the method's access (the loop's entry points are private).
    fn dispatch_to_loop(
        &mut self,
        selector: Value,
        args: &[Value],
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let receiver = self.actors[self.current].message_loop;
        let sel = self.selector_bytes(selector)?;
        let mut class = Some(self.class_of(receiver));
        while let Some(c) = class {
            if let Some(m) = self.method_at(c, &sel)? {
                self.stack.push(receiver);
                self.stack.extend(args.iter().copied());
                return self.activate(m, args.len(), host);
            }
            class = self.superclass(c)?;
        }
        Err(VmError::MissingUpcall("the message loop's entry point"))
    }

    /// The remote-representation rules (`actor-semantics.tex`, RR-Same to
    /// RR-Promise) for `v` going from actor `from` to actor `to`: a far
    /// reference into `to` becomes its target; any other far reference, any
    /// promise record and any value passes as itself; any other object
    /// becomes a new far reference into `from`, held by `to`.
    fn remote_representation(&mut self, v: Value, from: usize, to: usize) -> Value {
        match self.heap.format(v) {
            None => v,
            Some(Format::FarRef) => {
                let (actor, target) = self.heap.far_ref(v).expect("a far reference");
                if actor as usize == to { target } else { v }
            }
            Some(Format::Promise) => v,
            _ if from == to => v,
            Some(_) if self.is_value(v) => v,
            Some(_) => {
                let class = self.roles.get(Role::FarReferenceClass);
                let r = self.heap.allocate(
                    class,
                    Space::Actor(to as u32),
                    Body::FarRef {
                        actor: from as u32,
                        target: v,
                    },
                );
                self.heap.add_flags(r, VALUE);
                r
            }
        }
    }

    /// Settles promise record `record` (Π) from the running actor: with
    /// `value` (in its terms) as the resolution or the problem, or, for a
    /// resolution that is itself a promise record, by forwarding to it.
    /// Every waiter gets a packet. Answers false, changing nothing, if the
    /// record was not pending.
    fn settle(&mut self, record: Value, state: u8, value: Value) -> bool {
        let pending = self
            .heap
            .promise(record)
            .is_some_and(|p| p.state() == PromiseRecord::PENDING);
        if !pending {
            return false;
        }
        let mut value = self.neutral(value);
        let mut state = state;
        if state == PromiseRecord::FULFILLED && natives::is_promise(&self.heap, value) {
            if natives::last_promise(&self.heap, value) == record {
                state = PromiseRecord::BROKEN;
                value = self.new_string("Cyclic resolution");
            } else {
                state = PromiseRecord::FORWARDED;
            }
        }
        self.heap.set_promise(record, state, value);
        let nil = self.nil();
        let (waiters, queue) = self
            .heap
            .take_promise_lists(record, nil)
            .expect("checked above");
        if state == PromiseRecord::FORWARDED {
            // The queue moves to the end of the chain (or is delivered, if
            // that has settled).
            let last = natives::last_promise(&self.heap, value);
            let Some(q) = self.heap.promise(last) else {
                unreachable!("a chain of promise records ends in one")
            };
            let (s, v) = (q.state(), q.value());
            if s == PromiseRecord::PENDING {
                let array_class = self.roles.get(Role::ArrayClass);
                self.heap.push_promise_queue(last, &queue, array_class);
            } else {
                for entry in queue {
                    self.deliver(entry, s, v);
                }
            }
        } else {
            for entry in queue {
                self.deliver(entry, state, value);
            }
        }
        for w in waiters {
            self.notify(w, state, value);
        }
        true
    }

    /// `v` in no actor's terms: a non-value near object of the running actor
    /// becomes a far reference into it (RR-Near-Far); anything else is itself.
    fn neutral(&mut self, v: Value) -> Value {
        match self.heap.format(v) {
            Some(Format::FarRef | Format::Promise) | None => v,
            Some(_) if self.is_value(v) => v,
            Some(_) => {
                let current = self.current as u32;
                let class = self.roles.get(Role::FarReferenceClass);
                let r = self.heap.allocate(
                    class,
                    Space::Actor(current),
                    Body::FarRef {
                        actor: current,
                        target: v,
                    },
                );
                self.heap.add_flags(r, VALUE);
                r
            }
        }
    }

    /// Delivers a queued eventual send (`{sending actor. selector. result
    /// record. arguments...}`) to a promise record that has settled with
    /// `state` and `value` (Route-Fulfilled, Route-Broken): to a resolution
    /// that is a far reference, as a packet to its actor; to a value, as a
    /// packet to the sender's actor; to a broken promise, by breaking the
    /// result record with the same problem.
    fn deliver(&mut self, entry: Value, state: u8, value: Value) {
        let elements = self.heap.array_elements(entry).expect("an Array").to_vec();
        let sender = elements[0].as_small_integer().expect("an actor number") as u32;
        let result = elements[2];
        if state == PromiseRecord::BROKEN {
            if natives::is_promise(&self.heap, result) {
                self.settle(result, PromiseRecord::BROKEN, value);
            }
            return;
        }
        let to = match self.heap.far_ref(value) {
            Some((actor, _)) => actor,
            None => sender,
        };
        let mut packet = Vec::with_capacity(elements.len());
        packet.push(value);
        packet.extend_from_slice(&elements[1..]);
        let packet: Vec<Value> = packet
            .into_iter()
            .map(|v| natives::localize(&self.heap, v, to))
            .collect();
        let array_class = self.roles.get(Role::ArrayClass);
        let copy = self
            .heap
            .allocate(array_class, Space::Actor(to), Body::Array(packet));
        self.actors[to as usize].mailbox.push_back(copy);
    }

    /// Posts to the library promise that far reference `waiter` reaches
    /// `resolveRemotely: value` (fulfilled, or forwarded to the record
    /// `value`) or `breakRemotely: value`.
    fn notify(&mut self, waiter: Value, state: u8, value: Value) {
        let Some((to, _)) = self.heap.far_ref(waiter) else {
            unreachable!("waiters are far references")
        };
        let selector = if state == PromiseRecord::BROKEN {
            self.symbol("breakRemotely:")
        } else {
            self.symbol("resolveRemotely:")
        };
        let nil = self.nil();
        let packet: Vec<Value> = [waiter, selector, nil, value]
            .into_iter()
            .map(|v| natives::localize(&self.heap, v, to))
            .collect();
        let array_class = self.roles.get(Role::ArrayClass);
        let copy = self
            .heap
            .allocate(array_class, Space::Actor(to), Body::Array(packet));
        self.actors[to as usize].mailbox.push_back(copy);
    }

    /// `vm commit:` (operation list, section 6; M6 design 4.3): validates
    /// the change set, then, all or nothing, reshapes the instances its
    /// layout maps name, forwards each old object's identity to its new one,
    /// freezes the new program objects and what they reach of the program,
    /// and bumps the program version. Running frames keep their methods.
    /// Fails with the index of the malformed part (1 the pairs, 2 a layout
    /// map) before changing anything.
    fn commit(&mut self, change_set: Value) -> Result<(), u32> {
        let parts = self
            .heap
            .array_elements(change_set)
            .filter(|p| p.len() == 3)
            .map(<[Value]>::to_vec)
            .ok_or(1u32)?;
        let olds = self.heap.array_elements(parts[0]).ok_or(1u32)?.to_vec();
        let news = self.heap.array_elements(parts[1]).ok_or(1u32)?.to_vec();
        if olds.len() != news.len() || olds.iter().any(|o| o.as_reference().is_none()) {
            return Err(1);
        }
        let maps = self.heap.array_elements(parts[2]).ok_or(2u32)?.to_vec();
        let mut layouts = Vec::with_capacity(maps.len());
        for m in maps {
            let entry = self
                .heap
                .array_elements(m)
                .filter(|e| e.len() == 3)
                .map(<[Value]>::to_vec)
                .ok_or(2u32)?;
            let remap: Vec<usize> = self
                .heap
                .array_elements(entry[2])
                .ok_or(2u32)?
                .iter()
                .map(|v| v.as_small_integer().filter(|&i| i >= 0).map(|i| i as usize))
                .collect::<Option<Vec<usize>>>()
                .ok_or(2u32)?;
            layouts.push((entry[0], entry[1], remap));
        }
        // Reshape instances: identity, flags and actor are kept. An instance
        // whose size changes moves (the arena does not grow objects in
        // place); references to it are forwarded below with the rest.
        let nil = self.nil();
        let mut moved: Vec<(u64, Value)> = Vec::new();
        for (old_class, new_class, remap) in &layouts {
            let instances: Vec<Value> = self
                .heap
                .objects()
                .filter(|&v| {
                    self.heap.class(v) == Some(*old_class)
                        && self.heap.format(v) == Some(Format::Regular)
                })
                .collect();
            for v in instances {
                let old = self.heap.regular_slots(v).expect("filtered");
                let slots: Vec<Value> = remap
                    .iter()
                    .map(|&i| {
                        if i == 0 {
                            nil
                        } else {
                            old.get(i - 1).copied().unwrap_or(nil)
                        }
                    })
                    .collect();
                let now = self.heap.reshape(v, *new_class, slots);
                if now != v {
                    moved.push((v.as_reference().expect("an object"), now));
                }
            }
        }
        // Each new object takes its old one's identity hash, as psoup's
        // become copies it: identity-keyed tables (a Map keyed by a mixin)
        // hold the old object at its hash, and after forwarding they hold
        // the new one, which must hash the same. It takes the old sequence
        // number; the old object, unreachable once forwarded, keeps the new
        // one. A new object named twice takes the first old one's.
        let mut renumbered: BTreeSet<u64> = BTreeSet::new();
        for (o, n) in olds.iter().zip(news.iter()) {
            let Some(r) = n.as_reference() else { continue };
            if o != n && renumbered.insert(r) {
                self.heap.exchange_hashes(*o, *n);
            }
        }
        // Forward identities, in the heap and in every root the VM holds.
        let mut map: BTreeMap<u64, Value> = olds
            .iter()
            .zip(news.iter())
            .filter(|(o, n)| o != n)
            .map(|(o, n)| (o.as_reference().expect("checked"), *n))
            .collect();
        map.extend(moved);
        // What the change makes wrong, read before anything is forwarded.
        let touched = self.heap.lineages_touched(&map.keys().copied().collect());
        // The lineages the compiler assumes of every method: if one of
        // them is touched, everything goes.
        let small = self.roles.get(Role::SmallIntegerClass);
        let float = self.roles.get(Role::FloatClass);
        let basic = [
            self.heap.class_lineage(small),
            self.heap.class_lineage(float),
        ];
        if !map.is_empty() {
            self.forward_everywhere(&map);
        }
        // Freeze the new program: each new method, mixin and class, and the
        // methods and method arrays its mixins hold.
        let mut pending: Vec<Value> = news;
        let mut seen = alloc::collections::BTreeSet::new();
        while let Some(v) = pending.pop() {
            if !seen.insert(v.as_reference()) {
                continue;
            }
            let Some(format) = self.heap.format(v) else {
                continue;
            };
            if self.heap.flags(v) & FROZEN != 0 {
                continue;
            }
            match format {
                Format::Method => {
                    let literals = self.heap.method(v).expect("a method").literals();
                    self.heap.add_flags(v, FROZEN);
                    pending.push(literals);
                }
                Format::Mixin => {
                    let m = self.heap.mixin(v).expect("a mixin");
                    let (methods, class_mixin) = (m.methods(), m.class_mixin());
                    self.heap.add_flags(v, FROZEN);
                    pending.push(methods);
                    pending.push(class_mixin);
                }
                Format::Class | Format::Metaclass => {
                    let mixin = self.heap.behavior(v).expect("a class").mixin();
                    self.heap.add_flags(v, FROZEN);
                    pending.push(mixin);
                }
                // A mixin's methods, a method's literals: followed, not
                // frozen, so that only program objects are.
                Format::Array => {
                    let e = self.heap.fields(v).expect("an array").to_vec();
                    pending.extend(e);
                }
                _ => {}
            }
        }
        self.program_version += 1;
        if basic.iter().any(|b| touched.binary_search(b).is_ok()) {
            self.program_changed(0);
        } else {
            self.lineages_changed(&touched);
        }
        Ok(())
    }

    /// The classes the roots strongly reach (Eastasia design, section
    /// 3.3), with `extra` as one more root, in the order they were made
    /// (each was numbered then): found by a walk, with no collection, so
    /// that the answer does not depend on what a collector has cleared.
    /// Classes only, as psoup's weak sets hold: every metaclass's
    /// superclass is Class, which is not a subclass relation.
    fn reachable_classes(&self, extra: Option<Value>) -> Vec<Value> {
        let mut roots = self.roots();
        roots.extend(extra);
        let mut found: Vec<Value> = self
            .heap
            .canonical_order(&roots, true)
            .into_iter()
            .filter(|&v| self.heap.format(v) == Some(Format::Class))
            .collect();
        found.sort_by_key(|&v| self.heap.creation_number(v));
        found
    }

    /// Forwards each object `map` names (by reference) to its value, in the
    /// heap and in every root the VM holds (`commit:`'s forwarding pass;
    /// also `reclassify:as:` when the object moved).
    fn forward_everywhere(&mut self, map: &BTreeMap<u64, Value>) {
        let forward = |v: Value| match v.as_reference() {
            Some(i) => map.get(&i).copied().unwrap_or(v),
            None => v,
        };
        self.heap.forward_identities(&forward);
        // References were rewritten across the heap, old objects
        // included, without the barrier.
        self.heap.require_full_collection();
        for v in &mut self.stack {
            *v = forward(*v);
        }
        for f in &mut self.frames {
            f.receiver = forward(f.receiver);
            f.closure = f.closure.map(forward);
            f.literals = forward(f.literals);
            f.mixin = forward(f.mixin);
        }
        let pairs: Vec<(Role, Value)> = self.roles.pairs().collect();
        for (role, v) in pairs {
            self.roles.set(role, forward(v));
        }
        for a in &mut self.actors {
            a.message_loop = forward(a.message_loop);
            for p in a.mailbox.iter_mut() {
                *p = forward(*p);
            }
        }
        for e in &mut self.expats {
            e.0 = forward(e.0);
        }
        self.rebuild_expat_index();
        for v in self.symbols.values_mut() {
            *v = forward(*v);
        }
        // A callback may commit while its host call is under way.
        for v in &mut self.in_flight {
            *v = forward(*v);
        }
    }

    /// `vm reclassify: object as: class`, a one-command commit of the
    /// formal semantics' `changeObjectClass` (`reflection-semantics.tex`,
    /// eq. `class-object-heap-effects`; operation list, sections 4 and 6),
    /// as Eurasia's VM does it: sets `object`'s class to `class`, then
    /// reconciles its layout (eq. `reconcile-object-layout`): a slot is
    /// identified by its mixin application and its index there, so the
    /// slots of every application both chains share keep their values, and
    /// the new class's other slots start as nil. The nested-class caches
    /// are slots of their application, so they are kept or dropped with it
    /// (`reconcileNestedCaches`). Answers where `object` is now: a reshape
    /// that changes its size moves it, and every reference to it is
    /// forwarded. Fails, before changing anything, with 1 if `object` is
    /// not an ordinary object (a Regular one that is not frozen, a value or
    /// shared, nor of a class the VM gives a meaning to), or 2 if `class`
    /// is not a class whose instances are ordinary objects, or if a running
    /// activation on `object` would no longer have its current class on
    /// `object`'s class chain (eq. `live-activation-record-validity`).
    ///
    /// What was learned and compiled goes whole: code running on the
    /// object was compiled for its old layout.
    fn reclassify(&mut self, object: Value, class: Value) -> Result<Value, u32> {
        let kernel = [
            Role::AlienClass,
            Role::FarReferenceClass,
            Role::ExpatClass,
            Role::MediumIntegerClass,
        ];
        let kernel_class = |vm: &Self, c: Value| kernel.iter().any(|&r| vm.roles.get(r) == c);
        let old_class = self.class_of(object);
        if self.heap.format(object) != Some(Format::Regular)
            || self.heap.flags(object) & (FROZEN | VALUE | SHARED) != 0
            || kernel_class(self, old_class)
        {
            return Err(1);
        }
        if self.heap.format(class) != Some(Format::Class)
            || self.heap.flags(class) & VALUE_CLASS != 0
            || kernel_class(self, class)
            || natives::basic_new_regular(&self.heap, &self.roles, class).is_none()
        {
            return Err(2);
        }
        // Each application in a chain, from the top, with its first slot's
        // index and its slot count.
        let chain = |vm: &Self, c: Value| -> Result<Vec<(Value, usize, usize)>, VmError> {
            let mut applications = Vec::new();
            let mut k = Some(c);
            while let Some(a) = k {
                if applications.len() > MAX_FRAMES {
                    return Err(VmError::Malformed("cyclic superclass chain"));
                }
                let b = vm
                    .heap
                    .behavior(a)
                    .ok_or(VmError::Malformed("class expected"))?;
                let n = vm
                    .heap
                    .mixin(b.mixin())
                    .ok_or(VmError::Malformed("mixin expected"))?
                    .slot_count() as usize;
                applications.push((a, 0, n));
                k = vm.superclass(a)?;
            }
            applications.reverse();
            let mut first = 0;
            for e in &mut applications {
                e.1 = first;
                first += e.2;
            }
            Ok(applications)
        };
        let old = chain(self, old_class).map_err(|_| 1u32)?;
        let new = chain(self, class).map_err(|_| 2u32)?;
        // A running activation on the object keeps its current class (the
        // application of its method's mixin), which must stay on the chain.
        for f in &self.frames {
            if f.receiver != object {
                continue;
            }
            if let Ok(current) = self.find_application_of(f.mixin, old_class)
                && !new.iter().any(|&(a, _, _)| a == current)
            {
                return Err(2);
            }
        }
        let nil = self.nil();
        let slots: Vec<Value> = {
            let before = self.heap.regular_slots(object).expect("checked");
            new.iter()
                .flat_map(|&(a, _, n)| {
                    let kept = old
                        .iter()
                        .find(|&&(b, _, _)| b == a)
                        .map(|&(_, first, _)| first);
                    (0..n).map(move |j| match kept {
                        Some(first) => before.get(first + j).copied().unwrap_or(nil),
                        None => nil,
                    })
                })
                .collect()
        };
        let now = self.heap.reshape(object, class, slots);
        if now != object {
            let map = BTreeMap::from([(object.as_reference().expect("an object"), now)]);
            self.forward_everywhere(&map);
        }
        self.program_version += 1;
        // The object moved or changed class: what a site noted is void.
        self.moves = self.moves.wrapping_add(1);
        self.program_changed(0);
        Ok(now)
    }

    /// Rule Native-Fail: allocates the failure exception and sends it
    /// #signal; its answer is the send's answer.
    fn native_failure(
        &mut self,
        native: Native,
        receiver: Value,
        args: Vec<Value>,
        reason: Reason,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let failure = self.new_failure(native, receiver, args, reason, host);
        self.stack.push(failure);
        let signal = self.symbol("signal");
        self.ordinary_send(signal, 0, host)
    }

    /// `v` as it crosses to the host (operation list, section 10): nil,
    /// Booleans, Integers within 2^53, Floats and Strings by value,
    /// ByteArrays as copies of their bytes, Aliens as their references,
    /// closures as new expats owned by the running actor; anything else
    /// fails with `#wrongKind: index`.
    fn marshal_out(&mut self, v: Value, index: u32) -> Result<HostValue, Reason> {
        if v == self.nil() {
            return Ok(HostValue::Null);
        }
        if v == self.roles.get(Role::True) {
            return Ok(HostValue::Bool(true));
        }
        if v == self.roles.get(Role::False) {
            return Ok(HostValue::Bool(false));
        }
        if let Some(n) = v.as_small_integer() {
            // Beyond 2^53 exactly, as an Integer (Eastasia's FFI design,
            // section 4): a host that takes none refuses it.
            if n.abs() > natives::HOST_EXACT {
                return Ok(HostValue::Integer(n));
            }
            return Ok(HostValue::Number(n as f64));
        }
        if let Some(r) = natives::alien_reference_in(&self.heap, &self.roles, v) {
            return Ok(if r == 0 {
                HostValue::Undefined
            } else {
                HostValue::Ref(r)
            });
        }
        match self.heap.format(v) {
            Some(Format::Float) => Ok(HostValue::Number(self.heap.float(v).expect("a float"))),
            Some(Format::Bytes) => Ok(HostValue::Bytes(
                self.heap.bytes(v).expect("bytes").to_vec(),
            )),
            Some(Format::String) => {
                match core::str::from_utf8(self.heap.bytes(v).expect("bytes")) {
                    Ok(s) => Ok(HostValue::String(String::from(s))),
                    Err(_) => Err(Reason::WrongKind(index)),
                }
            }
            Some(Format::Closure) => {
                let owner = self.current as u32;
                if let Some(&id) = self.expat_index.get(&(v.to_bits(), owner)) {
                    return Ok(HostValue::Expat(id));
                }
                let id = match self.free_expats.pop_first() {
                    Some(id) => {
                        self.expats[id as usize] = (v, owner);
                        id
                    }
                    None => {
                        self.expats.push((v, owner));
                        self.expats.len() as u32 - 1
                    }
                };
                self.expat_index.insert((v.to_bits(), owner), id);
                Ok(HostValue::Expat(id))
            }
            Some(Format::LargeInteger) => {
                let (negative, magnitude) = self.heap.large_integer(v).expect("a large integer");
                crate::bigint::BigInt::from_bytes(negative, magnitude)
                    .to_i64()
                    .map(HostValue::Integer)
                    .ok_or(Reason::OutOfRange(index))
            }
            _ => Err(Reason::WrongKind(index)),
        }
    }

    /// A host value as it arrives in Newspeak, allocated in `space`: `null`
    /// as nil, `undefined` and host objects as Aliens, integral numbers
    /// within 2^53 as Integers, bytes as a new ByteArray.
    fn marshal_in(&mut self, v: HostValue, space: Space) -> Value {
        let alien = |vm: &mut Vm, r: u32| {
            let class = vm.roles.get(Role::AlienClass);
            let reference = Value::small_integer(i64::from(r)).expect("small");
            vm.heap
                .allocate(class, space, Body::Regular(alloc::vec![reference]))
        };
        match v {
            HostValue::Undefined => alien(self, 0),
            HostValue::Null => self.nil(),
            HostValue::Bool(b) => self.roles.get(if b { Role::True } else { Role::False }),
            HostValue::Number(x) => {
                if libm::trunc(x) == x && x.abs() <= natives::HOST_EXACT as f64 {
                    Value::small_integer(x as i64).expect("small")
                } else {
                    let x = if x.is_nan() { f64::NAN } else { x };
                    let class = self.roles.get(Role::FloatClass);
                    self.heap.allocate(class, space, Body::Float(x))
                }
            }
            HostValue::Integer(n) => match Value::small_integer(n) {
                Some(v) => v,
                None => {
                    let (negative, magnitude) = crate::bigint::BigInt::from_i64(n).to_bytes();
                    let class = self.roles.get(Role::LargeIntegerClass);
                    self.heap.allocate(
                        class,
                        space,
                        Body::LargeInteger {
                            negative,
                            magnitude,
                        },
                    )
                }
            },
            HostValue::String(s) => {
                let class = self.roles.get(Role::StringClass);
                self.heap
                    .allocate(class, space, Body::String(s.as_bytes().to_vec()))
            }
            HostValue::Ref(r) => {
                if r > crate::host::HOST_GLOBAL {
                    self.host_references.insert(r);
                }
                alien(self, r)
            }
            HostValue::Expat(r) => alien(self, r),
            HostValue::Bytes(b) => {
                let class = self.roles.get(Role::ByteArrayClass);
                self.heap.allocate(class, space, Body::Bytes(b))
            }
        }
    }

    /// Runs `closure` with the Array `arguments` as a callback: above the
    /// boundary frame (the callback-dispatch method, role 28), whose
    /// `on: Exception do:` stops exceptions and through which a non-local
    /// return raises `cannotReturn:`; nothing else runs meanwhile. Answers
    /// the boundary's `{true. result}` or `{false. description}`.
    fn run_callback(
        &mut self,
        closure: Value,
        arguments: Value,
        host: &mut dyn Host,
    ) -> Result<(bool, Value), VmError> {
        let method = self.roles.get(Role::CallbackDispatchMethod);
        if method == self.nil() {
            return Err(VmError::MissingUpcall("the callback-dispatch method"));
        }
        let base = self.frames.len();
        self.stack.push(closure);
        self.stack.push(arguments);
        if self.activate(method, 1, host)?.is_some() {
            return Err(VmError::Malformed("a callback exited"));
        }
        // A callback runs as a turn does: the fast loop, and compiled code,
        // neither of which runs a frame under `base` (`frame_floor`). An
        // application whose turn sits in the host's event loop
        // (NSApplication run) does all its work in callbacks with that
        // turn's frames under them. Under a step limit it steps.
        let idle = base == 0 && self.step_limit.is_none();
        let was_idle = core::mem::replace(&mut self.callback_idle, idle);
        let floor = core::mem::replace(&mut self.frame_floor, base);
        let ran = self.run_callback_frames(base, idle, host);
        self.frame_floor = floor;
        self.callback_idle = was_idle;
        ran?;
        let answer = self
            .stack
            .pop()
            .ok_or_else(|| VmError::Malformed("empty stack"))?;
        let pair = self
            .heap
            .array_elements(answer)
            .filter(|e| e.len() == 2)
            .map(<[Value]>::to_vec)
            .ok_or_else(|| VmError::Malformed("the callback boundary answered no pair"))?;
        Ok((pair[0] == self.roles.get(Role::True), pair[1]))
    }

    /// Runs the frames above `base` (a callback's) to their end, as the
    /// event loop runs a turn, or by `step` under a step limit. `idle`: no
    /// frame is under them, so the host is polled for an interrupt, which
    /// then has no host call to unwind through.
    fn run_callback_frames(
        &mut self,
        base: usize,
        idle: bool,
        host: &mut dyn Host,
    ) -> Result<(), VmError> {
        while self.frames.len() > base {
            if self.step_limit.is_some() || self.step_callbacks {
                if self.gc_due() {
                    self.scheduled_collection(host);
                }
                if self.extra_due() {
                    self.extra_collection();
                }
                if let Step::Done(_) = self.step(host)? {
                    return Err(VmError::Malformed("a callback exited"));
                }
                continue;
            }
            // The event loop's checks (no checkpoint inside a callback).
            if self.heap.allocation_counter() >= self.safepoint_at {
                if self.gc_due() {
                    self.scheduled_collection(host);
                }
                if self.extra_due() {
                    self.extra_collection();
                }
                self.safepoint_at = self.next_safepoint();
            }
            self.interrupt_countdown -= 1;
            if self.interrupt_countdown == 0 {
                self.interrupt_countdown = INTERRUPT_INTERVAL;
                if idle && host.interrupted() {
                    return Err(VmError::Interrupted);
                }
            }
            // As in the event loop: compiled code for the top frame, while
            // the machine's stack has room under the compiled code and the
            // host call this callback came through.
            if self.jit_threshold != 0
                && self.jit_depth < MAX_JIT_DEPTH
                && (self.jit_depth == 0 || self.jit_regs.room != 0)
                && let Some((code, ip, depth)) = self.compiled_entry()
            {
                self.enter_compiled(code, ip, depth, host);
                match self.jit_stop.take() {
                    None => {}
                    Some(Ok(_)) => return Err(VmError::Malformed("a callback exited")),
                    Some(Err(e)) => return Err(e),
                }
                continue;
            }
            if let Step::Done(_) = self.run_simple(host, false)? {
                return Err(VmError::Malformed("a callback exited"));
            }
        }
        Ok(())
    }

    /// The next frame serial number.
    #[inline]
    fn take_serial(&mut self) -> u64 {
        let serial = self.next_serial;
        self.next_serial += 1;
        serial
    }

    /// Sends `selector` (a role) to the current frame's activation with
    /// `args`, as psoup does for #cannotReturn:, #aboutToReturn:through: and
    /// #nonBooleanReceiver:. Lookup ignores access, like DNU.
    fn upcall(
        &mut self,
        selector: Role,
        args: &[Value],
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let _ = host;
        let top = self.ensure_activation(self.frames.len() - 1);
        let sel = self.selector_bytes(self.roles.get(selector))?;
        let mut class = Some(self.class_of(top));
        let mut method = None;
        while let Some(c) = class {
            if let Some(m) = self.method_at(c, &sel)? {
                method = Some(m);
                break;
            }
            class = self.superclass(c)?;
        }
        let method = method.ok_or_else(|| VmError::MissingUpcall(selector.name()))?;
        self.stack.push(top);
        self.stack.extend(args.iter().copied());
        self.activate(method, args.len(), host)
    }

    /// The home method activation of a closure: its defining activation,
    /// followed outward through enclosing closures.
    fn home_of(&self, closure: Value) -> Result<Value, VmError> {
        let nil = self.nil();
        let mut home = self
            .heap
            .closure(closure)
            .ok_or_else(|| VmError::Malformed("closure expected"))?
            .defining();
        for _ in 0..MAX_FRAMES {
            let a = self
                .heap
                .activation(home)
                .ok_or_else(|| VmError::Malformed("activation expected"))?;
            if a.closure() == nil {
                return Ok(home);
            }
            home = self
                .heap
                .closure(a.closure())
                .ok_or_else(|| VmError::Malformed("closure expected"))?
                .defining();
        }
        Err(VmError::Malformed("closure chain too deep"))
    }

    /// `^result` inside a closure: return from the home method, following
    /// psoup's protocol. An intervening ensure: frame gets
    /// #aboutToReturn:through:; a dead home, or a simulation-root (role 27,
    /// or a method marked by `vm markSimulationRoot:`) or callback-dispatch
    /// frame in between, gets #cannotReturn:.
    fn non_local_return(
        &mut self,
        result: Value,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let closure = self.frames.last().expect("a frame").closure;
        let Some(closure) = closure.get() else {
            // In a method frame, ^ is a local return.
            self.local_return(result);
            return Ok(None);
        };
        let home = self.home_of(closure)?;
        let home_serial = self.heap.activation(home).and_then(|a| a.frame());
        let Some(home_serial) = home_serial else {
            return self.upcall(Role::CannotReturnSelector, &[result], host);
        };
        let ensure = self.roles.get(Role::EnsureMethod);
        let blockers = [
            self.roles.get(Role::SimulationRootMethod),
            self.roles.get(Role::CallbackDispatchMethod),
        ];
        let nil = self.nil();
        let top = self.frames.len() - 1;
        for i in (0..top).rev() {
            if self.frames[i].serial == home_serial {
                // In place: no new vector for the frames cut.
                for k in i..self.frames.len() {
                    if let Some(a) = self.frames[k].activation.get() {
                        self.heap.set_activation_frame(a, None);
                    }
                }
                let bp = self.frames[i].bp;
                self.frames.truncate(i);
                self.stack.truncate(bp);
                self.stack.push(result);
                return Ok(None);
            }
            let method = self.frames[i].method;
            if method == ensure && ensure != nil {
                let unwind = self.ensure_activation(i);
                return self.upcall(Role::AboutToReturnThroughSelector, &[result, unwind], host);
            }
            let marked = self.heap.flags(method) & crate::object::SIMULATION_ROOT != 0;
            if marked || blockers.iter().any(|&b| b == method && b != nil) {
                break;
            }
        }
        self.upcall(Role::CannotReturnSelector, &[result], host)
    }

    /// The failure object of `eq:native-failure-reification`: an instance of
    /// the failure class with slots native name, receiver, arguments, reason
    /// and reason argument. No user code runs.
    /// Whether `v` is a value (see [`NativeContext::is_value`]).
    fn is_value(&self, v: Value) -> bool {
        v == self.nil()
            || v == self.roles.get(Role::True)
            || v == self.roles.get(Role::False)
            || self.heap.is_value(v)
    }

    fn new_failure(
        &mut self,
        native: Native,
        receiver: Value,
        args: Vec<Value>,
        reason: Reason,
        host: &mut dyn Host,
    ) -> Value {
        let name = self.new_string(native.name());
        let array_class = self.roles.get(Role::ArrayClass);
        let arguments = self.heap.allocate(
            array_class,
            Space::Actor(self.current as u32),
            Body::Array(args),
        );
        let reason_name = self.new_string(reason.name());
        let reason_argument = {
            let mut ctx = NativeContext {
                heap: &mut self.heap,
                roles: &self.roles,
                host,
                clock: &mut self.clock,
                space: Space::Actor(self.current as u32),
            };
            reason.argument(&mut ctx)
        };
        // The five failure fields are the failure class's own last five
        // slots, after any its superclasses declare (it is normally an
        // Exception subclass).
        let class = self.roles.get(Role::FailureClass);
        let nil = self.nil();
        let total = self.instance_slot_count(class).unwrap_or(5).max(5);
        let mut slots = alloc::vec![nil; total];
        slots[total - 5..].copy_from_slice(&[
            name,
            receiver,
            arguments,
            reason_name,
            reason_argument,
        ]);
        self.heap.allocate(
            class,
            Space::Actor(self.current as u32),
            Body::Regular(slots),
        )
    }

    // ----- Execution -----

    fn invalid(&self) -> VmError {
        let f = self.frames.last().expect("a frame");
        VmError::InvalidBytecode {
            selector: self.method_selector(f.method),
            index: f.ip,
        }
    }

    /// The innermost 24 frames, then, if there are more, "..." and the
    /// outermost 8, still innermost first: each `Class>>selector`, the
    /// receiver's class, so that a recursion says which object recurses,
    /// and the outermost frames say where it began.
    fn stack_exhausted(&self) -> VmError {
        const INNER: usize = 24;
        const OUTER: usize = 8;
        let label = |f: &Frame| {
            alloc::format!(
                "{}>>{}",
                self.class_name_of(f.receiver),
                self.method_selector(f.method)
            )
        };
        let n = self.frames.len();
        let mut top: Vec<String> = self.frames.iter().rev().take(INNER).map(label).collect();
        if n > INNER + OUTER {
            top.push(String::from("..."));
        }
        let rest = n.saturating_sub(INNER).min(OUTER);
        top.extend(self.frames[..rest].iter().rev().map(label));
        VmError::StackExhausted(top)
    }

    /// The name of `value`'s class, or "?".
    fn class_name_of(&self, value: Value) -> String {
        let class = self.class_of(value);
        self.heap
            .behavior(class)
            .and_then(|b| self.heap.string_bytes(b.name()))
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_else(|| String::from("?"))
    }

    fn bad_slot_access(&self, method: Value, receiver: Value) -> VmError {
        VmError::BadSlotAccess {
            selector: self.method_selector(method),
            receiver_class: self.class_name_of(receiver),
        }
    }

    fn method_selector(&self, method: Value) -> String {
        self.heap
            .method(method)
            .and_then(|m| self.heap.string_bytes(m.selector()))
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_else(|| String::from("?"))
    }

    /// Literal `i` of the running frame's method.
    fn literal(&self, i: usize) -> Option<Value> {
        let f = self.frames.last()?;
        self.heap.array_elements(f.literals)?.get(i).copied()
    }

    fn local_return(&mut self, result: Value) -> Step {
        let frame = self.frames.pop().expect("a frame");
        self.retire(&frame);
        self.stack.truncate(frame.bp);
        self.stack.push(result);
        Step::Continue
    }

    fn pop(&mut self) -> Result<Value, VmError> {
        let lp = self.frames.last().expect("a frame").lp;
        if self.stack.len() <= lp {
            return Err(self.invalid());
        }
        Ok(self.stack.pop().expect("checked"))
    }

    fn top(&self) -> Result<Value, VmError> {
        let lp = self.frames.last().expect("a frame").lp;
        if self.stack.len() <= lp {
            return Err(self.invalid());
        }
        Ok(*self.stack.last().expect("checked"))
    }

    fn local_slot(&self, i: usize) -> Result<usize, VmError> {
        let f = self.frames.last().expect("a frame");
        let slot = f.lp + i;
        if slot >= self.stack.len() {
            return Err(self.invalid());
        }
        Ok(slot)
    }

    fn send_by_literal(
        &mut self,
        kind: SendKind,
        selector_index: usize,
        n: usize,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let receiver = self.frames.last().expect("a frame").receiver;
        let selector = self.literal(selector_index).ok_or_else(|| self.invalid())?;
        self.sending_at = self.stepping_at;
        let available = self.stack.len() - self.frames.last().expect("a frame").lp;
        let needed = if kind == SendKind::Ordinary { n + 1 } else { n };
        if available < needed {
            return Err(self.invalid());
        }
        if kind == SendKind::Ordinary {
            return self.ordinary_send(selector, n, host);
        }
        let mixin = self.frames.last().expect("a frame").mixin;
        let rule = match kind {
            SendKind::SelfSend => Rule::SelfSend,
            SendKind::Super => Rule::Super,
            _ => Rule::ImplicitReceiver,
        };
        self.send(rule, selector, n, receiver, mixin, host)
    }

    fn outer_send(
        &mut self,
        selector_index: usize,
        n: usize,
        depth: usize,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let receiver = self.frames.last().expect("a frame").receiver;
        let selector = self.literal(selector_index).ok_or_else(|| self.invalid())?;
        let mixin = self.frames.last().expect("a frame").mixin;
        self.sending_at = self.stepping_at;
        self.send(Rule::Outer(depth), selector, n, receiver, mixin, host)
    }

    fn enclosing_object(&self, depth: usize) -> Result<Value, VmError> {
        let f = self.frames.last().expect("a frame");
        let mut receiver = f.receiver;
        let mut mixin = f.mixin;
        for _ in 0..depth {
            let application = self.find_application_of(mixin, self.class_of(receiver))?;
            receiver = self
                .heap
                .behavior(application)
                .expect("class")
                .enclosing_object();
            mixin = self
                .heap
                .mixin(mixin)
                .ok_or_else(|| VmError::Malformed("mixin expected"))?
                .enclosing_mixin();
        }
        Ok(receiver)
    }

    /// A conditional branch. A non-Boolean sends #nonBooleanReceiver: to the
    /// current activation, as psoup does; its answer stays on the stack and
    /// the branch is not taken (the kernel's handler normally raises).
    fn branch_if(
        &mut self,
        condition: bool,
        forward: usize,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        let v = self.pop()?;
        let taken = if v == self.roles.get(Role::True) {
            condition
        } else if v == self.roles.get(Role::False) {
            !condition
        } else {
            return self.upcall(Role::NonBooleanReceiverSelector, &[v], host);
        };
        if taken {
            self.frames.last_mut().expect("a frame").ip += forward;
        }
        Ok(None)
    }

    /// Runs instructions of the current frame, from its instruction, with
    /// the instruction pointer and the code in locals: the simple ones
    /// (pushes, stores, branches, SmallInteger arithmetic) here, and the
    /// first other one by [`Vm::step`], after writing the instruction
    /// pointer back. Anything out of the ordinary in a simple one (an index
    /// out of range, a non-Boolean condition) also goes to `step`, which
    /// does what it always did, errors included.
    ///
    /// The event loop's checks before an instruction still hold for each:
    /// no simple instruction allocates, so no collection or checkpoint can
    /// come due between two of them, and the interrupt countdown is counted
    /// down for every instruction, returning to the event loop before the
    /// one at which it polls the host.
    #[inline(always)]
    fn run_simple(&mut self, host: &mut dyn Host, once: bool) -> Result<Step, VmError> {
        // With `once`, exactly one instruction (the compiler's helper).
        // The event loop has done its checks for the first instruction.
        let mut first = true;
        loop {
            let (code, mut ip, bp, lp, arg_count, receiver, mixin, site_code) = {
                let f = self.frames.last().expect("a frame");
                (
                    self.frame_code(f).clone(),
                    f.ip,
                    f.bp,
                    f.lp,
                    f.arg_count,
                    f.receiver,
                    f.mixin,
                    f.site_code,
                )
            };
            let (nil, t, fl) = (
                self.nil(),
                self.roles.get(Role::True),
                self.roles.get(Role::False),
            );
            let code_len = code.len();
            let exit = loop {
                if !first {
                    // The event loop's countdown for this instruction; at the
                    // one that polls, let the event loop run it.
                    if once || self.interrupt_countdown == 1 {
                        break Exit::Polls;
                    }
                    self.interrupt_countdown -= 1;
                }
                first = false;
                let len = self.stack.len();
                if ip >= code_len {
                    break Exit::Step;
                }
                let opcode = code[ip];
                let ilen = instruction_length(opcode);
                if ip + ilen > code_len {
                    break Exit::Step;
                }
                let next = ip + ilen;
                let b1 = if ilen > 1 { code[ip + 1] } else { 0 };
                let b2 = if ilen > 2 { code[ip + 2] } else { 0 };
                let wide = u16::from_le_bytes([b1, b2]) as usize;
                match opcode {
                    0..=15 => match next.checked_sub((opcode & 15) as usize) {
                        Some(target) => {
                            self.count_back_edge(site_code);
                            ip = target;
                        }
                        None => break Exit::Step,
                    },
                    16..=31 => ip = next + (opcode & 15) as usize,
                    op::BRANCH_BACK => match next.checked_sub(wide) {
                        Some(target) => {
                            self.count_back_edge(site_code);
                            ip = target;
                        }
                        None => break Exit::Step,
                    },
                    op::BRANCH => ip = next + wide,
                    32..=63 | op::BRANCH_IF_TRUE | op::BRANCH_IF_FALSE => {
                        if len <= lp {
                            break Exit::Step;
                        }
                        let v = self.stack[len - 1];
                        let condition = matches!(opcode, 32..=47 | op::BRANCH_IF_TRUE);
                        let taken = if v == t {
                            condition
                        } else if v == fl {
                            !condition
                        } else {
                            break Exit::Step;
                        };
                        self.stack.pop();
                        let forward = if opcode < 64 {
                            (opcode & 15) as usize
                        } else {
                            wide
                        };
                        ip = if taken { next + forward } else { next };
                    }
                    112..=119 | op::PUSH_PARAMETER => {
                        let p = if opcode == op::PUSH_PARAMETER {
                            b1 as usize
                        } else {
                            (opcode & 7) as usize
                        };
                        if p == 0 || p > arg_count || bp + 1 + (arg_count - p) >= len {
                            break Exit::Step;
                        }
                        self.stack.push(self.stack[bp + 1 + (arg_count - p)]);
                        ip = next;
                    }
                    120..=127 | op::PUSH_LOCAL => {
                        let i = if opcode == op::PUSH_LOCAL {
                            b1 as usize
                        } else {
                            (opcode & 7) as usize
                        };
                        if lp + i >= len {
                            break Exit::Step;
                        }
                        self.stack.push(self.stack[lp + i]);
                        ip = next;
                    }
                    128..=135 | op::POP_INTO_LOCAL => {
                        let i = if opcode == op::POP_INTO_LOCAL {
                            b1 as usize
                        } else {
                            (opcode & 7) as usize
                        };
                        // `step` checks the slot before popping; a slot at the
                        // top is left to it as well.
                        if lp + i + 1 >= len || len <= lp {
                            break Exit::Step;
                        }
                        let v = self.stack[len - 1];
                        self.stack.pop();
                        self.stack[lp + i] = v;
                        ip = next;
                    }
                    136..=143 | op::STORE_INTO_LOCAL => {
                        let i = if opcode == op::STORE_INTO_LOCAL {
                            b1 as usize
                        } else {
                            (opcode & 7) as usize
                        };
                        if lp + i >= len || len <= lp {
                            break Exit::Step;
                        }
                        self.stack[lp + i] = self.stack[len - 1];
                        ip = next;
                    }
                    144..=151 | op::PUSH_LITERAL => {
                        let i = if opcode == op::PUSH_LITERAL {
                            wide
                        } else {
                            (opcode & 7) as usize
                        };
                        let Some(v) = self.literal(i) else {
                            break Exit::Step;
                        };
                        self.stack.push(v);
                        ip = next;
                    }
                    op::PUSH_NIL => {
                        self.stack.push(nil);
                        ip = next;
                    }
                    op::PUSH_FALSE => {
                        self.stack.push(fl);
                        ip = next;
                    }
                    op::PUSH_TRUE => {
                        self.stack.push(t);
                        ip = next;
                    }
                    op::PUSH_SELF => {
                        self.stack.push(receiver);
                        ip = next;
                    }
                    op::PUSH_MIXIN => {
                        self.stack.push(mixin);
                        ip = next;
                    }
                    op::POP => {
                        if len <= lp {
                            break Exit::Step;
                        }
                        self.stack.pop();
                        ip = next;
                    }
                    op::DUP => {
                        if len <= lp {
                            break Exit::Step;
                        }
                        self.stack.push(self.stack[len - 1]);
                        ip = next;
                    }
                    160..=163 => {
                        self.stack
                            .push(Value::small_integer(i64::from(opcode) - 161).expect("small"));
                        ip = next;
                    }
                    op::PUSH_INTEGER => {
                        let n = i16::from_le_bytes([b1, b2]);
                        self.stack
                            .push(Value::small_integer(n.into()).expect("small"));
                        ip = next;
                    }
                    // A send whose cached method is an accessor with a known
                    // slot: the slot is read or written here, without the
                    // send path (EURASIA_PERFORMANCE_2026-11-19.md section
                    // 12). Anything else, a miss included, goes to `step`.
                    64..=111
                    | 176..=207
                    | op::ORDINARY_SEND
                    | op::SELF_SEND
                    | op::IMPLICIT_RECEIVER_SEND => {
                        // SmallInteger arithmetic and comparisons first.
                        if (176..=189).contains(&opcode)
                            && len >= lp + 2
                            && let (Some(a), Some(b)) = (
                                self.stack[len - 2].as_small_integer(),
                                self.stack[len - 1].as_small_integer(),
                            )
                            && let Some(v) = self.small_integer_op((opcode - 176) as usize, a, b)
                        {
                            self.stack.pop();
                            self.stack[len - 2] = v;
                            ip = next;
                            continue;
                        }
                        if self.heap.lineages_stale() {
                            break Exit::Step;
                        }
                        // The site's own cases first; then the lookup cache.
                        let (e, n, ordinary) = match self.site_hit(site_code, ip, len, lp, receiver)
                        {
                            Some(found) => found,
                            None => {
                                let short = |kind: Rule| {
                                    (
                                        kind,
                                        Some((opcode & 7) as usize),
                                        ((opcode >> 3) & 1) as usize,
                                    )
                                };
                                let (rule, index, n) = match opcode {
                                    64..=79 => short(Rule::Ordinary),
                                    80..=95 => short(Rule::SelfSend),
                                    96..=111 => short(Rule::ImplicitReceiver),
                                    176..=207 => (Rule::Ordinary, None, 0),
                                    _ => {
                                        let rule = match opcode {
                                            op::ORDINARY_SEND => Rule::Ordinary,
                                            op::SELF_SEND => Rule::SelfSend,
                                            _ => Rule::ImplicitReceiver,
                                        };
                                        (
                                            rule,
                                            Some(b1 as usize | ((b2 as usize & 0x0f) << 8)),
                                            (b2 >> 4) as usize,
                                        )
                                    }
                                };
                                // A common send's selector and arity are in the table.
                                let (selector, n) = match index {
                                    Some(i) => match self.literal(i) {
                                        Some(sel) => (sel, n),
                                        None => break Exit::Step,
                                    },
                                    None => {
                                        let k = (opcode - 176) as usize;
                                        let table = self.roles.get(Role::CommonSelectors);
                                        match self.heap.array_elements(table).and_then(|e| {
                                            Some((
                                                *e.get(2 * k)?,
                                                e.get(2 * k + 1)?.as_small_integer()?,
                                            ))
                                        }) {
                                            Some((sel, arity)) if arity >= 0 => {
                                                (sel, arity as usize)
                                            }
                                            _ => break Exit::Step,
                                        }
                                    }
                                };
                                let ordinary = rule == Rule::Ordinary;
                                if len < lp + n + usize::from(ordinary) {
                                    break Exit::Step;
                                }
                                let (key, key_mixin) = if ordinary {
                                    (self.stack[len - 1 - n], nil)
                                } else {
                                    (receiver, mixin)
                                };
                                let Some(e) = self.cached(rule, selector, key, key_mixin) else {
                                    break Exit::Step;
                                };
                                if e.dnu {
                                    break Exit::Step;
                                }
                                let target = self.lookup_cache[e.index as usize]
                                    .as_ref()
                                    .expect("an entry")
                                    .target;
                                let lineage = self.lineage_key(key);
                                self.record_site(
                                    site_code, ip, ordinary, n, lineage, &target, false,
                                );
                                (e, n, ordinary)
                            }
                        };
                        let (slot, object) = (e.slot, e.object);
                        match (e.header.kind, n, slot) {
                            (MethodKind::Getter, 0, Some(slot)) => {
                                let Some(&v) =
                                    self.heap.regular_slots(object).and_then(|s| s.get(slot))
                                else {
                                    break Exit::Step;
                                };
                                if ordinary {
                                    self.stack[len - 1] = v;
                                } else {
                                    self.stack.push(v);
                                }
                            }
                            (MethodKind::Setter, 1, Some(slot)) => {
                                // A frozen object or a value: `step`, which refuses
                                // or checks the value.
                                if self.heap.flags(object) & (FROZEN | VALUE) != 0 {
                                    break Exit::Step;
                                }
                                let value = self.stack[len - 1];
                                let Some(s) = self
                                    .heap
                                    .regular_slots_mut(object)
                                    .and_then(|s| s.get_mut(slot))
                                else {
                                    break Exit::Step;
                                };
                                *s = value;
                                // The answer is the receiver.
                                if ordinary {
                                    self.stack.pop();
                                } else {
                                    self.stack[len - 1] = object;
                                }
                            }
                            // Any other method the cache found: the send, from here
                            // (what `step` would do, without looking it up again).
                            _ => {
                                self.frames.last_mut().expect("a frame").ip = next;
                                if !e.present {
                                    self.insert_receiver(object, n);
                                }
                                break Exit::Sent(
                                    self.activate_with(e.method, e.header, n, host, e.slot)?,
                                );
                            }
                        }
                        ip = next;
                    }
                    _ => break Exit::Step,
                }
            };
            match exit {
                Exit::Polls => {
                    self.frames.last_mut().expect("a frame").ip = ip;
                    return Ok(Step::Continue);
                }
                // Any other instruction, by `step`.
                Exit::Step => {
                    self.frames.last_mut().expect("a frame").ip = ip;
                    if let Step::Done(done) = self.step(host)? {
                        return Ok(Step::Done(done));
                    }
                }
                Exit::Sent(Some(done)) => return Ok(Step::Done(done)),
                Exit::Sent(None) => {}
            }
            if once {
                return Ok(Step::Continue);
            }
            // The event loop's checks for the next instruction: back to it
            // when it has something to do (no frame left, a collection or
            // checkpoint that can be due, the countdown's poll); otherwise
            // count the instruction down here and go on.
            if self.frames.len() <= self.frame_floor
                || self.heap.allocation_counter() >= self.safepoint_at
                || self.interrupt_countdown == 1
            {
                return Ok(Step::Continue);
            }
            self.interrupt_countdown -= 1;
            first = true;
        }
    }

    #[inline(always)]
    fn step(&mut self, host: &mut dyn Host) -> Result<Step, VmError> {
        let (ip, bytes) = {
            let f = self.frames.last().expect("a frame");
            let (code, ip) = (self.frame_code(f), f.ip);
            let Some(&first) = code.get(ip) else {
                return Err(self.invalid());
            };
            let len = instruction_length(first);
            if ip + len > code.len() {
                return Err(self.invalid());
            }
            let mut b = [0u8; 4];
            b[..len].copy_from_slice(&code[ip..ip + len]);
            (ip, b)
        };
        let opcode = bytes[0];
        let next = ip + instruction_length(opcode);
        self.frames.last_mut().expect("a frame").ip = next;
        (self.stepping_at, self.sending_at) = (Some(ip as u32), None);
        let wide = || u16::from_le_bytes([bytes[1], bytes[2]]) as usize;
        let ext_selector = || bytes[1] as usize | ((bytes[2] as usize & 0x0f) << 8);
        let ext_args = || (bytes[2] >> 4) as usize;
        let sent = match opcode {
            0..=15 => {
                let target = next
                    .checked_sub((opcode & 15) as usize)
                    .ok_or_else(|| self.invalid())?;
                self.frames.last_mut().expect("a frame").ip = target;
                None
            }
            16..=31 => {
                self.frames.last_mut().expect("a frame").ip += (opcode & 15) as usize;
                None
            }
            32..=47 => self.branch_if(true, (opcode & 15) as usize, host)?,
            48..=63 => self.branch_if(false, (opcode & 15) as usize, host)?,
            64..=111 => {
                let kind = match opcode {
                    64..=79 => SendKind::Ordinary,
                    80..=95 => SendKind::SelfSend,
                    _ => SendKind::ImplicitReceiver,
                };
                self.send_by_literal(
                    kind,
                    (opcode & 7) as usize,
                    ((opcode >> 3) & 1) as usize,
                    host,
                )?
            }
            112..=119 => {
                let p = (opcode & 7) as usize;
                self.push_parameter(p)?;
                None
            }
            120..=127 => {
                let slot = self.local_slot((opcode & 7) as usize)?;
                self.stack.push(self.stack[slot]);
                None
            }
            128..=135 => {
                let slot = self.local_slot((opcode & 7) as usize)?;
                let v = self.pop()?;
                self.stack[slot] = v;
                None
            }
            136..=143 => {
                let slot = self.local_slot((opcode & 7) as usize)?;
                self.stack[slot] = self.top()?;
                None
            }
            144..=151 => {
                let v = self
                    .literal((opcode & 7) as usize)
                    .ok_or_else(|| self.invalid())?;
                self.stack.push(v);
                None
            }
            op::PUSH_NIL => {
                self.stack.push(self.nil());
                None
            }
            op::PUSH_FALSE => {
                self.stack.push(self.roles.get(Role::False));
                None
            }
            op::PUSH_TRUE => {
                self.stack.push(self.roles.get(Role::True));
                None
            }
            op::PUSH_SELF => {
                let r = self.frames.last().expect("a frame").receiver;
                self.stack.push(r);
                None
            }
            op::PUSH_MIXIN => {
                let mixin = self.frames.last().expect("a frame").mixin;
                self.stack.push(mixin);
                None
            }
            op::POP => {
                self.pop()?;
                None
            }
            op::DUP => {
                let v = self.top()?;
                self.stack.push(v);
                None
            }
            160..=163 => {
                self.stack
                    .push(Value::small_integer(i64::from(opcode) - 161).expect("small"));
                None
            }
            op::RETURN_NIL => return Ok(self.local_return(self.nil())),
            op::RETURN_FALSE => return Ok(self.local_return(self.roles.get(Role::False))),
            op::RETURN_TRUE => return Ok(self.local_return(self.roles.get(Role::True))),
            op::RETURN_SELF => {
                let r = self.frames.last().expect("a frame").receiver;
                return Ok(self.local_return(r));
            }
            op::RETURN_TOP => {
                let v = self.pop()?;
                return Ok(self.local_return(v));
            }
            171..=175 => {
                let result = match opcode {
                    171 => self.nil(),
                    172 => self.roles.get(Role::False),
                    173 => self.roles.get(Role::True),
                    174 => self.frames.last().expect("a frame").receiver,
                    _ => self.pop()?,
                };
                self.non_local_return(result, host)?
            }
            176..=207 if let Some(v) = self.small_integer_fast_path((opcode - 176) as usize) => {
                let len = self.stack.len();
                self.stack.truncate(len - 2);
                self.stack.push(v);
                None
            }
            176..=207 => self.common_send((opcode - 176) as usize, host)?,
            op::PUSH_NEW_ARRAY => {
                let nil = self.nil();
                let class = self.roles.get(Role::ArrayClass);
                let a = self.heap.allocate_array_of(
                    class,
                    Space::Actor(self.current as u32),
                    false,
                    bytes[1] as usize,
                    nil,
                );
                self.stack.push(a);
                None
            }
            op::PUSH_NEW_ARRAY_WITH_ELEMENTS => {
                let n = bytes[1] as usize;
                if self.stack.len() - self.frames.last().expect("a frame").lp < n {
                    return Err(self.invalid());
                }
                let elements = self.stack.split_off(self.stack.len() - n);
                let class = self.roles.get(Role::ArrayClass);
                let a = self.heap.allocate(
                    class,
                    Space::Actor(self.current as u32),
                    Body::Array(elements),
                );
                self.stack.push(a);
                None
            }
            op::PUSH_PARAMETER => {
                self.push_parameter(bytes[1] as usize)?;
                None
            }
            op::PUSH_LOCAL => {
                let slot = self.local_slot(bytes[1] as usize)?;
                self.stack.push(self.stack[slot]);
                None
            }
            op::POP_INTO_LOCAL => {
                let slot = self.local_slot(bytes[1] as usize)?;
                let v = self.pop()?;
                self.stack[slot] = v;
                None
            }
            op::STORE_INTO_LOCAL => {
                let slot = self.local_slot(bytes[1] as usize)?;
                self.stack[slot] = self.top()?;
                None
            }
            op::PUSH_ENCLOSING_OBJECT => {
                let v = self.enclosing_object(bytes[1] as usize)?;
                self.stack.push(v);
                None
            }
            op::EVENTUAL_SEND => {
                // `r <-: sel args` is `messageLoop eventualSendTo: r
                // selector: sel arguments: {args}` (V5 spec, opcode 239).
                let index = bytes[1] as usize | (((bytes[2] & 15) as usize) << 8);
                let n = (bytes[2] >> 4) as usize;
                let selector = self.literal(index).ok_or_else(|| self.invalid())?;
                if self.stack.len() < self.frames.last().expect("a frame").lp + n + 1 {
                    return Err(self.invalid());
                }
                let args = self.stack.split_off(self.stack.len() - n);
                let receiver = self.pop()?;
                let array_class = self.roles.get(Role::ArrayClass);
                let array = self.heap.allocate(
                    array_class,
                    Space::Actor(self.current as u32),
                    Body::Array(args),
                );
                // The running actor's own loop.
                let message_loop = self
                    .actors
                    .get(self.current)
                    .map_or_else(|| self.roles.get(Role::MessageLoop), |a| a.message_loop);
                self.stack.extend([message_loop, receiver, selector, array]);
                let send = self.symbol("eventualSendTo:selector:arguments:");
                self.ordinary_send(send, 3, host)?
            }
            op::BRANCH_BACK => {
                let target = next.checked_sub(wide()).ok_or_else(|| self.invalid())?;
                self.frames.last_mut().expect("a frame").ip = target;
                None
            }
            op::BRANCH => {
                self.frames.last_mut().expect("a frame").ip += wide();
                None
            }
            op::BRANCH_IF_TRUE => self.branch_if(true, wide(), host)?,
            op::BRANCH_IF_FALSE => self.branch_if(false, wide(), host)?,
            op::PUSH_INDIRECT_LOCAL
            | op::POP_INTO_INDIRECT_LOCAL
            | op::STORE_INTO_INDIRECT_LOCAL => {
                let slot = self.local_slot(bytes[2] as usize)?;
                let vector = self.stack[slot];
                let index = bytes[1] as usize;
                let value = match opcode {
                    op::PUSH_INDIRECT_LOCAL => None,
                    op::POP_INTO_INDIRECT_LOCAL => Some(self.pop()?),
                    _ => Some(self.top()?),
                };
                let frozen = value.is_some() && self.heap.flags(vector) & FROZEN != 0;
                let ok = match self.heap.array_elements_mut(vector) {
                    Some(elements) if index < elements.len() => match value {
                        None => {
                            let v = elements[index];
                            self.stack.push(v);
                            true
                        }
                        Some(_) if frozen => false,
                        Some(v) => {
                            elements[index] = v;
                            true
                        }
                    },
                    _ => false,
                };
                if !ok {
                    return Err(self.invalid());
                }
                None
            }
            op::PUSH_LITERAL => {
                let v = self.literal(wide()).ok_or_else(|| self.invalid())?;
                self.stack.push(v);
                None
            }
            op::PUSH_INTEGER => {
                let n = i16::from_le_bytes([bytes[1], bytes[2]]);
                self.stack
                    .push(Value::small_integer(n.into()).expect("small"));
                None
            }
            op::ORDINARY_SEND => {
                self.send_by_literal(SendKind::Ordinary, ext_selector(), ext_args(), host)?
            }
            op::SELF_SEND => {
                self.send_by_literal(SendKind::SelfSend, ext_selector(), ext_args(), host)?
            }
            op::SUPER_SEND => {
                self.send_by_literal(SendKind::Super, ext_selector(), ext_args(), host)?
            }
            op::IMPLICIT_RECEIVER_SEND => {
                self.send_by_literal(SendKind::ImplicitReceiver, ext_selector(), ext_args(), host)?
            }
            op::OUTER_SEND => {
                self.outer_send(ext_selector(), ext_args(), bytes[3] as usize, host)?
            }
            op::PUSH_CLOSURE => {
                let copied_count = (bytes[1] >> 4) as usize;
                let num_args = u32::from(bytes[1] & 15);
                let length = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
                let code_len = self.top_code().len();
                if self.stack.len() - self.frames.last().expect("a frame").lp < copied_count
                    || next + length > code_len
                {
                    return Err(self.invalid());
                }
                let top = self.frames.len() - 1;
                let defining = self.ensure_activation(top);
                let class = self.roles.get(Role::ClosureClass);
                let from = self.stack.len() - copied_count;
                let closure = self.heap.allocate_closure(
                    class,
                    Space::Actor(self.current as u32),
                    defining,
                    next as u32,
                    num_args,
                    &self.stack[from..],
                );
                self.stack.truncate(from);
                self.stack.push(closure);
                self.frames.last_mut().expect("a frame").ip = next + length;
                None
            }
            _ => return Err(self.invalid()),
        };
        Ok(match sent {
            Some(done) => Step::Done(done),
            None => Step::Continue,
        })
    }

    /// A send of common selector `k` (SmallInteger fast paths first).
    fn common_send(
        &mut self,
        k: usize,
        host: &mut dyn Host,
    ) -> Result<Option<Completion>, VmError> {
        if let Some(v) = self.small_integer_fast_path(k) {
            let len = self.stack.len();
            self.stack.truncate(len - 2);
            self.stack.push(v);
            return Ok(None);
        }
        let table = self.roles.get(Role::CommonSelectors);
        let entries = self
            .heap
            .array_elements(table)
            .ok_or_else(|| VmError::Malformed("common selectors must be an Array"))?;
        let (Some(&selector), Some(&arity)) = (entries.get(2 * k), entries.get(2 * k + 1)) else {
            return Err(VmError::Malformed("common-selector table too short"));
        };
        let n = arity
            .as_small_integer()
            .and_then(|a| usize::try_from(a).ok())
            .ok_or_else(|| VmError::Malformed("common-selector arity"))?;
        if self.stack.len() - self.frames.last().expect("a frame").lp < n + 1 {
            return Err(self.invalid());
        }
        self.sending_at = self.stepping_at;
        self.ordinary_send(selector, n, host)
    }

    fn push_parameter(&mut self, p: usize) -> Result<(), VmError> {
        let f = self.frames.last().expect("a frame");
        if p == 0 || p > f.arg_count {
            return Err(self.invalid());
        }
        let v = self.stack[f.bp + 1 + (f.arg_count - p)];
        self.stack.push(v);
        Ok(())
    }
}

/// The owner of a released expat's tombstone (`vm releaseExpat:`): no
/// actor, so a call through it answers [`HostError::Dead`].
pub const RELEASED_EXPAT: u32 = u32::MAX;

/// The owner of a free expat slot, one the host dropped
/// ([`Host::dropped_expats`]): no actor, and its number is given out again.
pub const FREE_EXPAT: u32 = u32::MAX - 1;

impl Vm {
    /// Rebuilds [`Vm::expat_index`] and the free numbers from the table,
    /// after objects moved.
    fn rebuild_expat_index(&mut self) {
        self.free_expats = self
            .expats
            .iter()
            .enumerate()
            .filter(|&(_, &(_, owner))| owner == FREE_EXPAT)
            .map(|(i, _)| i as u32)
            .collect();
        self.expat_index = self
            .expats
            .iter()
            .enumerate()
            .filter(|&(_, &(_, owner))| owner < FREE_EXPAT)
            .map(|(i, &(v, owner))| ((v.to_bits(), owner), i as u32))
            .collect();
    }

    /// Frees the expats the host says it can no longer enter through
    /// ([`Host::dropped_expats`]; expat lifetime design, section 4): their
    /// objects are no longer kept alive, and their numbers are given out
    /// again. A released expat's tombstone is freed too. A number that
    /// names no expat, or a free one, is ignored.
    fn drop_expats(&mut self, dropped: &[u32]) {
        let nil = self.nil();
        for &id in dropped {
            let Some(&(object, owner)) = self.expats.get(id as usize) else {
                continue;
            };
            if owner == FREE_EXPAT {
                continue;
            }
            if owner != RELEASED_EXPAT {
                self.expat_index.remove(&(object.to_bits(), owner));
            }
            self.expats[id as usize] = (nil, FREE_EXPAT);
            self.free_expats.insert(id);
        }
    }

    /// The expats, for measuring: how many still name an object, and how
    /// many numbers were ever given out (tombstones included).
    pub fn expat_counts(&self) -> (usize, usize) {
        let live = self
            .expats
            .iter()
            .filter(|&&(_, owner)| owner < FREE_EXPAT)
            .count();
        (live, self.expats.len())
    }

    /// `vm releaseExpat: object`: makes the running actor's expat for
    /// `object` a tombstone, so that the host can no longer reach `object`
    /// through it and it no longer keeps `object` alive. Its number is not
    /// reused: the host may still hold code that names it, and a call
    /// through that must fail ([`HostError::Dead`]), not run another
    /// object (expat lifetime design, section 3.1). Answers whether there
    /// was such an expat.
    fn release_expat(&mut self, object: Value) -> bool {
        let Some(id) = self
            .expat_index
            .remove(&(object.to_bits(), self.current as u32))
        else {
            return false;
        };
        let nil = self.nil();
        self.expats[id as usize] = (nil, RELEASED_EXPAT);
        true
    }
}

impl HostCallbacks for Vm {
    /// A callback (design doc section 4). With a turn on the stack it is a
    /// sub-step of that turn, which only the expat's owning actor may run:
    /// from another actor's turn the call becomes a message to the owner and
    /// the host gets `undefined`. With no turn on the stack it starts a turn
    /// in the owning actor, whose message loop then drains the sends it
    /// queued.
    fn callback(
        &mut self,
        host: &mut dyn Host,
        expat: u32,
        args: &[HostValue],
    ) -> Result<HostValue, HostError> {
        let Some(&(closure, owner)) = self
            .expats
            .get(expat as usize)
            .filter(|&&(_, owner)| owner < FREE_EXPAT)
        else {
            return Err(HostError::Dead);
        };
        if self.callback_depth >= MAX_CALLBACK_NESTING {
            return Err(HostError::Raised(String::from(
                "callbacks nested too deeply (exhausted: nesting)",
            )));
        }
        let in_turn = !self.frames.is_empty();
        let space = Space::Actor(owner);
        let arity = self
            .heap
            .closure(closure)
            .map_or(0, |c| c.num_args() as usize);
        let mut values: Vec<Value> = args
            .iter()
            .take(arity)
            .map(|a| self.marshal_in(a.clone(), space))
            .collect();
        values.resize(arity, self.nil());
        let array_class = self.roles.get(Role::ArrayClass);
        let arguments = self.heap.allocate(array_class, space, Body::Array(values));
        if in_turn && owner as usize != self.current {
            let selector = self.symbol("valueWithArguments:");
            let nil = self.nil();
            let packet = self.heap.allocate(
                array_class,
                space,
                Body::Array(alloc::vec![closure, selector, nil, arguments]),
            );
            self.actors[owner as usize].mailbox.push_back(packet);
            return Ok(HostValue::Undefined);
        }
        if !in_turn {
            self.current = owner as usize;
        }
        self.callback_depth += 1;
        let outcome = self.run_callback(closure, arguments, host);
        self.callback_depth -= 1;
        if !in_turn {
            self.actors[owner as usize].poked = true;
        }
        match outcome {
            Ok((true, result)) => self.marshal_out(result, 0).map_err(|_| {
                HostError::Raised(String::from(
                    "the callback answered an object that cannot cross to the host",
                ))
            }),
            Ok((false, description)) => {
                let text = self
                    .heap
                    .string_bytes(description)
                    .and_then(|b| core::str::from_utf8(b).ok())
                    .unwrap_or("an exception");
                Err(HostError::Raised(alloc::format!("callback failed: {text}")))
            }
            Err(e) => Err(HostError::Raised(alloc::format!("callback failed: {e}"))),
        }
    }
}
