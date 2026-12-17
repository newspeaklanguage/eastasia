// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! The compiler's graph (design, section 7.1): a method's bytecode as
//! blocks of operations on values, in static single assignment form.
//!
//! A value is the result of an operation ([`Value::Node`]) or what a slot
//! of the frame held when its block was entered ([`Value::Param`]): every
//! block takes the slots it needs as parameters, and every edge into it
//! passes them. The slots are the interpreter's: the frame's locals, then
//! its operands.
//!
//! **This cut keeps the interpreter's frame as the place values come back
//! to.** Whatever may call out of compiled code happens on the frame: the
//! slots are written to the frame before it and read from the frame after
//! it, since what it calls may move objects and may leave to the
//! interpreter. So values live in registers from one such point to the
//! next, and no further.
//!
//! - An instruction the helper runs, or an allocation, ends its block
//!   ([`End::Out`]).
//! - A local that closures share is read and written where it is kept
//!   ([`Op::Indirect`]); if it is not kept as expected, the code leaves.
//! - A send whose site has feedback is a node ([`Op::Send`]) with the
//!   receiver and arguments as values. Where the feedback's case needs no
//!   frame (an accessor, a native done in line) the answer is a value
//!   like any other and the frame is not touched; where it calls a method
//!   or a closure, the frame is written just before the call.
//!
//! **Inlining.** Where a send's case is a small method that allocates
//! nothing itself but closures and has at most two sends that call, the method's blocks are in the
//! graph ([`Scope`]), and the send goes to them instead of calling. The
//! method's slots follow the caller's, where the interpreter would have
//! them: the receiver in place or put below the arguments, the arguments,
//! the method's locals and operands. Its frame is not pushed. Its returns
//! are edges to the block after the send, with the answer where the
//! receiver was.
//!
//! A send in an inlined method may have a method inlined in turn, four
//! deep at most, and never a method into itself.
//!
//! **Closures.** A closure is made by an instruction of the method
//! compiled, and [`Block::known`] says which slots hold one made by which
//! instruction. Where a send of `value` has such a closure as its
//! receiver (in the method, or in a method inlined into it that was
//! given the closure) the closure's body is inlined like a method: a
//! scope whose code is the method compiled's, whose receiver is that
//! method's, and whose first locals are the values the closure holds,
//! read from it. A body that makes a closure is not inlined. A non-local
//! return in an inlined body is a return from the frame ([`End::Home`]).
//!
//! An inlined method may have a loop, but then no send of its own may
//! call: what its sends call is inlined, or the method is not.
//!
//! A send in an inlined method whose case calls a method or a closure
//! pushes the inlined method's frame first (and those of the methods it
//! is inlined in), as the interpreter would have pushed them, and takes
//! them off again when the call returns: the block
//! after such a send is then entered from the stack, like a block of the
//! method compiled, though only from there.
//!
//! Each point where compiled code can leave carries a [`State`]: the
//! instruction, and the value of every slot there. It says what the
//! interpreter's stack must hold at that point; what is already there
//! ([`Block::clean`]) need not be written. In an inlined method the state
//! is also what its frame would be: leaving there, the code first pushes
//! that frame.
//!
//! Every block of the method itself starts at an entry of the compiled
//! code (the frame's slots are read as the parameters), and so does every
//! instruction that ends a block with [`End::Out`] (the frame holds
//! everything already). A send with feedback starts a block, so it is an
//! entry. The instructions between are not: a frame the interpreter
//! stopped at one of them goes on interpreted. Nothing enters an inlined
//! method's blocks from outside the code.

use std::ops::Range;

use eurasia_core::bytecode::{instruction_length, op};

use crate::jit::{Action, Flow, NO_ENTRY, Unit, depths, effect};

/// A value in a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    /// What the slot held when the block was entered.
    Param(u16),
    /// The result of a node.
    Node(u32),
}

/// An operation with a result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// nil.
    Nil,
    /// false.
    False,
    /// true.
    True,
    /// The frame's receiver.
    Receiver,
    /// The mixin of the method of the scope given.
    Mixin(usize),
    /// A SmallInteger.
    Integer(i64),
    /// A literal of the method of the scope given.
    Literal(usize, usize),
    /// A parameter of the frame, counted from the last. A frame with fewer
    /// leaves to the interpreter ([`Node::state`]).
    Parameter(usize),
    /// Value `index` of those the closure `closure` holds: a local of the
    /// closure's body, when the body is inlined.
    Copied {
        /// The closure.
        closure: Value,
        /// Which value.
        index: usize,
    },
    /// A closure the method compiled makes, holding the top `copied`
    /// slots of the frame before it ([`Node::state`]): made here from
    /// those values, the frame's slots not written, where there is room;
    /// otherwise on the frame, by the interpreter, and the code goes on
    /// from what the frame holds. The node is its block's last, and the
    /// instruction is an entry ([`Graph::out`]).
    Made {
        /// How many values it holds.
        copied: usize,
    },
    /// A local kept in an Array that closures share: element `index` of
    /// `vector`, if that is an Array with such an element. Otherwise the
    /// code leaves to the interpreter ([`Node::state`]).
    Indirect {
        /// The Array.
        vector: Value,
        /// Which element.
        index: usize,
    },
    /// [`Op::Indirect`], written: `value` becomes the element, and is the
    /// node's value.
    SetIndirect {
        /// The Array.
        vector: Value,
        /// Which element.
        index: usize,
        /// What is stored.
        value: Value,
    },
    /// Common send `k` (`+` is 0) of two values, computed here when both
    /// are SmallIntegers and the result is one. Otherwise it is a send
    /// like [`Op::Send`]. The node is its block's last.
    Small {
        /// Which send.
        k: u8,
        /// The receiver.
        x: Value,
        /// The argument.
        y: Value,
    },
    /// A send whose site has feedback. Its operands are the top `taken`
    /// slots of the frame before it ([`Node::state`]): the receiver, if
    /// the send has one on the stack, and the arguments. Where the
    /// feedback's case for the receiver needs no frame (an accessor, a
    /// native done in line), the answer is computed from those values; a
    /// case that is inlined goes to the method's blocks
    /// ([`Block::inlined`]); otherwise the send happens on the frame, and
    /// the code goes on at the next instruction from what the frame holds.
    /// The node is its block's last, and the block ends with
    /// [`End::Framed`] if no case can answer without the frame.
    Send {
        /// The site, by its index among its method's.
        site: usize,
        /// How many slots the send takes.
        taken: usize,
    },
}

/// The interpreter's stack at an instruction: what each slot holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct State {
    /// The instruction, in the method of the block's scope.
    pub ip: usize,
    /// The slots: the method's locals, then its operands; in an inlined
    /// method, the caller's first.
    pub slots: Vec<Value>,
}

/// An operation.
#[derive(Clone, Debug)]
pub struct Node {
    /// What it computes.
    pub op: Op,
    /// For an operation that may leave or call out: the stack before it.
    pub state: Option<State>,
}

/// What a return answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    /// nil.
    Nil,
    /// false.
    False,
    /// true.
    True,
    /// The frame's receiver.
    Receiver,
    /// A value.
    Value(Value),
}

/// A way into a block: from which, the block, what its slots are in the
/// other's terms, and the slot a closure was just made in, with the scope
/// and instruction that made it.
type Way = (usize, usize, Vec<Value>, Option<(usize, (usize, usize))>);

/// How a block ends. Blocks are named by their index.
#[derive(Clone, Debug)]
pub enum End {
    /// On to the block given, along the first of [`Block::edges`].
    Jump(usize),
    /// A branch on the top operand, which the state still holds: to
    /// `taken` if it is the boolean `on`, to `fall` if it is the other,
    /// along the first and second of [`Block::edges`]. Anything else
    /// leaves to the interpreter.
    Branch {
        /// See [`End::Branch`].
        on: bool,
        /// See [`End::Branch`].
        taken: usize,
        /// See [`End::Branch`].
        fall: usize,
        /// The stack before the branch.
        state: State,
    },
    /// After a send ([`Op::Send`]) none of whose cases answers here: the
    /// code goes on at the instruction given from what the frame holds.
    Framed(usize),
    /// A return from the frame.
    Return(Answer),
    /// A non-local return in a closure's body that is inlined: a return
    /// from the closure's home, if no method inlined between is one a
    /// return may not pass (`ensure:`, a simulation root, the callback
    /// dispatch); otherwise the interpreter's. The home is an inlined
    /// method, and the return goes on in its caller along the block's one
    /// edge; or it is the frame compiled, if that is a method's frame,
    /// and there is no edge.
    Home {
        /// What is answered.
        answer: Answer,
        /// The stack before the return.
        state: State,
    },
    /// In an inlined method or body: the instruction of `state` makes a
    /// closure. The method's frame is written (the closure is made by its
    /// activation, which the frame then has), and the closure made in
    /// line, on the stack; the code goes on at `next` from what the stack
    /// holds.
    Closure {
        /// The stack before the instruction.
        state: State,
        /// Where the code goes on: after the closure's body.
        next: usize,
    },
    /// The instruction of `state` happens on the frame: anything that may
    /// call out and is not a send with feedback. The code then goes on at
    /// `next` from what the frame holds, if it goes on in this frame at
    /// all.
    Out {
        /// The frame before the instruction.
        state: State,
        /// Where the frame goes on, if the instruction says.
        next: Option<usize>,
    },
}

/// A way from a block to another, and the slots the other is given.
#[derive(Clone, Debug)]
pub struct Edge {
    /// The block it leads to.
    pub to: usize,
    /// The slots there.
    pub slots: Vec<Value>,
}

/// A straight run of instructions.
#[derive(Clone, Debug)]
pub struct Block {
    /// Whose instructions: 0 is the method compiled.
    pub scope: usize,
    /// Its first instruction.
    pub ip: usize,
    /// How many slots there are there.
    pub depth: usize,
    /// Its nodes, in order.
    pub nodes: Range<usize>,
    /// How it ends.
    pub end: End,
    /// The ways on from it: those of its end, then one to each method
    /// inlined at its send.
    pub edges: Vec<Edge>,
    /// For a block that ends with a send: the cases of the site that are
    /// inlined, each with the edge to the method's first block and the
    /// method's scope.
    pub inlined: Vec<(usize, usize, usize)>,
    /// The slots it takes as parameters: those whose value on entry it
    /// uses, writes to the frame or passes on.
    pub live: Vec<bool>,
    /// The slots the stack is known to hold on entry, whichever way the
    /// block is entered.
    pub clean: Vec<bool>,
    /// For each slot on entry: the scope and the instruction that made
    /// the closure it holds, if it is known to hold one, whichever way
    /// the block is entered.
    pub known: Vec<Option<(usize, usize)>>,
    /// For each slot on entry: whether the block takes it as a Float kept
    /// as a number ([`Graph::floats`]): the number, and beside it the
    /// Float itself if there is one yet, else 0.
    pub float: Vec<bool>,
    /// For each slot on entry: whether the block takes it as a closure
    /// counted and not made ([`Graph::lazy`]), and then how many values
    /// the closure holds: the closure itself if there is one yet, else
    /// 0, and beside it those values.
    pub virt: Vec<Option<u8>>,
    /// Whether the block is not entered from the frame: it takes a
    /// closure not made that is kept around a loop, as its values, which
    /// are then the same wherever they are used ([`Graph::lazies`]).
    pub shut: bool,
    /// For a block whose send is covered ([`Graph::covered`]): how many
    /// allocations the clock must allow where the block is entered from
    /// the frame, the run's first send not having looked; else 0.
    pub promise: u8,
    /// Whether the block's send has been looked at for a closure's body
    /// to inline.
    seen: bool,
}

impl Block {
    /// Whether slot `k`, holding `v`, must be written to the stack before
    /// the code leaves this block.
    pub fn dirty(&self, k: usize, v: Value) -> bool {
        v != Value::Param(k as u16) || !self.clean[k]
    }
}

/// A method whose blocks are in the graph: the method compiled (scope 0),
/// or one inlined at a send.
#[derive(Clone, Debug)]
pub struct Scope {
    /// Which of the unit's methods to inline it is; `None` for the method
    /// compiled, and for a closure's body, which is that method's code.
    pub inline: Option<usize>,
    /// For the body of a closure, inlined where the closure is called: where the body starts and ends, and how
    /// many values the closure holds, which are the body's first locals.
    /// The slot [`Scope::bp`] holds the closure.
    pub closure: Option<(usize, usize, usize)>,
    /// The scope of the method whose send it is inlined at.
    pub parent: usize,
    /// The scope of the method whose code and receiver are this scope's:
    /// itself, or for a closure's body, the method the closure is of
    /// (the scope that made the closure, or the home of that one).
    pub home: usize,
    /// How many methods deep it is inlined: 0 for the method compiled.
    pub level: usize,
    /// How deep it counts as inlined ([`MAX_LEVELS`]): its level, less
    /// the methods no longer than [`TINY`] and the bodies of the
    /// closures they call. Such a method (`and:`, `or:`) is control
    /// flow: the closure's body is the caller's own code.
    weight: usize,
    /// The slot that is the method's first local.
    pub base: usize,
    /// The slot that holds its receiver, where its answer goes.
    pub bp: usize,
    /// How many arguments it has.
    pub args: usize,
    /// The instruction of the caller after the send.
    pub next: usize,
    /// For each of its instructions, the block that starts there.
    pub at: Vec<Option<u32>>,
}

/// A method's graph.
#[derive(Clone, Debug)]
pub struct Graph {
    /// The blocks: those of the method compiled, by first instruction,
    /// then those of the methods inlined.
    pub blocks: Vec<Block>,
    /// The nodes.
    pub nodes: Vec<Node>,
    /// The methods.
    pub scopes: Vec<Scope>,
    /// For each instruction of the method compiled, whether it ends its
    /// block with [`End::Out`].
    pub out: Vec<bool>,
    /// For each instruction of the method compiled, whether running code
    /// comes to it from the frame: the method's first, a closure's first,
    /// and the one after an instruction that may happen on the frame.
    /// Elsewhere the frame's slots are read only when the code is entered
    /// from outside.
    pub warm: Vec<bool>,
    /// The most slots there are anywhere.
    pub deepest: usize,
    /// For each node: 0, or that its value is a Float kept as a number,
    /// with the Float itself beside it if there is one yet; 2 if the
    /// Float is made where the number is computed, because something
    /// takes it as an object ([`Graph::kinds`]).
    pub floats: Vec<u8>,
    /// For each node: whether it is a closure that is counted where the
    /// interpreter makes it and made only where the code leaves with it
    /// ([`Graph::lazies`]).
    pub lazy: Vec<bool>,
    /// Whether a closure an inlined method makes is a value
    /// ([`Op::Made`]), not made on its frame ([`End::Closure`]): tried
    /// first, and kept if every such closure need not be made.
    inner: bool,
    /// For each node: whether it is a send in a run of sends that each
    /// answer a number, and not the run's first: the first has seen that
    /// the allocation clock allows them all ([`Graph::runs`]).
    pub covered: Vec<bool>,
    /// For each node: how many allocations the rest of its run may
    /// count after it.
    pub ahead: Vec<u8>,
    /// The ways between blocks of the method compiled that the code no
    /// longer goes ([`Graph::thread`]), each from the block given. The
    /// interpreter still does, and the code may then be entered.
    passed: Vec<(usize, Edge)>,
}

/// The longest method inlined, in bytes of code.
pub const MAX_INLINE_BYTES: usize = 64;

/// The most sends that call in a method inlined: each pushes the
/// method's frame, and the code grows with each (measured: with two,
/// DeltaBlue is 5% faster than with none; with no limit it gains
/// nothing and the code is a third larger again).
const MAX_INLINE_CALLS: usize = 2;

/// How deep methods are inlined in one another. (A closure's body
/// inlined in a loop's method is two deep before any send of its own:
/// with three, DeltaBlue was 11% slower than with four.)
const MAX_LEVELS: usize = 4;

/// The most methods inlined into one, not counting those that do not
/// count for [`MAX_LEVELS`] ([`Scope::weight`]).
const MAX_INLINES: usize = 32;
/// The most methods and bodies inlined into one, whatever they are.
const MAX_SCOPES: usize = 160;
/// How deep methods and bodies are inlined, whatever they are.
const MAX_DEPTH: usize = 12;
/// The longest method that is inlined into itself, in bytes of code: a
/// method that only calls its argument (`and:`, `or:`), which a closure
/// it is given may send in turn. [`MAX_LEVELS`] ends it.
const TINY: usize = 8;
/// The most values a closure that is not made holds ([`Graph::lazy`]).
pub const MAX_HELD: usize = 4;
/// The most sends in a run whose first looks at the allocation clock for
/// them all ([`Graph::runs`]).
const MAX_RUN: usize = 16;
/// The most allocations one send that answers a number counts: an
/// operation on a SmallInteger and a Float counts the SmallInteger's
/// Float too.
pub const RUN_COUNTS: u8 = 2;

/// What kind of instruction the graph makes of one.
enum Kind {
    /// An operation on values, in the block.
    Value,
    /// [`Op::Small`].
    Small,
    /// [`Op::Send`], of the site given.
    Send(usize),
    /// The end of its block.
    End,
}

/// The local an instruction names, which must be below `limit`.
fn local(opcode: u8, long: u8, b1: usize, limit: usize) -> Option<usize> {
    let i = if opcode == long {
        b1
    } else {
        (opcode & 7) as usize
    };
    (i < limit).then_some(i)
}

fn kind(u: &Unit, ip: usize) -> Kind {
    let opcode = u.bytes[ip];
    let small = matches!(opcode, 176..=189) && u.small_fast[(opcode - 176) as usize];
    if small {
        return Kind::Small;
    }
    // A send whose site has feedback, if the site agrees with the
    // instruction about what the send takes; else it is the helper's.
    if let Ok(k) = u.sites.binary_search_by_key(&ip, |c| c.ip) {
        let s = &u.sites[k];
        return match effect(u, ip) {
            Some((taken, 1, Flow::Next)) if taken == s.args + usize::from(s.ordinary) => {
                Kind::Send(k)
            }
            _ => Kind::End,
        };
    }
    match opcode {
        // Parameter 0 is the helper's.
        112 => Kind::End,
        op::PUSH_PARAMETER if u.bytes.get(ip + 1) == Some(&0) => Kind::End,
        113..=151
        | op::PUSH_PARAMETER
        | op::PUSH_LOCAL
        | op::POP_INTO_LOCAL
        | op::STORE_INTO_LOCAL
        | op::PUSH_LITERAL
        | op::PUSH_INDIRECT_LOCAL
        | op::POP_INTO_INDIRECT_LOCAL
        | op::STORE_INTO_INDIRECT_LOCAL
        | op::PUSH_NIL
        | op::PUSH_FALSE
        | op::PUSH_TRUE
        | op::PUSH_SELF
        | op::PUSH_MIXIN
        | op::POP
        | op::DUP
        | 160..=163
        | op::PUSH_INTEGER => Kind::Value,
        _ => Kind::End,
    }
}

/// The instructions of `u` that start a block, and those running code
/// comes to from the frame ([`Graph::warm`]).
fn leaders(u: &Unit, depth: &[u16]) -> Option<(Vec<bool>, Vec<bool>)> {
    let n = u.bytes.len();
    let mut leader = vec![false; n];
    let mut warm = vec![false; n];
    let mut mark =
        |ip: usize| -> Option<()> { (*depth.get(ip)? != NO_ENTRY).then(|| leader[ip] = true) };
    mark(0)?;
    for ip in 0..n {
        if depth[ip] == NO_ENTRY {
            continue;
        }
        let next = ip + instruction_length(u.bytes[ip]);
        match effect(u, ip)?.2 {
            Flow::Jump(target) => mark(target)?,
            Flow::Branch(target) => {
                mark(target)?;
                mark(next)?;
            }
            Flow::Closure { after, .. } => {
                mark(next)?;
                mark(after)?;
                (warm[next], warm[after]) = (true, true);
            }
            Flow::Next => match kind(u, ip) {
                Kind::Value => {}
                // A send is an entry: the frame may be found there.
                Kind::Send(_) => {
                    mark(ip)?;
                    mark(next)?;
                    warm[next] = true;
                }
                Kind::Small | Kind::End => {
                    mark(next)?;
                    warm[next] = true;
                }
            },
            Flow::Leave => {}
        }
    }
    warm[0] = true;
    Some((leader, warm))
}

/// Whether a frame has made a closure where it is ([`Graph::turns`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Turn {
    /// It has made none.
    First,
    /// It has made one.
    Later,
    /// It may have.
    Either,
}

/// A send of the method compiled at which a method may be inlined.
struct Candidate {
    /// The send's block.
    block: usize,
    /// The case of its site.
    case: usize,
    /// Which of the unit's methods to inline; or
    inline: usize,
    /// the scope and instruction that made the closure whose body to
    /// inline.
    closure: Option<(usize, usize)>,
    /// The stack before the send.
    state: State,
    /// Whether the receiver is on the stack.
    ordinary: bool,
    /// The receiver, if it is not, and nil.
    receiver: Value,
    /// See `receiver`.
    nil: Value,
    /// The instruction after the send.
    next: usize,
}

impl Graph {
    /// The graph of `u`, whose reachable instructions have the operand
    /// depths given ([`crate::jit`]'s `depths`); `None` if the bytecode is
    /// not what the compiler takes.
    pub(crate) fn build(u: &Unit, depth: &[u16]) -> Option<Graph> {
        if let Some(g) = Self::build_with(u, depth, true)
            && g.blocks.iter().all(|b| {
                b.scope == 0
                    || b.nodes
                        .clone()
                        .all(|id| !matches!(g.nodes[id].op, Op::Made { .. }) || g.lazy[id])
            })
        {
            return Some(g);
        }
        Self::build_with(u, depth, false)
    }

    fn build_with(u: &Unit, depth: &[u16], inner: bool) -> Option<Graph> {
        let n = u.bytes.len();
        let (leader, warm) = leaders(u, depth)?;
        let mut at = vec![None; n];
        let mut count = 0;
        for ip in 0..n {
            if leader[ip] {
                at[ip] = Some(count);
                count += 1;
            }
        }
        let mut g = Graph {
            blocks: Vec::new(),
            nodes: Vec::new(),
            scopes: vec![Scope {
                inline: None,
                closure: None,
                parent: 0,
                home: 0,
                level: 0,
                weight: 0,
                base: 0,
                bp: 0,
                args: 0,
                next: 0,
                at,
            }],
            out: vec![false; n],
            warm,
            deepest: 0,
            floats: Vec::new(),
            lazy: Vec::new(),
            inner,
            covered: Vec::new(),
            ahead: Vec::new(),
            passed: Vec::new(),
        };
        let mut candidates = std::collections::VecDeque::new();
        for start in 0..n {
            if leader[start] {
                let block = g.block(u, depth, &leader, 0, start, &mut candidates)?;
                g.blocks.push(block);
            }
        }
        // Nearest the method first: the sends of an inlined method are
        // candidates in turn.
        g.closures(u, &mut candidates);
        while let Some(c) = candidates.pop_front() {
            if g.weighty() > MAX_INLINES || g.scopes.len() > MAX_SCOPES {
                break;
            }
            if let Some(more) = g.inline(u, c) {
                candidates.extend(more);
                g.closures(u, &mut candidates);
            }
        }
        g.thread();
        g.clean();
        g.live();
        g.kinds(u)?;
        g.lazies(u)?;
        Some(g)
    }

    /// Whether compiled code can be entered at the instruction.
    pub fn entry(&self, ip: usize) -> bool {
        self.scopes[0].at[ip].is_some() || self.out[ip]
    }

    /// The block that starts at instruction `ip` of the method of `scope`.
    pub fn block_at(&self, scope: usize, ip: usize) -> Option<usize> {
        Some((*self.scopes.get(scope)?.at.get(ip)?)? as usize)
    }

    /// The scopes from the method compiled's send down to `scope`: the
    /// inlined methods whose frames there would be at a point in `scope`,
    /// outermost first. None for the method compiled.
    pub fn chain(&self, scope: usize) -> Vec<usize> {
        let mut chain = Vec::new();
        let mut s = scope;
        while s != 0 {
            chain.push(s);
            s = self.scopes[s].parent;
        }
        chain.reverse();
        chain
    }

    /// Whether the method to inline `inline` is that of `scope` or of a
    /// scope it is inlined in: a method is not inlined into itself.
    fn within(&self, scope: usize, inline: usize) -> bool {
        self.chain(scope)
            .iter()
            .any(|&s| self.scopes[s].inline == Some(inline))
    }

    /// How many of the scopes count for [`MAX_INLINES`].
    fn weighty(&self) -> usize {
        self.scopes
            .iter()
            .filter(|s| s.weight != self.scopes[s.parent].weight)
            .count()
            + 1
    }

    fn node(&mut self, op: Op, state: Option<State>) -> Value {
        self.nodes.push(Node { op, state });
        Value::Node(self.nodes.len() as u32 - 1)
    }

    /// Puts the method of candidate `c` in the graph, if it is one that
    /// needs no frame: its blocks, and the edge to them from the send.
    fn inline(&mut self, unit: &Unit, c: Candidate) -> Option<Vec<Candidate>> {
        let d = c.state.slots.len();
        // What is inlined: a method, or the body of a closure of the
        // method compiled.
        let (u, range, args, locals, closure) = match c.closure {
            None => {
                let u = unit.callee(c.inline)?;
                if u.bytes.len() > MAX_INLINE_BYTES {
                    return None;
                }
                let n = u.bytes.len();
                (u, 0..n, unit.inlines[c.inline].args, u.local_count, None)
            }
            Some((maker, made)) => {
                let u = self.unit_of(unit, maker)?;
                let Some((copied, 1, Flow::Closure { after, .. })) = effect(&u, made) else {
                    return None;
                };
                let (start, args) = (made + 4, (u.bytes[made + 1] & 15) as usize);
                if after - start > MAX_INLINE_BYTES {
                    return None;
                }
                (u, start..after, args, copied, Some((start, after, copied)))
            }
        };
        let depth = depths(&u)?;
        let (leader, _) = leaders(&u, &depth)?;
        let present = usize::from(c.ordinary);
        let bp = d.checked_sub(args + present)?;
        let base = d + 1 - present;
        // The slots as the method finds them: the caller's below the
        // send's operands, the receiver, the arguments, its locals. (A
        // closure's first locals are the values it holds, which its
        // first block reads.)
        let mut slots = c.state.slots[..bp].to_vec();
        slots.push(if c.ordinary {
            c.state.slots[bp]
        } else {
            c.receiver
        });
        slots.extend_from_slice(&c.state.slots[d - args..]);
        slots.resize(base + locals, c.nil);
        let first = self.blocks.len();
        let (blocks, nodes) = (self.blocks.len(), self.nodes.len());
        // Not the bodies of the closures it makes: those are other
        // frames' code.
        let mut leader = leader;
        for ip in range.clone() {
            if depth[ip] != NO_ENTRY
                && let Some((_, _, Flow::Closure { after, .. })) = effect(&u, ip)
            {
                leader[ip + 4..after.min(u.bytes.len())].fill(false);
            }
        }
        let mut at = vec![None; u.bytes.len()];
        let mut count = first as u32;
        for ip in range.clone() {
            if leader[ip] {
                at[ip] = Some(count);
                count += 1;
            }
        }
        let scope = self.scopes.len();
        let parent = self.blocks[c.block].scope;
        let mut found = Vec::new();
        self.scopes.push(Scope {
            inline: match c.closure {
                None => Some(c.inline),
                Some((maker, _)) => self.scopes[maker].inline,
            },
            closure,
            parent,
            home: match c.closure {
                None => scope,
                Some((maker, _)) => self.scopes[maker].home,
            },
            level: self.scopes[parent].level + 1,
            weight: self.scopes[parent].weight
                + usize::from(match c.closure {
                    None => u.bytes.len() > TINY,
                    // Called by a method that counts.
                    Some(_) => {
                        self.scopes[parent].weight != self.scopes[self.scopes[parent].parent].weight
                            || parent == 0
                    }
                }),
            base,
            bp,
            args,
            next: c.next,
            at,
        });
        let mut built = Some(());
        for start in range.clone() {
            if leader[start] {
                match self.block(&u, &depth, &leader, scope, start, &mut found) {
                    Some(block) => self.blocks.push(block),
                    None => {
                        built = None;
                        break;
                    }
                }
            }
        }
        // Each send that calls pushes the method's frame again: with
        // more than a few, calling the method is cheaper.
        let calling = self.nodes[nodes..]
            .iter()
            .filter(|n| match n.op {
                Op::Send { site, .. } => u.sites[site].cases.iter().any(|c| c.action.on_frame()),
                _ => false,
            })
            .count();
        if calling > MAX_INLINE_CALLS {
            built = None;
        }
        // A closure's first block reads the values the closure holds:
        // nothing may come back to it.
        if closure.is_some()
            && self.blocks[blocks..]
                .iter()
                .any(|b| b.edges.iter().any(|e| e.to == first))
        {
            built = None;
        }
        if built.is_none() {
            self.blocks.truncate(blocks);
            self.nodes.truncate(nodes);
            self.scopes.pop();
            return None;
        }
        let from = &mut self.blocks[c.block];
        from.inlined.push((c.case, from.edges.len(), scope));
        from.edges.push(Edge { to: first, slots });
        // A method with a loop: a send in it that calls would push the
        // method's frame at every turn, which costs more than calling
        // the method. So what its sends call is inlined now, closures'
        // bodies first of all, and if a send still calls, the method is
        // not inlined.
        let looped = (blocks..self.blocks.len()).any(|b| {
            self.blocks[b]
                .edges
                .iter()
                .any(|e| (blocks..=b).contains(&e.to))
        });
        // A method that makes a closure: its frame is written for the
        // closure, as a call would push it, so inlining it gains only
        // where the closure's body is inlined too.
        let made: Vec<usize> = self.blocks[blocks..]
            .iter()
            .filter_map(|b| match &b.end {
                End::Closure { state, .. } => Some(state.ip + 4),
                _ => b.nodes.clone().last().and_then(|id| {
                    match (self.nodes[id].op, &self.nodes[id].state) {
                        (Op::Made { .. }, Some(state)) => Some(state.ip + 4),
                        _ => None,
                    }
                }),
            })
            .collect();
        if looped || !made.is_empty() {
            let mut queue: std::collections::VecDeque<Candidate> = found.drain(..).collect();
            self.closures(unit, &mut queue);
            while let Some(next) = queue.pop_front() {
                if self.weighty() > MAX_INLINES || self.scopes.len() > MAX_SCOPES {
                    break;
                }
                if let Some(more) = self.inline(unit, next) {
                    queue.extend(more);
                    self.closures(unit, &mut queue);
                }
            }
            let calls = self.blocks[blocks..].iter().any(|b| {
                b.scope == scope
                    && b.nodes
                        .clone()
                        .last()
                        .is_some_and(|id| match self.nodes[id].op {
                            Op::Send { site, .. } => {
                                u.sites[site].cases.iter().enumerate().any(|(k, case)| {
                                    case.action.on_frame() && !b.inlined.iter().any(|i| i.0 == k)
                                })
                            }
                            _ => false,
                        })
            });
            let home = self.scopes[scope].home;
            let lone = !made.is_empty()
                && !self.scopes[scope + 1..].iter().any(|s| {
                    s.home == home && s.closure.is_some_and(|(start, _, _)| made.contains(&start))
                });
            if (looped && calls) || lone {
                let from = &mut self.blocks[c.block];
                from.inlined.pop();
                from.edges.pop();
                self.blocks.truncate(blocks);
                self.nodes.truncate(nodes);
                self.scopes.truncate(scope);
                return None;
            }
        }
        Some(found)
    }

    #[allow(clippy::too_many_lines)]
    fn block(
        &mut self,
        u: &Unit,
        depth: &[u16],
        leader: &[bool],
        scope: usize,
        start: usize,
        candidates: &mut impl Extend<Candidate>,
    ) -> Option<Block> {
        let bytes = u.bytes;
        let (base, bp, args, after, parent, level, closure, home) = {
            let s = &self.scopes[scope];
            (
                s.base, s.bp, s.args, s.next, s.parent, s.weight, s.closure, s.home,
            )
        };
        let inlined = scope != 0;
        // A closure's body is its method's code, and its receiver that
        // method's: the frame compiled's, or what an inlined method's
        // slot holds.
        let code = home;
        let (home_bp, home_parent, home_next) = {
            let h = &self.scopes[home];
            (h.bp, h.parent, h.next)
        };
        let entry = base + depth[start] as usize;
        if entry >= NO_ENTRY as usize {
            return None;
        }
        let mut slots: Vec<Value> = (0..entry).map(|k| Value::Param(k as u16)).collect();
        let first = self.nodes.len();
        if let Some((body, _, copied)) = closure
            && start == body
        {
            for index in 0..copied {
                let closure = Value::Param(bp as u16);
                slots[base + index] = self.node(Op::Copied { closure, index }, None);
            }
        }
        let mut ip = start;
        let mut edges = Vec::new();
        let end = loop {
            let opcode = bytes[ip];
            let len = instruction_length(opcode);
            let next = ip + len;
            // The method's own slots: `d` of them.
            let d = slots.len() - base;
            if d != depth[ip] as usize {
                return None;
            }
            self.deepest = self.deepest.max(slots.len() + 1);
            let b1 = if len > 1 { bytes[ip + 1] as usize } else { 0 };
            let b2 = if len > 2 { bytes[ip + 2] as usize } else { 0 };
            let wide = b1 | (b2 << 8);
            let (_, _, flow) = effect(u, ip)?;
            let state = |slots: &[Value]| State {
                ip,
                slots: slots.to_vec(),
            };
            match kind(u, ip) {
                Kind::Small => {
                    let all = slots.len();
                    let (x, y) = (slots[all.checked_sub(2)?], slots[all - 1]);
                    if d < 2 {
                        return None;
                    }
                    let k = opcode - 176;
                    let v = self.node(Op::Small { k, x, y }, Some(state(&slots)));
                    slots.truncate(all - 2);
                    slots.push(v);
                    let to = self.block_at(scope, next)?;
                    edges.push(Edge { to, slots });
                    break End::Jump(to);
                }
                Kind::Send(site) => {
                    let (taken, _, _) = effect(u, ip)?;
                    let s = &u.sites[site];
                    let before = state(&slots);
                    // What a method inlined here would need besides the
                    // operands: the receiver, if it is the frame's, and
                    // nil for its locals.
                    let mut wanted = Vec::new();
                    if level < MAX_LEVELS && self.scopes[scope].level < MAX_DEPTH {
                        for (case, c) in s.cases.iter().enumerate() {
                            if let Action::Call { code, locals } = c.action
                                && c.path.is_none()
                                && let Some(inline) = u.inlines.iter().position(|i| i.code == code)
                                && u.inlines[inline].args == s.args
                                && u.inlines[inline].local_count == locals
                                && (!self.within(scope, inline)
                                    || u.callee(inline).is_some_and(|c| c.bytes.len() <= TINY))
                            {
                                wanted.push((case, inline));
                            }
                        }
                    }
                    if !wanted.is_empty() {
                        let receiver = if home != 0 {
                            slots[home_bp]
                        } else {
                            self.node(Op::Receiver, None)
                        };
                        let nil = self.node(Op::Nil, None);
                        for (case, inline) in wanted {
                            candidates.extend([Candidate {
                                block: self.block_at(scope, start)?,
                                case,
                                inline,
                                closure: None,
                                state: before.clone(),
                                ordinary: s.ordinary,
                                receiver,
                                nil,
                                next,
                            }]);
                        }
                    }
                    let v = self.node(Op::Send { site, taken }, Some(before));
                    if d < taken {
                        return None;
                    }
                    slots.truncate(slots.len() - taken);
                    slots.push(v);
                    let direct = s.cases.iter().any(|c| !c.action.on_frame())
                        || (s.mega != 0 && s.args <= 1);
                    if direct {
                        let to = self.block_at(scope, next)?;
                        edges.push(Edge { to, slots });
                        break End::Jump(to);
                    }
                    break End::Framed(next);
                }
                Kind::End => match opcode {
                    0..=31 | op::BRANCH_BACK | op::BRANCH => {
                        let Flow::Jump(target) = flow else {
                            return None;
                        };
                        let to = self.block_at(scope, target)?;
                        edges.push(Edge { to, slots });
                        break End::Jump(to);
                    }
                    32..=63 | op::BRANCH_IF_TRUE | op::BRANCH_IF_FALSE => {
                        let Flow::Branch(taken) = flow else {
                            return None;
                        };
                        let state = state(&slots);
                        if d < 1 {
                            return None;
                        }
                        slots.pop()?;
                        let (taken, fall) =
                            (self.block_at(scope, taken)?, self.block_at(scope, next)?);
                        edges.push(Edge {
                            to: taken,
                            slots: slots.clone(),
                        });
                        edges.push(Edge { to: fall, slots });
                        break End::Branch {
                            on: matches!(opcode, 32..=47 | op::BRANCH_IF_TRUE),
                            taken,
                            fall,
                            state,
                        };
                    }
                    op::RETURN_NIL
                    | op::RETURN_FALSE
                    | op::RETURN_TRUE
                    | op::RETURN_SELF
                    | op::RETURN_TOP => {
                        if opcode == op::RETURN_TOP && d < 1 {
                            return None;
                        }
                        if !inlined {
                            break End::Return(match opcode {
                                op::RETURN_NIL => Answer::Nil,
                                op::RETURN_FALSE => Answer::False,
                                op::RETURN_TRUE => Answer::True,
                                op::RETURN_SELF => Answer::Receiver,
                                _ => Answer::Value(*slots.last()?),
                            });
                        }
                        // An inlined method's return: on in the caller,
                        // the answer where the receiver was.
                        let answer = match opcode {
                            op::RETURN_NIL => self.node(Op::Nil, None),
                            op::RETURN_FALSE => self.node(Op::False, None),
                            op::RETURN_TRUE => self.node(Op::True, None),
                            op::RETURN_SELF if home != 0 => slots[home_bp],
                            op::RETURN_SELF => self.node(Op::Receiver, None),
                            _ => *slots.last()?,
                        };
                        slots.truncate(bp);
                        slots.push(answer);
                        let to = self.block_at(parent, after)?;
                        edges.push(Edge { to, slots });
                        break End::Jump(to);
                    }
                    171..=175 if closure.is_some() => {
                        if opcode == 175 && d < 1 {
                            return None;
                        }
                        let before = state(&slots);
                        if home == 0 {
                            break End::Home {
                                answer: match opcode {
                                    171 => Answer::Nil,
                                    172 => Answer::False,
                                    173 => Answer::True,
                                    174 => Answer::Receiver,
                                    _ => Answer::Value(*slots.last()?),
                                },
                                state: before,
                            };
                        }
                        // The home is an inlined method: a return from
                        // it, on in its caller.
                        let answer = match opcode {
                            171 => self.node(Op::Nil, None),
                            172 => self.node(Op::False, None),
                            173 => self.node(Op::True, None),
                            174 => slots[home_bp],
                            _ => *slots.last()?,
                        };
                        slots.truncate(home_bp);
                        slots.push(answer);
                        let to = self.block_at(home_parent, home_next)?;
                        edges.push(Edge { to, slots });
                        break End::Home {
                            answer: Answer::Value(answer),
                            state: before,
                        };
                    }
                    op::PUSH_CLOSURE if inlined && !self.inner => {
                        let Flow::Closure { copied, after } = flow else {
                            return None;
                        };
                        if d < copied || self.block_at(scope, after).is_none() {
                            return None;
                        }
                        break End::Closure {
                            state: state(&slots),
                            next: after,
                        };
                    }
                    op::PUSH_CLOSURE
                        if matches!(flow, Flow::Closure { copied, after }
                            if copied <= slots.len() && self.block_at(scope, after).is_some()) =>
                    {
                        let Flow::Closure { copied, after } = flow else {
                            return None;
                        };
                        if d < copied {
                            return None;
                        }
                        let v = self.node(Op::Made { copied }, Some(state(&slots)));
                        slots.truncate(slots.len() - copied);
                        slots.push(v);
                        if !inlined {
                            self.out[ip] = true;
                        }
                        let to = self.block_at(scope, after)?;
                        edges.push(Edge { to, slots });
                        break End::Jump(to);
                    }
                    _ => {
                        if inlined {
                            return None;
                        }
                        let next = match flow {
                            Flow::Next => Some(next),
                            Flow::Closure { after, .. } => Some(after),
                            Flow::Leave => None,
                            Flow::Jump(_) | Flow::Branch(_) => return None,
                        };
                        self.out[ip] = true;
                        break End::Out {
                            state: state(&slots),
                            next,
                        };
                    }
                },
                Kind::Value => match opcode {
                    113..=119 | op::PUSH_PARAMETER => {
                        let p = if opcode == op::PUSH_PARAMETER {
                            b1
                        } else {
                            (opcode & 7) as usize
                        };
                        let v = if inlined {
                            // The caller's operands are the parameters.
                            if p > args {
                                return None;
                            }
                            slots[base - p]
                        } else {
                            self.node(Op::Parameter(p), Some(state(&slots)))
                        };
                        slots.push(v);
                    }
                    120..=127 | op::PUSH_LOCAL => {
                        let i = local(opcode, op::PUSH_LOCAL, b1, d)?;
                        slots.push(slots[base + i]);
                    }
                    128..=135 | op::POP_INTO_LOCAL => {
                        let i = local(opcode, op::POP_INTO_LOCAL, b1, d.checked_sub(1)?)?;
                        slots[base + i] = slots.pop()?;
                    }
                    136..=143 | op::STORE_INTO_LOCAL => {
                        let i = local(opcode, op::STORE_INTO_LOCAL, b1, d)?;
                        slots[base + i] = *slots.last()?;
                    }
                    op::PUSH_INDIRECT_LOCAL => {
                        if b2 >= d {
                            return None;
                        }
                        let vector = slots[base + b2];
                        let op = Op::Indirect { vector, index: b1 };
                        let v = self.node(op, Some(state(&slots)));
                        slots.push(v);
                    }
                    op::POP_INTO_INDIRECT_LOCAL | op::STORE_INTO_INDIRECT_LOCAL => {
                        if b2 >= d.checked_sub(1)? {
                            return None;
                        }
                        let (vector, value) = (slots[base + b2], *slots.last()?);
                        let index = b1;
                        let op = Op::SetIndirect {
                            vector,
                            index,
                            value,
                        };
                        self.node(op, Some(state(&slots)));
                        if opcode == op::POP_INTO_INDIRECT_LOCAL {
                            slots.pop()?;
                        }
                    }
                    144..=151 | op::PUSH_LITERAL => {
                        let i = if opcode == op::PUSH_LITERAL {
                            wide
                        } else {
                            (opcode & 7) as usize
                        };
                        if i >= u.literal_count {
                            return None;
                        }
                        let v = self.node(Op::Literal(code, i), None);
                        slots.push(v);
                    }
                    op::PUSH_SELF if home != 0 => slots.push(slots[home_bp]),
                    op::PUSH_NIL
                    | op::PUSH_FALSE
                    | op::PUSH_TRUE
                    | op::PUSH_SELF
                    | op::PUSH_MIXIN => {
                        let v = self.node(
                            match opcode {
                                op::PUSH_NIL => Op::Nil,
                                op::PUSH_FALSE => Op::False,
                                op::PUSH_TRUE => Op::True,
                                op::PUSH_SELF => Op::Receiver,
                                _ => Op::Mixin(code),
                            },
                            None,
                        );
                        slots.push(v);
                    }
                    op::POP => {
                        if d < 1 {
                            return None;
                        }
                        slots.pop()?;
                    }
                    op::DUP => {
                        if d < 1 {
                            return None;
                        }
                        slots.push(*slots.last()?);
                    }
                    160..=163 | op::PUSH_INTEGER => {
                        let n = if opcode == op::PUSH_INTEGER {
                            i64::from(i16::from_le_bytes([b1 as u8, b2 as u8]))
                        } else {
                            i64::from(opcode) - 161
                        };
                        let v = self.node(Op::Integer(n), None);
                        slots.push(v);
                    }
                    _ => return None,
                },
            }
            ip = next;
            if *leader.get(ip)? {
                let to = self.block_at(scope, ip)?;
                edges.push(Edge { to, slots });
                break End::Jump(to);
            }
        };
        Some(Block {
            scope,
            ip: start,
            depth: entry,
            nodes: first..self.nodes.len(),
            end,
            edges,
            inlined: Vec::new(),
            live: vec![false; entry],
            clean: vec![true; entry],
            known: vec![None; entry],
            float: vec![false; entry],
            virt: vec![None; entry],
            shut: false,
            promise: 0,
            seen: false,
        })
    }

    /// Leads a jump that takes true or false to a branch on it straight
    /// to where the branch goes, past the returns of the inlined methods
    /// between: `a and: [b]` answers false and is then tested. The way
    /// it had is kept ([`Graph::passed`]). (The ways of an inlined
    /// method's blocks need not be: the interpreter comes back from such
    /// a method after the send, which [`Graph::flows`] has.)
    fn thread(&mut self) {
        for p in 0..self.blocks.len() {
            let block = &self.blocks[p];
            let sends = block.nodes.clone().last().is_some_and(|id| {
                matches!(
                    self.nodes[id].op,
                    Op::Send { .. } | Op::Small { .. } | Op::Made { .. }
                )
            });
            if sends || !matches!(block.end, End::Jump(_)) {
                continue;
            }
            let mut edge = block.edges[0].clone();
            let had = edge.clone();
            let mut past = false;
            // Past blocks that do nothing.
            for _ in 0..MAX_DEPTH {
                let on = &self.blocks[edge.to];
                if !on.nodes.is_empty() {
                    break;
                }
                let value = |v: &Value| match *v {
                    Value::Param(k) => edge.slots.get(k as usize).copied(),
                    Value::Node(_) => None,
                };
                let way = match &on.end {
                    End::Jump(_) => 0,
                    End::Branch { on, state, .. } => {
                        let is = match state.slots.last().and_then(value) {
                            Some(Value::Node(id)) => match self.nodes[id as usize].op {
                                Op::True => true,
                                Op::False => false,
                                _ => break,
                            },
                            _ => break,
                        };
                        usize::from(is != *on)
                    }
                    _ => break,
                };
                let Some(slots) = on.edges[way].slots.iter().map(value).collect() else {
                    break;
                };
                let tested = matches!(on.end, End::Branch { .. });
                edge = Edge {
                    to: on.edges[way].to,
                    slots,
                };
                if tested {
                    self.blocks[p].end = End::Jump(edge.to);
                    self.blocks[p].edges[0] = edge.clone();
                    past = true;
                }
            }
            if past && self.blocks[p].scope == 0 {
                self.passed.push((p, had));
            }
        }
    }

    /// Finds, for each block, the slots the stack holds on entry: those
    /// every edge into it leaves as the block before found them. (Entered
    /// from outside, or after an instruction that happened on the frame,
    /// the stack holds them all.)
    fn clean(&mut self) {
        loop {
            let mut changed = false;
            for p in 0..self.blocks.len() {
                for e in 0..self.blocks[p].edges.len() {
                    let t = self.blocks[p].edges[e].to;
                    for k in 0..self.blocks[t].depth {
                        let from = &self.blocks[p];
                        let kept = from.edges[e].slots.get(k) == Some(&Value::Param(k as u16))
                            && from.clean[k];
                        if !kept && self.blocks[t].clean[k] {
                            self.blocks[t].clean[k] = false;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// The unit of the method whose code the blocks of `scope` are.
    pub(crate) fn unit_of<'a>(&self, unit: &Unit<'a>, scope: usize) -> Option<Unit<'a>> {
        match self.scopes.get(scope)?.inline {
            Some(k) => unit.callee(k),
            None => Some(*unit),
        }
    }

    /// The ways into a block: from which, what its slots are in the
    /// other's terms, and the slot a closure was just made in. Those only
    /// the interpreter goes are among them.
    fn flows(&self, unit: &Unit) -> Option<Vec<Way>> {
        let mut flows: Vec<Way> = self
            .passed
            .iter()
            .map(|(p, e)| (*p, e.to, e.slots.clone(), None))
            .collect();
        for (p, b) in self.blocks.iter().enumerate() {
            // A closure made from values is in the slot its edge gives.
            let made = b.nodes.clone().last().and_then(|id| {
                match (self.nodes[id].op, &self.nodes[id].state) {
                    (Op::Made { copied }, Some(state)) => {
                        Some((state.slots.len().checked_sub(copied)?, (b.scope, state.ip)))
                    }
                    _ => None,
                }
            });
            for (k, e) in b.edges.iter().enumerate() {
                flows.push((p, e.to, e.slots.clone(), made.filter(|_| k == 0)));
            }
            let u = self.unit_of(unit, b.scope)?;
            if let Some(node) = b.nodes.clone().last().map(|id| &self.nodes[id])
                && let (Op::Send { .. } | Op::Small { .. }, Some(state)) = (node.op, &node.state)
            {
                let taken = match node.op {
                    Op::Send { taken, .. } => taken,
                    _ => 2,
                };
                let next = state.ip + instruction_length(u.bytes[state.ip]);
                if let Some(t) = self.block_at(b.scope, next) {
                    let keep = state.slots.len().checked_sub(taken)?;
                    flows.push((p, t, state.slots[..keep].to_vec(), None));
                }
            }
            if let End::Closure { state, next } = &b.end
                && let Some(t) = self.block_at(b.scope, *next)
            {
                let (taken, _, _) = effect(&u, state.ip)?;
                let keep = state.slots.len().checked_sub(taken)?;
                let made = Some((keep, (b.scope, state.ip)));
                flows.push((p, t, state.slots[..keep].to_vec(), made));
            }
            if let End::Out {
                state,
                next: Some(next),
            } = &b.end
                && let Some(t) = self.block_at(b.scope, *next)
            {
                let (taken, _, flow) = effect(&u, state.ip)?;
                let keep = state.slots.len().checked_sub(taken)?;
                let made = matches!(flow, Flow::Closure { .. }).then_some((keep, (0, state.ip)));
                flows.push((p, t, state.slots[..keep].to_vec(), made));
            }
        }
        Some(flows)
    }

    /// Finds, for each block, the slots that hold a closure made by a
    /// known instruction of the method compiled ([`Block::known`]): what
    /// is true of the frame at that point whoever ran it there, since
    /// every way the bytecode comes to a block is followed. A block's
    /// slots are what an edge gives it, or what the frame holds after an
    /// instruction that happened there, which changes no slot below its
    /// operands.
    fn known(&mut self, unit: &Unit) -> Option<()> {
        #[derive(Clone, Copy, PartialEq)]
        enum K {
            Unset,
            Known((usize, usize)),
            Unknown,
        }
        let flows = self.flows(unit)?;
        let mut known: Vec<Vec<K>> = self
            .blocks
            .iter()
            .map(|b| vec![K::Unset; b.depth])
            .collect();
        // Entered from outside with anything: the method's first block, a
        // closure's body, a block nothing here leads to.
        let mut led = vec![false; self.blocks.len()];
        for f in &flows {
            led[f.1] = true;
        }
        for (t, b) in self.blocks.iter().enumerate() {
            let body = b.scope == 0
                && b.ip >= 4
                && self.out[b.ip - 4]
                && unit.bytes[b.ip - 4] == op::PUSH_CLOSURE;
            if !led[t] || (b.scope == 0 && b.ip == 0) || body {
                known[t].fill(K::Unknown);
            }
        }
        loop {
            let mut changed = false;
            for (p, t, slots, made) in &flows {
                for k in 0..self.blocks[*t].depth {
                    let from = match made {
                        Some((at, ip)) if *at == k => K::Known(*ip),
                        _ => match slots.get(k) {
                            Some(Value::Param(j)) => known[*p][*j as usize],
                            _ => K::Unknown,
                        },
                    };
                    let old = known[*t][k];
                    let new = match (old, from) {
                        (_, K::Unset) => old,
                        (K::Unset, x) => x,
                        (K::Known(a), K::Known(b)) if a == b => old,
                        _ => K::Unknown,
                    };
                    if new != old {
                        known[*t][k] = new;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for (block, known) in self.blocks.iter_mut().zip(known) {
            block.known = known
                .into_iter()
                .map(|k| match k {
                    K::Known(made) => Some(made),
                    _ => None,
                })
                .collect();
        }
        Some(())
    }

    /// How many values `v` holds, in block `b`, if it is a closure
    /// counted and not made ([`Graph::lazy`]).
    pub fn virt(&self, b: usize, v: Value) -> Option<usize> {
        match v {
            Value::Param(k) => self.blocks[b]
                .virt
                .get(k as usize)
                .copied()?
                .map(usize::from),
            Value::Node(id) => match self.nodes[id as usize].op {
                Op::Made { copied } if self.lazy[id as usize] => Some(copied),
                _ => None,
            },
        }
    }

    /// The scope and instruction that made `v`, in block `b`, if it is
    /// a closure counted and not made.
    pub fn maker(&self, b: usize, v: Value) -> Option<(usize, usize)> {
        self.virt(b, v)?;
        match v {
            Value::Param(k) => *self.blocks[b].known.get(k as usize)?,
            Value::Node(id) => {
                let block = self
                    .blocks
                    .iter()
                    .find(|x| x.nodes.contains(&(id as usize)))?;
                Some((block.scope, self.nodes[id as usize].state.as_ref()?.ip))
            }
        }
    }

    /// Decides which closures are not made ([`Graph::lazy`]): those
    /// whose body is inlined wherever they are called, and that nothing
    /// else takes as an object. Such a closure is passed along as the
    /// values it holds; where the code leaves with it in a slot, it is
    /// made then ([`crate::jit::MakeClosure`]), its allocation counted
    /// where the interpreter makes it.
    ///
    /// The closure made by an instruction qualifies if:
    /// - it holds at most [`MAX_HELD`] values;
    /// - wherever it goes, the slot is known to hold it
    ///   ([`Block::known`]), and the slots of a block that hold it hold
    ///   the same closure, whichever way the block is entered;
    /// - it is an operand only of sends whose every case is inlined: as
    ///   the receiver, of a send that calls it, its body inlined; and it
    ///   is in no slot when a send calls a method or the helper runs an
    ///   instruction (it would be made there every time, by the runtime);
    /// - it is not answered, stored or held by another closure.
    fn lazies(&mut self, unit: &Unit) -> Option<()> {
        self.lazy = vec![false; self.nodes.len()];
        self.known(unit)?;
        let flows = self.flows(unit)?;
        let makers: Vec<(usize, (usize, usize), usize)> = self
            .blocks
            .iter()
            .filter_map(|b| {
                let id = b.nodes.clone().last()?;
                match (self.nodes[id].op, &self.nodes[id].state) {
                    (Op::Made { copied }, Some(state)) => Some((id, (b.scope, state.ip), copied)),
                    _ => None,
                }
            })
            .collect();
        for (id, key, copied) in makers {
            if copied <= MAX_HELD && self.lazy_one(unit, &flows, id, key) == Some(true) {
                self.lazy[id] = true;
                // Kept around a loop: in a slot of a block that an edge
                // comes back to. The code that leaves with it there goes
                // on interpreted; a closure made and called within one
                // turn is taken from the frame again where the code
                // comes back, since leaving is not so rare there.
                let holds = |b: &Block| (0..b.depth).any(|k| b.known[k] == Some(key) && b.live[k]);
                let around = self.blocks.iter().enumerate().any(|(p, b)| {
                    b.edges
                        .iter()
                        .any(|e| holds(&self.blocks[e.to]) && self.reaches(e.to, p))
                });
                for b in &mut self.blocks {
                    for k in 0..b.depth {
                        if b.known[k] == Some(key) {
                            b.virt[k] = Some(copied as u8);
                            b.shut |= around && b.live[k];
                        }
                    }
                }
            }
        }
        Some(())
    }

    /// For each instruction of the code of `scope`, what the code alone
    /// says of the closures its frame has made before it, whichever way
    /// the frame came there ([`Turn`]). A frame's first closure gives it
    /// its activation, which it keeps.
    pub(crate) fn turns(&self, unit: &Unit, scope: usize) -> Option<Vec<Turn>> {
        let callee = match self.scopes[self.scopes.get(scope)?.home].inline {
            Some(k) => Some(unit.callee(k)?),
            None => None,
        };
        let u = callee.as_ref().unwrap_or(unit);
        let n = u.bytes.len();
        // Each closure's instruction with its body, and each jump.
        let (mut makers, mut jumps) = (Vec::new(), Vec::new());
        let mut at = 0;
        while at < n {
            let next = at + instruction_length(u.bytes[at]);
            match effect(u, at)?.2 {
                Flow::Jump(to) | Flow::Branch(to) => jumps.push((at, to)),
                Flow::Closure { after, .. } => makers.push((at, next, after)),
                Flow::Next | Flow::Leave => {}
            }
            at = next;
        }
        // The innermost body each instruction is in: the code of one
        // frame.
        let mut body = vec![0; n];
        for &(_, from, to) in &makers {
            body.get_mut(from..to)?.fill(from);
        }
        Some(
            (0..n)
                .map(|ip| {
                    let own = |&&(from, _): &&(usize, usize)| body[from] == body[ip];
                    let mut before = makers
                        .iter()
                        .map(|m| m.0)
                        .filter(|&m| m < ip && body[m] == body[ip])
                        .peekable();
                    let none = before.peek().is_none();
                    // One before it that no jump passes over has run.
                    if before.any(|m| {
                        !jumps
                            .iter()
                            .filter(own)
                            .any(|&(from, to)| from < m && m < to)
                    }) {
                        return Turn::Later;
                    }
                    let again = jumps
                        .iter()
                        .filter(own)
                        .any(|&(from, to)| to <= ip && ip <= from);
                    if none && !again {
                        Turn::First
                    } else {
                        Turn::Either
                    }
                })
                .collect(),
        )
    }

    /// Whether the edges lead from block `from` to block `to`.
    fn reaches(&self, from: usize, to: usize) -> bool {
        let mut seen = vec![false; self.blocks.len()];
        let mut work = vec![from];
        while let Some(b) = work.pop() {
            if b == to {
                return true;
            }
            if !core::mem::replace(&mut seen[b], true) {
                work.extend(self.blocks[b].edges.iter().map(|e| e.to));
            }
        }
        false
    }

    /// Whether the closure node `id` makes, by the instruction `key`,
    /// need not be made ([`Graph::lazies`]).
    fn lazy_one(&self, unit: &Unit, flows: &[Way], id: usize, key: (usize, usize)) -> Option<bool> {
        let is = |b: usize, v: Value| match v {
            Value::Node(n) => n as usize == id,
            Value::Param(k) => self.blocks[b].known.get(k as usize) == Some(&Some(key)),
        };
        // The slots of a block that hold it hold the same closure.
        for (p, t, slots, made) in flows {
            let to = &self.blocks[*t];
            let mut from: Option<Option<Value>> = None;
            for k in 0..to.depth {
                if to.known[k] != Some(key) || !to.live[k] {
                    continue;
                }
                // Made on the way, or what the block before had.
                let source = match made {
                    Some((at, _)) if *at == k => None,
                    _ => Some(*slots.get(k)?),
                };
                if let Some(v) = source
                    && !is(*p, v)
                {
                    return Some(false);
                }
                match (from, source) {
                    (None, _) => from = Some(source),
                    (Some(Some(Value::Param(_))), Some(Value::Param(_))) => {}
                    (Some(a), b) if a == b && b.is_some() => {}
                    _ => return Some(false),
                }
            }
        }
        for (index, b) in self.blocks.iter().enumerate() {
            let u = self.unit_of(unit, b.scope)?;
            let held = |state: &State| state.slots.iter().any(|&v| is(index, v));
            for n in b.nodes.clone() {
                let node = &self.nodes[n];
                match node.op {
                    Op::Small { x, y, .. } if is(index, x) || is(index, y) => return Some(false),
                    Op::Indirect { vector, .. } if is(index, vector) => return Some(false),
                    Op::SetIndirect { vector, value, .. }
                        if is(index, vector) || is(index, value) =>
                    {
                        return Some(false);
                    }
                    Op::Made { copied } if n != id => {
                        let state = node.state.as_ref()?;
                        let d = state.slots.len();
                        if state.slots[d.checked_sub(copied)?..]
                            .iter()
                            .any(|&v| is(index, v))
                        {
                            return Some(false);
                        }
                    }
                    Op::Send { site, taken } => {
                        let state = node.state.as_ref()?;
                        if !held(state) {
                            continue;
                        }
                        let s = u.sites.get(site)?;
                        let d = state.slots.len();
                        let operands = &state.slots[d.checked_sub(taken)?..];
                        let inlined = |k: usize| b.inlined.iter().any(|i| i.0 == k);
                        let all =
                            s.mega == 0 && !s.cases.is_empty() && (0..s.cases.len()).all(inlined);
                        if operands.iter().any(|&v| is(index, v)) {
                            if !all {
                                return Some(false);
                            }
                            // The receiver: of a send that calls it.
                            if s.ordinary && is(index, operands[0]) {
                                let body =
                                    b.inlined.iter().all(|i| self.scopes[i.2].closure.is_some());
                                if s.cases.len() != 1
                                    || s.cases[0].action != Action::Value
                                    || !body
                                    || operands[1..].iter().any(|&v| is(index, v))
                                {
                                    return Some(false);
                                }
                            } else if b.inlined.iter().any(|i| self.scopes[i.2].closure.is_some()) {
                                return Some(false);
                            }
                        } else if !all
                            && (s.mega != 0
                                || s.cases.is_empty()
                                || s.cases
                                    .iter()
                                    .enumerate()
                                    .any(|(k, c)| c.action.on_frame() && !inlined(k)))
                        {
                            return Some(false);
                        }
                    }
                    _ => {}
                }
            }
            let escapes = match &b.end {
                End::Return(Answer::Value(v)) => is(index, *v),
                End::Home { answer, state } => {
                    matches!(answer, Answer::Value(v) if is(index, *v)) || held(state)
                }
                End::Out { state, .. } | End::Closure { state, .. } => held(state),
                End::Branch { state, .. } => state.slots.last().is_some_and(|&v| is(index, v)),
                _ => false,
            };
            if escapes {
                return Some(false);
            }
            for e in &b.edges {
                let to = &self.blocks[e.to];
                // Not out of the method that made it.
                let out = key.0 != 0 && to.scope != key.0 && !self.chain(to.scope).contains(&key.0);
                for (k, &v) in e.slots.iter().enumerate() {
                    if is(index, v) && to.live.get(k) == Some(&true) && out {
                        return Some(false);
                    }
                    if is(index, v) && to.live.get(k) == Some(&true) && to.known[k] != Some(key) {
                        return Some(false);
                    }
                }
            }
        }
        Some(true)
    }

    /// Whether `v`, in block `b`, is a Float kept as a number.
    pub fn float(&self, b: usize, v: Value) -> bool {
        match v {
            Value::Param(k) => self.blocks[b].float.get(k as usize) == Some(&true),
            Value::Node(id) => self.floats.get(id as usize).is_some_and(|&f| f != 0),
        }
    }

    /// Finds the Floats that are kept as numbers ([`Graph::floats`],
    /// [`Block::float`]).
    ///
    /// A send answers one if every case that answers here computes a
    /// Float (or is a Float answering itself); an arithmetic instruction,
    /// besides, only if its receiver is one, since two SmallIntegers
    /// answer another. A block takes a slot as one if every edge into it
    /// gives one there; an inlined method's block after a send is also
    /// come to from the stack, which then holds what the send's block had
    /// below the operands, so that must be one too. (What a send left on
    /// the stack as its answer, and anything in the frame when the code
    /// is entered, is looked at where it is read.)
    ///
    /// Such a number has no Float until the code leaves or passes it to a
    /// block that takes an object. An object is the same wherever it is
    /// seen, so a value that anything here takes as an object (to store
    /// it, compare it for identity, answer it, send it something that is
    /// not Float arithmetic) has its Float made where it is computed, as
    /// every Float was before; and so has every value that may be that
    /// one, back through the blocks' parameters.
    fn kinds(&mut self, unit: &Unit) -> Option<()> {
        let produces = |a: Action| {
            matches!(
                a,
                Action::Float(_)
                    | Action::SmallFloat(_)
                    | Action::AsFloat
                    | Action::Sqrt
                    | Action::FloatItself
            )
        };
        let takes = |a: Action| {
            matches!(
                a,
                Action::Float(_)
                    | Action::Compare(_)
                    | Action::SmallFloat(_)
                    | Action::Call { .. }
                    | Action::Value
            )
        };
        // Each send: its block, node, receiver and arguments, whether it
        // may answer a number, and whether its receiver and its arguments
        // are taken as objects.
        struct Sent {
            block: usize,
            node: usize,
            receiver: Option<Value>,
            arguments: Vec<Value>,
            small: bool,
            answers: bool,
            object: (bool, bool),
        }
        let mut sends = Vec::new();
        // The ways into a block from the stack: from which block, and how
        // many slots it kept.
        let mut flows: Vec<(usize, usize, Vec<Value>)> = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            let u = self.unit_of(unit, block.scope)?;
            if let Some(id) = block.nodes.clone().last()
                && let (Op::Send { .. } | Op::Small { .. }, Some(state)) =
                    (self.nodes[id].op, &self.nodes[id].state)
            {
                let site = u
                    .sites
                    .binary_search_by_key(&state.ip, |c| c.ip)
                    .ok()
                    .map(|k| &u.sites[k]);
                let d = state.slots.len();
                let (receiver, taken, small) = match self.nodes[id].op {
                    Op::Small { x, .. } => (Some(x), 2, true),
                    Op::Send { taken, .. } => (
                        site.filter(|s| s.ordinary)
                            .and_then(|_| state.slots.get(d.checked_sub(taken)?).copied()),
                        taken,
                        false,
                    ),
                    _ => return None,
                };
                let keep = d.checked_sub(taken)?;
                let arguments = state.slots[d - site.map_or(1, |s| s.args).min(taken)..].to_vec();
                let direct = |s: &&crate::jit::Site| {
                    s.cases
                        .iter()
                        .filter(|c| !c.action.on_frame())
                        .map(|c| c.action)
                        .collect::<Vec<_>>()
                };
                let answers = site.as_ref().is_some_and(|s| {
                    let direct = direct(s);
                    s.mega == 0 && !direct.is_empty() && direct.iter().all(|&a| produces(a))
                });
                // (A Float that answers itself is the answer: both are
                // the one object.)
                let object = match site {
                    Some(s) => (
                        s.mega != 0
                            || s.cases
                                .iter()
                                .any(|c| matches!(c.action, Action::Itself | Action::FloatItself)),
                        s.mega != 0 || s.cases.iter().any(|c| !takes(c.action)),
                    ),
                    // No feedback: the helper sends, from the stack.
                    None => (false, false),
                };
                sends.push(Sent {
                    block: b,
                    node: id,
                    receiver,
                    arguments,
                    small,
                    answers,
                    object,
                });
                let next = state.ip + instruction_length(u.bytes[state.ip]);
                if let Some(t) = self.block_at(block.scope, next) {
                    flows.push((b, t, state.slots[..keep].to_vec()));
                }
            }
            if let End::Closure { state, next } = &block.end
                && let Some(t) = self.block_at(block.scope, *next)
            {
                let (taken, _, _) = effect(&u, state.ip)?;
                let keep = state.slots.len().checked_sub(taken)?;
                flows.push((b, t, state.slots[..keep].to_vec()));
            }
        }
        let mut nodes = vec![false; self.nodes.len()];
        for s in &sends {
            nodes[s.node] = s.answers;
        }
        let mut led = vec![false; self.blocks.len()];
        for block in &self.blocks {
            for e in &block.edges {
                led[e.to] = true;
            }
        }
        let mut params: Vec<Vec<bool>> = self
            .blocks
            .iter()
            .enumerate()
            .map(|(b, block)| vec![led[b]; block.depth])
            .collect();
        let is = |nodes: &[bool], params: &[Vec<bool>], b: usize, v: Option<&Value>| match v {
            Some(Value::Param(k)) => params[b].get(*k as usize) == Some(&true),
            Some(Value::Node(id)) => nodes[*id as usize],
            None => false,
        };
        loop {
            let mut changed = false;
            for (p, block) in self.blocks.iter().enumerate() {
                for e in &block.edges {
                    for k in 0..self.blocks[e.to].depth {
                        if params[e.to][k] && !is(&nodes, &params, p, e.slots.get(k)) {
                            params[e.to][k] = false;
                            changed = true;
                        }
                    }
                }
            }
            for (p, t, kept) in &flows {
                if self.blocks[*t].scope == 0 {
                    continue;
                }
                for k in 0..kept.len().min(self.blocks[*t].depth) {
                    if params[*t][k] && !is(&nodes, &params, *p, kept.get(k)) {
                        params[*t][k] = false;
                        changed = true;
                    }
                }
            }
            for s in &sends {
                if s.small
                    && !unit.speculate
                    && nodes[s.node]
                    && !is(&nodes, &params, s.block, s.receiver.as_ref())
                {
                    nodes[s.node] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // What is taken as an object.
        let mut made = vec![false; self.nodes.len()];
        let mut made_params: Vec<Vec<bool>> =
            self.blocks.iter().map(|b| vec![false; b.depth]).collect();
        let mut work: Vec<(usize, usize)> = Vec::new();
        let take = |made: &mut Vec<bool>,
                    made_params: &mut Vec<Vec<bool>>,
                    work: &mut Vec<(usize, usize)>,
                    b: usize,
                    v: Value| match v {
            Value::Node(id) => made[id as usize] = true,
            Value::Param(k) => {
                if let Some(m) = made_params[b].get_mut(k as usize)
                    && !*m
                {
                    *m = true;
                    work.push((b, k as usize));
                }
            }
        };
        for s in &sends {
            if s.object.0
                && let Some(v) = s.receiver
            {
                take(&mut made, &mut made_params, &mut work, s.block, v);
            }
            if s.object.1 {
                for &v in &s.arguments {
                    take(&mut made, &mut made_params, &mut work, s.block, v);
                }
            }
        }
        for (b, block) in self.blocks.iter().enumerate() {
            for node in &self.nodes[block.nodes.clone()] {
                match node.op {
                    Op::Indirect { vector, .. } => {
                        take(&mut made, &mut made_params, &mut work, b, vector)
                    }
                    Op::Copied { closure, .. } => {
                        take(&mut made, &mut made_params, &mut work, b, closure)
                    }
                    Op::Made { copied } => {
                        if let Some(state) = &node.state {
                            for &v in &state.slots[state.slots.len().checked_sub(copied)?..] {
                                take(&mut made, &mut made_params, &mut work, b, v);
                            }
                        }
                    }
                    Op::SetIndirect { vector, value, .. } => {
                        take(&mut made, &mut made_params, &mut work, b, vector);
                        take(&mut made, &mut made_params, &mut work, b, value);
                    }
                    _ => {}
                }
            }
            match &block.end {
                End::Branch { state, .. } => {
                    if let Some(&v) = state.slots.last() {
                        take(&mut made, &mut made_params, &mut work, b, v);
                    }
                }
                End::Return(Answer::Value(v))
                | End::Home {
                    answer: Answer::Value(v),
                    ..
                } => take(&mut made, &mut made_params, &mut work, b, *v),
                _ => {}
            }
            // An inlined method's receiver is its frame's.
            for &(_, edge, scope) in &block.inlined {
                if let Some(&v) = block.edges.get(edge)?.slots.get(self.scopes[scope].bp) {
                    take(&mut made, &mut made_params, &mut work, b, v);
                }
            }
        }
        // And whatever may be one of those.
        while let Some((t, k)) = work.pop() {
            for (p, block) in self.blocks.iter().enumerate() {
                for e in block.edges.iter().filter(|e| e.to == t) {
                    if let Some(&v) = e.slots.get(k) {
                        take(&mut made, &mut made_params, &mut work, p, v);
                    }
                }
            }
        }
        self.floats = nodes
            .iter()
            .zip(&made)
            .map(|(&float, &made)| match (float, made) {
                (false, _) => 0,
                (true, false) => 1,
                (true, true) => 2,
            })
            .collect();
        for (block, float) in self.blocks.iter_mut().zip(params) {
            block.float = float;
        }
        self.runs();
        Some(())
    }

    /// Finds the runs of sends that each answer a number
    /// ([`Graph::covered`]): blocks that follow one another with no other
    /// way in but from the frame, each ending with such a send and doing
    /// nothing before it that allocates or calls. A send counts at most
    /// [`RUN_COUNTS`] allocations, and a run has at most [`MAX_RUN`]
    /// sends.
    fn runs(&mut self) {
        let mut into = vec![0usize; self.blocks.len()];
        for block in &self.blocks {
            for e in &block.edges {
                into[e.to] += 1;
            }
        }
        // A block's send that answers a number, the block going straight
        // on to the next.
        let tail = |g: &Graph, b: usize| -> Option<usize> {
            let block = &g.blocks[b];
            let last = block.nodes.clone().next_back()?;
            let sends = matches!(g.nodes[last].op, Op::Small { .. } | Op::Send { .. });
            let on = matches!(block.end, End::Jump(_));
            (sends
                && on
                && g.floats[last] == 1
                && block.edges.len() == 1
                && block.inlined.is_empty())
            .then_some(last)
        };
        let quiet = |g: &Graph, b: usize| {
            let nodes = g.blocks[b].nodes.clone();
            let before = nodes.end.saturating_sub(1);
            (nodes.start..before)
                .all(|id| !matches!(g.nodes[id].op, Op::Made { .. } | Op::SetIndirect { .. }))
        };
        // The block that follows `b` in a run.
        let follows = |g: &Graph, b: usize| -> Option<usize> {
            tail(g, b)?;
            let to = g.blocks[b].edges[0].to;
            let same = g.blocks[to].scope == g.blocks[b].scope && g.blocks[to].ip > g.blocks[b].ip;
            (same && into[to] == 1 && tail(g, to).is_some() && quiet(g, to)).then_some(to)
        };
        self.covered = vec![false; self.nodes.len()];
        self.ahead = vec![0; self.nodes.len()];
        let mut led = vec![false; self.blocks.len()];
        for b in 0..self.blocks.len() {
            if let Some(to) = follows(self, b) {
                led[to] = true;
            }
        }
        for (first, &led) in led.iter().enumerate() {
            if led || tail(self, first).is_none() {
                continue;
            }
            let mut run = vec![first];
            while let Some(to) = follows(self, *run.last().unwrap_or(&first)) {
                run.push(to);
            }
            for part in run.chunks(MAX_RUN) {
                for (i, &b) in part.iter().enumerate() {
                    let Some(node) = tail(self, b) else { continue };
                    let after = (part.len() - 1 - i) as u8 * RUN_COUNTS;
                    self.ahead[node] = after;
                    if i > 0 {
                        self.covered[node] = true;
                        self.blocks[b].promise = after + RUN_COUNTS;
                    }
                }
            }
        }
    }

    /// Offers, for each send not looked at yet that calls a closure made
    /// by a known instruction, the closure's body for inlining.
    fn closures(&mut self, unit: &Unit, candidates: &mut impl Extend<Candidate>) {
        if self.known(unit).is_none() {
            return;
        }
        for b in 0..self.blocks.len() {
            if self.blocks[b].seen {
                continue;
            }
            self.blocks[b].seen = true;
            let block = &self.blocks[b];
            let scope = &self.scopes[block.scope];
            // One level deeper than methods go: a closure's body is where
            // the work of a loop is.
            if scope.weight > MAX_LEVELS || scope.level >= MAX_DEPTH {
                continue;
            }
            let Some(u) = self.unit_of(unit, block.scope) else {
                continue;
            };
            let Some(id) = block.nodes.clone().last() else {
                continue;
            };
            let (Op::Send { site, taken }, Some(state)) =
                (self.nodes[id].op, self.nodes[id].state.clone())
            else {
                continue;
            };
            let s = &u.sites[site];
            let Some(case) = s.cases.iter().position(|c| c.action == Action::Value) else {
                continue;
            };
            if !s.ordinary || taken != s.args + 1 {
                continue;
            }
            let Some(&Value::Param(k)) = state.slots.get(state.slots.len() - taken) else {
                continue;
            };
            let Some(made) = block.known[k as usize] else {
                continue;
            };
            // The scope that made it is still running here: the body
            // takes its receiver from it.
            if made.0 != 0 && !self.chain(block.scope).contains(&made.0) {
                continue;
            }
            let Some(maker) = self.unit_of(unit, made.0) else {
                continue;
            };
            if (maker.bytes[made.1 + 1] & 15) as usize != s.args {
                continue;
            }
            let next = state.ip + instruction_length(u.bytes[state.ip]);
            let nil = self.node(Op::Nil, None);
            candidates.extend([Candidate {
                block: b,
                case,
                inline: 0,
                closure: Some(made),
                state,
                ordinary: true,
                receiver: nil,
                nil,
                next,
            }]);
        }
    }

    /// Finds, for each block, the slots whose value on entry it needs.
    fn live(&mut self) {
        for b in 0..self.blocks.len() {
            let block = &self.blocks[b];
            let mut live = vec![false; block.depth];
            let mut used = |v: Value| {
                if let Value::Param(k) = v {
                    live[k as usize] = true;
                }
            };
            // Leaving an inlined method takes its receiver, and those of
            // the methods it is inlined in, for their frames.
            let receivers: Vec<usize> = self
                .chain(block.scope)
                .iter()
                .map(|&s| self.scopes[s].bp)
                .collect();
            let written = |state: &State, used: &mut dyn FnMut(Value)| {
                for (k, &v) in state.slots.iter().enumerate() {
                    if block.dirty(k, v) || receivers.contains(&k) {
                        used(v);
                    }
                }
            };
            for node in &self.nodes[block.nodes.clone()] {
                match node.op {
                    Op::Small { x, y, .. } => {
                        used(x);
                        used(y);
                    }
                    Op::Indirect { vector, .. } => used(vector),
                    Op::Copied { closure, .. } => used(closure),
                    Op::Made { copied } => {
                        if let Some(state) = &node.state {
                            let from = state.slots.len() - copied;
                            state.slots[from..].iter().for_each(|&v| used(v));
                        }
                    }
                    Op::SetIndirect { vector, value, .. } => {
                        used(vector);
                        used(value);
                    }
                    Op::Send { taken, .. } => {
                        if let Some(state) = &node.state {
                            let from = state.slots.len() - taken;
                            state.slots[from..].iter().for_each(|&v| used(v));
                        }
                    }
                    _ => {}
                }
                if let Some(state) = &node.state {
                    written(state, &mut used);
                }
            }
            match &block.end {
                End::Branch { state, .. } => {
                    if let Some(&v) = state.slots.last() {
                        used(v);
                    }
                    written(state, &mut used);
                }
                End::Out { state, .. } | End::Closure { state, .. } => written(state, &mut used),
                End::Home { answer, state } => {
                    if let Answer::Value(v) = answer {
                        used(*v);
                    }
                    written(state, &mut used);
                }
                End::Return(Answer::Value(v)) => used(*v),
                End::Return(_) | End::Jump(_) | End::Framed(_) => {}
            }
            self.blocks[b].live = live;
        }
        loop {
            let mut changed = false;
            for p in (0..self.blocks.len()).rev() {
                for e in 0..self.blocks[p].edges.len() {
                    let t = self.blocks[p].edges[e].to;
                    for k in 0..self.blocks[t].depth {
                        if self.blocks[t].live[k]
                            && let Some(&Value::Param(j)) = self.blocks[p].edges[e].slots.get(k)
                            && !self.blocks[p].live[j as usize]
                        {
                            self.blocks[p].live[j as usize] = true;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
}
