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
//! - A send whose site has feedback is a node ([`Op::Send`]) with the
//!   receiver and arguments as values. Where the feedback's case needs no
//!   frame (an accessor, a native done in line) the answer is a value
//!   like any other and the frame is not touched; where it calls a method
//!   or a closure, the frame is written just before the call.
//!
//! Each point where compiled code can leave carries a [`State`]: the
//! instruction, and the value of every slot there. It says what the
//! interpreter's frame must hold at that point; what is already there
//! ([`Block::clean`]) need not be written.
//!
//! Every block's first instruction is an entry of the compiled code (the
//! frame's slots are read as the parameters), and so is every instruction
//! that ends a block with [`End::Out`] (the frame holds everything
//! already). A send with feedback starts a block, so it is an entry. The
//! instructions between are not: a frame the interpreter stopped at one of
//! them goes on interpreted.

use std::ops::Range;

use eurasia_core::bytecode::{instruction_length, op};

use crate::jit::{Flow, NO_ENTRY, Unit, effect};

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
    /// The frame's mixin.
    Mixin,
    /// A SmallInteger.
    Integer(i64),
    /// A literal of the method.
    Literal(usize),
    /// A parameter of the frame, counted from the last. A frame with fewer
    /// leaves to the interpreter ([`Node::state`]).
    Parameter(usize),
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
    /// native done in line), the answer is computed from those values;
    /// otherwise the send happens on the frame, and the code goes on at
    /// the next instruction from what the frame holds. The node is its
    /// block's first and last; the block ends with [`End::Framed`] if no
    /// case can answer without the frame.
    Send {
        /// The site, by its index among the method's.
        site: usize,
        /// How many slots the send takes.
        taken: usize,
    },
}

/// The interpreter's frame at an instruction: what each slot holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct State {
    /// The instruction.
    pub ip: usize,
    /// The locals, then the operands.
    pub slots: Vec<Value>,
}

/// An operation.
#[derive(Clone, Debug)]
pub struct Node {
    /// What it computes.
    pub op: Op,
    /// For an operation that may leave or call out: the frame before it.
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

/// How a block ends.
#[derive(Clone, Debug)]
pub enum End {
    /// On to the block at the instruction given, with [`Block::out`].
    Jump(usize),
    /// A branch on the top operand, which the state still holds: to
    /// `taken` if it is the boolean `on`, to `fall` if it is the other,
    /// with [`Block::out`]. Anything else leaves to the interpreter.
    Branch {
        /// See [`End::Branch`].
        on: bool,
        /// See [`End::Branch`].
        taken: usize,
        /// See [`End::Branch`].
        fall: usize,
        /// The frame before the branch.
        state: State,
    },
    /// After a send ([`Op::Send`]) none of whose cases is done without
    /// the frame: the code goes on at the instruction given from what the
    /// frame holds, and no slot is passed on.
    Framed(usize),
    /// A return from the frame.
    Return(Answer),
    /// The instruction of `state` happens on the frame: a send, or
    /// anything else that may call out. The code then goes on at `next`
    /// from what the frame holds, if it goes on in this frame at all.
    Out {
        /// The frame before the instruction.
        state: State,
        /// Where the frame goes on, if the instruction says.
        next: Option<usize>,
    },
}

/// A straight run of instructions.
#[derive(Clone, Debug)]
pub struct Block {
    /// Its first instruction.
    pub ip: usize,
    /// How many slots the frame has there.
    pub depth: usize,
    /// Its nodes, in order.
    pub nodes: Range<usize>,
    /// How it ends.
    pub end: End,
    /// The slots where it ends, for [`End::Jump`] and [`End::Branch`].
    pub out: Vec<Value>,
    /// The slots it takes as parameters: those whose value on entry it
    /// uses, writes to the frame or passes on.
    pub live: Vec<bool>,
    /// The slots the frame is known to hold on entry, whichever way the
    /// block is entered.
    pub clean: Vec<bool>,
}

impl Block {
    /// Whether slot `k`, holding `v`, must be written to the frame before
    /// the code leaves this block.
    pub fn dirty(&self, k: usize, v: Value) -> bool {
        v != Value::Param(k as u16) || !self.clean[k]
    }

    /// The blocks this one passes its slots on to.
    fn successors(&self) -> [Option<usize>; 2] {
        match self.end {
            End::Jump(t) => [Some(t), None],
            End::Branch { taken, fall, .. } => [Some(taken), Some(fall)],
            End::Framed(_) | End::Return(_) | End::Out { .. } => [None, None],
        }
    }
}

/// A method's graph.
#[derive(Clone, Debug)]
pub struct Graph {
    /// The blocks, by first instruction.
    pub blocks: Vec<Block>,
    /// The nodes.
    pub nodes: Vec<Node>,
    /// For each instruction, the block that starts there.
    pub at: Vec<Option<u32>>,
    /// For each instruction, whether it ends its block with [`End::Out`].
    pub out: Vec<bool>,
    /// For each instruction, whether running code comes to it from the
    /// frame: the method's first, a closure's first, and the one after an
    /// instruction that may happen on the frame. Elsewhere the frame's
    /// slots are read only when the code is entered from outside.
    pub warm: Vec<bool>,
}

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

impl Graph {
    /// The graph of `u`, whose reachable instructions have the operand
    /// depths given ([`crate::jit`]'s `depths`); `None` if the bytecode is
    /// not what the compiler takes.
    pub(crate) fn build(u: &Unit, depth: &[u16]) -> Option<Graph> {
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
        let mut g = Graph {
            blocks: Vec::new(),
            nodes: Vec::new(),
            at: vec![None; n],
            out: vec![false; n],
            warm,
        };
        for start in 0..n {
            if leader[start] {
                g.at[start] = Some(g.blocks.len() as u32);
                let block = g.block(u, depth, &leader, start)?;
                g.blocks.push(block);
            }
        }
        g.clean();
        g.live();
        Some(g)
    }

    /// Whether compiled code can be entered at the instruction.
    pub fn entry(&self, ip: usize) -> bool {
        self.at[ip].is_some() || self.out[ip]
    }

    fn node(&mut self, op: Op, state: Option<State>) -> Value {
        self.nodes.push(Node { op, state });
        Value::Node(self.nodes.len() as u32 - 1)
    }

    fn block(&mut self, u: &Unit, depth: &[u16], leader: &[bool], start: usize) -> Option<Block> {
        let bytes = u.bytes;
        let entry = depth[start] as usize;
        let mut slots: Vec<Value> = (0..entry).map(|k| Value::Param(k as u16)).collect();
        let first = self.nodes.len();
        let mut ip = start;
        let end = loop {
            let opcode = bytes[ip];
            let len = instruction_length(opcode);
            let next = ip + len;
            let d = slots.len();
            if d != depth[ip] as usize {
                return None;
            }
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
                    let (x, y) = (slots[d.checked_sub(2)?], slots[d - 1]);
                    let k = opcode - 176;
                    let v = self.node(Op::Small { k, x, y }, Some(state(&slots)));
                    slots.truncate(d - 2);
                    slots.push(v);
                    break End::Jump(next);
                }
                Kind::Send(site) => {
                    let (taken, _, _) = effect(u, ip)?;
                    let op = Op::Send { site, taken };
                    let v = self.node(op, Some(state(&slots)));
                    slots.truncate(d.checked_sub(taken)?);
                    slots.push(v);
                    let s = &u.sites[site];
                    let direct = s.cases.iter().any(|c| !c.action.on_frame())
                        || (s.mega != 0 && s.args <= 1);
                    break if direct {
                        End::Jump(next)
                    } else {
                        End::Framed(next)
                    };
                }
                Kind::End => match opcode {
                    0..=31 | op::BRANCH_BACK | op::BRANCH => {
                        let Flow::Jump(target) = flow else {
                            return None;
                        };
                        break End::Jump(target);
                    }
                    32..=63 | op::BRANCH_IF_TRUE | op::BRANCH_IF_FALSE => {
                        let Flow::Branch(taken) = flow else {
                            return None;
                        };
                        let state = state(&slots);
                        slots.pop()?;
                        break End::Branch {
                            on: matches!(opcode, 32..=47 | op::BRANCH_IF_TRUE),
                            taken,
                            fall: next,
                            state,
                        };
                    }
                    op::RETURN_NIL => break End::Return(Answer::Nil),
                    op::RETURN_FALSE => break End::Return(Answer::False),
                    op::RETURN_TRUE => break End::Return(Answer::True),
                    op::RETURN_SELF => break End::Return(Answer::Receiver),
                    op::RETURN_TOP => break End::Return(Answer::Value(*slots.last()?)),
                    _ => {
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
                        let v = self.node(Op::Parameter(p), Some(state(&slots)));
                        slots.push(v);
                    }
                    120..=127 | op::PUSH_LOCAL => {
                        let i = local(opcode, op::PUSH_LOCAL, b1, d)?;
                        slots.push(slots[i]);
                    }
                    128..=135 | op::POP_INTO_LOCAL => {
                        let i = local(opcode, op::POP_INTO_LOCAL, b1, d.checked_sub(1)?)?;
                        slots[i] = slots.pop()?;
                    }
                    136..=143 | op::STORE_INTO_LOCAL => {
                        let i = local(opcode, op::STORE_INTO_LOCAL, b1, d)?;
                        slots[i] = *slots.last()?;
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
                        let v = self.node(Op::Literal(i), None);
                        slots.push(v);
                    }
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
                                _ => Op::Mixin,
                            },
                            None,
                        );
                        slots.push(v);
                    }
                    op::POP => {
                        slots.pop()?;
                    }
                    op::DUP => slots.push(*slots.last()?),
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
                break End::Jump(ip);
            }
        };
        Some(Block {
            ip: start,
            depth: entry,
            nodes: first..self.nodes.len(),
            end,
            out: slots,
            live: vec![false; entry],
            clean: vec![true; entry],
        })
    }

    fn index(&self, ip: usize) -> usize {
        self.at[ip].expect("a block") as usize
    }

    /// Finds, for each block, the slots the frame holds on entry: those
    /// every edge into it leaves as the block before found them. (Entered
    /// from outside, or after an instruction that happened on the frame,
    /// the frame holds them all.)
    fn clean(&mut self) {
        loop {
            let mut changed = false;
            for p in 0..self.blocks.len() {
                for target in self.blocks[p].successors().into_iter().flatten() {
                    let t = self.index(target);
                    for k in 0..self.blocks[t].depth {
                        let from = &self.blocks[p];
                        let kept =
                            from.out.get(k) == Some(&Value::Param(k as u16)) && from.clean[k];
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
            let written = |state: &State, used: &mut dyn FnMut(Value)| {
                for (k, &v) in state.slots.iter().enumerate() {
                    if block.dirty(k, v) {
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
                End::Out { state, .. } => written(state, &mut used),
                End::Return(Answer::Value(v)) => used(*v),
                End::Return(_) | End::Jump(_) | End::Framed(_) => {}
            }
            self.blocks[b].live = live;
        }
        loop {
            let mut changed = false;
            for p in (0..self.blocks.len()).rev() {
                for target in self.blocks[p].successors().into_iter().flatten() {
                    let t = self.index(target);
                    for k in 0..self.blocks[t].depth {
                        if self.blocks[t].live[k]
                            && let Some(&Value::Param(j)) = self.blocks[p].out.get(k)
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
