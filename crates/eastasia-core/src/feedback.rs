// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! What the interpreter learns about a method as it runs it (design,
//! section 6): for each send site, the lineages of the receivers seen and
//! what each ran, up to [`POLYMORPHISM`] of them. The same entries are the
//! interpreter's inline caches, and they are what the optimizing compiler
//! will read.
//!
//! A method's feedback is kept with its code ([`crate::object`]'s code
//! table), and goes when the code does. It refers to methods, which it does
//! not keep alive, and to lineages by id:
//! - a case is recorded only for a method that is old, so a minor
//!   collection neither moves nor frees anything a case refers to;
//! - after a full collection the interpreter drops the cases whose method
//!   or lineage died, and follows the methods that moved
//!   ([`Feedback::after_full_collection`]), before a lineage id is reused;
//! - a change to the program makes every method's feedback out of date at
//!   once: the interpreter's epoch moves on ([`Feedback::epoch`]).
//!
//! **Not yet per actor**, as the design has it: there is one thread.

use alloc::boxed::Box;
use alloc::vec::Vec;

use eurasia_core::bytecode::{instruction_length, op};
use eurasia_core::object::MethodHeader;

use crate::value::Value;

/// The most lineages a send site records before it is megamorphic.
pub const POLYMORPHISM: usize = 4;

/// The most levels out a cached send finds its receiver by lineage.
pub(crate) const MAX_LEVELS: usize = 4;

/// The lineage of SmallIntegers, not yet asked of the heap.
pub(crate) const UNKNOWN_LINEAGE: u32 = u32::MAX;

/// The lineage of a case that is empty: no object has it.
const NO_LINEAGE: u32 = u32::MAX - 1;

/// `site_at`'s entry for an instruction that is not a send.
const NO_SITE: u16 = u16::MAX;

/// `site_at`'s entry for a send that has recorded nothing: it has no site
/// yet.
const UNREACHED: u16 = u16::MAX - 1;

/// How to find an enclosing object `n` levels out from a receiver, and what
/// makes it the right one for a cached target (design, section 5.3). At
/// each level: from the class of the object so far, `hops` superclasses up,
/// is the application of the sending mixin at that level; its enclosing
/// object is the next object, which must have the lineage in `lineages`.
/// The hops follow from the lineage of the object before, and the method
/// found from the lineage of the last, so nothing here depends on which
/// classes they are.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Levels {
    pub(crate) n: u8,
    pub(crate) hops: [u8; MAX_LEVELS],
    pub(crate) lineages: [u32; MAX_LEVELS],
}

impl Levels {
    /// These levels and one more; `None` if that is too many or too far.
    pub(crate) fn with(mut self, hops: usize, lineage: u32) -> Option<Levels> {
        let n = self.n as usize;
        if n == MAX_LEVELS || hops > 255 || lineage == 0 || lineage == UNKNOWN_LINEAGE {
            return None;
        }
        self.hops[n] = hops as u8;
        self.lineages[n] = lineage;
        self.n += 1;
        Some(self)
    }
}

/// Where a send's receiver comes from, once its method is found.
#[derive(Clone, Copy, Debug)]
pub(crate) enum How {
    /// Already on the stack, below the arguments (an ordinary send).
    Present,
    /// The sending frame's receiver, inserted below the arguments.
    Frame,
    /// An object enclosing the sending frame's receiver, inserted below
    /// the arguments.
    Enclosing(Levels),
}

/// One lineage seen at a send site, and what the send ran for it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Case {
    /// The lineage of the receiver (the one on the stack, for an ordinary
    /// send; else the sending frame's).
    pub(crate) lineage: u32,
    /// For [`How::Enclosing`]: the class id of the last receiver, the
    /// number of the collection after which it was noted, and the object
    /// found for it. A class's enclosing objects do not change, and the
    /// class id and the object are good until the next collection.
    pub(crate) memo_class: u32,
    pub(crate) memo_stamp: u32,
    pub(crate) memo_object: Value,
    pub(crate) method: Value,
    pub(crate) header: MethodHeader,
    /// For an accessor, the absolute index of its slot in the object it
    /// runs with.
    pub(crate) slot: Option<usize>,
    pub(crate) how: How,
}

/// A send site of a method.
#[derive(Clone, Debug)]
pub(crate) struct Site {
    /// The cases, the first `n` of them in use.
    pub(crate) cases: [Case; POLYMORPHISM],
    pub(crate) n: u8,
    /// The send's arguments, and whether its receiver is on the stack;
    /// known once a case is.
    pub(crate) args: u8,
    pub(crate) ordinary: bool,
    /// More lineages were seen than there are cases.
    pub(crate) megamorphic: bool,
    /// For a megamorphic site of compiled code: its number in the table
    /// the code looks up what the site ran (`jit::Mega`). Else 0.
    pub(crate) mega: u32,
    /// A send here ran something a case cannot say: a
    /// #doesNotUnderstand:, a method not yet old, a receiver without a
    /// lineage, an enclosing object too far out.
    pub(crate) other: bool,
}

impl Site {
    fn new(header: MethodHeader) -> Site {
        let zero = Value::small_integer(0).expect("small");
        Site {
            cases: [Case {
                lineage: NO_LINEAGE,
                memo_class: 0,
                memo_stamp: 0,
                memo_object: zero,
                method: zero,
                header,
                slot: None,
                how: How::Present,
            }; POLYMORPHISM],
            n: 0,
            args: u8::MAX,
            ordinary: false,
            megamorphic: false,
            mega: 0,
            other: false,
        }
    }

    /// The index of the case for `lineage`, if there is one.
    #[inline(always)]
    pub(crate) fn case_for(&self, lineage: u32) -> Option<usize> {
        // Most sites have one case.
        if self.cases[0].lineage == lineage {
            return Some(0);
        }
        (1..self.n as usize).find(|&i| self.cases[i].lineage == lineage)
    }

    /// Records that a send here, of `args` arguments, to a receiver of
    /// `lineage` ran `case`. Answers whether that is news for code
    /// compiled from the site: a lineage it had not seen.
    pub(crate) fn record(&mut self, args: usize, ordinary: bool, case: Case) -> bool {
        let Ok(args) = u8::try_from(args) else {
            self.other = true;
            return false;
        };
        (self.args, self.ordinary) = (args, ordinary);
        if let Some(i) = self.case_for(case.lineage) {
            self.cases[i] = case;
            false
        } else if (self.n as usize) < POLYMORPHISM {
            self.cases[self.n as usize] = case;
            self.n += 1;
            true
        } else {
            let news = !self.megamorphic;
            self.megamorphic = true;
            news
        }
    }
}

/// What the interpreter has learned about one method's code.
#[derive(Clone, Debug)]
pub(crate) struct Feedback {
    /// The interpreter's epoch when this was learned: a change to the
    /// program makes it out of date.
    pub(crate) epoch: u32,
    /// For each byte of the code, the index in `sites` of the send that
    /// starts there, if one does and has recorded something.
    site_at: Box<[u16]>,
    /// The sites of the sends that have recorded something.
    pub(crate) sites: Vec<Site>,
}

impl Feedback {
    /// Empty feedback for `code`.
    pub(crate) fn new(code: &[u8], epoch: u32) -> Feedback {
        let mut site_at = alloc::vec![NO_SITE; code.len()].into_boxed_slice();
        let mut ip = 0;
        while ip < code.len() {
            let opcode = code[ip];
            let is_send = matches!(opcode, 64..=111 | 176..=207)
                || matches!(
                    opcode,
                    op::ORDINARY_SEND
                        | op::SELF_SEND
                        | op::SUPER_SEND
                        | op::IMPLICIT_RECEIVER_SEND
                        | op::OUTER_SEND
                );
            if is_send {
                site_at[ip] = UNREACHED;
            }
            ip += instruction_length(opcode);
        }
        Feedback {
            epoch,
            site_at,
            sites: Vec::new(),
        }
    }

    /// The index of the site of the send at `ip`, if it has one.
    #[inline(always)]
    pub(crate) fn site_at(&self, ip: usize) -> Option<usize> {
        match self.site_at.get(ip) {
            Some(&k) if k < UNREACHED => Some(k as usize),
            _ => None,
        }
    }

    /// The site of the send at `ip`, made if this is the first time it
    /// records something (`header`: any method header, to fill it with).
    /// `None` if no send is there.
    pub(crate) fn site_to_record(&mut self, ip: usize, header: MethodHeader) -> Option<&mut Site> {
        let at = self.site_at.get_mut(ip)?;
        if *at == NO_SITE {
            return None;
        }
        if *at == UNREACHED {
            if self.sites.len() >= UNREACHED as usize {
                return None;
            }
            *at = self.sites.len() as u16;
            self.sites.push(Site::new(header));
        }
        Some(&mut self.sites[*at as usize])
    }

    /// Forgets every case: the program changed. The epoch is now `epoch`.
    pub(crate) fn reset(&mut self, epoch: u32) {
        self.epoch = epoch;
        self.sites.clear();
        for at in &mut self.site_at {
            if *at != NO_SITE {
                *at = UNREACHED;
            }
        }
    }

    /// After a full collection: `moved` is where a method is now (`None`
    /// if it died), `live` whether a lineage still is one. A case whose
    /// method or lineage is gone goes.
    pub(crate) fn after_full_collection(
        &mut self,
        moved: impl Fn(Value) -> Option<Value>,
        live: impl Fn(u32) -> bool,
    ) {
        for site in &mut self.sites {
            if site.n == 0 {
                continue;
            }
            let mut kept = 0;
            for i in 0..site.n as usize {
                let mut case = site.cases[i];
                let levels_live = match case.how {
                    How::Enclosing(l) => l.lineages[..l.n as usize].iter().all(|&x| live(x)),
                    _ => true,
                };
                if let Some(method) = moved(case.method)
                    && live(case.lineage)
                    && levels_live
                {
                    case.method = method;
                    site.cases[kept] = case;
                    kept += 1;
                }
            }
            for case in &mut site.cases[kept..] {
                case.lineage = NO_LINEAGE;
            }
            site.n = kept as u8;
        }
    }

    /// Forgets the cases that name a lineage that `gone` says is one a
    /// change to the program made wrong.
    pub(crate) fn forget(&mut self, gone: impl Fn(u32) -> bool) {
        for site in &mut self.sites {
            let mut kept = 0;
            for i in 0..site.n as usize {
                let case = site.cases[i];
                let levels_gone = match case.how {
                    How::Enclosing(l) => l.lineages[..l.n as usize].iter().any(|&x| gone(x)),
                    _ => false,
                };
                if !gone(case.lineage) && !levels_gone {
                    site.cases[kept] = case;
                    kept += 1;
                }
            }
            for case in &mut site.cases[kept..] {
                case.lineage = NO_LINEAGE;
            }
            site.n = kept as u8;
        }
    }

    /// The number of sends that recorded no case, one, several, and more
    /// than fit.
    pub(crate) fn census(&self) -> [usize; 4] {
        let mut census = [0; 4];
        census[0] = self.site_at.iter().filter(|&&at| at == UNREACHED).count();
        for site in &self.sites {
            let kind = match (site.megamorphic, site.n) {
                (true, _) => 3,
                (false, 0) => 0,
                (false, 1) => 1,
                (false, _) => 2,
            };
            census[kind] += 1;
        }
        census
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eurasia_core::object::{Access, MethodKind};

    fn header() -> MethodHeader {
        MethodHeader {
            kind: MethodKind::Ordinary,
            access: Access::Public,
            arg_count: 0,
            local_count: 0,
            native: 0,
            slot: 0,
        }
    }

    fn case(lineage: u32, method: i64) -> Case {
        Case {
            lineage,
            memo_class: 0,
            memo_stamp: 0,
            memo_object: Value::small_integer(0).unwrap(),
            method: Value::small_integer(method).unwrap(),
            header: header(),
            slot: None,
            how: How::Present,
        }
    }

    #[test]
    fn a_site_is_made_for_each_send_and_for_nothing_else() {
        // push self; send (short, ordinary); a three-byte ordinary send; return.
        let code = [112, 64, op::ORDINARY_SEND, 0, 0, 208];
        let mut f = Feedback::new(&code, 0);
        // A send has a site once it records something.
        assert_eq!((f.site_at(1), f.site_at(2)), (None, None));
        assert_eq!(f.census(), [2, 0, 0, 0]);
        f.site_to_record(2, header())
            .unwrap()
            .record(0, true, case(1, 1));
        assert_eq!((f.site_at(1), f.site_at(2)), (None, Some(0)));
        assert_eq!(f.census(), [1, 1, 0, 0]);
        // Not the send's operands, the other instructions or beyond the code.
        for ip in [0, 3, 4, 5, 6, 100] {
            assert!(f.site_to_record(ip, header()).is_none());
            assert_eq!(f.site_at(ip), None);
        }
    }

    #[test]
    fn a_site_records_lineages_until_it_is_megamorphic() {
        let mut f = Feedback::new(&[64], 0);
        let site = f.site_to_record(0, header()).unwrap();
        // No lineage matches an empty site, the SmallIntegers' unknown one
        // included.
        assert_eq!(site.case_for(UNKNOWN_LINEAGE), None);
        assert_eq!(site.case_for(0), None);
        for lineage in 1..=POLYMORPHISM as u32 {
            site.record(1, true, case(lineage, i64::from(lineage)));
            assert_eq!(site.case_for(lineage), Some(lineage as usize - 1));
        }
        assert!(!site.megamorphic);
        // A lineage seen again replaces its case.
        site.record(1, true, case(2, 20));
        assert_eq!(site.cases[1].method, Value::small_integer(20).unwrap());
        assert_eq!(site.n as usize, POLYMORPHISM);
        // One more is one too many; the cases stay.
        site.record(1, true, case(99, 99));
        assert!(site.megamorphic);
        assert_eq!(site.case_for(99), None);
        assert_eq!(site.case_for(1), Some(0));
        assert_eq!(f.census(), [0, 0, 0, 1]);
        f.reset(1);
        assert_eq!((f.epoch, f.census()), (1, [1, 0, 0, 0]));
        assert_eq!(f.site_at(0), None);
    }

    #[test]
    fn a_full_collection_drops_cases_of_dead_methods_and_lineages() {
        let mut f = Feedback::new(&[64], 0);
        for lineage in 1..=4 {
            f.site_to_record(0, header()).unwrap().record(
                0,
                true,
                case(lineage, i64::from(lineage)),
            );
        }
        // Method 2 died, lineage 3 died, the others moved.
        f.after_full_collection(
            |m| {
                let n = m.as_small_integer().unwrap();
                (n != 2).then(|| Value::small_integer(n + 100).unwrap())
            },
            |lineage| lineage != 3,
        );
        let site = &f.sites[0];
        assert_eq!(site.n, 2);
        assert_eq!(site.case_for(1), Some(0));
        assert_eq!(site.case_for(4), Some(1));
        assert_eq!(site.case_for(2), None);
        assert_eq!(site.case_for(3), None);
        assert_eq!(site.cases[1].method, Value::small_integer(104).unwrap());
    }
}
