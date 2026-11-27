// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! Lineages (design, section 5.3). Each instance of an outer class has its
//! own class objects for its nested classes. Two such classes apply the
//! same mixins in the same order, so they have the same methods, lookup
//! results and slot layout, and differ only in their enclosing objects. A
//! **lineage** is the shared part: the mixins from a class up to the root.
//! Inline caches and guards test an object's lineage, which is in its
//! header, and compiled code is customized by it.

use std::collections::HashMap;

use crate::value::Value;

/// The interned lineages of a cohort. Id 0 is no lineage (an object whose
/// class is not a class or metaclass). A lineage does not keep its mixins
/// alive: the classes that have it do, and it goes when a mixin of its
/// chain does.
#[derive(Default)]
pub struct Lineages {
    /// Each lineage's chain, by id minus one; empty for an id that is free.
    chains: Vec<Vec<Value>>,
    ids: HashMap<Vec<Value>, u32>,
    free: Vec<u32>,
    /// The ids of lineages that died in a collection that left the
    /// interpreter's feedback alone. It may still name them; a full
    /// collection that cleans it ([`crate::feedback`]) releases them.
    limbo: Vec<u32>,
    /// The lineages made since the last collection: only their mixins can
    /// be young.
    recent: Vec<u32>,
    /// The ids that may be given out again and were not yet reported
    /// ([`Lineages::take_released`]).
    released: Vec<u32>,
}

impl Lineages {
    /// The id of the lineage with this chain of mixins, a class's own
    /// mixin first.
    pub fn intern(&mut self, chain: Vec<Value>) -> u32 {
        if chain.is_empty() {
            return 0;
        }
        if let Some(&id) = self.ids.get(&chain) {
            return id;
        }
        let id = match self.free.pop() {
            Some(id) => {
                self.chains[id as usize - 1] = chain.clone();
                id
            }
            None => {
                self.chains.push(chain.clone());
                u32::try_from(self.chains.len()).expect("lineage ids in range")
            }
        };
        self.ids.insert(chain, id);
        self.recent.push(id);
        id
    }

    /// The mixins of lineage `id`, a class's own mixin first.
    pub fn chain(&self, id: u32) -> &[Value] {
        match id {
            0 => &[],
            _ => &self.chains[id as usize - 1],
        }
    }

    /// Every mixin of every lineage, with repeats.
    pub fn mixins(&self) -> impl Iterator<Item = Value> + '_ {
        self.chains.iter().flatten().copied()
    }

    /// Every lineage's id and chain (empty for an id that is free).
    pub(crate) fn chains(&self) -> impl Iterator<Item = (u32, &[Value])> + '_ {
        self.chains
            .iter()
            .enumerate()
            .map(|(i, c)| (i as u32 + 1, c.as_slice()))
    }

    /// The ids released since this was last asked: each may now come to
    /// name another lineage, so nothing may go on naming it.
    pub(crate) fn take_released(&mut self) -> Vec<u32> {
        core::mem::take(&mut self.released)
    }

    /// The number of lineages.
    pub fn len(&self) -> usize {
        self.chains.len() - self.free.len() - self.limbo.len()
    }

    /// The largest id given out so far.
    pub(crate) fn len_with_free(&self) -> usize {
        self.chains.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// After a collection: every mixin is replaced by its image under
    /// `moved`, and a lineage with a mixin that has none is dropped. With
    /// `all`, every lineage is looked at; without, only those made since
    /// the last collection. An object may have moved to where another was,
    /// so the keys of the chains that change all go before a new one comes.
    ///
    /// With `release`, the caller then sees to it that nothing names a
    /// lineage that has died, so their ids can be given out again; without,
    /// the ids of those that die wait.
    pub(crate) fn follow(
        &mut self,
        all: bool,
        release: bool,
        moved: impl Fn(Value) -> Option<Value>,
    ) {
        let recent = core::mem::take(&mut self.recent);
        if release {
            self.released.extend_from_slice(&self.limbo);
            self.free.append(&mut self.limbo);
        }
        let ids: Vec<u32> = if all {
            (1..=self.chains.len() as u32).collect()
        } else {
            recent
        };
        let mut changed = Vec::new();
        for id in ids {
            let chain = &self.chains[id as usize - 1];
            if !chain.is_empty() && !chain.iter().all(|&v| moved(v) == Some(v)) {
                self.ids.remove(chain);
                changed.push(id);
            }
        }
        for id in changed {
            let chain = &mut self.chains[id as usize - 1];
            let now: Option<Vec<Value>> = chain.iter().map(|&v| moved(v)).collect();
            match now {
                Some(now) => {
                    self.ids.insert(now.clone(), id);
                    *chain = now;
                }
                None => {
                    chain.clear();
                    if release {
                        self.released.push(id);
                        self.free.push(id);
                    } else {
                        self.limbo.push(id);
                    }
                }
            }
        }
    }
}
