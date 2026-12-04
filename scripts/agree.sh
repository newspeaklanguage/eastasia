#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# Eurasia is the oracle (EASTASIA_DESIGN_2026-11-23.md, section 11): the same
# images and the same logs must give the same results on both VMs.
#   1. Genesis: from Eurasia's kernel-tests genesis image, Eastasia must write
#      the base image Eurasia wrote, byte for byte.
#   2. The kernel tests: every test with the same outcome and message.
#   3. Replay: a log recorded on either VM, with checkpoints, replays on the
#      other from its start and from a checkpoint, also when the two VMs
#      collect on different schedules.
# Needs Eurasia's scripts/kernel-tests.sh to have run in the Eurasia tree
# (EURASIA, by default ../eurasia-contract). Outputs go to target/agree/.
set -eu
cd "$(dirname "$0")/.."
EASTASIA=$(pwd)
EURASIA=${EURASIA:-$EASTASIA/../eurasia-contract}
K=$EURASIA/target/kerneltests
OUT=$EASTASIA/target/agree
mkdir -p "$OUT"
[ -f "$K/genesis.eus" ] || { echo "run $EURASIA/scripts/kernel-tests.sh first"; exit 1; }

cargo build -q --release -p eastasia-native
(cd "$EURASIA" && cargo build -q --release -p eurasia-native)
EA=$EASTASIA/target/release/eastasia
EU=$EURASIA/target/release/eurasia
# Eastasia compiles unless told not to; until the compiler's section, the
# runs here are the interpreter's.
export EASTASIA_JIT=0

echo "== genesis"
cp "$K/genesis.eus" "$OUT/genesis.eus"
(cd "$OUT" && "$EA" genesis.eus base.eus)
cmp "$OUT/base.eus" "$K/base.eus" || { echo "Eastasia's base image differs from Eurasia's"; exit 1; }

echo "== the kernel tests"
"$EU" "$K/base.eus" > "$OUT/eurasia.txt" 2>&1 || true
"$EA" "$OUT/base.eus" > "$OUT/eastasia.txt" 2>&1 || true
# Every test's line, sorted, as Eurasia's kernel-tests.sh compares with psoup:
# the tests use real timers, so what else a run prints depends on the clock.
grep '>>' "$OUT/eurasia.txt" | sort > "$OUT/eurasia-tests.txt"
grep '>>' "$OUT/eastasia.txt" | sort > "$OUT/eastasia-tests.txt"
cmp "$OUT/eurasia-tests.txt" "$OUT/eastasia-tests.txt" || { echo "the kernel tests differ"; exit 1; }
echo "$(grep -c '>>' "$OUT/eastasia.txt") tests, $(grep -c ' success' "$OUT/eastasia.txt") successes, as on Eurasia"

echo "== replay across the VMs"
matched() { "$@" 2>&1 | grep -q 'the replay matched the log' || { echo "no match: $*"; exit 1; }; }
"$EU" --record "$OUT/eurasia.log" --checkpoint-every 2000000 "$K/base.eus" > /dev/null 2>&1 || true
"$EA" --record "$OUT/eastasia.log" --checkpoint-every 2000000 "$OUT/base.eus" > /dev/null 2>&1 || true
matched "$EA" --replay "$OUT/eurasia.log"
matched "$EA" --replay "$OUT/eurasia.log" 1
matched "$EU" --replay "$OUT/eastasia.log"
matched "$EU" --replay "$OUT/eastasia.log" 1

echo "== replay across the VMs, their collectors on different schedules"
# What a collector clears, and when the next clearing point is, are in the
# log (design, section 3.2): a recording made with a collection every few
# allocations replays on the other VM, which collects as it likes.
EURASIA_GC_STRESS=997 "$EU" --record "$OUT/eurasia-stress.log" --checkpoint-every 500000 "$K/base.eus" > /dev/null 2>&1 || true
EURASIA_GC_STRESS=1499 "$EA" --record "$OUT/eastasia-stress.log" --checkpoint-every 500000 "$OUT/base.eus" > /dev/null 2>&1 || true
matched "$EA" --replay "$OUT/eurasia-stress.log"
matched "$EA" --replay "$OUT/eurasia-stress.log" 2
matched "$EU" --replay "$OUT/eastasia-stress.log"
matched "$EU" --replay "$OUT/eastasia-stress.log" 2
# And with collections of Eastasia's own between the clearing points.
EASTASIA_GC_EXTRA=311 matched "$EA" --replay "$OUT/eurasia-stress.log"
EASTASIA_GC_EXTRA=311 matched "$EA" --replay "$OUT/eurasia.log" 1
# An IDE session recorded in a browser on Eurasia's wasm build (ide.html?record,
# eurasiaUploadLog; copy the log to target/ide/session.eurl): the IDE's image
# runs on Eastasia with the browser's answers taken from the log, and must
# reach every checkpoint with Eurasia's digest. Skipped when there is none.
# The session is replayed on Eurasia's main tree if it is built
# (EURASIA_MAIN; this script does not build it): the contract tree's VM does
# not release expats, which an IDE session does. From a checkpoint too, if
# the recording has as many.
MAIN=${EURASIA_MAIN:-$EASTASIA/../eurasia}/target/release/eurasia
IDE_FROM=
if [ -f target/ide/session.eurl ]; then
  echo "== an IDE session recorded in a browser"
  if [ -x "$MAIN" ]; then
    matched "$MAIN" --replay target/ide/session.eurl
  else
    echo "(not replayed on Eurasia: $MAIN is not built)"
  fi
  matched "$EA" --replay target/ide/session.eurl
  if "$EA" --replay target/ide/session.eurl 2 2>&1 | grep -q 'the log has'; then
    echo "(no checkpoint 2 in the session: not replayed from one)"
  else
    IDE_FROM=2
    matched "$EA" --replay target/ide/session.eurl 2
  fi
  EASTASIA_GC_VERIFY=1 EASTASIA_GC_EXTRA=311 matched "$EA" --replay target/ide/session.eurl
fi
# The compiler (design, section 7): compiled code runs over the
# interpreter's frames, so nothing a program can observe may change. With a
# method compiled at its 30th activation or loop turn: the kernel tests'
# outcomes; Eurasia's recordings, from the start, from a checkpoint and the
# one made under collector stress with the heap verified; a recording made
# with the compiler, on Eurasia; the IDE session if there is one. JIT_GATE=1
# adds a replay with every method compiled at its first activation, which
# takes a couple of minutes. The VM waits for each method's code where it
# asks for it (EASTASIA_JIT_WAIT), so that every run compiles the same; the
# lines after leave the compiler's thread to itself, when its code comes
# when it comes; the last are Eastasia as it runs when told nothing.
echo "== the compiler"
export EASTASIA_JIT_WAIT=1
EASTASIA_JIT=30 "$EA" "$OUT/base.eus" > "$OUT/eastasia-jit.txt" 2>&1 || true
grep '>>' "$OUT/eastasia-jit.txt" | sort | cmp - "$OUT/eurasia-tests.txt" || { echo "the kernel tests differ compiled"; exit 1; }
EASTASIA_JIT=30 matched "$EA" --replay "$OUT/eurasia.log"
EASTASIA_JIT=30 matched "$EA" --replay "$OUT/eurasia.log" 1
EASTASIA_JIT=30 EASTASIA_GC_VERIFY=1 matched "$EA" --replay "$OUT/eurasia-stress.log"
EASTASIA_JIT=30 "$EA" --record "$OUT/eastasia-jit.log" --checkpoint-every 500000 "$OUT/base.eus" > /dev/null 2>&1 || true
matched "$EU" --replay "$OUT/eastasia-jit.log"
matched "$EU" --replay "$OUT/eastasia-jit.log" 3
if [ -f target/ide/session.eurl ]; then
  EASTASIA_JIT=5 matched "$EA" --replay target/ide/session.eurl
  [ -z "$IDE_FROM" ] || EASTASIA_JIT=5 matched "$EA" --replay target/ide/session.eurl 2
fi
if [ "${JIT_GATE:-}" = 1 ]; then
  EASTASIA_JIT=1 matched "$EA" --replay "$OUT/eurasia.log"
  EASTASIA_JIT=1 matched "$EA" --replay "$OUT/eurasia-stress.log" 2
fi
unset EASTASIA_JIT_WAIT
EASTASIA_JIT=1 "$EA" "$OUT/base.eus" > "$OUT/eastasia-jit.txt" 2>&1 || true
grep '>>' "$OUT/eastasia-jit.txt" | sort | cmp - "$OUT/eurasia-tests.txt" || { echo "the kernel tests differ compiled in the background"; exit 1; }
EASTASIA_JIT=3 matched "$EA" --replay "$OUT/eurasia.log"
EASTASIA_JIT=3 EASTASIA_GC_VERIFY=1 matched "$EA" --replay "$OUT/eurasia-stress.log"
if [ -f target/ide/session.eurl ]; then
  EASTASIA_JIT=5 matched "$EA" --replay target/ide/session.eurl
fi
unset EASTASIA_JIT
"$EA" "$OUT/base.eus" > "$OUT/eastasia-jit.txt" 2>&1 || true
grep '>>' "$OUT/eastasia-jit.txt" | sort | cmp - "$OUT/eurasia-tests.txt" || { echo "the kernel tests differ as Eastasia runs by default"; exit 1; }
matched "$EA" --replay "$OUT/eurasia.log"
"$EA" --record "$OUT/eastasia-default.log" --checkpoint-every 500000 "$OUT/base.eus" > /dev/null 2>&1 || true
matched "$EU" --replay "$OUT/eastasia-default.log"
matched "$EU" --replay "$OUT/eastasia-default.log" 3
if [ -f target/ide/session.eurl ]; then
  matched "$EA" --replay target/ide/session.eurl
fi
echo "Agreement: genesis, the kernel tests, and replay in both directions, from the start and from a checkpoint, whatever each VM's collector does, compiled or interpreted."
