#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# The collector under stress (EASTASIA_DESIGN_2026-11-23.md, section 5.4), on
# the kernel tests:
#   1. With a collection every few allocations (minor ones, every fourth
#      full) and the heap checked before and after each (EASTASIA_GC_VERIFY),
#      every test has the outcome it has without.
#   2. A recording made under stress replays under the same stress, from its
#      start and from each of its first checkpoints: what a collection keeps
#      does not depend on how memory was laid out when it ran.
# Needs scripts/agree.sh to have run. Outputs go to target/collector/.
set -eu
cd "$(dirname "$0")/.."
A=target/agree
OUT=target/collector
mkdir -p "$OUT"
[ -f "$A/eastasia-tests.txt" ] || { echo "run scripts/agree.sh first"; exit 1; }
cargo build -q --release -p eastasia-native
EA=target/release/eastasia
# The interpreter's runs: Eastasia compiles unless told not to.
export EASTASIA_JIT=0

echo "== the kernel tests under stress, the heap verified"
for n in 5003 997 101; do
  verify=
  # Checking the heap walks all of it: at the shortest interval, not.
  [ "$n" = 101 ] || verify=1
  env EURASIA_GC_STRESS=$n ${verify:+EASTASIA_GC_VERIFY=1} EASTASIA_GC_STATS=1 \
    "$EA" "$A/base.eus" > "$OUT/stress-$n.txt" 2> "$OUT/stress-$n.err" || true
  grep '>>' "$OUT/stress-$n.txt" | sort > "$OUT/stress-$n-tests.txt"
  cmp "$OUT/stress-$n-tests.txt" "$A/eastasia-tests.txt" || { echo "the tests differ with a collection every $n allocations"; exit 1; }
  echo "every $n allocations: $(grep 'minor collections' "$OUT/stress-$n.err" | sed 's/^eastasia: //;s/;.*full collections.*/ and full ones/')"
done

echo "== replay of a recording made under stress"
matched() { "$@" 2>&1 | grep -q 'the replay matched the log' || { echo "no match: $*"; exit 1; }; }
export EURASIA_GC_STRESS=997
"$EA" --record "$OUT/stress.log" --checkpoint-every 500000 "$A/base.eus" > /dev/null 2>&1 || true
matched "$EA" --replay "$OUT/stress.log"
for k in 1 2 3; do matched "$EA" --replay "$OUT/stress.log" $k; done
echo "The collector: the kernel tests under stress with the heap verified, and replay under stress from the start and three checkpoints."
