#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# Released expats (newspeak/EURASIA_EXPAT_LIFETIME_DESIGN_2026-12-02.md,
# sections 3 and 7): builds newspeak/EastasiaExpatReleaseProbeApp.ns into
# target/expat/base.eus as ffi.sh builds its probes, and runs it on
# Eastasia interpreted, compiled, with a collection every 101 allocations
# and the heap verified, and recorded and replayed. The host's report of a
# call through a released expat goes to stderr, which is not compared.
# The probe takes a checkpoint between a closure's two crossings.
# Needs what Eurasia's scripts/genesis.sh needs.
set -eu
cd "$(dirname "$0")/.."
EASTASIA=$(pwd)
EURASIA=${EURASIA:-$EASTASIA/../eurasia-contract}
NEWSPEAK=${NEWSPEAK:-$EASTASIA/../newspeak}
PRIMORDIALSOUP=${PRIMORDIALSOUP:-$EASTASIA/../primordialsoup}
PSOUP_BIN=$PRIMORDIALSOUP/out/ReleaseX64/primordialsoup
P=$PRIMORDIALSOUP/newspeak
OUT=$EASTASIA/target/expat
mkdir -p "$OUT"
(cd "$PRIMORDIALSOUP" && "$PSOUP_BIN" ./out/snapshots/WebCompiler.vfuel \
  ./newspeak/*.ns \
  ./newspeak/platform/PrimordialSoup/*.ns \
  "$NEWSPEAK/Newspeak2V5BytecodeCompilation.ns" \
  "$NEWSPEAK/EurasiaPackager.ns" \
  PrimordialSoup/RuntimeWithMirrors EurasiaPackager "$OUT/EurasiaPackager.vfuel" > "$OUT/build.log" 2>&1) \
  || { echo "building the packager failed; see $OUT/build.log"; exit 1; }
MODULES="$P/Kernel.ns $P/platform/PrimordialSoup/Collections.ns $NEWSPEAK/platform/Eurasia/Actors.ns $NEWSPEAK/platform/Eurasia/Runtime.ns"
# shellcheck disable=SC2086
(cd "$EURASIA" && "$PSOUP_BIN" "$OUT/EurasiaPackager.vfuel" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EastasiaExpatReleaseProbeApp.ns" $MODULES "$OUT/genesis.eus" > "$OUT/package.log")
(cd "$EURASIA" && cargo build -q --release -p eurasia-native)
cargo build -q --release -p eastasia-native
EU=$EURASIA/target/release/eurasia
EA=${EA:-$EASTASIA/target/release/eastasia}
(cd "$OUT" && "$EU" genesis.eus base.eus)

EASTASIA_JIT=0 "$EA" "$OUT/base.eus" > "$OUT/interpreted.txt" 2> "$OUT/interpreted.err" || true
cat "$OUT/interpreted.txt"
tail -1 "$OUT/interpreted.txt" | grep -qx done || { echo "the probe failed"; exit 1; }
EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/base.eus" > "$OUT/compiled.txt" 2> /dev/null || true
cmp "$OUT/interpreted.txt" "$OUT/compiled.txt" || { echo "the probe differs compiled"; exit 1; }
EURASIA_GC_STRESS=101 EASTASIA_GC_VERIFY=1 EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/base.eus" > "$OUT/stress.txt" 2> /dev/null || true
cmp "$OUT/interpreted.txt" "$OUT/stress.txt" || { echo "the probe differs under collector stress"; exit 1; }
EASTASIA_JIT=0 "$EA" --record "$OUT/probe.eurl" "$OUT/base.eus" > "$OUT/recorded.txt" 2> /dev/null || true
cmp "$OUT/interpreted.txt" "$OUT/recorded.txt" || { echo "the recorded run differs"; exit 1; }
"$EA" --replay "$OUT/probe.eurl" 2>&1 | grep -q 'matched the log' || { echo "the replay diverged"; exit 1; }
"$EA" --replay "$OUT/probe.eurl" 1 2>&1 | grep -q 'matched the log' || { echo "the replay from a checkpoint diverged"; exit 1; }
echo "Released expats: the probe interpreted, compiled, under collector stress, and replayed from the start and a checkpoint."
