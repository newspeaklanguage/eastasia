#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# Callbacks run as turns do, also with frames under them: builds
# newspeak/EastasiaCallbackSpeedProbeApp.ns, which works in callbacks under
# main's frame, and runs it interpreted, compiled, compiled with a
# collection every 101 allocations and the heap verified, and with
# EASTASIA_STEP_CALLBACKS (one instruction at a time, never compiled, as
# before 2026-12-09). The answers must be the same, and the stepped run
# at least three times as slow as the compiled one: if callbacks stepped
# again, it would not be.
# Needs what Eurasia's scripts/genesis.sh needs.
set -eu
cd "$(dirname "$0")/.."
EASTASIA=$(pwd)
EURASIA=${EURASIA:-$EASTASIA/../eurasia-contract}
NEWSPEAK=${NEWSPEAK:-$EASTASIA/../newspeak}
PRIMORDIALSOUP=${PRIMORDIALSOUP:-$EASTASIA/../primordialsoup}
PSOUP_BIN=$PRIMORDIALSOUP/out/ReleaseX64/primordialsoup
P=$PRIMORDIALSOUP/newspeak
OUT=$EASTASIA/target/callbacks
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
  "$NEWSPEAK/EastasiaCallbackSpeedProbeApp.ns" $MODULES "$OUT/genesis.eus" > "$OUT/package.log")
(cd "$EURASIA" && cargo build -q --release -p eurasia-native)
cargo build -q --release -p eastasia-native
EU=$EURASIA/target/release/eurasia
EA=${EA:-$EASTASIA/target/release/eastasia}
(cd "$OUT" && "$EU" genesis.eus base.eus)

ms() { python3 -c 'import subprocess, sys, time
t = time.time()
subprocess.run(sys.argv[2:], stdout=open(sys.argv[1], "w"), stderr=subprocess.DEVNULL)
print(int((time.time() - t) * 1000))' "$@"; }
T_INT=$(EASTASIA_JIT=0 ms "$OUT/interpreted.txt" "$EA" "$OUT/base.eus")
cat "$OUT/interpreted.txt"
tail -1 "$OUT/interpreted.txt" | grep -qx done || { echo "the probe failed"; exit 1; }
T_JIT=$(EASTASIA_JIT_WAIT=1 ms "$OUT/compiled.txt" "$EA" "$OUT/base.eus")
cmp "$OUT/interpreted.txt" "$OUT/compiled.txt" || { echo "the probe differs compiled"; exit 1; }
T_STEP=$(EASTASIA_STEP_CALLBACKS=1 EASTASIA_JIT_WAIT=1 ms "$OUT/stepped.txt" "$EA" "$OUT/base.eus")
cmp "$OUT/interpreted.txt" "$OUT/stepped.txt" || { echo "the probe differs stepped"; exit 1; }
EURASIA_GC_STRESS=101 EASTASIA_GC_VERIFY=1 EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/base.eus" > "$OUT/stress.txt" 2> /dev/null || true
cmp "$OUT/interpreted.txt" "$OUT/stress.txt" || { echo "the probe differs under collector stress"; exit 1; }
EURASIA_GC_STRESS=101 EASTASIA_GC_VERIFY=1 EASTASIA_JIT=0 "$EA" "$OUT/base.eus" > "$OUT/stress0.txt" 2> /dev/null || true
cmp "$OUT/interpreted.txt" "$OUT/stress0.txt" || { echo "the probe differs interpreted under collector stress"; exit 1; }
echo "stepped $T_STEP ms, interpreted $T_INT ms, compiled $T_JIT ms"
[ "$T_STEP" -ge $((3 * T_JIT)) ] || { echo "callbacks are not compiled: stepped is not three times as slow"; exit 1; }
echo "Callbacks: the same answers stepped, interpreted, compiled and under collector stress; compiled, they are fast."
