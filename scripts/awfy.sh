#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# The Are We Fast Yet benchmarks (newspeak/benchmarks/are-we-fast-yet, run by
# newspeak/EurasiaAreWeFastYetApp.ns): builds their image as Eurasia's
# scripts/benchmarks.sh builds the other benchmarks', in target/awfy/, and
# has every benchmark check its result once on Eurasia and on Eastasia,
# interpreted and compiled. Then: target/release/eastasia target/awfy/base.eus
# [verify] [Benchmark ...]. Needs what Eurasia's scripts/genesis.sh needs.
set -eu
cd "$(dirname "$0")/.."
EASTASIA=$(pwd)
EURASIA=${EURASIA:-$EASTASIA/../eurasia-contract}
NEWSPEAK=${NEWSPEAK:-$EASTASIA/../newspeak}
PRIMORDIALSOUP=${PRIMORDIALSOUP:-$EASTASIA/../primordialsoup}
PSOUP_BIN=$PRIMORDIALSOUP/out/ReleaseX64/primordialsoup
P=$PRIMORDIALSOUP/newspeak
B=$NEWSPEAK/benchmarks/are-we-fast-yet
OUT=$EASTASIA/target/awfy
mkdir -p "$OUT"

echo "== building EurasiaPackager.vfuel"
(cd "$PRIMORDIALSOUP" && "$PSOUP_BIN" ./out/snapshots/WebCompiler.vfuel \
  ./newspeak/*.ns \
  ./newspeak/platform/PrimordialSoup/*.ns \
  "$NEWSPEAK/Newspeak2V5BytecodeCompilation.ns" \
  "$NEWSPEAK/EurasiaPackager.ns" \
  PrimordialSoup/RuntimeWithMirrors EurasiaPackager "$OUT/EurasiaPackager.vfuel" > "$OUT/build.log" 2>&1) \
  || { echo "building the packager failed; see $OUT/build.log"; exit 1; }
echo "== packaging and genesis"
MODULES="$P/Kernel.ns $P/platform/PrimordialSoup/Collections.ns $NEWSPEAK/platform/Eurasia/Actors.ns $NEWSPEAK/platform/Eurasia/Runtime.ns $B/Som.ns"
for b in Bounce CD DeltaBlue DeltaBlueTon80 Havlak Json List Mandelbrot NBody Permute Queens Richards RichardsTon80 Sieve Storage Towers; do
  MODULES="$MODULES $B/$b.ns"
done
# shellcheck disable=SC2086
(cd "$EURASIA" && "$PSOUP_BIN" "$OUT/EurasiaPackager.vfuel" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EurasiaAreWeFastYetApp.ns" $MODULES "$OUT/genesis.eus" > "$OUT/package.log")
(cd "$EURASIA" && cargo build -q --release -p eurasia-native)
cargo build -q --release -p eastasia-native
EU=$EURASIA/target/release/eurasia
EA=$EASTASIA/target/release/eastasia
(cd "$OUT" && "$EU" genesis.eus base.eus)
echo "== every benchmark's result, on Eurasia and on Eastasia"
"$EU" "$OUT/base.eus" verify > "$OUT/eurasia.txt" 2>&1 || true
EASTASIA_JIT=0 "$EA" "$OUT/base.eus" verify > "$OUT/eastasia.txt" 2>&1 || true
EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/base.eus" verify > "$OUT/eastasia-jit.txt" 2>&1 || true
cat "$OUT/eurasia.txt"
cmp "$OUT/eurasia.txt" "$OUT/eastasia.txt" || { echo "Eastasia differs interpreted"; exit 1; }
cmp "$OUT/eurasia.txt" "$OUT/eastasia-jit.txt" || { echo "Eastasia differs compiled"; exit 1; }
[ "$(grep -c ': ok' "$OUT/eurasia.txt")" = 16 ] || { echo "not every benchmark is ok"; exit 1; }
echo "The Are We Fast Yet benchmarks: 16 results right, the same on both VMs, compiled or interpreted."
