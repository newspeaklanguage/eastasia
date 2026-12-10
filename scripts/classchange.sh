#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# Changing classes with the atomic installer, which asks for the classes
# once per install (native 184, `vm allClasses`): builds
# newspeak/EurasiaClassChangeProbe.ns into target/classchange/base.eus as
# Eurasia's scripts/reflection-tests.sh does, and runs it on Eastasia
# interpreted, compiled, with a collection every 101 allocations and the
# heap verified, and recorded and replayed, here and on Eurasia's main if
# it is built (EURASIA_MAIN; this script does not build it), and one made
# there here.
# Needs what Eurasia's scripts/genesis.sh needs.
set -eu
cd "$(dirname "$0")/.."
EASTASIA=$(pwd)
EURASIA=${EURASIA:-$EASTASIA/../eurasia-contract}
NEWSPEAK=${NEWSPEAK:-$EASTASIA/../newspeak}
PRIMORDIALSOUP=${PRIMORDIALSOUP:-$EASTASIA/../primordialsoup}
PSOUP_BIN=$PRIMORDIALSOUP/out/ReleaseX64/primordialsoup
P=$PRIMORDIALSOUP/newspeak
OUT=$EASTASIA/target/classchange
mkdir -p "$OUT"
(cd "$PRIMORDIALSOUP" && "$PSOUP_BIN" ./out/snapshots/WebCompiler.vfuel \
  ./newspeak/*.ns \
  ./newspeak/platform/PrimordialSoup/*.ns \
  "$NEWSPEAK/Newspeak2V5BytecodeCompilation.ns" \
  "$NEWSPEAK/EurasiaPackager.ns" \
  PrimordialSoup/RuntimeWithMirrors EurasiaPackager "$OUT/EurasiaPackager.vfuel" > "$OUT/build.log" 2>&1) \
  || { echo "building the packager failed; see $OUT/build.log"; exit 1; }
REFLECTIVE="$P/Kernel.ns $P/platform/PrimordialSoup/Collections.ns $NEWSPEAK/platform/Eurasia/Actors.ns $NEWSPEAK/platform/Eurasia/Runtime.ns $NEWSPEAK/platform/Eurasia/Mirrors.ns $NEWSPEAK/platform/Eurasia/RuntimeWithMirrors.ns $P/NewspeakASTs.ns $P/NewspeakPredictiveParsing.ns $P/IntermediatesForPrimordialSoup.ns $P/NewspeakCompilation.ns $P/NewspeakBytecodeCompilation.ns $NEWSPEAK/Newspeak2V5BytecodeCompilation.ns $P/MetadataParsing.ns"
# shellcheck disable=SC2086
(cd "$EURASIA" && "$PSOUP_BIN" "$OUT/EurasiaPackager.vfuel" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EurasiaClassChangeProbe.ns" $REFLECTIVE "$OUT/genesis.eus" > "$OUT/package.log")
(cd "$EURASIA" && cargo build -q --release -p eurasia-native)
cargo build -q --release -p eastasia-native
EU=$EURASIA/target/release/eurasia
EA=${EA:-$EASTASIA/target/release/eastasia}
(cd "$OUT" && "$EU" genesis.eus base.eus)

printf '%s\n' \
  'before: old old old old 3 3 1 1001' \
  'after: new new new new 103 103 101 1101' \
  'new instances: 33 33 31 1031' \
  done > "$OUT/expected.txt"
EASTASIA_JIT=0 "$EA" "$OUT/base.eus" > "$OUT/interpreted.txt" 2> "$OUT/interpreted.err" || true
cat "$OUT/interpreted.txt"
cmp "$OUT/expected.txt" "$OUT/interpreted.txt" || { echo "unexpected output from the class change probe"; exit 1; }
EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/base.eus" > "$OUT/compiled.txt" 2> /dev/null || true
cmp "$OUT/expected.txt" "$OUT/compiled.txt" || { echo "the probe differs compiled"; exit 1; }
EURASIA_GC_STRESS=101 EASTASIA_GC_VERIFY=1 EASTASIA_JIT=0 "$EA" "$OUT/base.eus" > "$OUT/stress.txt" 2> /dev/null || true
cmp "$OUT/expected.txt" "$OUT/stress.txt" || { echo "the probe differs under collector stress"; exit 1; }
EURASIA_GC_STRESS=101 EASTASIA_GC_VERIFY=1 EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/base.eus" > "$OUT/stress-compiled.txt" 2> /dev/null || true
cmp "$OUT/expected.txt" "$OUT/stress-compiled.txt" || { echo "the probe differs compiled under collector stress"; exit 1; }
EASTASIA_JIT=0 "$EA" --record "$OUT/probe.eurl" "$OUT/base.eus" > "$OUT/recorded.txt" 2> /dev/null || true
cmp "$OUT/expected.txt" "$OUT/recorded.txt" || { echo "the recorded run differs"; exit 1; }
"$EA" --replay "$OUT/probe.eurl" 2>&1 | grep -q 'matched the log' || { echo "the replay diverged"; exit 1; }
EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" --replay "$OUT/probe.eurl" 2>&1 | grep -q 'matched the log' || { echo "the replay diverged compiled"; exit 1; }
MAIN=${EURASIA_MAIN:-$EASTASIA/../eurasia}/target/release/eurasia
if [ -x "$MAIN" ]; then
  "$MAIN" --replay "$OUT/probe.eurl" 2>&1 | grep -q 'matched the log' || { echo "the replay diverged on Eurasia"; exit 1; }
  "$MAIN" --record "$OUT/eurasia.eurl" "$OUT/base.eus" > "$OUT/eurasia.txt" 2> /dev/null || true
  cmp "$OUT/expected.txt" "$OUT/eurasia.txt" || { echo "Eurasia's output differs"; exit 1; }
  "$EA" --replay "$OUT/eurasia.eurl" 2>&1 | grep -q 'matched the log' || { echo "Eurasia's recording diverged here"; exit 1; }
  echo "The recordings replay across the VMs."
else
  echo "(not replayed on Eurasia: $MAIN is not built)"
fi
echo "Changed classes: the probe interpreted, compiled, under collector stress, and replayed."
