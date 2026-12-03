#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# Eastasia's FFI (newspeak/EASTASIA_FFI_DESIGN_2026-12-02.md), steps 1 to 5: builds
# newspeak/EastasiaObjectiveCProbeApp.ns into target/ffi/base.eus (as
# awfy.sh builds the benchmarks), runs it on Eastasia interpreted and
# compiled, records a run, and replays the recording on Eastasia and on
# Eurasia, which has no Objective-C: the host's answers come from the log.
# Then newspeak/EastasiaWindowProbeApp.ns as an application (eastasia
# --app; a small window shows for a moment): run, recorded, and the
# recording replayed headless on both VMs.
# Then newspeak/EurasiaJavaScriptAlienProbeApp.ns on Eurasia's web host
# under Node: JavaScript Aliens must behave as they always did.
# Needs what Eurasia's scripts/genesis.sh needs.
set -eu
cd "$(dirname "$0")/.."
EASTASIA=$(pwd)
EURASIA=${EURASIA:-$EASTASIA/../eurasia-contract}
NEWSPEAK=${NEWSPEAK:-$EASTASIA/../newspeak}
PRIMORDIALSOUP=${PRIMORDIALSOUP:-$EASTASIA/../primordialsoup}
PSOUP_BIN=$PRIMORDIALSOUP/out/ReleaseX64/primordialsoup
P=$PRIMORDIALSOUP/newspeak
OUT=$EASTASIA/target/ffi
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
MODULES="$P/Kernel.ns $P/platform/PrimordialSoup/Collections.ns $NEWSPEAK/platform/Eurasia/Actors.ns $NEWSPEAK/platform/Eurasia/Runtime.ns"
# shellcheck disable=SC2086
(cd "$EURASIA" && "$PSOUP_BIN" "$OUT/EurasiaPackager.vfuel" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EastasiaObjectiveCProbeApp.ns" $MODULES "$OUT/genesis.eus" > "$OUT/package.log")
(cd "$EURASIA" && cargo build -q --release -p eurasia-native)
cargo build -q --release -p eastasia-native
EU=$EURASIA/target/release/eurasia
EA=$EASTASIA/target/release/eastasia
(cd "$OUT" && "$EU" genesis.eus base.eus)

echo "== the probe on Eastasia, interpreted and compiled"
EASTASIA_JIT=0 "$EA" "$OUT/base.eus" > "$OUT/interpreted.txt" 2>&1 || true
EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/base.eus" > "$OUT/compiled.txt" 2>&1 || true
cat "$OUT/interpreted.txt"
tail -1 "$OUT/interpreted.txt" | grep -qx done || { echo "the probe failed"; exit 1; }
cmp "$OUT/interpreted.txt" "$OUT/compiled.txt" || { echo "the probe differs compiled"; exit 1; }

echo "== recorded, and replayed on both VMs"
EASTASIA_JIT=0 "$EA" --record "$OUT/probe.eurl" "$OUT/base.eus" > "$OUT/recorded.txt" 2>&1 || true
cmp "$OUT/interpreted.txt" "$OUT/recorded.txt" || { echo "the recorded run differs"; exit 1; }
"$EA" --replay "$OUT/probe.eurl" > "$OUT/replay-eastasia.txt" 2>&1 || { cat "$OUT/replay-eastasia.txt"; echo "Eastasia's replay diverged"; exit 1; }
"$EU" --replay "$OUT/probe.eurl" > "$OUT/replay-eurasia.txt" 2>&1 || { cat "$OUT/replay-eurasia.txt"; echo "Eurasia's replay diverged"; exit 1; }
grep -q 'matched the log' "$OUT/replay-eastasia.txt"
grep -q 'matched the log' "$OUT/replay-eurasia.txt"
grep -c '^ok: ' "$OUT/replay-eurasia.txt" | grep -qx "$(grep -c '^ok: ' "$OUT/interpreted.txt")" \
  || { echo "Eurasia's replay printed different results"; exit 1; }
echo "== a window: a view defined in Newspeak, as an application (step 3)"
(cd "$EURASIA" && "$PSOUP_BIN" "$OUT/EurasiaPackager.vfuel" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EastasiaWindowProbeApp.ns" $MODULES "$OUT/window-genesis.eus" > "$OUT/window-package.log")
(cd "$OUT" && "$EU" window-genesis.eus window-base.eus)
EASTASIA_JIT=0 "$EA" --app "$OUT/window-base.eus" > "$OUT/window.txt" 2>&1 || true
EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" --app "$OUT/window-base.eus" > "$OUT/window-compiled.txt" 2>&1 || true
cat "$OUT/window.txt"
tail -1 "$OUT/window.txt" | grep -qx done || { echo "the window probe failed"; exit 1; }
tail -1 "$OUT/window-compiled.txt" | grep -qx done || { cat "$OUT/window-compiled.txt"; echo "the window probe failed compiled"; exit 1; }
EASTASIA_JIT=0 "$EA" --record "$OUT/window.eurl" --app "$OUT/window-base.eus" > "$OUT/window-recorded.txt" 2>&1 || true
tail -1 "$OUT/window-recorded.txt" | grep -qx done || { cat "$OUT/window-recorded.txt"; echo "the recorded window probe failed"; exit 1; }
"$EA" --replay "$OUT/window.eurl" > "$OUT/window-replay-eastasia.txt" 2>&1 || { cat "$OUT/window-replay-eastasia.txt"; echo "Eastasia's replay of the window diverged"; exit 1; }
"$EU" --replay "$OUT/window.eurl" > "$OUT/window-replay-eurasia.txt" 2>&1 || { cat "$OUT/window-replay-eurasia.txt"; echo "Eurasia's replay of the window diverged"; exit 1; }
for f in window-replay-eastasia window-replay-eurasia; do
  grep -q 'matched the log' "$OUT/$f.txt"
  grep '^ok: \|^FAILED: \|^done' "$OUT/$f.txt" | cmp -s - "$OUT/window-recorded.txt" || { echo "$f printed differently"; exit 1; }
done
echo "== the JavaScript side: Eurasia's web host under Node"
(cd "$EURASIA" && "$PSOUP_BIN" "$OUT/EurasiaPackager.vfuel" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EurasiaJavaScriptAlienProbeApp.ns" $MODULES "$OUT/js-genesis.eus" > "$OUT/js-package.log")
(cd "$OUT" && "$EU" js-genesis.eus js-base.eus)
(cd "$EURASIA" && cargo build -q --release -p eurasia-web --target wasm32-unknown-unknown)
node "$EURASIA/web/run-node.mjs" "$EURASIA/target/wasm32-unknown-unknown/release/eurasia_web.wasm" "$OUT/js-base.eus" > "$OUT/js.txt" 2>&1 || true
cat "$OUT/js.txt"
tail -1 "$OUT/js.txt" | grep -qx done || { echo "the JavaScript probe failed"; exit 1; }
echo "The FFI, steps 1 to 5: every check ok on Eastasia, interpreted and compiled; the window, with text input, a menu and a pasteboard, works as an application; the recordings replay on Eastasia and on Eurasia; JavaScript Aliens behave as before."
