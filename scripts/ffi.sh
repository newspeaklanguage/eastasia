#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# Eastasia's FFI (newspeak/EASTASIA_FFI_DESIGN_2026-12-02.md), steps 1 to 5: builds
# newspeak/EastasiaObjectiveCProbeApp.ns into target/ffi/base.eus (as
# awfy.sh builds the benchmarks), runs it on Eastasia interpreted and
# compiled, records a run, and replays the recording on Eastasia and on
# Eurasia, which has no Objective-C: the host's answers come from the log.
# Then newspeak/EastasiaWindowProbeApp.ns as an application (eastasia
# --app; a small window shows for a moment, and the application never
# activates, so it takes no keystrokes): run, recorded, and the recording
# replayed headless on both VMs. Its last check is the live host's run
# loop (EASTASIA_FFI_DESIGN section 11.1): a timer fires while AppKit tracks
# a menu; if it does not, the application hangs and is killed after 60 s.
# Then EastasiaMenuFromEventProbeApp.ns: a method the run loop called
# opens a menu, and a timer due meanwhile waits for it to return.
# Then the live host's lifecycle (EastasiaQuitProbeApp.ns) and save and
# restore (EastasiaRestoreProbeApp.ns). Then newspeak/EurasiaJavaScriptAlienProbeApp.ns on Eurasia's web host
# under Node: JavaScript Aliens must behave as they always did.
# Needs what Eurasia's scripts/genesis.sh needs.
set -eu
cd "$(dirname "$0")/.."
EASTASIA=$(pwd)
EURASIA=${EURASIA:-$EASTASIA/../eurasia-contract}
NEWSPEAK=${NEWSPEAK:-$EASTASIA/../newspeak}
P=$NEWSPEAK # the library sources, formerly primordialsoup/newspeak
PACKAGER=${PACKAGER:-$EASTASIA/../eurasia/scripts/packager.sh} # Eurasia's packager, on Eurasia (its stage 0); the contract tree has none
OUT=$EASTASIA/target/ffi
mkdir -p "$OUT"
# Runs a command, killed after $1 seconds: an application that hangs (a
# timer that does not fire while AppKit tracks a menu) fails the check
# instead of stopping it.
within() {
  seconds=$1; shift
  "$@" & pid=$!
  ( sleep "$seconds"; kill "$pid" 2>/dev/null ) & watchdog=$!
  status=0; wait "$pid" || status=$?
  kill "$watchdog" 2>/dev/null || true
  wait "$watchdog" 2>/dev/null || true
  return "$status"
}

echo "== packaging and genesis"
MODULES="$P/Kernel.ns $P/Collections.ns $NEWSPEAK/platform/Eurasia/Actors.ns $NEWSPEAK/platform/Eurasia/Runtime.ns"
# shellcheck disable=SC2086
(cd "$EURASIA" && "$PACKAGER" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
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
(cd "$EURASIA" && "$PACKAGER" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EastasiaWindowProbeApp.ns" $MODULES "$OUT/window-genesis.eus" > "$OUT/window-package.log")
(cd "$OUT" && "$EU" window-genesis.eus window-base.eus)
EASTASIA_JIT=0 within 60 "$EA" --app "$OUT/window-base.eus" > "$OUT/window.txt" 2>&1 || true
EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 within 60 "$EA" --app "$OUT/window-base.eus" > "$OUT/window-compiled.txt" 2>&1 || true
cat "$OUT/window.txt"
tail -1 "$OUT/window.txt" | grep -qx done || { echo "the window probe failed"; exit 1; }
tail -1 "$OUT/window-compiled.txt" | grep -qx done || { cat "$OUT/window-compiled.txt"; echo "the window probe failed compiled"; exit 1; }
EASTASIA_JIT=0 within 60 "$EA" --record "$OUT/window.eurl" --app "$OUT/window-base.eus" > "$OUT/window-recorded.txt" 2>&1 || true
tail -1 "$OUT/window-recorded.txt" | grep -qx done || { cat "$OUT/window-recorded.txt"; echo "the recorded window probe failed"; exit 1; }
"$EA" --replay "$OUT/window.eurl" > "$OUT/window-replay-eastasia.txt" 2>&1 || { cat "$OUT/window-replay-eastasia.txt"; echo "Eastasia's replay of the window diverged"; exit 1; }
"$EU" --replay "$OUT/window.eurl" > "$OUT/window-replay-eurasia.txt" 2>&1 || { cat "$OUT/window-replay-eurasia.txt"; echo "Eurasia's replay of the window diverged"; exit 1; }
for f in window-replay-eastasia window-replay-eurasia; do
  grep -q 'matched the log' "$OUT/$f.txt"
  grep '^ok: \|^FAILED: \|^done' "$OUT/$f.txt" | cmp -s - "$OUT/window-recorded.txt" || { echo "$f printed differently"; exit 1; }
done
echo "== a menu opened by a method the run loop called, and a timer due meanwhile (section 11.1)"
(cd "$EURASIA" && "$PACKAGER" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EastasiaMenuFromEventProbeApp.ns" $MODULES "$OUT/menu-genesis.eus" > "$OUT/menu-package.log")
(cd "$OUT" && "$EU" menu-genesis.eus menu-base.eus)
EASTASIA_JIT=0 within 30 "$EA" --app "$OUT/menu-base.eus" > "$OUT/menu.txt" 2>&1 || true
EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 within 30 "$EA" --app "$OUT/menu-base.eus" > "$OUT/menu-compiled.txt" 2>&1 || true
cat "$OUT/menu.txt"
tail -1 "$OUT/menu.txt" | grep -qx done || { echo "the menu probe failed"; exit 1; }
tail -1 "$OUT/menu-compiled.txt" | grep -qx done || { cat "$OUT/menu-compiled.txt"; echo "the menu probe failed compiled"; exit 1; }
echo "== the live host's lifecycle: the host's menu, and command-Q (section 11.3)"
(cd "$EURASIA" && "$PACKAGER" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EastasiaQuitProbeApp.ns" $MODULES "$OUT/quit-genesis.eus" > "$OUT/quit-package.log")
(cd "$OUT" && "$EU" quit-genesis.eus quit-base.eus)
status=0
EASTASIA_JIT=0 within 30 "$EA" --app "$OUT/quit-base.eus" > "$OUT/quit.txt" 2>&1 || status=$?
cat "$OUT/quit.txt"
{ [ "$status" = 0 ] && tail -1 "$OUT/quit.txt" | grep -qx quitting; } || { echo "command-Q did not end the run cleanly (status $status)"; exit 1; }
# Quit ends the run through the host, so a recording is written (AppKit's
# own quit would exit() first), and it replays on both VMs.
rm -f "$OUT/quit.eurl"
EASTASIA_JIT=0 within 30 "$EA" --record "$OUT/quit.eurl" --app "$OUT/quit-base.eus" > "$OUT/quit-recorded.txt" 2>&1 || true
[ -f "$OUT/quit.eurl" ] || { echo "quitting a recorded run wrote no log"; exit 1; }
"$EA" --replay "$OUT/quit.eurl" > "$OUT/quit-replay-eastasia.txt" 2>&1 || { cat "$OUT/quit-replay-eastasia.txt"; echo "Eastasia's replay of the quit diverged"; exit 1; }
"$EU" --replay "$OUT/quit.eurl" > "$OUT/quit-replay-eurasia.txt" 2>&1 || { cat "$OUT/quit-replay-eurasia.txt"; echo "Eurasia's replay of the quit diverged"; exit 1; }
echo "== the live host's save and restore (section 11.4)"
(cd "$EURASIA" && "$PACKAGER" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EastasiaRestoreProbeApp.ns" $MODULES "$OUT/restore-genesis.eus" > "$OUT/restore-package.log")
(cd "$OUT" && "$EU" restore-genesis.eus restore-base.eus)
rm -f "$OUT/restore-probe.eus"
(cd "$OUT" && EASTASIA_JIT=0 within 30 "$EA" --app restore-base.eus > restore-saved.txt 2>&1) || true
cat "$OUT/restore-saved.txt"
{ tail -1 "$OUT/restore-saved.txt" | grep -qx saved && [ -f "$OUT/restore-probe.eus" ]; } || { echo "the running application was not saved"; exit 1; }
(cd "$OUT" && EASTASIA_JIT=0 within 30 "$EA" --app restore-probe.eus > restore-restored.txt 2>&1) || true
cat "$OUT/restore-restored.txt"
tail -1 "$OUT/restore-restored.txt" | grep -qx done || { echo "the saved application did not come back"; exit 1; }
echo "== the JavaScript side: Eurasia's web host under Node"
(cd "$EURASIA" && "$PACKAGER" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EurasiaJavaScriptAlienProbeApp.ns" $MODULES "$OUT/js-genesis.eus" > "$OUT/js-package.log")
(cd "$OUT" && "$EU" js-genesis.eus js-base.eus)
(cd "$EURASIA" && cargo build -q --release -p eurasia-web --target wasm32-unknown-unknown)
node "$EURASIA/web/run-node.mjs" "$EURASIA/target/wasm32-unknown-unknown/release/eurasia_web.wasm" "$OUT/js-base.eus" > "$OUT/js.txt" 2>&1 || true
cat "$OUT/js.txt"
tail -1 "$OUT/js.txt" | grep -qx done || { echo "the JavaScript probe failed"; exit 1; }
echo "The FFI, steps 1 to 5, and the live host's run loop: every check ok on Eastasia, interpreted and compiled; the window, with text input, a menu and a pasteboard, works as an application, its timers run while AppKit tracks a menu, and wait while a method the run loop called is in the VM, and calls from other threads reach it; command-Q ends a run cleanly; a running application saves and comes back; the recordings replay on Eastasia and on Eurasia; JavaScript Aliens behave as before."
