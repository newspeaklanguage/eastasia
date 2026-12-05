#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# The scene tree (newspeak/EASTASIA_SCENE_TREE_DESIGN_2026-12-02.md):
# newspeak/EastasiaSceneTreeProbeApp.ns (SceneTree.ns, headless) on Eastasia,
# interpreted and compiled, and on Eurasia; then
# newspeak/EastasiaSceneTreeWindowProbeApp.ns (SceneTreeCoreGraphics.ns too)
# as an application, interpreted and compiled, with its pixels checked (a
# small window shows for a moment; the application never activates), and
# a recording of it replayed headless on both VMs; then
# newspeak/EastasiaSceneTreeEventsProbeApp.ns (events from AppKit to the
# scene's nodes) the same way; then the Hopscotch fork
# (newspeak/HOPSCOTCH_FOR_SCENES_DESIGN_2026-12-02.md): its layout and its
# presenters headless on both VMs (EastasiaSceneLayoutProbeApp,
# EastasiaHopscotchProbeApp, EastasiaHopscotchInteractionProbeApp,
# EastasiaHopscotchScrollProbeApp, EastasiaHopscotchShellProbeApp,
# EastasiaHopscotchTilingProbeApp, EastasiaHopscotchTextProbeApp,
# EastasiaTodoMVCProbeApp), and in native windows
# (EastasiaHopscotchWindowProbeApp, EastasiaHopscotchInteractionWindowProbeApp,
# EastasiaHopscotchScrollWindowProbeApp, EastasiaHopscotchShellWindowProbeApp,
# EastasiaHopscotchTilingWindowProbeApp, EastasiaHopscotchTextWindowProbeApp,
# EastasiaTodoMVCWindowProbeApp, which leaves target/scene/todomvc.png).
# scripts/todomvc.sh runs TodoMVC natively, to use by hand. Builds the packager as
# scripts/ffi.sh does, if it is not built.
set -eu
cd "$(dirname "$0")/.."
EASTASIA=$(pwd)
EURASIA=$(cd "${EURASIA:-$EASTASIA/../eurasia-contract}" && pwd)
NEWSPEAK=$(cd "${NEWSPEAK:-$EASTASIA/../newspeak}" && pwd)
PRIMORDIALSOUP=$(cd "${PRIMORDIALSOUP:-$EASTASIA/../primordialsoup}" && pwd)
PSOUP_BIN=$PRIMORDIALSOUP/out/ReleaseX64/primordialsoup
P=$PRIMORDIALSOUP/newspeak
OUT=$EASTASIA/target/scene
PACKAGER=$EASTASIA/target/ffi/EurasiaPackager.vfuel
mkdir -p "$OUT" "$EASTASIA/target/ffi"
within() {
  seconds=$1; shift
  "$@" & pid=$!
  ( sleep "$seconds"; kill "$pid" 2>/dev/null ) & watchdog=$!
  status=0; wait "$pid" || status=$?
  kill "$watchdog" 2>/dev/null || true
  wait "$watchdog" 2>/dev/null || true
  return "$status"
}
if [ ! -f "$PACKAGER" ] || [ "$NEWSPEAK/EurasiaPackager.ns" -nt "$PACKAGER" ]; then
  echo "== building EurasiaPackager.vfuel"
  (cd "$PRIMORDIALSOUP" && "$PSOUP_BIN" ./out/snapshots/WebCompiler.vfuel \
    ./newspeak/*.ns ./newspeak/platform/PrimordialSoup/*.ns \
    "$NEWSPEAK/Newspeak2V5BytecodeCompilation.ns" "$NEWSPEAK/EurasiaPackager.ns" \
    PrimordialSoup/RuntimeWithMirrors EurasiaPackager "$PACKAGER" > "$OUT/build.log" 2>&1)
fi
MODULES="$P/Kernel.ns $P/platform/PrimordialSoup/Collections.ns $NEWSPEAK/platform/Eurasia/Actors.ns $NEWSPEAK/platform/Eurasia/Runtime.ns"
(cd "$EURASIA" && cargo build -q --release -p eurasia-native)
cargo build -q --release -p eastasia-native
EU=$EURASIA/target/release/eurasia
EA=$EASTASIA/target/release/eastasia
package() { # app, image, further modules...
  app=$1; image=$2; shift 2
  # shellcheck disable=SC2086
  (cd "$EURASIA" && "$PSOUP_BIN" "$PACKAGER" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
    "$NEWSPEAK/$app" $MODULES "$@" "$OUT/$image-genesis.eus" > "$OUT/$image-package.log")
  (cd "$OUT" && "$EU" "$image-genesis.eus" "$image.eus")
}

echo "== the model, headless (step 1)"
package EastasiaSceneTreeProbeApp.ns model "$NEWSPEAK/SceneTree.ns"
EASTASIA_JIT=0 "$EA" "$OUT/model.eus" > "$OUT/model.txt" 2>&1 || true
EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/model.eus" > "$OUT/model-compiled.txt" 2>&1 || true
"$EU" "$OUT/model.eus" > "$OUT/model-eurasia.txt" 2>&1 || true
cat "$OUT/model.txt"
for f in model model-compiled model-eurasia; do
  tail -1 "$OUT/$f.txt" | grep -qx done || { cat "$OUT/$f.txt"; echo "the model probe failed ($f)"; exit 1; }
done
cmp -s "$OUT/model.txt" "$OUT/model-eurasia.txt" || { echo "the model probe printed differently on Eurasia"; exit 1; }

echo "== superclass clauses the packager leaves to run time (EurasiaPackagerSuperclassProbeApp)"
package EurasiaPackagerSuperclassProbeApp.ns super "$NEWSPEAK/EurasiaPackagerSuperclassProbeBase.ns"
EASTASIA_JIT=0 "$EA" "$OUT/super.eus" > "$OUT/super.txt" 2>&1 || true
EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/super.eus" > "$OUT/super-compiled.txt" 2>&1 || true
"$EU" "$OUT/super.eus" > "$OUT/super-eurasia.txt" 2>&1 || true
cat "$OUT/super.txt"
for f in super super-compiled super-eurasia; do
  tail -1 "$OUT/$f.txt" | grep -qx done || { cat "$OUT/$f.txt"; echo "the superclass probe failed ($f)"; exit 1; }
done

echo "== CoreGraphics and CoreText, in a window (step 2)"
package EastasiaSceneTreeWindowProbeApp.ns window "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns"
EASTASIA_JIT=0 within 60 "$EA" --app "$OUT/window.eus" > "$OUT/window.txt" 2>&1 || true
EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 within 60 "$EA" --app "$OUT/window.eus" > "$OUT/window-compiled.txt" 2>&1 || true
cat "$OUT/window.txt"
for f in window window-compiled; do
  tail -1 "$OUT/$f.txt" | grep -qx done || { cat "$OUT/$f.txt"; echo "the window probe failed ($f)"; exit 1; }
done
rm -f "$OUT/window.eurl"
EASTASIA_JIT=0 within 60 "$EA" --record "$OUT/window.eurl" --app "$OUT/window.eus" > "$OUT/window-recorded.txt" 2>&1 || true
"$EA" --replay "$OUT/window.eurl" > "$OUT/window-replay-eastasia.txt" 2>&1 || { cat "$OUT/window-replay-eastasia.txt"; echo "Eastasia's replay diverged"; exit 1; }
"$EU" --replay "$OUT/window.eurl" > "$OUT/window-replay-eurasia.txt" 2>&1 || { cat "$OUT/window-replay-eurasia.txt"; echo "Eurasia's replay diverged"; exit 1; }
echo "== events, from AppKit to the scene's nodes (step 3)"
package EastasiaSceneTreeEventsProbeApp.ns events "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns"
EASTASIA_JIT=0 within 60 "$EA" --app "$OUT/events.eus" > "$OUT/events.txt" 2>&1 || true
EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 within 60 "$EA" --app "$OUT/events.eus" > "$OUT/events-compiled.txt" 2>&1 || true
cat "$OUT/events.txt"
for f in events events-compiled; do
  tail -1 "$OUT/$f.txt" | grep -qx done || { cat "$OUT/$f.txt"; echo "the events probe failed ($f)"; exit 1; }
done
rm -f "$OUT/events.eurl"
EASTASIA_JIT=0 within 60 "$EA" --record "$OUT/events.eurl" --app "$OUT/events.eus" > "$OUT/events-recorded.txt" 2>&1 || true
"$EA" --replay "$OUT/events.eurl" > "$OUT/events-replay-eastasia.txt" 2>&1 || { cat "$OUT/events-replay-eastasia.txt"; echo "Eastasia's replay of the events diverged"; exit 1; }
"$EU" --replay "$OUT/events.eurl" > "$OUT/events-replay-eurasia.txt" 2>&1 || { cat "$OUT/events-replay-eurasia.txt"; echo "Eurasia's replay of the events diverged"; exit 1; }
echo "== damage and speed: an IDE-sized scene (step 4)"
package EastasiaSceneTreeSpeedProbeApp.ns speed "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns"
EASTASIA_JIT=0 within 120 "$EA" --app "$OUT/speed.eus" > "$OUT/speed.txt" 2>&1 || true
cat "$OUT/speed.txt"
tail -1 "$OUT/speed.txt" | grep -qx done || { echo "the speed probe failed"; exit 1; }
echo "== the Hopscotch fork: SceneLayout and HopscotchForScenes, headless (steps 1 to 6)"
package EastasiaSceneLayoutProbeApp.ns layout "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns"
package EastasiaHopscotchProbeApp.ns hopscotch "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
package EastasiaHopscotchInteractionProbeApp.ns interaction "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
package EastasiaHopscotchScrollProbeApp.ns scroll "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
package EastasiaHopscotchShellProbeApp.ns shell "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
package EastasiaHopscotchTilingProbeApp.ns tiling "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
package EastasiaHopscotchTextProbeApp.ns text "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
package EastasiaTodoMVCProbeApp.ns todo "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns" "$NEWSPEAK/TodoMVC.ns"
package EastasiaHopscotchHelpProbeApp.ns help "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
for app in layout hopscotch interaction scroll shell tiling text todo help; do
  EASTASIA_JIT=0 "$EA" "$OUT/$app.eus" > "$OUT/$app.txt" 2>&1 || true
  EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/$app.eus" > "$OUT/$app-compiled.txt" 2>&1 || true
  "$EU" "$OUT/$app.eus" > "$OUT/$app-eurasia.txt" 2>&1 || true
  cat "$OUT/$app.txt"
  for f in $app $app-compiled $app-eurasia; do
    tail -1 "$OUT/$f.txt" | grep -qx done || { cat "$OUT/$f.txt"; echo "the $app probe failed ($f)"; exit 1; }
  done
done
echo "== the Hopscotch fork in native windows (steps 1 to 6)"
package EastasiaHopscotchWindowProbeApp.ns hopscotch-window "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
package EastasiaHopscotchInteractionWindowProbeApp.ns interaction-window "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
package EastasiaHopscotchScrollWindowProbeApp.ns scroll-window "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
package EastasiaHopscotchShellWindowProbeApp.ns shell-window "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
package EastasiaHopscotchTilingWindowProbeApp.ns tiling-window "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
package EastasiaHopscotchTextWindowProbeApp.ns text-window "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
package EastasiaTodoMVCWindowProbeApp.ns todo-window "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns" "$NEWSPEAK/TodoMVC.ns"
for app in hopscotch-window interaction-window scroll-window shell-window tiling-window text-window todo-window; do
  EASTASIA_JIT=0 within 60 "$EA" --app "$OUT/$app.eus" > "$OUT/$app.txt" 2>&1 || true
  EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 within 60 "$EA" --app "$OUT/$app.eus" > "$OUT/$app-compiled.txt" 2>&1 || true
  cat "$OUT/$app.txt"
  for f in $app $app-compiled; do
    tail -1 "$OUT/$f.txt" | grep -qx done || { cat "$OUT/$f.txt"; echo "the $app probe failed ($f)"; exit 1; }
    # a callback that raised is reported on stderr, and the run goes on
    ! grep -q "failed:" "$OUT/$f.txt" || { cat "$OUT/$f.txt"; echo "a callback failed in the $app probe ($f)"; exit 1; }
  done
done
echo "The scene tree: the model's checks ok on Eastasia (interpreted and compiled) and on Eurasia; drawn by CoreGraphics and CoreText, its pixels ok, interpreted and compiled; AppKit's events reach its nodes; changes redraw only what they damaged; the recordings replay on both VMs. The Hopscotch fork lays out and shows presenters, its buttons, links, checkboxes, keyed reconciliation and native menus work, it scrolls, with lazy columns of 10000 rows, its windows navigate, resize and come several at a time, a window divides into tiles, text fields take typing and input methods, and TodoMVC runs on it unchanged, headless on both VMs and in native windows."
