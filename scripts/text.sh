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
# The reflective platform, as Eurasia's IDE has it (RuntimeWithMirrors and the compiler it uses), and
# what NewspeakColorization needs (its grammar and parsers, and psoup's graphics and text): for the
# code editor's probes, which colorize as Browsing does.
REFLECTIVE="$NEWSPEAK/platform/Eurasia/Mirrors.ns $NEWSPEAK/platform/Eurasia/RuntimeWithMirrors.ns $P/NewspeakASTs.ns $P/NewspeakPredictiveParsing.ns $P/IntermediatesForPrimordialSoup.ns $P/NewspeakCompilation.ns $P/NewspeakBytecodeCompilation.ns $NEWSPEAK/Newspeak2V5BytecodeCompilation.ns $P/MetadataParsing.ns"
COLORIZING="$NEWSPEAK/CombinatorialParsing.ns $NEWSPEAK/NewspeakGrammar.ns $NEWSPEAK/NewspeakColorization.ns $NEWSPEAK/GraphicsForHTML5.ns $NEWSPEAK/TextModule.ns"

# Native text editing (NATIVE_TEXT_EDITING_DESIGN_2026-12-03.md in newspeak): each step's probes,
# headless on Eastasia (interpreted and compiled) and Eurasia, then in native windows.

echo "== TextLayout, headless (step 1)"
package EastasiaTextLayoutProbeApp.ns textlayout "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/TextLayout.ns"
echo "== TextEditing, headless (step 2)"
package EastasiaTextEditingProbeApp.ns textediting "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns"
echo "== a Hopscotch editor of several lines, headless (step 2)"
package EastasiaHopscotchEditorProbeApp.ns editor "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
echo "== the code editor (codeMirror:), headless (step 3)"
package EastasiaCodeEditorProbeApp.ns code $REFLECTIVE $COLORIZING "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
for app in textlayout textediting editor code; do
  EASTASIA_JIT=0 "$EA" "$OUT/$app.eus" > "$OUT/$app.txt" 2>&1 || true
  EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/$app.eus" > "$OUT/$app-compiled.txt" 2>&1 || true
  "$EU" "$OUT/$app.eus" > "$OUT/$app-eurasia.txt" 2>&1 || true
  cat "$OUT/$app.txt"
  for f in $app $app-compiled $app-eurasia; do
    tail -1 "$OUT/$f.txt" | grep -qx done || { cat "$OUT/$f.txt"; echo "the $app probe failed ($f)"; exit 1; }
  done
  cmp -s "$OUT/$app.txt" "$OUT/$app-eurasia.txt" || { echo "the $app probe printed differently on Eurasia"; exit 1; }
done
echo "== TextLayout in a native window (step 1)"
package EastasiaTextLayoutWindowProbeApp.ns textlayout-window "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns" "$NEWSPEAK/TextLayout.ns"
echo "== a Hopscotch editor of several lines in a native window (step 2)"
package EastasiaHopscotchEditorWindowProbeApp.ns editor-window "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
echo "== the code editor in a native window (step 3)"
package EastasiaCodeEditorWindowProbeApp.ns code-window $REFLECTIVE $COLORIZING "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns" "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns"
for app in textlayout-window editor-window code-window; do
  EASTASIA_JIT=0 within 60 "$EA" --app "$OUT/$app.eus" > "$OUT/$app.txt" 2>&1 || true
  EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 within 60 "$EA" --app "$OUT/$app.eus" > "$OUT/$app-compiled.txt" 2>&1 || true
  cat "$OUT/$app.txt"
  for f in $app $app-compiled; do
    tail -1 "$OUT/$f.txt" | grep -qx done || { cat "$OUT/$f.txt"; echo "the $app probe failed ($f)"; exit 1; }
  done
done
echo "all text probes passed"
