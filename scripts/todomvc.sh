#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# TodoMVC (newspeak/TodoMVC.ns, unchanged) as a native application on the
# Hopscotch fork (newspeak/HOPSCOTCH_FOR_SCENES_DESIGN_2026-12-02.md, step 6):
# packages newspeak/EastasiaTodoMVCApp.ns into target/scene/todomvc.eus and
# runs it. It runs until quit (Command-Q). EASTASIA_JIT=1 runs it compiled.
# Builds the packager as scripts/scene.sh does, if it is not built.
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
if [ ! -f "$PACKAGER" ] || [ "$NEWSPEAK/EurasiaPackager.ns" -nt "$PACKAGER" ]; then
  echo "== building EurasiaPackager.vfuel"
  (cd "$PRIMORDIALSOUP" && "$PSOUP_BIN" ./out/snapshots/WebCompiler.vfuel \
    ./newspeak/*.ns ./newspeak/platform/PrimordialSoup/*.ns \
    "$NEWSPEAK/Newspeak2V5BytecodeCompilation.ns" "$NEWSPEAK/EurasiaPackager.ns" \
    PrimordialSoup/RuntimeWithMirrors EurasiaPackager "$PACKAGER" > "$OUT/build.log" 2>&1)
fi
(cd "$EURASIA" && cargo build -q --release -p eurasia-native)
cargo build -q --release -p eastasia-native
(cd "$EURASIA" && "$PSOUP_BIN" "$PACKAGER" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EastasiaTodoMVCApp.ns" "$P/Kernel.ns" "$P/platform/PrimordialSoup/Collections.ns" \
  "$NEWSPEAK/platform/Eurasia/Actors.ns" "$NEWSPEAK/platform/Eurasia/Runtime.ns" \
  "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns" \
  "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns" "$NEWSPEAK/TodoMVC.ns" "$OUT/todomvc-genesis.eus" > "$OUT/todomvc-package.log")
(cd "$OUT" && "$EURASIA/target/release/eurasia" todomvc-genesis.eus todomvc.eus)
exec "$EASTASIA/target/release/eastasia" --app "$OUT/todomvc.eus"
