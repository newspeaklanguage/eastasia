#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# TodoMVC (newspeak/TodoMVC.ns, unchanged) as a native application on the
# Hopscotch fork (newspeak/HOPSCOTCH_FOR_SCENES_DESIGN_2026-12-02.md, step 6):
# packages newspeak/EastasiaTodoMVCApp.ns into target/scene/todomvc.eus and
# runs it. It runs until quit (Command-Q). EASTASIA_JIT=1 runs it compiled.
# Packages with Eurasia's packager (eurasia/scripts/packager.sh), as scripts/scene.sh does.
set -eu
cd "$(dirname "$0")/.."
EASTASIA=$(pwd)
EURASIA=$(cd "${EURASIA:-$EASTASIA/../eurasia-contract}" && pwd)
NEWSPEAK=$(cd "${NEWSPEAK:-$EASTASIA/../newspeak}" && pwd)
P=$NEWSPEAK # the library sources, formerly primordialsoup/newspeak
OUT=$EASTASIA/target/scene
PACKAGER=${PACKAGER:-$EASTASIA/../eurasia/scripts/packager.sh} # Eurasia's packager, on Eurasia (its stage 0); the contract tree has none
mkdir -p "$OUT" "$EASTASIA/target/ffi"
(cd "$EURASIA" && cargo build -q --release -p eurasia-native)
cargo build -q --release -p eastasia-native
(cd "$EURASIA" && "$PACKAGER" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EastasiaTodoMVCApp.ns" "$P/Kernel.ns" "$P/platform/PrimordialSoup/Collections.ns" \
  "$NEWSPEAK/platform/Eurasia/Actors.ns" "$NEWSPEAK/platform/Eurasia/Runtime.ns" \
  "$NEWSPEAK/SceneTree.ns" "$NEWSPEAK/SceneLayout.ns" "$NEWSPEAK/SceneTreeCoreGraphics.ns" \
  "$NEWSPEAK/TextLayout.ns" "$NEWSPEAK/TextEditing.ns" "$NEWSPEAK/HopscotchForScenes.ns" "$NEWSPEAK/TodoMVC.ns" "$OUT/todomvc-genesis.eus" > "$OUT/todomvc-package.log")
(cd "$OUT" && "$EURASIA/target/release/eurasia" todomvc-genesis.eus todomvc.eus)
exec "$EASTASIA/target/release/eastasia" --app "$OUT/todomvc.eus"
