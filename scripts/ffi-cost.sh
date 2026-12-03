#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# The cost of a foreign call (newspeak/EASTASIA_FFI_DESIGN_2026-12-02.md,
# step 6): the Mac host alone (crates/eastasia-mac/examples/ffi_cost.rs),
# then newspeak/EastasiaFFICostApp.ns end to end on Eastasia, interpreted
# and compiled. Measurements, not checks. Run scripts/ffi.sh first: it
# builds the packager this uses.
set -eu
cd "$(dirname "$0")/.."
EASTASIA=$(pwd)
EURASIA=${EURASIA:-$EASTASIA/../eurasia-contract}
NEWSPEAK=${NEWSPEAK:-$EASTASIA/../newspeak}
PRIMORDIALSOUP=${PRIMORDIALSOUP:-$EASTASIA/../primordialsoup}
EURASIA=$(cd "$EURASIA" && pwd)
NEWSPEAK=$(cd "$NEWSPEAK" && pwd)
PRIMORDIALSOUP=$(cd "$PRIMORDIALSOUP" && pwd)
PSOUP_BIN=$PRIMORDIALSOUP/out/ReleaseX64/primordialsoup
P=$PRIMORDIALSOUP/newspeak
OUT=$EASTASIA/target/ffi
MODULES="$P/Kernel.ns $P/platform/PrimordialSoup/Collections.ns $NEWSPEAK/platform/Eurasia/Actors.ns $NEWSPEAK/platform/Eurasia/Runtime.ns"
echo "== the Mac host alone"
cargo run -q --release -p eastasia-mac --example ffi_cost
echo "== end to end from Newspeak"
# shellcheck disable=SC2086
(cd "$EURASIA" && "$PSOUP_BIN" "$OUT/EurasiaPackager.vfuel" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EastasiaFFICostApp.ns" $MODULES "$OUT/cost-genesis.eus" > "$OUT/cost-package.log")
(cd "$OUT" && "$EURASIA/target/release/eurasia" cost-genesis.eus cost-base.eus)
cargo build -q --release -p eastasia-native
echo "-- interpreted"
EASTASIA_JIT=0 target/release/eastasia "$OUT/cost-base.eus"
echo "-- compiled"
target/release/eastasia "$OUT/cost-base.eus"
