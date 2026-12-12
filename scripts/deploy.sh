#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# Deploying from what is running (`platform mirrors genesisImageOf...`; the
# VM's genesis_heap): builds newspeak/EurasiaDeployProbe.ns into
# target/deploy/base.eus with Eurasia's scripts/tool-image.py (its main
# tree's, like the packager the other scripts use), as Eurasia's
# scripts/reflection-tests.sh does, and has it write three genesis images
# of itself on Eastasia: with sources, without them, and, without them, of
# just the kernel. That last reaches less than the running program, so
# program objects die in the copy and nil moves; a VM that strips sources
# after collecting the copy writes nil's old address, and the image writer
# panics. Each image must be, byte for byte, the one Eurasia writes, and
# the same interpreted, compiled, and with a collection every 101
# allocations and the heap verified; the first two must hold the packaged
# image's methods and run afresh, and the second must be much the smaller.
# Needs what Eurasia's scripts/genesis.sh needs.
set -eu
cd "$(dirname "$0")/.."
EASTASIA=$(pwd)
EURASIA=${EURASIA:-$EASTASIA/../eurasia-contract}
NEWSPEAK=${NEWSPEAK:-$EASTASIA/../newspeak}
OUT=$EASTASIA/target/deploy
mkdir -p "$OUT"
TOOL_IMAGE=${TOOL_IMAGE:-$EASTASIA/../eurasia/scripts/tool-image.py} # Eurasia's own: the contract tree's looks for the packager where psoup had it
NEWSPEAK=$NEWSPEAK python3 "$TOOL_IMAGE" "$NEWSPEAK/EurasiaDeployProbe.ns" "$OUT" > /dev/null
cargo build -q --release -p eastasia-native
EU=$EURASIA/target/release/eurasia
EA=${EA:-$EASTASIA/target/release/eastasia}
"$EU" --methods "$OUT/genesis.eus" > "$OUT/packaged-methods.txt"

for mode in deploy deploy-without-sources deploy-small-without-sources; do
  EASTASIA_JIT=0 "$EA" "$OUT/base.eus" "$mode" "$OUT/$mode.eus" > "$OUT/$mode.txt" 2>&1 \
    || { cat "$OUT/$mode.txt"; echo "$mode failed"; exit 1; }
  grep -q '^deployed [0-9]* bytes$' "$OUT/$mode.txt" || { cat "$OUT/$mode.txt"; echo "$mode did not deploy"; exit 1; }
  echo "$mode: $(cat "$OUT/$mode.txt")"
  "$EU" --methods "$OUT/$mode.eus" > "$OUT/$mode-methods.txt" \
    || { echo "the image of $mode does not read back"; exit 1; }
  "$EU" "$OUT/base.eus" "$mode" "$OUT/$mode.eurasia.eus" > /dev/null 2>&1 \
    || { echo "$mode failed on Eurasia"; exit 1; }
  cmp "$OUT/$mode.eus" "$OUT/$mode.eurasia.eus" || { echo "the image of $mode differs from Eurasia's"; exit 1; }
  EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/base.eus" "$mode" "$OUT/$mode.compiled.eus" > /dev/null 2>&1 \
    || { echo "$mode failed compiled"; exit 1; }
  cmp "$OUT/$mode.eus" "$OUT/$mode.compiled.eus" || { echo "the image of $mode differs compiled"; exit 1; }
  EURASIA_GC_STRESS=101 EASTASIA_GC_VERIFY=1 EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/base.eus" "$mode" "$OUT/$mode.stress.eus" > /dev/null 2>&1 \
    || { echo "$mode failed under collector stress"; exit 1; }
  cmp "$OUT/$mode.eus" "$OUT/$mode.stress.eus" || { echo "the image of $mode differs under collector stress"; exit 1; }
done

for mode in deploy deploy-without-sources; do
  cmp "$OUT/packaged-methods.txt" "$OUT/$mode-methods.txt" \
    || { echo "the image of $mode has different methods from the packaged image's"; exit 1; }
  (cd "$OUT" && "$EU" "$mode.eus" "$mode.base.eus")
  [ "$("$EA" "$OUT/$mode.base.eus")" = "running, run 1" ] \
    || { echo "the image of $mode does not run afresh"; exit 1; }
done
[ "$(wc -c < "$OUT/deploy-without-sources.eus")" -lt "$(( $(wc -c < "$OUT/deploy.eus") * 2 / 3 ))" ] \
  || { echo "the image deployed without sources still holds them"; ls -l "$OUT"/deploy*.eus; exit 1; }
echo "Deployed images: with sources, without, and of just the kernel; as Eurasia writes them, interpreted, compiled and under collector stress; they run afresh."
