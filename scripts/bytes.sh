#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# Bytes in bulk between Newspeak and the native host: builds
# newspeak/EastasiaBulkBytesProbeApp.ns, which copies a megabyte into C
# memory and back in one host operation each way, passes a ByteArray as
# an NSData and reads one back (native 185), deflates and inflates it by
# Foundation, has zlib's crc32 read the memory, and writes and reads a
# file by the VM (natives 91 and 92). Runs it interpreted, compiled, and
# with a collection every 101 allocations and the heap verified.
# Needs what Eurasia's scripts/genesis.sh needs.
set -eu
cd "$(dirname "$0")/.."
EASTASIA=$(pwd)
EURASIA=${EURASIA:-$EASTASIA/../eurasia-contract}
NEWSPEAK=${NEWSPEAK:-$EASTASIA/../newspeak}
PRIMORDIALSOUP=${PRIMORDIALSOUP:-$EASTASIA/../primordialsoup}
PSOUP_BIN=$PRIMORDIALSOUP/out/ReleaseX64/primordialsoup
P=$PRIMORDIALSOUP/newspeak
OUT=$EASTASIA/target/bytes
mkdir -p "$OUT"
(cd "$PRIMORDIALSOUP" && "$PSOUP_BIN" ./out/snapshots/WebCompiler.vfuel \
  ./newspeak/*.ns \
  ./newspeak/platform/PrimordialSoup/*.ns \
  "$NEWSPEAK/Newspeak2V5BytecodeCompilation.ns" \
  "$NEWSPEAK/EurasiaPackager.ns" \
  PrimordialSoup/RuntimeWithMirrors EurasiaPackager "$OUT/EurasiaPackager.vfuel" > "$OUT/build.log" 2>&1) \
  || { echo "building the packager failed; see $OUT/build.log"; exit 1; }
MODULES="$P/Kernel.ns $P/platform/PrimordialSoup/Collections.ns $NEWSPEAK/platform/Eurasia/Actors.ns $NEWSPEAK/platform/Eurasia/Runtime.ns"
# shellcheck disable=SC2086
(cd "$EURASIA" && "$PSOUP_BIN" "$OUT/EurasiaPackager.vfuel" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" kernel/natives.tsv \
  "$NEWSPEAK/EastasiaBulkBytesProbeApp.ns" $MODULES "$OUT/genesis.eus" > "$OUT/package.log")
(cd "$EURASIA" && cargo build -q --release -p eurasia-native)
cargo build -q --release -p eastasia-native
EU=$EURASIA/target/release/eurasia
EA=${EA:-$EASTASIA/target/release/eastasia}
(cd "$OUT" && "$EU" genesis.eus base.eus)

EASTASIA_JIT=0 "$EA" "$OUT/base.eus" "$OUT/written.bin" > "$OUT/interpreted.txt" 2> "$OUT/interpreted.err" || true
cat "$OUT/interpreted.txt"
tail -1 "$OUT/interpreted.txt" | grep -qx done || { echo "the probe failed"; exit 1; }
[ "$(wc -c < "$OUT/written.bin")" -eq 1048576 ] || { echo "the file written is not a megabyte"; exit 1; }
EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/base.eus" "$OUT/written.bin" > "$OUT/compiled.txt" 2> /dev/null || true
cmp "$OUT/interpreted.txt" "$OUT/compiled.txt" || { echo "the probe differs compiled"; exit 1; }
EURASIA_GC_STRESS=101 EASTASIA_GC_VERIFY=1 EASTASIA_JIT=1 EASTASIA_JIT_WAIT=1 "$EA" "$OUT/base.eus" "$OUT/written.bin" > "$OUT/stress.txt" 2> /dev/null || true
cmp "$OUT/interpreted.txt" "$OUT/stress.txt" || { echo "the probe differs under collector stress"; exit 1; }
echo "Bytes in bulk: into memory and back, as an NSData and back, through Foundation, zlib and a file; interpreted, compiled and under collector stress."
