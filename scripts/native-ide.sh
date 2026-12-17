#!/bin/sh
# Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
# code is governed by a BSD-style license that can be found in the LICENSE file.
# The Newspeak IDE as a native application on Eastasia (newspeak/NATIVE_TEXT_EDITING_DESIGN_2026-12-03.md,
# section 5.1, the native IDE track): HopscotchWebIDE on newspeak's NativeRuntime, its Hopscotch the
# native fork (HopscotchForScenes). Built as eurasia/scripts/build.sh builds its applications (EurasiaBuild,
# from newspeak/EurasiaBuildList.ns: the application native-ide, on EurasiaDeployment's
# withMirrorsAndNativeHopscotch), but into target/native-ide here, so that Eurasia's own target/build is left
# as it is; then started with eastasia --app. Builds Eurasia's VMs from the Eurasia checkout as it stands.
#
#   scripts/native-ide.sh            build, then run (until quit) in the current directory, where the IDE keeps
#                                    its drafts repository (newspeak-ide-drafts); the checks below run in
#                                    target/native-ide
#   scripts/native-ide.sh build      build only
#   scripts/native-ide.sh start      run (until quit) as run does, without building: the image and the VM the
#                                    last build left (IMAGE=<file> runs another, a saved one, say)
#   SKIP_VMS=1 (any mode)            use the VMs as they are, not built by cargo first (while another session's
#                                    VM checks run on them)
#   scripts/native-ide.sh check      build, run for a while, and report how far the IDE got: N1 passes when
#                                    HopscotchWebIDE's main:args: ran natively (whatever it then failed on);
#                                    a picture of its window, 15 s in, is written to target/native-ide/home.png;
#                                    CLICKS='--click=Workspaces ...' presses those labels first, 5 s apart
#                                    (also --type=<text>, --command=<selector>, --expect=<label>; CLICKS is
#                                    read with the shell's quoting: CLICKS="--click='Newspeak Source'")
#   scripts/native-ide.sh workspace  N4: opens Workspaces, types 3+4, selects it, evaluates (Shift-Return's
#                                    evaluate:), and passes only if the window then shows 7. With
#                                    NEGATIVE=1 it leaves out the evaluation, and must then fail.
#   scripts/native-ide.sh secrets    N3: NativeHost's secrets, in the Keychain (under ns_probe_, cleared before
#                                    and after): EastasiaKeychainProbeApp, five checks.
#   scripts/native-ide.sh drafts     N3: NativeHost's drafts repository, real git, in a fresh temporary
#                                    repository: EastasiaDraftsProbeApp.
#   scripts/native-ide.sh history    N3: accepts beWeak (as browse), opens its history, which must list the
#                                    Baseline commit, and expands it (Make Live appears). With NEGATIVE=1 it
#                                    does not accept, so there is no history, and must fail.
#   scripts/native-ide.sh lastresort a handler of last resort that fails is entered once, and the VM goes on
#                                    (EastasiaFailingHandlerProbeApp); without the guard it re-entered itself
#                                    without end, and native IDEs ran away (2026-12-04).
#   scripts/native-ide.sh restore    N3: evaluates 3+4 in a workspace and saves the image (⤓), then starts a new
#                                    process from it, which must show the workspace with its 7.
#   scripts/native-ide.sh browse     N5: Newspeak Source, Ducts, Duct, expands beWeak, edits it (the edit
#                                    bar, ✓, appears) and accepts it (the bar goes); passes only if both are
#                                    seen. With NEGATIVE=1 it does not accept, and must then fail. The
#                                    accepted method lives in that run's image only; no file is written.
set -eu
CALLER=$(pwd) # where the IDE runs (scripts/native-ide.sh run): its drafts repository goes in newspeak-ide-drafts here
cd "$(dirname "$0")/.."
EASTASIA=$(pwd)
EURASIA=$(cd "${EURASIA:-$EASTASIA/../eurasia}" && pwd)
NEWSPEAK=$(cd "${NEWSPEAK:-$EASTASIA/../newspeak}" && pwd)
# Where the IDE finds its images (HopscotchForScenes imageDirectories): the newspeak checkout holds their files.
export NEWSPEAK_IMAGES="${NEWSPEAK_IMAGES:-$NEWSPEAK}"
# Where documents not yet loaded are read from (NativeHost FolderFetcher), with no network natively: web/docs beside the checkout.
export NEWSPEAK_DOCUMENTS="${NEWSPEAK_DOCUMENTS:-$(dirname "$NEWSPEAK")/docs}"
OUT=$EASTASIA/target/native-ide
STAGE=$OUT/build-stage
WASM=$EURASIA/target/wasm32-unknown-unknown/release/eurasia_web.wasm
mkdir -p "$OUT" "$STAGE"
APP_PID=''
trap '[ -n "$APP_PID" ] && kill -9 "$APP_PID" 2>/dev/null || true' EXIT INT TERM
run_app() { # seconds, then eastasia's arguments after --app base.eus: run the IDE in $OUT for that long, then stop it
  # exec, so that $! is eastasia itself, not a subshell (killing a subshell left eastasia running: 2026-12-04, 16
  # leaked IDEs, six of them runaways at 34-48 GB, exhausted memory and the kernel panicked). Its resident memory is
  # watched: past MAX_MB (4096) it is killed and the run fails.
  secs=$1; shift
  ( cd "$OUT" && exec "$EASTASIA/target/release/eastasia" --app "${IMAGE:-$OUT/native-ide/base.eus}" "$@" ) > "$OUT/run.txt" 2>&1 &
  APP_PID=$!
  t=0; peak=0; over=''
  while [ "$t" -lt "$secs" ] && kill -0 "$APP_PID" 2>/dev/null; do
    sleep 1; t=$((t + 1))
    rss=$(ps -o rss= -p "$APP_PID" 2>/dev/null | tr -d ' ')
    [ -n "$rss" ] && [ "$rss" -gt "$peak" ] && peak=$rss
    if [ -n "$rss" ] && [ "$rss" -gt $(( ${MAX_MB:-4096} * 1024 )) ]; then over=$t; break; fi
  done
  kill "$APP_PID" 2>/dev/null || true; sleep 1; kill -9 "$APP_PID" 2>/dev/null || true
  wait "$APP_PID" 2>/dev/null || true # its status is the kill's: not a failure (set -e)
  APP_PID=''
  echo "memory: peak $((peak / 1024)) MB over ${t}s" >> "$OUT/run.txt"
  [ -z "$over" ] && return 0
  echo "FAILED: eastasia passed ${MAX_MB:-4096} MB after ${over}s, and was killed"; exit 1
}
probe() { # app, image, label, and a module more the app takes after NativeHost (if any): package a NativeHost probe as scene.sh packages its probes, run it on Eastasia
  PACKAGER=${PACKAGER:-$EASTASIA/../eurasia/scripts/packager.sh}
  P=$NEWSPEAK
  (cd "$EURASIA" && cargo build -q --release -p eurasia-native)
  cargo build -q --release -p eastasia-native
  (cd "$EURASIA" && "$PACKAGER" --entry-in-kernel "$NEWSPEAK/platform/Eurasia/InternalKernel.ns" \
    kernel/natives.tsv "$NEWSPEAK/$1" "$P/Kernel.ns" "$P/Collections.ns" \
    "$NEWSPEAK/platform/Eurasia/Actors.ns" "$NEWSPEAK/platform/Eurasia/Runtime.ns" "$NEWSPEAK/platform/Eurasia/NativeHost.ns" \
    ${4:+"$NEWSPEAK/$4"} "$OUT/$2-genesis.eus" > "$OUT/$2-package.log")
  (cd "$OUT" && "$EURASIA/target/release/eurasia" "$2-genesis.eus" "$2.eus")
  "$EASTASIA/target/release/eastasia" "$OUT/$2.eus" > "$OUT/$2.txt" 2>&1 || true
  grep -E "^(ok|FAILED)" "$OUT/$2.txt"
  [ "$(tail -1 "$OUT/$2.txt")" = done ] && { echo "ok: N3, $3"; exit 0; }
  echo "FAILED: $3"; grep -v "^ok" "$OUT/$2.txt" | head -12; exit 1
}
# N3: NativeHost's secrets (Keychain) and settings; the IDE's drafts repository (Drafts over its git service: real git).
[ "${1:-run}" = secrets ] && probe EastasiaKeychainProbeApp.ns keychain "secrets in the Keychain, settings in the image"
[ "${1:-run}" = drafts ] && probe EastasiaDraftsProbeApp.ns drafts "the drafts repository (Drafts) in real git" Drafts.ns
# A handler of last resort that fails is not re-entered (Actors MessageLoop unhandledException:from:; 2026-12-04).
[ "${1:-run}" = lastresort ] && probe EastasiaFailingHandlerProbeApp.ns lastresort "a failing handler of last resort is entered once"
if [ "${1:-run}" = start ]; then
  IMAGE=${IMAGE:-$OUT/native-ide/base.eus}
  [ -f "$IMAGE" ] || { echo "no image at $IMAGE: build first (scripts/native-ide.sh build)"; exit 1; }
  cd "$CALLER" && exec "$EASTASIA/target/release/eastasia" --app "$IMAGE"
fi
if [ "${SKIP_VMS:-0}" = 1 ]; then
  echo "== the VMs: not built (SKIP_VMS=1), used as they are"
else
  echo "== the VMs"
  (cd "$EURASIA" && cargo build -q --release -p eurasia-native && cargo build -q --release -p eurasia-web --target wasm32-unknown-unknown)
  cargo build -q --release -p eastasia-native
fi
echo "== EurasiaBuild's image"
(cd "$EURASIA" && python3 scripts/tool-image.py "$NEWSPEAK/EurasiaBuild.ns" "$NEWSPEAK/platform/Eurasia/EurasiaPackager.ns" \
  "$NEWSPEAK/platform/Eurasia/EurasiaNatives.ns" "$NEWSPEAK/EurasiaDeployment.ns" "$STAGE" > /dev/null)
echo "== stamping BuildInfo"
NS_SHA=$(git -C "$NEWSPEAK" rev-parse --short HEAD 2>/dev/null || echo unknown)
NS_DATE=$(git -C "$NEWSPEAK" show -s --format=%cs HEAD 2>/dev/null || echo unknown)
VM_SHA=$(git -C "$EASTASIA" rev-parse --short HEAD 2>/dev/null || echo unknown)
DIRTY=''
test -n "$(git -C "$NEWSPEAK" status --porcelain --untracked-files=no 2>/dev/null)$(git -C "$EASTASIA" status --porcelain --untracked-files=no 2>/dev/null)" && DIRTY=' (dirty)'
BUILT=$(date -u +%Y-%m-%dT%H:%MZ)
cat > "$OUT/BuildInfo.ns" <<NSEOF
Newspeak3
'Root'
class BuildInfo packageUsing: manifest = (
	(* Build stamp -- GENERATED by eastasia/scripts/native-ide.sh for this build; not tracked. *)
) (
) : (
	public builtAt = (
		^'${BUILT}'
	)
	public dirty = (
		^'${DIRTY}'
	)
	public version = (
		^'${NS_SHA} ${NS_DATE}, VM Eastasia ${VM_SHA}'
	)
)
NSEOF
echo "== packaging (native-ide)"
rm -f "$OUT/native-ide.genesis.eus"
(cd "$EURASIA" && EURASIA_JIT=1 node web/run-node.mjs "$WASM" "$STAGE/base.eus" \
  "$NEWSPEAK" "$EURASIA" "$OUT/BuildInfo.ns" "$OUT" native-ide) | tee "$OUT/build.log"
[ -f "$OUT/native-ide.genesis.eus" ] || { echo "nothing was packaged; see $OUT/build.log"; exit 1; }
echo "== genesis"
mkdir -p "$OUT/native-ide"
(cd "$OUT/native-ide" && "$EURASIA/target/release/eurasia" "$OUT/native-ide.genesis.eus" base.eus)
echo "native-ide: $OUT/native-ide/base.eus"
[ "${1:-run}" = build ] && exit 0
if [ "${1:-run}" = workspace ]; then
  rm -f "$OUT/home.png"
  EVALUATE="--command=evaluate:"; [ "${NEGATIVE:-0}" = 1 ] && EVALUATE=""
  run_app ${CHECK_SECONDS:-50} --picture="$OUT/home.png" \
    --click=Workspaces --type=3+4 --command=selectAll: $EVALUATE --expect=7
  [ -f "$OUT/home.png" ] && echo "picture: $OUT/home.png"
  grep -q "^expect 7: true" "$OUT/run.txt" && { echo "ok: N4, 3+4 evaluated to 7 in a native workspace"; exit 0; }
  echo "FAILED: no 7 after evaluating 3+4"; grep -E "^(click|typed|command|expect)|Exception" "$OUT/run.txt"; exit 1
fi
if [ "${1:-run}" = browse ]; then
  rm -f "$OUT/home.png"
  ACCEPT="--command=accept:"; [ "${NEGATIVE:-0}" = 1 ] && ACCEPT=""
  run_app ${CHECK_SECONDS:-90} --picture="$OUT/home.png" \
    "--click=Newspeak Source" --click=Ducts --click=Duct --click=beWeak --command=moveToEndOfDocument: \
    --command=moveUp: --command=moveToEndOfLine: "--type= (* native *)" --expect=✓ $ACCEPT --expect=✓
  [ -f "$OUT/home.png" ] && echo "picture: $OUT/home.png"
  [ "$(grep "^expect ✓:" "$OUT/run.txt" | tr '\n' ' ')" = "expect ✓: true expect ✓: false " ] && {
    echo "ok: N5, a method edited and accepted in a native class browser"; exit 0; }
  echo "FAILED: no edit, or no accept"; grep -E "^(click|typed|command|expect)|Exception" "$OUT/run.txt"; exit 1
fi
if [ "${1:-run}" = history ]; then
  rm -f "$OUT/home.png"; rm -rf "$OUT/newspeak-ide-drafts"
  ACCEPT="--command=accept:"; [ "${NEGATIVE:-0}" = 1 ] && ACCEPT=""
  run_app ${CHECK_SECONDS:-105} --picture="$OUT/home.png" \
    "--click=Newspeak Source" --click=Ducts --click=Duct --click=beWeak --command=moveToEndOfDocument: \
    --command=moveUp: --command=moveToEndOfLine: "--type= (* native *)" $ACCEPT "--click=☰@beWeak" \
    "--expect=Baseline: Ducts" "--click=▸@Baseline: Ducts" "--expect=Make Live"
  [ -f "$OUT/home.png" ] && echo "picture: $OUT/home.png"
  grep -q "Exception" "$OUT/run.txt" || [ "$(grep "^expect" "$OUT/run.txt" | tr '\n' ' ')" != "expect Baseline: Ducts: true expect Make Live: true " ] || {
    echo "ok: N3, an Accept's history read back from the drafts repository in real git"; exit 0; }
  echo "FAILED: no history"; grep -E "^(click|typed|command|expect)|Exception" "$OUT/run.txt"; exit 1
fi
if [ "${1:-run}" = restore ]; then
  rm -f "$OUT/Newspeak IDE"*.eus "$OUT/home.png"
  run_app ${CHECK_SECONDS:-60} --click=Workspaces --type=3+4 --command=selectAll: --command=evaluate: --expect=7 "--click=⤓"
  SAVED=$(sed -n 's/^alert: Saved the image in \(.*\.eus\)\. .*/\1/p' "$OUT/run.txt")
  grep -q "^expect 7: true" "$OUT/run.txt" && [ -n "$SAVED" ] && [ -f "$SAVED" ] || {
    echo "FAILED: no image saved"; grep -E "^(click|expect|alert)|Exception" "$OUT/run.txt"; exit 1; }
  echo "saved: $SAVED"
  mv "$OUT/run.txt" "$OUT/run-saving.txt"
  IMAGE="$SAVED" run_app ${CHECK_SECONDS:-45} --picture="$OUT/home.png" --expect=7
  [ -f "$OUT/home.png" ] && echo "picture: $OUT/home.png"
  # The 7 is in the scene whether or not a window shows it (the image keeps the boxes); the picture, taken from the
  # new process's own view, is what shows that the window was opened again.
  [ -f "$OUT/home.png" ] && grep -q "^expect 7: true" "$OUT/run.txt" && ! grep -q "Exception\|failed" "$OUT/run.txt" && {
    echo "ok: N3, an image saved natively starts again in a new process as it was saved"; exit 0; }
  echo "FAILED: the restored image does not show the workspace"; grep -E "^(click|expect)|Exception|failed" "$OUT/run.txt"; exit 1
fi
if [ "${1:-run}" = check ]; then
  rm -f "$OUT/home.png"
  eval "set -- ${CLICKS:-}"
  run_app ${CHECK_SECONDS:-40} --picture="$OUT/home.png" "$@"
  [ -f "$OUT/home.png" ] && echo "picture: $OUT/home.png"
  echo "-- first failure, if any:"; grep -m1 -E "Exception|failed|Unhandled" "$OUT/run.txt" || echo "(none)"
  grep -q "HopscotchWebIDE main:args:" "$OUT/run.txt" && { echo "ok: N1, HopscotchWebIDE's main:args: ran natively"; exit 0; }
  grep -q "Exception\|Unhandled" "$OUT/run.txt" || { echo "ok: ran without failing"; exit 0; }
  echo "FAILED: the IDE did not reach main:args:"; cat "$OUT/run.txt"; exit 1
fi
echo "== running (quit it to end)"
cd "$CALLER" && exec "$EASTASIA/target/release/eastasia" --app "$OUT/native-ide/base.eus"
