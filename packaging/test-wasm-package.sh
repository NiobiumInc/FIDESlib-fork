#!/usr/bin/env bash
#
# Prove the browser-client package matches a native FIDESlib package: the same OpenFHE,
# so a browser and a server read each other's keys and ciphertexts and compute
# byte-identical results.
#
# Builds the package's parity example (client.cpp) twice -- to WebAssembly against the
# browser-client package, run under Node, and natively against the FIDESlib package --
# plus server.cpp, which evaluates through FIDESlib's API on its CPU backend. Then:
#   browser keys  wasm keygen + encrypt; the FIDESlib server, the native client and the
#                 wasm client each evaluate rot(x*x, 1) + x: all three results must be
#                 byte-identical, and the wasm client must decrypt the server's
#   native keys   the reverse: native keygen + encrypt; wasm re-serializes the ciphertext
#                 byte for byte, computes what the server computes, and decrypts it
#
# Usage: test-wasm-package.sh <client-tarball-or-dir> <fideslib-tarball-or-dir> [workdir]
#
# Environment:
#   RING   ring dimension (default 65536, the size the Fog runs; smaller is faster)
#   CXX    native compiler (default c++)
#   NODE   the Node.js that runs the WebAssembly client (default node on PATH). wasm64
#          needs Node 24 or newer. emsdk exports its own as EMSDK_NODE but leaves any
#          other node first on PATH.
# Needs Emscripten (em++) on PATH.
set -euo pipefail
CLIENT_PKG_IN=${1:?usage: test-wasm-package.sh <client-pkg> <fideslib-pkg> [workdir]}
NATIVE_PKG_IN=${2:?usage: test-wasm-package.sh <client-pkg> <fideslib-pkg> [workdir]}
WORK=${3:-$(mktemp -d)}
RING=${RING:-65536}
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)

unpack() {  # <tarball-or-dir> <name glob>
    if [ -f "$1" ]; then
        mkdir -p "$WORK/pkg"
        tar -xzf "$1" -C "$WORK/pkg"
        find "$WORK/pkg" -maxdepth 1 -mindepth 1 -type d -name "$2" | head -1
    else
        (cd "$1" && pwd)
    fi
}
CPKG=$(unpack "$CLIENT_PKG_IN" 'fideslib-client-*')
NPKG=$(unpack "$NATIVE_PKG_IN" 'fideslib-[lm]*')
[ -f "$CPKG/BUILDINFO" ] || { echo "no browser-client package at $CLIENT_PKG_IN" >&2; exit 2; }
[ -d "$NPKG/include/fideslib" ] || { echo "no FIDESlib package at $NATIVE_PKG_IN" >&2; exit 2; }
SRC="$CPKG/share/fideslib-client/examples/parity"
info() { awk -v k="$1" '$1 == k { $1 = ""; sub(/^ /, ""); print }' "$CPKG/BUILDINFO"; }
ARCH=$(info wasm_arch)
NODE=${NODE:-node}
echo "== browser client: $(basename "$CPKG") ($ARCH, Emscripten $(info emscripten))"
echo "== FIDESlib:       $(basename "$NPKG")"
echo "== Node.js:        $("$NODE" --version) ($(command -v "$NODE"))"

# ---- build ----------------------------------------------------------------------------
mkdir -p "$WORK/build"
echo "== building (logs in $WORK/build)"
# The WebAssembly client takes every input from BUILDINFO, as a consumer's build would, so
# this run also proves BUILDINFO. Include directories and libraries are package-relative.
[ -n "$(info consumer_includes)" ] || { echo "$CPKG/BUILDINFO has no consumer_includes line" >&2; exit 2; }
WASM_INCLUDES=(); for d in $(info consumer_includes); do WASM_INCLUDES+=(-I"$CPKG/$d"); done
WASM_LIBS=(); for l in $(info consumer_libs); do WASM_LIBS+=("$CPKG/$l"); done
# shellcheck disable=SC2046 # the recorded flags are word lists
em++ -std=c++17 -O2 $(info consumer_cxxflags) "${WASM_INCLUDES[@]}" "$SRC/client.cpp" \
    "${WASM_LIBS[@]}" $(info consumer_ldflags) -sNODERAWFS=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8MB \
    -o "$WORK/build/client.js" >"$WORK/build/wasm.log" 2>&1 \
    || { echo "wasm build failed:" >&2; tail -30 "$WORK/build/wasm.log" >&2; exit 1; }
INCLUDES=(-I"$NPKG/include/fideslib" -I"$NPKG/include")
for sub in "" /core /pke /binfhe /third-party/include; do
    [ -d "$NPKG/include/openfhe$sub" ] && INCLUDES+=(-I"$NPKG/include/openfhe$sub")
done
for prog in client server; do
    "${CXX:-c++}" -std=c++20 -O2 "${INCLUDES[@]}" "$SRC/$prog.cpp" -o "$WORK/build/$prog" \
        -L"$NPKG/lib" -lfideslib -Wl,-rpath,"$NPKG/lib" >"$WORK/build/$prog.log" 2>&1 \
        || { echo "native $prog build failed:" >&2; tail -30 "$WORK/build/$prog.log" >&2; exit 1; }
done
WASM=("$NODE" "$WORK/build/client.js")
NAT="$WORK/build/client"
SRV="$WORK/build/server"
echo "  wasm module $(du -h "$WORK/build/client.wasm" | cut -f1)"

fail=0
check() {  # <label> <command...>: run, report PASS/FAIL, keep going
    local label=$1; shift
    if out=$("$@" 2>&1); then
        printf '  %-58s PASS %s\n' "$label" "$(grep -m1 'max error' <<<"$out" || true)"
    else
        printf '  %-58s FAIL\n' "$label"; sed 's/^/      /' <<<"$out" | tail -8; fail=1
    fi
}
same() {  # <label> <file> <file>
    if cmp -s "$2" "$3"; then printf '  %-58s PASS (%s bytes)\n' "$1" "$(wc -c <"$2" | tr -d ' ')"
    else printf '  %-58s FAIL (%s vs %s bytes)\n' "$1" "$(wc -c <"$2" | tr -d ' ')" "$(wc -c <"$3" | tr -d ' ')"; fail=1; fi
}
server_home() {  # what a server is given: everything but the secret key
    mkdir -p "$1/server"; cp "$1"/{cc,pk,mk,rk}.bin "$1/server/"
}

echo "== configuration"
W_INFO=$("${WASM[@]}" info); N_INFO=$("$NAT" info)
echo "  wasm:   $W_INFO"
echo "  native: $N_INFO"
for k in nativeint reduced_noise; do
    w=$(tr ' ' '\n' <<<"$W_INFO" | grep "^$k="); n=$(tr ' ' '\n' <<<"$N_INFO" | grep "^$k=")
    if [ "$w" = "$n" ]; then printf '  %-58s PASS\n' "$k matches ($w)"
    else printf '  %-58s FAIL (%s vs %s)\n' "$k matches" "$w" "$n"; fail=1; fi
done

echo "== browser keys (ring $RING): wasm keygen and encrypt"
A="$WORK/browser"; rm -rf "$A"; mkdir -p "$A"
check "wasm keygen" "${WASM[@]}" keygen "$A" "$RING"
check "wasm encrypt" "${WASM[@]}" encrypt "$A" "$A/x.bin"
server_home "$A"
check "FIDESlib server evaluates the browser's ciphertext" "$SRV" "$A/server" "$A/x.bin" "$A/y_server.bin"
check "native OpenFHE evaluates it" "$NAT" eval "$A" "$A/x.bin" "$A/y_native.bin"
check "wasm OpenFHE evaluates it" "${WASM[@]}" eval "$A" "$A/x.bin" "$A/y_wasm.bin"
same "server result == wasm result, byte for byte" "$A/y_server.bin" "$A/y_wasm.bin"
same "native result == wasm result, byte for byte" "$A/y_native.bin" "$A/y_wasm.bin"
check "wasm decrypts the server's result" "${WASM[@]}" decrypt "$A" "$A/y_server.bin"

echo "== native keys (ring $RING): native keygen and encrypt"
B="$WORK/native"; rm -rf "$B"; mkdir -p "$B"
check "native keygen" "$NAT" keygen "$B" "$RING"
check "native encrypt" "$NAT" encrypt "$B" "$B/x.bin"
check "wasm reads and rewrites the ciphertext" "${WASM[@]}" copy "$B" "$B/x.bin" "$B/x_wasm.bin"
same "rewritten ciphertext == original, byte for byte" "$B/x.bin" "$B/x_wasm.bin"
server_home "$B"
check "FIDESlib server evaluates it" "$SRV" "$B/server" "$B/x.bin" "$B/y_server.bin"
check "wasm OpenFHE evaluates it" "${WASM[@]}" eval "$B" "$B/x.bin" "$B/y_wasm.bin"
same "server result == wasm result, byte for byte" "$B/y_server.bin" "$B/y_wasm.bin"
check "wasm decrypts the server's result" "${WASM[@]}" decrypt "$B" "$B/y_server.bin"
check "native decrypts the wasm result" "$NAT" decrypt "$B" "$B/y_wasm.bin"

if [ "$fail" = 0 ]; then echo "== PASS"; else echo "== FAIL"; fi
exit $fail
