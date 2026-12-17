#!/usr/bin/env bash
#
# Build the browser-client package: OpenFHE compiled to WebAssembly with Emscripten, from
# the same source, patch and options as the native FIDESlib packages (openfhe-common.sh).
# A browser client (key generation, encryption, decryption) linked against it makes keys
# and ciphertexts a FIDESlib server reads, and computes bit for bit what the server's
# OpenFHE computes. packaging/test-wasm-package.sh proves that against a native package.
#
# The package holds OpenFHE only: FIDESlib and haze are server-side and stay native.
#
# Usage: build-wasm.sh [version]
#
# Environment:
#   WASM_ARCH     wasm32 (default) or wasm64. wasm64 (Memory64) lifts the 4 GB memory cap
#                 but runs slower and does not load in Safari yet.
#   BUILD_ROOT    scratch build trees    (default /opt/$USER/fideslib-wasm/build)
#   OUT_DIR       where the tarball goes (default <repo>/packaging/dist)
#   JOBS          parallelism            (default nproc)
#   DEPS_CACHED=1 skip step 1 and reuse $BUILD_ROOT/openfhe-install-$WASM_ARCH
#
# Needs Emscripten on PATH (emsdk activated, or brew install emscripten).

set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VERSION=${1:-$(date -u +%Y.%m.%d)}
WASM_ARCH=${WASM_ARCH:-wasm32}
JOBS=${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}
BUILD_ROOT=${BUILD_ROOT:-/opt/${USER}/fideslib-wasm/build}
OUT_DIR=${OUT_DIR:-$REPO/packaging/dist}

# Every object -- OpenFHE's and the consumer's -- must agree on these, or the link fails
# (or, for exceptions, throws abort at run time). BUILDINFO records them for consumers.
#   -fexceptions  OpenFHE reports errors by throwing; its CMakeLists forces Emscripten's
#                 JavaScript-based exception handling, so consumers must use it too.
#   -m64          wasm64 only (Memory64): 64-bit pointers, size_t and long. Emscripten 7
#                 deprecates the older spelling -sMEMORY64=1; objects built with either link.
case "$WASM_ARCH" in
    wasm32) ARCH_FLAGS=""; MAX_MEMORY=4GB ;;
    wasm64) ARCH_FLAGS="-m64"; MAX_MEMORY=16GB ;;
    *) echo "WASM_ARCH must be wasm32 or wasm64, not $WASM_ARCH" >&2; exit 1 ;;
esac
CONSUMER_CXXFLAGS="-fexceptions $ARCH_FLAGS"
CONSUMER_LDFLAGS="-fexceptions $ARCH_FLAGS -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=$MAX_MEMORY"
# A plain static link is enough: the patch registers OpenFHE's serialization versions in
# headers (upstream registers some in .cpp files a static link drops, so the module wrote
# version 0 where a native server writes 1). test-wasm-package.sh links exactly this.
CONSUMER_LIBS="lib/libOPENFHEpke_static.a lib/libOPENFHEbinfhe_static.a lib/libOPENFHEcore_static.a"
# OpenFHE's headers name one another by paths below core, pke and binfhe (cryptocontext.h
# pulls in binfhe), and cereal's below include/openfhe. Relative to the package, like
# consumer_libs, so a build system can take every input from BUILDINFO, not the layout.
CONSUMER_INCLUDES="include/openfhe include/openfhe/core include/openfhe/pke include/openfhe/binfhe"

command -v emcmake >/dev/null && command -v em++ >/dev/null \
    || { echo "Emscripten not found: activate emsdk (source emsdk_env.sh) or brew install emscripten" >&2; exit 1; }
# The bare version: the --version banner of an emsdk install ends in a commit hash, and
# BUILDINFO's version is what a consumer passes to `emsdk install`.
EMCC_VERSION=$(emcc -dumpversion)

. "$REPO/packaging/openfhe-common.sh"

PKGNAME="fideslib-client-$WASM_ARCH-${VERSION//./-}"
OFHE_SRC="$REPO/deps/openfhe-src"
OFHE_BLD="$BUILD_ROOT/openfhe-$WASM_ARCH"
OFHE_INS="$BUILD_ROOT/openfhe-install-$WASM_ARCH"
STAGE="$BUILD_ROOT/stage-$WASM_ARCH"
OFHE_COMMIT=$(git -C "$REPO" ls-tree HEAD deps/openfhe-src | awk '{ print $3 }')
OFHE_TAG=$(git -C "$OFHE_SRC" describe --tags --exact-match "$OFHE_COMMIT" 2>/dev/null || echo "untagged")
PATCH_SHA=$( (sha256sum "$OFHE_PATCH" 2>/dev/null || shasum -a 256 "$OFHE_PATCH") | awk '{ print $1 }')

# Keep build-host paths out of __FILE__ strings, as build-release.sh does.
PREFIX_MAP="-ffile-prefix-map=$OFHE_SRC=/openfhe -ffile-prefix-map=$BUILD_ROOT=/build"

echo "==> FIDESlib browser client $VERSION ($WASM_ARCH), Emscripten $EMCC_VERSION"
mkdir -p "$BUILD_ROOT" "$OUT_DIR" \
    || { echo "set BUILD_ROOT and OUT_DIR to writable directories (BUILD_ROOT defaults to /opt/\$USER/fideslib-wasm/build)" >&2; exit 1; }

if [ "${DEPS_CACHED:-0}" = 1 ]; then
    echo "==> [1/3] OpenFHE from cache"
    [ -d "$OFHE_INS" ] || { echo "DEPS_CACHED=1 but $OFHE_INS is missing" >&2; exit 1; }
else
    # ---- 1. OpenFHE for WebAssembly --------------------------------------------------
    # The submodule's pinned commit, patched in place exactly as build-release.sh does.
    echo "==> [1/3] OpenFHE $OFHE_TAG ($OFHE_COMMIT) for $WASM_ARCH"
    [ "$(git -C "$OFHE_SRC" rev-parse HEAD)" = "$OFHE_COMMIT" ] \
        || { echo "deps/openfhe-src is not at its pinned commit $OFHE_COMMIT (git submodule update)" >&2; exit 1; }
    git -C "$OFHE_SRC" checkout -- .
    git -C "$OFHE_SRC" apply "$OFHE_PATCH"
    # -DCMAKE_POSITION_INDEPENDENT_CODE stays OFF: these link into one static module.
    rm -rf "$OFHE_BLD" "$OFHE_INS"
    emcmake cmake -S "$OFHE_SRC" -B "$OFHE_BLD" $OFHE_BUILD $OFHE_COMPUTE \
          -DWITH_OPENMP=OFF -DCMAKE_INSTALL_PREFIX="$OFHE_INS" \
          -DCMAKE_C_FLAGS="$ARCH_FLAGS $PREFIX_MAP" \
          -DCMAKE_CXX_FLAGS="$CONSUMER_CXXFLAGS $PREFIX_MAP" >/dev/null
    cmake --build "$OFHE_BLD" -j"$JOBS" --target install >/dev/null
fi

# The flags the build actually recorded, so BUILDINFO states facts, not intentions.
CFG="$OFHE_INS/include/openfhe/core/config_core.h"
[ -f "$CFG" ] || { echo "no $CFG: OpenFHE install incomplete" >&2; exit 1; }
grep -q '#define WITH_REDUCED_NOISE' "$CFG" || { echo "OpenFHE was built without WITH_REDUCED_NOISE" >&2; exit 1; }
NATIVEINT=$(awk '/#define NATIVEINT/ { print $3 }' "$CFG")
[ "$NATIVEINT" = 64 ] || { echo "NATIVEINT is $NATIVEINT, expected 64" >&2; exit 1; }

# ---- 2. stage -----------------------------------------------------------------------
echo "==> [2/3] stage"
rm -rf "$STAGE"
mkdir -p "$STAGE/lib" "$STAGE/share/fideslib-client/examples"
cp -a "$OFHE_INS/include" "$STAGE/include"
cp "$OFHE_INS"/lib/libOPENFHE*_static.a "$STAGE/lib/"
# OpenFHE's own CMake package (lib/OpenFHE) records absolute install paths, so it is not
# shipped; README.md gives the compiler flags.
cp -a "$REPO/packaging/wasm-smoke" "$STAGE/share/fideslib-client/examples/parity"
cp "$REPO/LICENSE.txt" "$STAGE/" 2>/dev/null || true
cp "$OFHE_SRC/LICENSE" "$STAGE/LICENSE-OpenFHE.txt"
cp "$REPO/packaging/README-wasm.md" "$STAGE/README.md"
printf '%s\n' "$VERSION" > "$STAGE/VERSION"
cat > "$STAGE/BUILDINFO" <<EOF
# What this package is, so a consumer can check it matches its FIDESlib server.
version            $VERSION
wasm_arch          $WASM_ARCH
emscripten         $EMCC_VERSION
openfhe_commit     $OFHE_COMMIT
openfhe_tag        $OFHE_TAG
openfhe_patch      $(basename "$OFHE_PATCH")
openfhe_patch_sha256 $PATCH_SHA
openfhe_options    $(echo $OFHE_COMPUTE)
nativeint          $NATIVEINT
reduced_noise      ON
exceptions         javascript (-fexceptions)
consumer_includes  $CONSUMER_INCLUDES
consumer_cxxflags  $(echo $CONSUMER_CXXFLAGS)
consumer_ldflags   $(echo $CONSUMER_LDFLAGS)
consumer_libs      $CONSUMER_LIBS
EOF

# ---- 3. package and check -----------------------------------------------------------
echo "==> [3/3] package"
# Every path BUILDINFO gives a consumer must be in the package.
for p in $CONSUMER_INCLUDES $CONSUMER_LIBS; do
    [ -e "$STAGE/$p" ] || { echo "BUILDINFO names $p, which the package lacks" >&2; exit 1; }
done
# Nothing in the package may name the build host's paths.
if grep -rlaF -e "$REPO" -e "$BUILD_ROOT" "$STAGE" >/dev/null 2>&1; then
    echo "build-host paths found in:" >&2
    grep -rlaF -e "$REPO" -e "$BUILD_ROOT" "$STAGE" >&2
    exit 1
fi
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp -a "$STAGE" "$WORK/$PKGNAME"
tar -czf "$OUT_DIR/$PKGNAME.tar.gz" -C "$WORK" "$PKGNAME"
echo "==> wrote $OUT_DIR/$PKGNAME.tar.gz ($(du -h "$OUT_DIR/$PKGNAME.tar.gz" | cut -f1); unpacked $(du -sh "$STAGE" | cut -f1))"
