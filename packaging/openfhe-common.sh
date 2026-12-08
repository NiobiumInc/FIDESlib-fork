# Sourced, not run. The OpenFHE every release package is built from, shared by
# build-release.sh (the native packages) and build-wasm.sh (the browser-client package),
# so a browser and a server always run the same OpenFHE: the deps/openfhe-src submodule
# pin, this patch, and these options. Change them here, never in one script alone.
#
# Expects REPO (the repository root) to be set.

# FIDESlib's api/*.cpp and CUDA sources reach into OpenFHE internals (m_FHE,
# m_bootPrecomMap, K_SPARSE, ...) that are protected/private upstream and call an
# EvalBootstrapSetup overload the patch adds. deps/build.sh (the dev build) applies the
# same file.
OFHE_PATCH="$REPO/deps/fideslib-ref-1.5.1.8.patch"

# Options that decide what OpenFHE computes and how it serializes. A client and a server
# whose builds differ in any of these can produce keys or ciphertexts the other rejects or
# misreads.
#   WITH_REDUCED_NOISE=ON  required for haze's bit-exact parity with the CPU backend
#   NATIVE_SIZE=64         the only size Emscripten supports (and OpenFHE's default)
#   WITH_NATIVEOPT=OFF     the patch defaults it ON, which bakes in -march=native
OFHE_COMPUTE="-DWITH_REDUCED_NOISE=ON -DNATIVE_SIZE=64 -DWITH_NATIVEOPT=OFF"

# Options that only shape the build: static libraries, nothing extra.
OFHE_BUILD="-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED=OFF -DBUILD_STATIC=ON
            -DBUILD_EXAMPLES=OFF -DBUILD_UNITTESTS=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_EXTRAS=OFF"
