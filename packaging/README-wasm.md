# FIDESlib browser client (OpenFHE for WebAssembly)

This package lets a web page do the client side of a FIDESlib application: generate
keys, encrypt inputs and decrypt results. It is OpenFHE compiled to WebAssembly with
Emscripten, from the same OpenFHE source, patch and options as the FIDESlib release of
the same date. A FIDESlib server reads the keys and ciphertexts it produces, and both
sides compute byte-identical results.

FIDESlib computes with fully homomorphic encryption (FHE): the server works on data it
cannot read. The client keeps the *secret key*, which never leaves the page. It sends
the server encrypted inputs (*ciphertexts*) and the public *evaluation keys* the server
needs to compute on them, then decrypts the encrypted result that comes back. The
scheme is CKKS, which computes on vectors of real numbers with a small, bounded error.

The package contains OpenFHE only; FIDESlib and its haze backend run on the server.

Checked with Emscripten 7.0.2 (from emsdk) and Node.js 24.19 on an Apple silicon Mac.
The example client below was compiled for the browser and run as a Node.js build; it
was not loaded in a browser. Release CI runs the package check on Ubuntu 24.04.

## Quick start

Download two files from the same release at
https://github.com/NiobiumInc/FIDESlib-fork/releases: this package and the FIDESlib
package your server runs. File names carry the release date with dashes, for example
`fideslib-client-wasm32-2026-12-08.tar.gz`; the `VERSION` file inside writes it with
dots (`2026.12.08`).

1. Unpack the package:

   ```sh
   tar -xzf fideslib-client-wasm32-<YYYY-MM-DD>.tar.gz
   PKG=$PWD/fideslib-client-wasm32-<YYYY-MM-DD>
   ```

2. Install the Emscripten version `BUILDINFO` names. Use exactly that version: the
   libraries contain code it compiled, including its C++ standard library, and the
   package is tested only with it.

   ```sh
   ver=$(awk '$1 == "emscripten" { print $2 }' "$PKG/BUILDINFO")
   git clone --depth 1 --branch "$ver" https://github.com/emscripten-core/emsdk.git
   ./emsdk/emsdk install "$ver"
   ./emsdk/emsdk activate "$ver"
   . ./emsdk/emsdk_env.sh
   ```

3. Write the client. Include `openfhe.h` and expose the functions your page calls with
   embind, Emscripten's C++-to-JavaScript bindings. This minimal `my_client.cpp` builds
   a CKKS context and returns its ring dimension:

   ```cpp
   #include <emscripten/bind.h>

   #include "openfhe.h"

   using namespace lbcrypto;

   uint32_t ringDimension() {
       CCParams<CryptoContextCKKSRNS> params;
       params.SetMultiplicativeDepth(2);
       params.SetScalingModSize(42);
       params.SetBatchSize(64);
       return GenCryptoContext(params)->GetRingDimension();
   }

   EMSCRIPTEN_BINDINGS(my_client) {
       emscripten::function("ringDimension", &ringDimension);
   }
   ```

   For the real work, `share/fideslib-client/examples/parity/client.cpp` in this package
   shows key generation, encryption, decryption and serialization (writing keys and
   ciphertexts as bytes to send), with the parameters the package is tested with. It is
   a command-line program, so it has no bindings.

4. Compile it. The include directories, the flags before `-lembind` and the three
   libraries are the ones the package is tested with. `BUILDINFO` lists them as
   `consumer_includes`, `consumer_cxxflags`, `consumer_ldflags` and `consumer_libs`, with
   directories and libraries relative to the package, so a build system can read them
   there instead of relying on this layout. Keep `-fexceptions` on both the compile and
   the link: OpenFHE reports errors by throwing, and without it an error aborts the
   module instead of reaching your `catch`. The flags from `-lembind` on make an ES
   module for a web page or worker, `my_client.js` plus `my_client.wasm`.

   ```sh
   em++ -std=c++17 -O2 -fexceptions \
       -I"$PKG/include/openfhe" -I"$PKG/include/openfhe/core" \
       -I"$PKG/include/openfhe/pke" -I"$PKG/include/openfhe/binfhe" \
       my_client.cpp \
       "$PKG/lib/libOPENFHEpke_static.a" "$PKG/lib/libOPENFHEbinfhe_static.a" \
       "$PKG/lib/libOPENFHEcore_static.a" \
       -fexceptions -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB \
       -lembind -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker \
       -o my_client.js
   ```

   For wasm64, add `-m64` to the compile and the link and use `-sMAXIMUM_MEMORY=16GB`,
   as that package's `BUILDINFO` lists. For Node.js instead of a browser, use
   `-sENVIRONMENT=node` and an output name ending in `.mjs`.

5. Load it from JavaScript:

   ```js
   import createModule from "./my_client.js";

   const module = await createModule();
   console.log(module.ringDimension()); // 16384
   ```

## wasm32 or wasm64

| | wasm32 | wasm64 (Memory64) |
|---|---|---|
| Browsers | all current ones | Chrome 133+, Firefox 134+; not Safari (as of December 2026) |
| Node.js | checked with 24.19 and 26.14 | 24 or newer |
| Memory cap | 4 GB | 16 GB in Chrome |
| Speed | baseline | 10–35% slower in the parity example's key generation, encryption, evaluation and decryption (Apple silicon Mac) |

wasm64 is slower because the engine must bounds-check memory accesses that a 32-bit
memory gets checked for free.

Keys take most of the memory. These are the parity example's sizes, at ring dimension
65536 (2^16) and multiplicative depth 2. The ring dimension is the size of the
polynomials that ciphertexts and keys are made of; it sets both security and cost. The
depth is how many multiplications in a row the parameters allow.

| Object | Size |
|---|---|
| One ciphertext | 3.1 MB |
| Public key | 3.1 MB |
| Multiplication key (an evaluation key) | 10.5 MB |
| One rotation key (an evaluation key) | 10.5 MB |

A rotation key lets the server shift the packed values by one particular number of
positions, so a computation that shifts by many amounts needs one key for each, and
keys grow with depth. If the key set nears 4 GB, generate and serialize keys a few at a
time and clear them from memory as you go
(`CryptoContextImpl<DCRTPoly>::ClearEvalAutomorphismKeys()` and
`ClearEvalMultKeys()`), or use wasm64.

## Check a package

`packaging/test-wasm-package.sh`, in https://github.com/NiobiumInc/FIDESlib-fork at the
release's tag, proves this package against a FIDESlib package of the same release. It
builds the parity example in this package to WebAssembly and natively, runs the
WebAssembly side under Node.js, and checks two things: keys and ciphertexts cross in
both directions, and the browser, native OpenFHE and the FIDESlib server compute
byte-identical results. A run takes under a minute.

It needs the two tarballs, Emscripten on `PATH` (the version `BUILDINFO` names),
Node.js 24 or newer, and a C++20 compiler. Use the FIDESlib package for the machine you
run it on. `NODE` picks the Node.js; emsdk installs its own as `EMSDK_NODE` but leaves
any other `node` first on `PATH`.

```sh
NODE="$EMSDK_NODE" bash test-wasm-package.sh \
    fideslib-client-wasm32-<YYYY-MM-DD>.tar.gz fideslib-linux-x86-64-<YYYY-MM-DD>.tar.gz
```

## Layout

```
fideslib-client-<wasm32|wasm64>-<YYYY-MM-DD>/
  include/openfhe/    core, pke, binfhe, cereal
  lib/                libOPENFHEcore_static.a, libOPENFHEpke_static.a, libOPENFHEbinfhe_static.a
  share/fideslib-client/examples/parity/
                      client.cpp (OpenFHE-only client), server.cpp (its FIDESlib server)
  BUILDINFO           OpenFHE commit and patch, Emscripten version, and the include
                      directories, flags and libraries to build with
  VERSION  LICENSE.txt  LICENSE-OpenFHE.txt  README.md
```
