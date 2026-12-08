// Browser-client parity check, client half: what a browser client does (key generation,
// encryption, decryption), written against OpenFHE alone, as a browser client is.
//
// packaging/test-wasm-package.sh builds this one source twice -- to WebAssembly against the
// browser-client package (run under Node), and natively against a FIDESlib release
// package -- and server.cpp evaluates through FIDESlib's API as a server does. It then
// checks that all three compute byte-identical results and that each side reads what the
// other writes.
//
// Usage: client <command> <dir> [args]
//   info                      the build's OpenFHE configuration, one line
//   keygen  <dir> <ring>      context, key pair, mult and rotation keys -> <dir>/{cc,pk,sk,mk,rk}.bin
//   encrypt <dir> <out>       encrypt the test vector with <dir>/pk.bin
//   eval    <dir> <in> <out>  the test circuit, rot(x*x, 1) + x, with OpenFHE
//   decrypt <dir> <in>        decrypt with <dir>/sk.bin and compare with the plain circuit
//   copy    <dir> <in> <out>  read a ciphertext and write it again
// Exit status: 0 on success, 1 on a failed check, 2 on usage or I/O errors.

#include "openfhe.h"

#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lbcrypto;

namespace {

constexpr uint32_t kSlots = 64;
constexpr uint32_t kDepth = 2;
constexpr int32_t kRot = 1;
constexpr double kTol = 1e-4;

std::vector<double> input() {
    std::vector<double> x(kSlots);
    for (uint32_t i = 0; i < kSlots; ++i) x[i] = 0.9 * std::sin(0.37 * (i + 1));
    return x;
}

std::vector<double> expected() {
    const auto x = input();
    std::vector<double> y(kSlots);
    for (uint32_t i = 0; i < kSlots; ++i) y[i] = x[(i + kRot) % kSlots] * x[(i + kRot) % kSlots] + x[i];
    return y;
}

template <typename T>
void save(const std::string& path, const T& obj) {
    if (!Serial::SerializeToFile(path, obj, SerType::BINARY)) throw std::runtime_error("cannot write " + path);
}

template <typename T>
T load(const std::string& path) {
    T obj;
    if (!Serial::DeserializeFromFile(path, obj, SerType::BINARY)) throw std::runtime_error("cannot read " + path);
    return obj;
}

CryptoContext<DCRTPoly> load_context(const std::string& dir, bool eval_keys) {
    auto cc = load<CryptoContext<DCRTPoly>>(dir + "/cc.bin");
    if (eval_keys) {
        std::ifstream mk(dir + "/mk.bin", std::ios::binary);
        if (!mk || !cc->DeserializeEvalMultKey(mk, SerType::BINARY)) throw std::runtime_error("cannot read mk.bin");
        std::ifstream rk(dir + "/rk.bin", std::ios::binary);
        if (!rk || !cc->DeserializeEvalAutomorphismKey(rk, SerType::BINARY))
            throw std::runtime_error("cannot read rk.bin");
    }
    return cc;
}

// server.cpp runs the same three calls through FIDESlib.
Ciphertext<DCRTPoly> circuit(const CryptoContext<DCRTPoly>& cc, const Ciphertext<DCRTPoly>& x) {
    auto sq = cc->EvalMult(x, x);
    auto rot = cc->EvalRotate(sq, kRot);
    return cc->EvalAdd(rot, x);
}

int run(const std::vector<std::string>& a) {
    const std::string& cmd = a[0];
    if (cmd == "info") {
#ifdef WITH_REDUCED_NOISE
        const int reduced = 1;
#else
        const int reduced = 0;
#endif
        std::cout << "nativeint=" << NATIVEINT << " reduced_noise=" << reduced << " long=" << 8 * sizeof(long)
                  << " size_t=" << 8 * sizeof(size_t) << " pointer=" << 8 * sizeof(void*) << std::endl;
        return 0;
    }
    if (a.size() < 2) return 2;
    const std::string& dir = a[1];

    if (cmd == "keygen" && a.size() == 3) {
        const uint32_t ring = static_cast<uint32_t>(std::stoul(a[2]));
        CCParams<CryptoContextCKKSRNS> p;
        p.SetSecurityLevel(ring >= 65536 ? HEStd_128_classic : HEStd_NotSet);
        p.SetRingDim(ring);
        p.SetMultiplicativeDepth(kDepth);
        p.SetScalingModSize(42);
        p.SetFirstModSize(57);
        p.SetScalingTechnique(FLEXIBLEAUTO);
        p.SetBatchSize(kSlots);
        auto cc = GenCryptoContext(p);
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);
        auto kp = cc->KeyGen();
        cc->EvalMultKeyGen(kp.secretKey);
        cc->EvalRotateKeyGen(kp.secretKey, {kRot});
        save(dir + "/cc.bin", cc);
        save(dir + "/pk.bin", kp.publicKey);
        save(dir + "/sk.bin", kp.secretKey);
        std::ofstream mk(dir + "/mk.bin", std::ios::binary);
        if (!mk || !cc->SerializeEvalMultKey(mk, SerType::BINARY)) throw std::runtime_error("cannot write mk.bin");
        std::ofstream rk(dir + "/rk.bin", std::ios::binary);
        if (!rk || !cc->SerializeEvalAutomorphismKey(rk, SerType::BINARY))
            throw std::runtime_error("cannot write rk.bin");
        return 0;
    }
    if (cmd == "encrypt" && a.size() == 3) {
        auto cc = load_context(dir, false);
        auto pk = load<PublicKey<DCRTPoly>>(dir + "/pk.bin");
        save(a[2], cc->Encrypt(pk, cc->MakeCKKSPackedPlaintext(input())));
        return 0;
    }
    if (cmd == "eval" && a.size() == 4) {
        auto cc = load_context(dir, true);
        save(a[3], circuit(cc, load<Ciphertext<DCRTPoly>>(a[2])));
        return 0;
    }
    if (cmd == "copy" && a.size() == 4) {
        load_context(dir, false);
        save(a[3], load<Ciphertext<DCRTPoly>>(a[2]));
        return 0;
    }
    if (cmd == "decrypt" && a.size() == 3) {
        auto cc = load_context(dir, false);
        auto sk = load<PrivateKey<DCRTPoly>>(dir + "/sk.bin");
        Plaintext pt;
        cc->Decrypt(sk, load<Ciphertext<DCRTPoly>>(a[2]), &pt);
        pt->SetLength(kSlots);
        const auto got = pt->GetRealPackedValue();
        const auto want = expected();
        double worst = 0;
        for (uint32_t i = 0; i < kSlots; ++i) {
            // A NaN slot must fail: std::max and > both skip NaN, so test for it, and
            // once worst is NaN no later slot replaces it.
            const double e = std::abs(got[i] - want[i]);
            if (std::isnan(e) || e > worst) worst = e;
        }
        std::cout << "max error " << worst << (worst < kTol ? " (ok)" : " (TOO LARGE)") << std::endl;
        return worst < kTol ? 0 : 1;
    }
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (args.empty()) {
        std::cerr << "usage: client info | keygen|encrypt|eval|decrypt|copy <dir> [args]" << std::endl;
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    int rc;
    try {
        rc = run(args);
    } catch (const std::exception& e) {
        std::cerr << "[client " << args[0] << "] " << e.what() << std::endl;
        return 2;
    }
    if (rc == 2) std::cerr << "usage: client info | keygen|encrypt|eval|decrypt|copy <dir> [args]" << std::endl;
    if (args[0] != "info" && rc != 2) {
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cerr << "[client " << args[0] << "] " << s << " s" << std::endl;
    }
    return rc;
}
