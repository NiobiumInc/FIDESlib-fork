// Browser-client parity check, server half: evaluates client.cpp's test circuit,
// rot(x*x, 1) + x, through FIDESlib's API on its CPU backend, the way a FIDESlib server
// reads what a browser sends: OpenFHE-format files in, fideslib::Import*, compute,
// fideslib::ExportCiphertext, OpenFHE-format file out. Built natively against a FIDESlib
// release package by packaging/test-wasm-package.sh.
//
// Usage: server <dir> <in> <out>    (<dir> holds cc.bin, pk.bin, mk.bin, rk.bin; no sk.bin)

#include <fideslib.hpp>
#include <Interop.hpp>

#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr uint32_t kDepth = 2;  // client.cpp's
constexpr int32_t kRot = 1;

template <typename T>
T load(const std::string& path) {
    T obj;
    if (!lbcrypto::Serial::DeserializeFromFile(path, obj, lbcrypto::SerType::BINARY))
        throw std::runtime_error("cannot read " + path);
    return obj;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: server <dir> <in> <out>" << std::endl;
        return 2;
    }
    const std::string dir = argv[1];
    try {
        using namespace fideslib;
        auto lcc = load<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>>(dir + "/cc.bin");
        std::ifstream mk(dir + "/mk.bin", std::ios::binary);
        if (!mk || !lcc->DeserializeEvalMultKey(mk, lbcrypto::SerType::BINARY))
            throw std::runtime_error("cannot read mk.bin");
        std::ifstream rk(dir + "/rk.bin", std::ios::binary);
        if (!rk || !lcc->DeserializeEvalAutomorphismKey(rk, lbcrypto::SerType::BINARY))
            throw std::runtime_error("cannot read rk.bin");
        auto lpk = load<lbcrypto::PublicKey<lbcrypto::DCRTPoly>>(dir + "/pk.bin");

        CryptoContext<DCRTPoly> cc = ImportCryptoContext(lcc, Backend::CPU, kDepth, LinkedOpenFheReducedNoise());
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);
        cc->LoadContext(ImportPublicKey(lpk));

        auto x = ImportCiphertext(cc, load<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(argv[2]));
        auto sq = cc->EvalMult(x, x);
        auto rot = cc->EvalRotate(sq, kRot);
        auto y = cc->EvalAdd(rot, x);
        cc->MarkOutput(y);
        cc->RecoverHostCiphertext(y);
        if (!lbcrypto::Serial::SerializeToFile(argv[3], ExportCiphertext(y), lbcrypto::SerType::BINARY))
            throw std::runtime_error(std::string("cannot write ") + argv[3]);
    } catch (const std::exception& e) {
        std::cerr << "[server] " << e.what() << std::endl;
        return 2;
    }
    return 0;
}
