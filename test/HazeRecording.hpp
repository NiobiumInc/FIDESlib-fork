//
// What the tests of the haze engine's recordings share: an environment that is restored, a runs
// directory that is removed, and one small CKKS context. Each test sets its own environment,
// records one small program in a fresh runs directory and reads what the engine left there.
//
#ifndef FIDESLIB_TEST_HAZERECORDING_HPP
#define FIDESLIB_TEST_HAZERECORDING_HPP

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "TestEngineConfig.hpp" // FIDESlib::Testing::ConfigureTestEngine
#include "fideslib.hpp"

namespace FIDESlib::Testing::HazeRecording {

using namespace fideslib;
namespace fs = std::filesystem;

// Sets environment variables for one scope and restores what was there before.
class ScopedEnv {
  public:
	void set(const char* name, const std::string& value) {
		const char* old = std::getenv(name);
		saved_.emplace_back(name, old ? std::optional<std::string>(old) : std::nullopt);
		setenv(name, value.c_str(), 1);
	}

	void unset(const char* name) {
		const char* old = std::getenv(name);
		saved_.emplace_back(name, old ? std::optional<std::string>(old) : std::nullopt);
		unsetenv(name);
	}

	~ScopedEnv() {
		for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) {
			if (it->second)
				setenv(it->first.c_str(), it->second->c_str(), 1);
			else
				unsetenv(it->first.c_str());
		}
	}

  private:
	std::vector<std::pair<std::string, std::optional<std::string>>> saved_;
};

// A fresh runs directory under the one the suite was given (or the temp dir), removed at scope exit.
class RunsDir {
  public:
	explicit RunsDir(const std::string& name) {
		const char* base = std::getenv("FIDESLIB_HAZE_RUNS_DIR");
		root_			 = fs::path(base && base[0] ? base : fs::temp_directory_path().string()) / ("roles-" + name + "-" + std::to_string(getpid()));
		fs::remove_all(root_);
		fs::create_directories(root_);
	}

	~RunsDir() {
		std::error_code ec;
		fs::remove_all(root_, ec);
	}

	const fs::path& root() const {
		return root_;
	}

	// The program directory the program was written to: the ctx<N> directory holding
	// fideslib.fhetch (a context can load more than once, and a kept directory stays behind).
	fs::path programDir() const {
		std::vector<fs::path> dirs;
		for (const auto& key : fs::directory_iterator(root_))
			if (key.is_directory())
				for (const auto& ctx : fs::directory_iterator(key.path()))
					if (ctx.is_directory() && fs::exists(ctx.path() / "fideslib.fhetch"))
						dirs.push_back(ctx.path());
		EXPECT_EQ(dirs.size(), 1u) << "directories holding a written program under " << root_;
		return dirs.empty() ? fs::path() : dirs.front();
	}

  private:
	fs::path root_;
};

inline std::string Slurp(const fs::path& p) {
	std::ifstream in(p);
	return { std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>() };
}

struct Context {
	CryptoContext<DCRTPoly> cc;
	KeyPair<DCRTPoly> keys;
};

// A context with the relinearization key and a rotation key for each of `rotations`.
inline Context MakeContext(const std::vector<int32_t>& rotations = {}) {
	CCParams<CryptoContextCKKSRNS> params;
	params.SetMultiplicativeDepth(2);
	params.SetScalingModSize(50);
	params.SetBatchSize(8);
	params.SetRingDim(1u << 13);
	params.SetSecurityLevel(HEStd_NotSet);
	params.SetScalingTechnique(FIXEDAUTO);
	ConfigureTestEngine(params);
	Context c;
	c.cc = GenCryptoContext(params);
	c.cc->Enable(PKE);
	c.cc->Enable(KEYSWITCH);
	c.cc->Enable(LEVELEDSHE);
	c.keys = c.cc->KeyGen();
	c.cc->EvalMultKeyGen(c.keys.secretKey);
	if (!rotations.empty())
		c.cc->EvalRotateKeyGen(c.keys.secretKey, rotations);
	c.cc->LoadContext(c.keys.publicKey);
	return c;
}

inline std::vector<double> DecryptValues(Context& c, Ciphertext<DCRTPoly>& ct, size_t n) {
	Plaintext pt;
	c.cc->Decrypt(ct, c.keys.secretKey, &pt);
	pt->SetLength(n);
	return pt->GetRealPackedValue();
}

inline const std::vector<double> kValues = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };

} // namespace FIDESlib::Testing::HazeRecording

#endif
