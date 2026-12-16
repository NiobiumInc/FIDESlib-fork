//
// The haze engine's recording modes: trace-only recording (FIDESLIB_HAZE_TRACE_ONLY=1), the
// roles file it writes beside every program (fideslib.input_roles.json), with
// FIDESLIB_HAZE_OMIT_INPUTS, and the decode metadata each output's ciphertext template carries. Each test sets its own environment, records one small program
// in a fresh runs directory and reads what the engine left there. haze only: on any other backend nothing is recorded.
// Also the input scope the engine records its own deployment state with (keys and bootstrap plaintexts fixed, the
// caller's plaintexts as the caller set) and that it puts back the scope it found.
//
#include <gtest/gtest.h>

#include <openfhe.h>

#include <ciphertext-ser.h>
#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>

#include <haze/haze.h>
#include <haze/haze_types.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "TestEngineConfig.hpp" // FIDESlib::Testing::ConfigureTestEngine
#include "TestRegistration.hpp" // FIDES_TEST_IF, OnHaze
#include "fideslib.hpp"

using namespace fideslib;
using FIDESlib::Testing::ConfigureTestEngine;
using FIDESlib::Testing::OnHaze;

namespace {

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

std::string Slurp(const fs::path& p) {
	std::ifstream in(p);
	return { std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>() };
}

// One entry of the roles file's "inputs" array: the writer puts each on its own line.
struct RoleLine {
	std::string name, role, tag;
	bool omitted  = false;
	bool extended = false; // a plaintext over the extended Q_l||P basis (the bootstrap's linear transforms)
};

std::string Field(const std::string& line, const std::string& key) {
	const std::string open = "\"" + key + "\": \"";
	const size_t at		   = line.find(open);
	if (at == std::string::npos)
		return {};
	const size_t from = at + open.size();
	return line.substr(from, line.find('"', from) - from);
}

// One entry of the roles file's "outputs" array: the name its component goes by in the program.
struct OutputLine {
	std::string name, tag;
};

std::vector<OutputLine> OutputRoles(const fs::path& rolesFile) {
	std::vector<OutputLine> outputs;
	std::ifstream in(rolesFile);
	std::string line;
	bool inOutputs = false;
	while (std::getline(in, line)) {
		if (line.find("\"outputs\": [") != std::string::npos) {
			inOutputs = true;
			continue;
		}
		if (inOutputs && line.find("{\"name\"") != std::string::npos)
			outputs.push_back({ Field(line, "name"), Field(line, "tag") });
	}
	return outputs;
}

std::vector<RoleLine> InputRoles(const fs::path& rolesFile) {
	std::vector<RoleLine> roles;
	std::ifstream in(rolesFile);
	std::string line;
	bool inInputs = false;
	while (std::getline(in, line)) {
		if (line.find("\"inputs\": [") != std::string::npos) {
			inInputs = true;
			continue;
		}
		if (inInputs && line.find(']') == line.find_first_not_of(' ') && line.find("{\"name\"") == std::string::npos)
			break; // end of the inputs array
		if (inInputs && line.find("{\"name\"") != std::string::npos)
			roles.push_back({ Field(line, "name"), Field(line, "role"), Field(line, "tag"), line.find("\"omitted\": true") != std::string::npos,
			  line.find("\"extended\": true") != std::string::npos });
	}
	return roles;
}

// The input names the program directory has a word file for: fideslib.input_<name>.bin.
std::vector<std::string> InputFiles(const fs::path& dir) {
	std::vector<std::string> names;
	const std::string prefix = "fideslib.input_";
	for (const auto& e : fs::directory_iterator(dir)) {
		const std::string f = e.path().filename().string();
		if (f.rfind(prefix, 0) == 0 && e.path().extension() == ".bin")
			names.push_back(f.substr(prefix.size(), f.size() - prefix.size() - 4));
	}
	return names;
}

struct Context {
	CryptoContext<DCRTPoly> cc;
	KeyPair<DCRTPoly> keys;
};

Context MakeContext(const std::vector<int32_t>& rotations = {}) {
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

std::vector<double> DecryptValues(Context& c, Ciphertext<DCRTPoly>& ct, size_t n) {
	Plaintext pt;
	c.cc->Decrypt(ct, c.keys.secretKey, &pt);
	pt->SetLength(n);
	return pt->GetRealPackedValue();
}

const std::vector<double> kValues = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };

// The names of the program's inputs haze recorded "scope": "fixed" (fideslib.inputs.json, haze's inputs index;
// entries are flat objects, so the braces around a name bound its entry).
std::set<std::string> FixedInputNames(const fs::path& programDir) {
	const std::string doc	 = Slurp(programDir / "fideslib.inputs.json");
	const std::string fixed	 = R"("scope": "fixed")";
	const std::string needle = R"("name": ")";
	std::set<std::string> out;
	EXPECT_FALSE(doc.empty()) << "no fideslib.inputs.json in " << programDir;
	for (size_t pos = doc.find(needle); pos != std::string::npos; pos = doc.find(needle, pos + 1)) {
		const size_t open  = doc.rfind('{', pos);
		const size_t close = doc.find('}', pos);
		if (open == std::string::npos || close == std::string::npos)
			continue;
		if (doc.substr(open, close - open).find(fixed) == std::string::npos)
			continue;
		const size_t start = pos + needle.size();
		out.insert(doc.substr(start, doc.find('"', start) - start));
	}
	return out;
}

hazeInputScope CurrentScope() {
	hazeInputScope scope = HAZE_INPUT_SCOPE_PER_REQUEST;
	EXPECT_EQ(hazeGetInputScope(&scope), HAZE_SUCCESS);
	return scope;
}

// Per role: how many inputs, and how many of them were recorded fixed.
struct ScopeCount {
	size_t total = 0, fixed = 0;
};

std::map<std::string, ScopeCount> CountByRole(const std::vector<RoleLine>& roles, const std::set<std::string>& fixed) {
	std::map<std::string, ScopeCount> out;
	for (const auto& r : roles) {
		auto& c = out[r.role];
		++c.total;
		if (fixed.count(r.name) != 0)
			++c.fixed;
	}
	return out;
}

std::set<std::string> FixedOfRoleTag(const std::vector<RoleLine>& roles, const std::set<std::string>& fixed, const std::string& role, const std::string& tag) {
	std::set<std::string> out;
	for (const auto& r : roles)
		if (r.role == role && r.tag == tag && fixed.count(r.name) != 0)
			out.insert(r.name);
	return out;
}

size_t CountOfRoleTag(const std::vector<RoleLine>& roles, const std::string& role, const std::string& tag) {
	size_t n = 0;
	for (const auto& r : roles)
		n += (r.role == role && r.tag == tag) ? 1 : 0;
	return n;
}

} // namespace

// Trace-only: reading an input back gives the caller's own value (its words were never uploaded,
// and the host value is the value), before and after the program is written; and the program
// directory, all a trace-only recording produces, outlives the context without
// FIDESLIB_HAZE_KEEP_RUNS.
FIDES_TEST_IF(OnHaze(), HazeRoles, TraceOnlyKeepsInputValuesAndProgram) {
	RunsDir runs("trace-only");
	ScopedEnv env;
	env.set("FIDESLIB_HAZE_TRACE_ONLY", "1");
	env.set("FIDESLIB_HAZE_RUNS_DIR", runs.root().string());
	env.unset("FIDESLIB_HAZE_KEEP_RUNS");
	env.unset("FIDESLIB_HAZE_PROGRAM_KEY");
	env.unset("FIDESLIB_HAZE_OMIT_INPUTS");
	fs::path program;
	{
		Context c  = MakeContext();
		auto input = c.cc->MakeCKKSPackedPlaintext(kValues);
		auto ct	   = c.cc->Encrypt(input, c.keys.publicKey);
		auto sum   = c.cc->EvalAdd(ct, ct);
		c.cc->MarkOutput(sum);

		auto before = DecryptValues(c, ct, kValues.size());
		for (size_t i = 0; i < kValues.size(); ++i)
			EXPECT_NEAR(before[i], kValues[i], 1e-6) << "input slot " << i << " before the program is written";

		(void)DecryptValues(c, sum, kValues.size()); // writes the program (a result reads back as zeros)
		program = runs.programDir();
		EXPECT_TRUE(fs::exists(program / "fideslib.input_roles.json"));

		auto after = DecryptValues(c, ct, kValues.size());
		for (size_t i = 0; i < kValues.size(); ++i)
			EXPECT_NEAR(after[i], kValues[i], 1e-6) << "input slot " << i << " after the program is written";
	}
	ASSERT_FALSE(program.empty());
	EXPECT_TRUE(fs::exists(program / "fideslib.input_roles.json")) << program << " was removed with the context";
}

// The roles file names every input the program has a word file for (the monomial MultByMonomial
// uploads included), and FIDESLIB_HAZE_OMIT_INPUTS=plaintext empties a tagged plaintext's words
// but keeps an untagged one's, a constant of the program no runtime can supply.
FIDES_TEST_IF(OnHaze(), HazeRoles, RolesNameEveryInputAndOmitKeepsConstants) {
	RunsDir runs("omit");
	ScopedEnv env;
	env.set("FIDESLIB_HAZE_RUNS_DIR", runs.root().string());
	env.set("FIDESLIB_HAZE_KEEP_RUNS", "1");
	env.set("FIDESLIB_HAZE_OMIT_INPUTS", "plaintext");
	env.unset("FIDESLIB_HAZE_TRACE_ONLY");
	env.unset("FIDESLIB_HAZE_PROGRAM_KEY");
	{
		Context c		= MakeContext();
		auto input		= c.cc->MakeCKKSPackedPlaintext(kValues);
		auto ct			= c.cc->Encrypt(input, c.keys.publicKey);
		auto constant	= c.cc->MakeCKKSPackedPlaintext(std::vector<double>(kValues.size(), 0.5));
		auto weights	= c.cc->MakeCKKSPackedPlaintext(std::vector<double>(kValues.size(), 2.0));
		weights->tag	= "weights";
		auto byConstant = c.cc->EvalMult(ct, constant);
		auto byWeights	= c.cc->EvalMult(ct, weights);
		auto shifted	= c.cc->MultByMonomial(ct, 1);
		c.cc->MarkOutput(byConstant);
		c.cc->MarkOutput(byWeights);
		c.cc->MarkOutput(shifted);
		auto got = DecryptValues(c, byWeights, kValues.size());
		for (size_t i = 0; i < kValues.size(); ++i)
			EXPECT_NEAR(got[i], 2.0 * kValues[i], 1e-3) << "slot " << i;

		const fs::path program = runs.programDir();
		ASSERT_FALSE(program.empty());
		const fs::path rolesFile = program / "fideslib.input_roles.json";
		ASSERT_TRUE(fs::exists(rolesFile));
		const auto roles = InputRoles(rolesFile);
		SCOPED_TRACE(Slurp(rolesFile));

		for (const std::string& name : InputFiles(program)) {
			bool listed = false;
			for (const auto& r : roles)
				listed = listed || r.name == name;
			EXPECT_TRUE(listed) << "input " << name << " has a word file but no role";
		}

		size_t constants = 0, tagged = 0;
		for (const auto& r : roles) {
			if (r.role != "plaintext")
				continue;
			const auto bin = program / ("fideslib.input_" + r.name + ".bin");
			if (r.tag.empty()) {
				++constants;
				EXPECT_FALSE(r.omitted) << "constant " << r.name << " marked omitted";
				EXPECT_GT(fs::file_size(bin), 0u) << "constant " << r.name << " lost its words";
			} else {
				++tagged;
				EXPECT_EQ(r.tag, "weights");
				EXPECT_TRUE(r.omitted) << "tagged plaintext " << r.name << " not omitted";
				EXPECT_EQ(fs::file_size(bin), 0u) << "tagged plaintext " << r.name << " kept its words";
			}
		}
		EXPECT_GE(constants, 2u) << "the untagged plaintext and the monomial";
		EXPECT_EQ(tagged, 1u);
	}
}

// Each output's ciphertext template in the written program carries how it is decoded: the
// scaling factor, scale degree and slots of the ciphertext it stands for. A sum keeps scale
// degree 1; a product with a plaintext, not yet rescaled (FIXEDAUTO rescales lazily), has scale
// degree 2 at the square of the scale. Without them a template keeps haze's defaults (scale 1,
// no slots), and a replayed output cannot be decoded.
FIDES_TEST_IF(OnHaze(), HazeRoles, OutputTemplatesCarryDecodeMetadata) {
	RunsDir runs("output-metadata");
	ScopedEnv env;
	env.set("FIDESLIB_HAZE_RUNS_DIR", runs.root().string());
	env.set("FIDESLIB_HAZE_KEEP_RUNS", "1");
	env.unset("FIDESLIB_HAZE_TRACE_ONLY");
	env.unset("FIDESLIB_HAZE_PROGRAM_KEY");
	env.unset("FIDESLIB_HAZE_OMIT_INPUTS");
	{
		Context c	 = MakeContext();
		auto input	 = c.cc->MakeCKKSPackedPlaintext(kValues);
		auto ct		 = c.cc->Encrypt(input, c.keys.publicKey);
		auto weights = c.cc->MakeCKKSPackedPlaintext(std::vector<double>(kValues.size(), 2.0));
		auto sum	 = c.cc->EvalAdd(ct, ct);
		auto product = c.cc->EvalMult(ct, weights);
		sum->tag	 = "sum";
		product->tag = "product";
		c.cc->MarkOutput(sum);
		c.cc->MarkOutput(product);
		auto got = DecryptValues(c, product, kValues.size());
		for (size_t i = 0; i < kValues.size(); ++i)
			EXPECT_NEAR(got[i], 2.0 * kValues[i], 1e-3) << "slot " << i;

		const fs::path program = runs.programDir();
		ASSERT_FALSE(program.empty());
		const fs::path rolesFile = program / "fideslib.input_roles.json";
		ASSERT_TRUE(fs::exists(rolesFile));
		SCOPED_TRACE(Slurp(rolesFile));
		const auto outputs = OutputRoles(rolesFile);
		ASSERT_EQ(outputs.size(), 4u) << "two outputs of two components each";

		double sumScale = 0, productScale = 0;
		for (const auto& output : outputs) {
			const fs::path path = program / "ciphertext_templates" / (output.name + ".template");
			ASSERT_TRUE(fs::exists(path)) << path;
			lbcrypto::Ciphertext<lbcrypto::DCRTPoly> tpl;
			ASSERT_TRUE(lbcrypto::Serial::DeserializeFromFile(path.string(), tpl, lbcrypto::SerType::BINARY)) << path;
			EXPECT_EQ(tpl->GetSlots(), kValues.size()) << output.tag << " " << output.name << ": slots";
			if (output.tag == "sum") {
				EXPECT_EQ(tpl->GetNoiseScaleDeg(), 1u) << output.name << ": a sum's scale degree";
				sumScale = tpl->GetScalingFactor();
			} else {
				EXPECT_EQ(output.tag, "product");
				EXPECT_EQ(tpl->GetNoiseScaleDeg(), 2u) << output.name << ": an unrescaled product's scale degree";
				productScale = tpl->GetScalingFactor();
			}
		}
		EXPECT_GT(sumScale, 1.0) << "a sum's scaling factor is its ciphertext's, not the default";
		EXPECT_NEAR(productScale / (sumScale * sumScale), 1.0, 1e-9) << "an unrescaled product is at the square of the scale";
	}
}

// An output at scale degree 0 (a ciphertext at scale degree 1, rescaled: the rescale divides out
// the scale it was encoded at) cannot be decoded, so declaring one fails and says why, rather
// than writing a program whose template for it nobody can decode.
FIDES_TEST_IF(OnHaze(), HazeRoles, OutputAtScaleDegreeZeroIsRefused) {
	RunsDir runs("output-degree-zero");
	ScopedEnv env;
	env.set("FIDESLIB_HAZE_RUNS_DIR", runs.root().string());
	env.unset("FIDESLIB_HAZE_TRACE_ONLY");
	env.unset("FIDESLIB_HAZE_PROGRAM_KEY");
	env.unset("FIDESLIB_HAZE_OMIT_INPUTS");
	{
		Context c  = MakeContext();
		auto input = c.cc->MakeCKKSPackedPlaintext(kValues);
		auto ct	   = c.cc->Encrypt(input, c.keys.publicKey);
		c.cc->RescaleInPlace(ct);
		ASSERT_EQ(ct->GetNoiseScaleDeg(), 0u) << "the rescale this test relies on";
		try {
			c.cc->MarkOutput(ct);
			FAIL() << "declaring an output at scale degree 0 succeeded";
		} catch (const std::runtime_error& e) {
			EXPECT_NE(std::string(e.what()).find("scale degree 0 cannot be decoded"), std::string::npos) << e.what();
		}
	}
}

// Keyswitch keys are deployment state, so the engine records their uploads fixed: the relinearization key and a
// rotation key here. A plaintext the caller multiplies by goes through the same upload path as the bootstrap's own
// plaintexts but is the caller's data: with no window of the caller's it stays per-request, as does the ciphertext.
// The engine's window closes back to the scope it found (per-request).
FIDES_TEST_IF(OnHaze(), HazeRoles, KeysRecordFixedCallerPlaintextsDoNot) {
	RunsDir runs("scope-keys");
	ScopedEnv env;
	env.set("FIDESLIB_HAZE_RUNS_DIR", runs.root().string());
	env.set("FIDESLIB_HAZE_KEEP_RUNS", "1");
	env.unset("FIDESLIB_HAZE_TRACE_ONLY");
	env.unset("FIDESLIB_HAZE_PROGRAM_KEY");
	env.unset("FIDESLIB_HAZE_OMIT_INPUTS");
	{
		Context c = MakeContext({ 1 });
		ASSERT_EQ(CurrentScope(), HAZE_INPUT_SCOPE_PER_REQUEST);
		auto input	   = c.cc->MakeCKKSPackedPlaintext(kValues);
		auto ct		   = c.cc->Encrypt(input, c.keys.publicKey);
		auto weights   = c.cc->MakeCKKSPackedPlaintext(std::vector<double>(kValues.size(), 2.0));
		weights->tag   = "weights";
		auto squared   = c.cc->EvalMult(ct, ct); // uploads the relinearization key
		EXPECT_EQ(CurrentScope(), HAZE_INPUT_SCOPE_PER_REQUEST) << "the key upload left its window open";
		auto weighted  = c.cc->EvalMult(squared, weights); // the caller's plaintext, after the key
		auto rotated   = c.cc->EvalRotate(ct, 1);		 // uploads a rotation key
		weighted->tag  = "weighted";
		rotated->tag   = "rotated";
		c.cc->MarkOutput(weighted);
		c.cc->MarkOutput(rotated);
		EXPECT_EQ(CurrentScope(), HAZE_INPUT_SCOPE_PER_REQUEST);
		(void)DecryptValues(c, weighted, kValues.size()); // writes the program

		const fs::path program = runs.programDir();
		ASSERT_FALSE(program.empty());
		const auto roles = InputRoles(program / "fideslib.input_roles.json");
		const auto fixed = FixedInputNames(program);
		SCOPED_TRACE(Slurp(program / "fideslib.input_roles.json"));
		const auto byRole = CountByRole(roles, fixed);
		ASSERT_TRUE(byRole.count("key") != 0) << "no key input recorded";
		EXPECT_GE(byRole.at("key").total, 4u) << "relin + rotation key, two components each";
		EXPECT_EQ(byRole.at("key").fixed, byRole.at("key").total) << "a key input recorded per-request";
		EXPECT_EQ(CountOfRoleTag(roles, "plaintext", "weights"), 1u);
		EXPECT_TRUE(FixedOfRoleTag(roles, fixed, "plaintext", "weights").empty()) << "the caller's plaintext was recorded fixed";
		if (byRole.count("ciphertext") != 0)
			EXPECT_EQ(byRole.at("ciphertext").fixed, 0u) << "a ciphertext input recorded fixed";
		size_t fixedWithRole = 0;
		for (const auto& [role, n] : byRole)
			fixedWithRole += n.fixed;
		EXPECT_EQ(fixedWithRole, fixed.size()) << "a fixed input the roles file does not name";
	}
}

// A window the caller opens around the engine stays open across the engine's own: the key upload inside it puts
// back FIXED, so the caller's plaintext uploaded after it is recorded fixed too, and the scope the caller set is
// still in force when the engine returns.
FIDES_TEST_IF(OnHaze(), HazeRoles, EngineWindowKeepsTheCallersWindowOpen) {
	RunsDir runs("scope-nested");
	ScopedEnv env;
	env.set("FIDESLIB_HAZE_RUNS_DIR", runs.root().string());
	env.set("FIDESLIB_HAZE_KEEP_RUNS", "1");
	env.unset("FIDESLIB_HAZE_TRACE_ONLY");
	env.unset("FIDESLIB_HAZE_PROGRAM_KEY");
	env.unset("FIDESLIB_HAZE_OMIT_INPUTS");
	{
		Context c	 = MakeContext();
		auto input	 = c.cc->MakeCKKSPackedPlaintext(kValues);
		auto ct		 = c.cc->Encrypt(input, c.keys.publicKey);
		auto weights = c.cc->MakeCKKSPackedPlaintext(std::vector<double>(kValues.size(), 2.0));
		weights->tag = "weights";
		ASSERT_EQ(hazeSetInputScope(HAZE_INPUT_SCOPE_FIXED), HAZE_SUCCESS);
		auto squared = c.cc->EvalMult(ct, ct); // the engine's key window opens and closes inside the caller's
		EXPECT_EQ(CurrentScope(), HAZE_INPUT_SCOPE_FIXED) << "the engine ended the caller's window";
		auto weighted = c.cc->EvalMult(squared, weights);
		ASSERT_EQ(hazeSetInputScope(HAZE_INPUT_SCOPE_PER_REQUEST), HAZE_SUCCESS);
		weighted->tag = "weighted";
		c.cc->MarkOutput(weighted);
		(void)DecryptValues(c, weighted, kValues.size());

		const fs::path program = runs.programDir();
		ASSERT_FALSE(program.empty());
		const auto roles = InputRoles(program / "fideslib.input_roles.json");
		const auto fixed = FixedInputNames(program);
		SCOPED_TRACE(Slurp(program / "fideslib.input_roles.json"));
		const auto byRole = CountByRole(roles, fixed);
		ASSERT_TRUE(byRole.count("key") != 0) << "no key input recorded";
		EXPECT_EQ(byRole.at("key").fixed, byRole.at("key").total);
		EXPECT_EQ(CountOfRoleTag(roles, "plaintext", "weights"), 1u);
		EXPECT_EQ(FixedOfRoleTag(roles, fixed, "plaintext", "weights").size(), 1u) << "the caller's window ended at the key upload";
	}
}

// The bootstrap's precomputed linear-transform plaintexts are deployment state too: in a program that only
// bootstraps, every extended-basis plaintext input is one of them, and all are recorded fixed, as are its keys. The
// ciphertext and the engine's own constants (scalars, the monomials of the sparse fold: plaintexts over Q only) are
// not marked. Sparse 32 slots, level budget {1,1}: the smallest bootstrap the haze
// engine runs (HazeBootstrapStageTest's first shape).
FIDES_TEST_IF(OnHaze(), HazeRoles, BootstrapPlaintextsAndKeysRecordFixed) {
	RunsDir runs("scope-boot");
	ScopedEnv env;
	env.set("FIDESLIB_HAZE_RUNS_DIR", runs.root().string());
	env.set("FIDESLIB_HAZE_KEEP_RUNS", "1");
	env.unset("FIDESLIB_HAZE_TRACE_ONLY");
	env.unset("FIDESLIB_HAZE_PROGRAM_KEY");
	env.unset("FIDESLIB_HAZE_OMIT_INPUTS");
	env.unset("FIDESLIB_HAZE_BOOT_DEBUG_STAGE");
	{
		constexpr uint32_t kSlots = 1u << 5;
		const std::vector<uint32_t> levelBudget = { 1, 1 };
		const uint32_t depth = 3 + lbcrypto::FHECKKSRNS::GetBootstrapDepth(levelBudget, lbcrypto::UNIFORM_TERNARY);
		CCParams<CryptoContextCKKSRNS> params;
		params.SetMultiplicativeDepth(depth);
		params.SetScalingModSize(50);
		params.SetFirstModSize(60);
		params.SetBatchSize(kSlots);
		params.SetRingDim(1u << 12);
		params.SetScalingTechnique(FIXEDAUTO);
		params.SetKeySwitchTechnique(HYBRID);
		params.SetNumLargeDigits(3);
		params.SetSecretKeyDist(UNIFORM_TERNARY);
		params.SetSecurityLevel(HEStd_NotSet);
		ConfigureTestEngine(params);
		auto cc = GenCryptoContext(params);
		cc->Enable(PKE);
		cc->Enable(KEYSWITCH);
		cc->Enable(LEVELEDSHE);
		cc->Enable(ADVANCEDSHE);
		cc->Enable(FHE);
		auto keys = cc->KeyGen();
		cc->EvalMultKeyGen(keys.secretKey);
		cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, kSlots, 0, /*precompute=*/true, /*btsfirstboot=*/false);
		cc->EvalBootstrapKeyGen(keys.secretKey, kSlots);
		cc->LoadContext(keys.publicKey);

		std::vector<double> values(kSlots, 0.25);
		auto pt	 = cc->MakeCKKSPackedPlaintext(values, 1, depth - 1, nullptr, kSlots);
		auto ct	 = cc->Encrypt(pt, keys.publicKey);
		auto out = cc->EvalBootstrap(ct);
		EXPECT_EQ(CurrentScope(), HAZE_INPUT_SCOPE_PER_REQUEST) << "the bootstrap left a window open";
		out->tag = "refreshed";
		cc->MarkOutput(out);
		Plaintext back;
		cc->Decrypt(out, keys.secretKey, &back); // writes the program

		const fs::path program = runs.programDir();
		ASSERT_FALSE(program.empty());
		const auto roles = InputRoles(program / "fideslib.input_roles.json");
		const auto fixed = FixedInputNames(program);
		SCOPED_TRACE(Slurp(program / "fideslib.input_roles.json"));
		const auto byRole = CountByRole(roles, fixed);
		size_t bootPts = 0, bootPtsFixed = 0, constantsFixed = 0;
		for (const auto& r : roles) {
			if (r.role != "plaintext")
				continue;
			const bool isFixed = fixed.count(r.name) != 0;
			if (r.extended) {
				++bootPts;
				bootPtsFixed += isFixed ? 1 : 0;
			} else {
				constantsFixed += isFixed ? 1 : 0;
			}
		}
		EXPECT_GT(bootPts, 0u) << "no bootstrap plaintext recorded";
		EXPECT_EQ(bootPtsFixed, bootPts) << "a bootstrap plaintext recorded per-request";
		EXPECT_EQ(constantsFixed, 0u) << "an engine constant (Q-only plaintext) recorded fixed";
		ASSERT_TRUE(byRole.count("key") != 0) << "no key input recorded";
		EXPECT_EQ(byRole.at("key").fixed, byRole.at("key").total) << "a bootstrap key recorded per-request";
		for (const char* perRequest : { "ciphertext", "scalar" })
			if (byRole.count(perRequest) != 0)
				EXPECT_EQ(byRole.at(perRequest).fixed, 0u) << "a " << perRequest << " input recorded fixed";
	}
}