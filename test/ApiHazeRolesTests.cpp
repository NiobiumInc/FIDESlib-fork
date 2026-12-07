//
// The haze engine's recording modes: trace-only recording (FIDESLIB_HAZE_TRACE_ONLY=1), the
// roles file it writes beside every program (fideslib.input_roles.json), with
// FIDESLIB_HAZE_OMIT_INPUTS, and the decode metadata each output's ciphertext template carries. Each test sets its own environment, records one small program
// in a fresh runs directory and reads what the engine left there. haze only: on any other backend nothing is recorded.
//
#include <gtest/gtest.h>

#include <openfhe.h>

#include <ciphertext-ser.h>
#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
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
	bool omitted = false;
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
			roles.push_back({ Field(line, "name"), Field(line, "role"), Field(line, "tag"), line.find("\"omitted\": true") != std::string::npos });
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

Context MakeContext() {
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

// A copy of a tagged input the program has been given (it is on the device) is a value the program
// computes, not a second input under the same tag: the roles name each component of the input
// once, and the copy holds the input's value.
FIDES_TEST_IF(OnHaze(), HazeRoles, CopyOfAnInputIsNoSecondInput) {
	RunsDir runs("copy");
	ScopedEnv env;
	env.set("FIDESLIB_HAZE_RUNS_DIR", runs.root().string());
	env.set("FIDESLIB_HAZE_KEEP_RUNS", "1");
	env.unset("FIDESLIB_HAZE_TRACE_ONLY");
	env.unset("FIDESLIB_HAZE_PROGRAM_KEY");
	env.unset("FIDESLIB_HAZE_OMIT_INPUTS");
	{
		Context c = MakeContext();
		// Tagged before it is uploaded, as a ciphertext read from a file is: Encrypt would upload
		// it untagged.
		c.cc->SetAutoLoadCiphertexts(false);
		auto input = c.cc->MakeCKKSPackedPlaintext(kValues);
		auto ct	   = c.cc->Encrypt(input, c.keys.publicKey);
		ct->tag	   = "x";
		c.cc->LoadCiphertext(ct);
		auto copy = ct->Clone();
		auto sum  = c.cc->EvalAdd(copy, ct);
		c.cc->MarkOutput(sum);
		auto got = DecryptValues(c, sum, kValues.size());
		for (size_t i = 0; i < kValues.size(); ++i)
			EXPECT_NEAR(got[i], 2.0 * kValues[i], 1e-3) << "slot " << i;

		const fs::path program = runs.programDir();
		ASSERT_FALSE(program.empty());
		const fs::path rolesFile = program / "fideslib.input_roles.json";
		ASSERT_TRUE(fs::exists(rolesFile));
		SCOPED_TRACE(Slurp(rolesFile));
		size_t components = 0;
		for (const auto& r : InputRoles(rolesFile))
			components += (r.role == "ciphertext" && r.tag == "x") ? 1 : 0;
		EXPECT_EQ(components, 2u) << "x's two components, each once";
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

namespace {

// Records x * x for a ciphertext input x (tagged `tag` before it is uploaded, as one read from a
// file is), with the relinearization key, into an output tagged "y"; returns the program
// directory. `traceOnly` writes the program without running it.
fs::path RecordProduct(RunsDir& runs, const std::string& tag, bool traceOnly) {
	ScopedEnv env;
	env.set("FIDESLIB_HAZE_RUNS_DIR", runs.root().string());
	env.set("FIDESLIB_HAZE_KEEP_RUNS", "1");
	env.unset("FIDESLIB_HAZE_PROGRAM_KEY");
	env.unset("FIDESLIB_HAZE_OMIT_INPUTS");
	if (traceOnly) {
		env.set("FIDESLIB_HAZE_TRACE_ONLY", "1");
	} else {
		env.unset("FIDESLIB_HAZE_TRACE_ONLY");
	}
	Context c = MakeContext();
	c.cc->SetAutoLoadCiphertexts(false);
	auto input = c.cc->MakeCKKSPackedPlaintext(kValues);
	auto ct	   = c.cc->Encrypt(input, c.keys.publicKey);
	ct->tag	   = tag;
	c.cc->LoadCiphertext(ct);
	auto product = c.cc->EvalMult(ct, ct);
	product->tag = "y";
	c.cc->MarkOutput(product);
	auto got = DecryptValues(c, product, kValues.size());
	if (!traceOnly) {
		for (size_t i = 0; i < kValues.size(); ++i)
			EXPECT_NEAR(got[i], kValues[i] * kValues[i], 1e-2) << "slot " << i;
	}
	return runs.programDir();
}

// The written program's file with `extension`, if any.
std::optional<fs::path> Written(const fs::path& dir, const std::string& extension) {
	for (const auto& entry : fs::directory_iterator(dir))
		if (entry.path().extension() == extension)
			return entry.path();
	return std::nullopt;
}

} // namespace

// The binding labels: a tagged ciphertext input, the relinearization key and a tagged output give
// the written program a binding record and output metadata, which its fhetch_replay.json names,
// whether the program runs or is only written.
FIDES_TEST_IF(OnHaze(), HazeRoles, LabelsGiveTheProgramABindingRecord) {
	for (const bool traceOnly : { false, true }) {
		SCOPED_TRACE(traceOnly ? "trace-only" : "run");
		RunsDir runs(traceOnly ? "labels-trace" : "labels-run");
		const fs::path program = RecordProduct(runs, "x", traceOnly);
		ASSERT_FALSE(program.empty());
		const auto record	= Written(program, ".nbbr");
		const auto metadata = Written(program, ".nbom");
		ASSERT_TRUE(record.has_value()) << "no binding record in " << program;
		ASSERT_TRUE(metadata.has_value()) << "no output metadata in " << program;
		const std::string config = Slurp(program / "fhetch_replay.json");
		EXPECT_NE(config.find(record->filename().string()), std::string::npos) << config;
		EXPECT_NE(config.find(metadata->filename().string()), std::string::npos) << config;
	}
}

// A ciphertext input without a tag, or with one no label can carry, has no name to bind by: the
// program is written without binding labels, so with neither file, and runs all the same.
FIDES_TEST_IF(OnHaze(), HazeRoles, UnnamedCiphertextInputLeavesNoBindingRecord) {
	for (const std::string tag : { "", "x y" }) {
		SCOPED_TRACE("tag \"" + tag + "\"");
		RunsDir runs("labels-unnamed");
		const fs::path program = RecordProduct(runs, tag, false);
		ASSERT_FALSE(program.empty());
		EXPECT_FALSE(Written(program, ".nbbr").has_value());
		EXPECT_FALSE(Written(program, ".nbom").has_value());
	}
}

namespace {

// Records x * z for two ciphertext inputs, each tagged before it is uploaded and x uploaded first,
// with the relinearization key, into an output tagged "y"; returns the program directory. With
// `freeInputs`, both inputs are destroyed once the product is computed, so their uploads are freed
// before the readback writes the program.
fs::path RecordProductOfTwo(RunsDir& runs, const std::string& tagX, const std::string& tagZ, bool freeInputs) {
	ScopedEnv env;
	env.set("FIDESLIB_HAZE_RUNS_DIR", runs.root().string());
	env.set("FIDESLIB_HAZE_KEEP_RUNS", "1");
	env.unset("FIDESLIB_HAZE_TRACE_ONLY");
	env.unset("FIDESLIB_HAZE_PROGRAM_KEY");
	env.unset("FIDESLIB_HAZE_OMIT_INPUTS");
	Context c = MakeContext();
	c.cc->SetAutoLoadCiphertexts(false);
	auto input = c.cc->MakeCKKSPackedPlaintext(kValues);
	auto x	   = c.cc->Encrypt(input, c.keys.publicKey);
	auto z	   = c.cc->Encrypt(input, c.keys.publicKey);
	x->tag = tagX;
	z->tag = tagZ;
	c.cc->LoadCiphertext(x);
	c.cc->LoadCiphertext(z);
	auto product = c.cc->EvalMult(x, z);
	product->tag = "y";
	c.cc->MarkOutput(product);
	if (freeInputs) {
		x.reset();
		z.reset();
	}
	auto got = DecryptValues(c, product, kValues.size());
	for (size_t i = 0; i < kValues.size(); ++i)
		EXPECT_NEAR(got[i], kValues[i] * kValues[i], 1e-2) << "slot " << i;
	return runs.programDir();
}

} // namespace

// An input's binding label is given as it is uploaded and outlives the upload: two tagged inputs
// freed before the readback writes the program are still named in its binding record.
FIDES_TEST_IF(OnHaze(), HazeRoles, InputFreedBeforeTheProgramIsWrittenKeepsItsLabel) {
	RunsDir runs("labels-freed");
	const fs::path program = RecordProductOfTwo(runs, "x", "z", true);
	ASSERT_FALSE(program.empty());
	const auto record = Written(program, ".nbbr");
	ASSERT_TRUE(record.has_value()) << "no binding record in " << program;
	EXPECT_TRUE(Written(program, ".nbom").has_value()) << "no output metadata in " << program;
	const std::string bytes = Slurp(*record);
	for (const char* label : { "input:x", "input:z", "key:relin", "output:y" })
		EXPECT_NE(bytes.find(label), std::string::npos) << label << " is not in " << *record;
}

// A ciphertext input with no name to bind by, uploaded after one that was labelled as it came,
// leaves the program with neither file: the label already given is dropped, so no record binds x
// and leaves the unnamed input at its recorded value.
FIDES_TEST_IF(OnHaze(), HazeRoles, UnnamedInputAfterALabelledOneLeavesNoBindingRecord) {
	for (const std::string tag : { "", "x y" }) {
		SCOPED_TRACE("second input's tag \"" + tag + "\"");
		RunsDir runs("labels-unnamed-second");
		const fs::path program = RecordProductOfTwo(runs, "x", tag, false);
		ASSERT_FALSE(program.empty());
		EXPECT_FALSE(Written(program, ".nbbr").has_value());
		EXPECT_FALSE(Written(program, ".nbom").has_value());
	}
}

// A tagged input freed and uploaded again under the same tag, as one read from its file a second
// time is, is two trace inputs the program reads, and a binding record names each object once: no
// label can bind both. The program is written without binding labels, so with neither file, and
// runs all the same.
FIDES_TEST_IF(OnHaze(), HazeRoles, InputUploadedAgainUnderItsTagLeavesNoBindingRecord) {
	RunsDir runs("labels-uploaded-again");
	ScopedEnv env;
	env.set("FIDESLIB_HAZE_RUNS_DIR", runs.root().string());
	env.set("FIDESLIB_HAZE_KEEP_RUNS", "1");
	env.unset("FIDESLIB_HAZE_TRACE_ONLY");
	env.unset("FIDESLIB_HAZE_PROGRAM_KEY");
	env.unset("FIDESLIB_HAZE_OMIT_INPUTS");
	{
		Context c = MakeContext();
		c.cc->SetAutoLoadCiphertexts(false);
		auto input = c.cc->MakeCKKSPackedPlaintext(kValues);
		auto first = c.cc->Encrypt(input, c.keys.publicKey);
		first->tag = "x";
		c.cc->LoadCiphertext(first);
		auto square = c.cc->EvalMult(first, first);
		first.reset(); // frees the first upload
		auto again = c.cc->Encrypt(input, c.keys.publicKey);
		again->tag = "x";
		c.cc->LoadCiphertext(again);
		auto sum = c.cc->EvalAdd(square, again);
		sum->tag = "y";
		c.cc->MarkOutput(sum);
		auto got = DecryptValues(c, sum, kValues.size());
		for (size_t i = 0; i < kValues.size(); ++i)
			EXPECT_NEAR(got[i], kValues[i] * kValues[i] + kValues[i], 1e-2) << "slot " << i;

		const fs::path program = runs.programDir();
		ASSERT_FALSE(program.empty());
		EXPECT_FALSE(Written(program, ".nbbr").has_value());
		EXPECT_FALSE(Written(program, ".nbom").has_value());
	}
}
