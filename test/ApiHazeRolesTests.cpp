//
// The haze engine's recording modes: trace-only recording (FIDESLIB_HAZE_TRACE_ONLY=1), the
// roles file it writes beside every program (fideslib.input_roles.json), with
// FIDESLIB_HAZE_OMIT_INPUTS, the decode metadata each output's ciphertext template carries, and the
// binding labels every upload and output gets. Each test sets its own environment, records one small program
// in a fresh runs directory and reads what the engine left there. haze only: on any other backend nothing is recorded.
//
#include <gtest/gtest.h>

#include <openfhe.h>

#include <ciphertext-ser.h>
#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "TestEngineConfig.hpp" // FIDESlib::Testing::ConfigureTestEngine
#include "TestRegistration.hpp" // FIDES_TEST_IF, OnHaze
#include "fideslib.hpp"

#ifdef FIDESLIB_HAVE_BINDING_READER	  // fhetch's reader of the binding record, where the build has it
#include "engine/haze/HazeLabels.hpp" // hazebk::LabelBook
#include <niobium/binding_record.h>
#endif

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

// A context with the relinearization key and a rotation key for each of `rotations`.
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

#ifdef FIDESLIB_HAVE_BINDING_READER // the binding labels, checked with fhetch's own reader of the record

namespace {

namespace nb = niobium::binding;
using fideslib::hazebk::LabelBook;
using Names = std::vector<std::string>;

// What the book reports, line by line without the common prefix.
Names Reported(LabelBook& labels) {
	std::ostringstream out;
	labels.reportEngineNames(out);
	const std::string prefix = "haze backend: named by the engine: ";
	Names lines;
	std::istringstream in(out.str());
	for (std::string line; std::getline(in, line);) {
		EXPECT_EQ(line.rfind(prefix, 0), 0u) << line;
		lines.push_back(line.substr(std::min(prefix.size(), line.size())));
	}
	return lines;
}

// Expects `label` to be a well-formed label of `kind` by fhetch's own rule.
void ExpectWellFormed(const std::string& label, nb::Kind kind) {
	EXPECT_EQ(nb::label_problem(label, kind), "");
}

const size_t kLongestInputTag  = nb::kMaxLabelLen - std::string("input:").size();
const size_t kLongestOutputTag = nb::kMaxLabelLen - std::string("output:").size();

} // namespace

// A tag a label can carry is the object's name, up to the longest that fits its kind, and nothing
// is reported for it.
FIDES_TEST_IF(OnHaze(), HazeLabels, TagIsTheName) {
	LabelBook labels;
	const std::string longInput(kLongestInputTag, 'a'), longOutput(kLongestOutputTag, 'b');
	EXPECT_EQ(labels.input("x"), "input:x");
	EXPECT_EQ(labels.input("A-z_0.9"), "input:A-z_0.9");
	EXPECT_EQ(labels.input(longInput), "input:" + longInput);
	EXPECT_EQ(labels.output("x"), "output:x") << "an input and an output may share a tag";
	EXPECT_EQ(labels.output(longOutput), "output:" + longOutput);
	for (const std::string& label : Names{ "input:x", "input:A-z_0.9", "input:" + longInput })
		ExpectWellFormed(label, nb::Kind::Input);
	for (const std::string& label : Names{ "output:x", "output:" + longOutput })
		ExpectWellFormed(label, nb::Kind::Output);
	EXPECT_EQ(Reported(labels), Names{});
}

// No caller has to tag anything: an object without a tag gets the engine's next name for its
// kind, numbered from 0 for inputs and for outputs apart, and is not reported.
FIDES_TEST_IF(OnHaze(), HazeLabels, UntaggedObjectsAreNumberedAndNotReported) {
	LabelBook labels;
	EXPECT_EQ(labels.input(""), "input:untagged_0");
	EXPECT_EQ(labels.input(""), "input:untagged_1");
	EXPECT_EQ(labels.output(""), "output:untagged_0");
	EXPECT_EQ(labels.input(""), "input:untagged_2");
	EXPECT_EQ(labels.output(""), "output:untagged_1");
	ExpectWellFormed("input:untagged_2", nb::Kind::Input);
	ExpectWellFormed("output:untagged_1", nb::Kind::Output);
	EXPECT_EQ(Reported(labels), Names{});
	labels.clear();
	EXPECT_EQ(labels.input(""), "input:untagged_0") << "a new program starts over";
}

// A tag no label can carry (a byte outside [A-Za-z0-9_.-], ':' included, or one byte too long
// with its kind prefix for a label's 255) is no error: the engine names the object and says so.
FIDES_TEST_IF(OnHaze(), HazeLabels, TagNoLabelCanCarryIsReplacedAndReported) {
	LabelBook labels;
	size_t n = 0;
	for (const std::string& tag : { std::string("x y"), std::string("a:b"), std::string("caf\xc3\xa9"), std::string(kLongestInputTag + 1, 'a') }) {
		SCOPED_TRACE("tag \"" + tag + "\"");
		const std::string label = "input:untagged_" + std::to_string(n++);
		EXPECT_EQ(labels.input(tag), label);
		const Names said = Reported(labels);
		ASSERT_EQ(said.size(), 1u);
		EXPECT_EQ(said[0].rfind("input tagged \"" + tag + "\": no binding label can carry the tag", 0), 0u) << said[0];
		EXPECT_NE(said[0].find("; labelled " + label), std::string::npos) << said[0];
	}
	EXPECT_EQ(labels.output(std::string(kLongestOutputTag + 1, 'b')), "output:untagged_0");
	const Names said = Reported(labels);
	ASSERT_EQ(said.size(), 1u);
	EXPECT_NE(said[0].find("; labelled output:untagged_0"), std::string::npos) << said[0];
	EXPECT_EQ(Reported(labels), Names{}) << "a report is made once";
}

// Labels are unique within a program. A second object under a tag is named by the engine and
// reported; a tag that spells one of the engine's names keeps it, and the engine's next name steps
// over it.
FIDES_TEST_IF(OnHaze(), HazeLabels, LabelsAreUnique) {
	LabelBook labels;
	EXPECT_EQ(labels.input("x"), "input:x");
	EXPECT_EQ(labels.input("x"), "input:untagged_0");
	EXPECT_EQ(Reported(labels), Names{ "input tagged \"x\": an earlier input has the tag; labelled input:untagged_0" });
	EXPECT_EQ(labels.input("untagged_1"), "input:untagged_1");
	EXPECT_EQ(labels.input(""), "input:untagged_2") << "steps over the caller's untagged_1";
	EXPECT_EQ(labels.input("untagged_0"), "input:untagged_3") << "the engine's untagged_0 came first";
	EXPECT_EQ(Reported(labels), Names{ "input tagged \"untagged_0\": an earlier input has the tag; labelled input:untagged_3" });
	EXPECT_EQ(labels.output("y"), "output:y");
	EXPECT_EQ(labels.output("y"), "output:untagged_0");
	EXPECT_EQ(Reported(labels), Names{ "output tagged \"y\": an earlier output has the tag; labelled output:untagged_0" });
}

// The labels that are not a caller's to give: constants numbered from 0, the two keys a key label
// can name, and each key half at its big polynomial (digit j: b at 2j, a at 2j + 1).
FIDES_TEST_IF(OnHaze(), HazeLabels, ConstantAndKeyLabelsAreWellFormed) {
	LabelBook labels;
	EXPECT_EQ(labels.constant(), "const:op:0");
	EXPECT_EQ(labels.constant(), "const:op:1");
	ExpectWellFormed("const:op:1", nb::Kind::Constant);
	EXPECT_EQ(LabelBook::relinKey(), "key:relin");
	EXPECT_EQ(LabelBook::galoisKey(5), "key:galois:5");
	ExpectWellFormed(LabelBook::relinKey(), nb::Kind::Key);
	ExpectWellFormed(LabelBook::galoisKey(16383), nb::Kind::Key);
	EXPECT_EQ(fideslib::hazebk::keyBigPoly(0, false), 0u);
	EXPECT_EQ(fideslib::hazebk::keyBigPoly(0, true), 1u);
	EXPECT_EQ(fideslib::hazebk::keyBigPoly(2, false), 4u);
	EXPECT_EQ(fideslib::hazebk::keyBigPoly(2, true), 5u);
	EXPECT_EQ(Reported(labels), Names{});
}

// KNOWN EXCEPTION (LabelBook::sparseKeyHalf): the sparse-secret switching key is labelled as two
// constants, one per half, until a key label can name it.
FIDES_TEST_IF(OnHaze(), HazeLabels, SparseKeyHalvesAreConstantsForNow) {
	EXPECT_EQ(LabelBook::sparseKeyHalf(true), "const:key_sparse_a");
	EXPECT_EQ(LabelBook::sparseKeyHalf(false), "const:key_sparse_b");
	ExpectWellFormed(LabelBook::sparseKeyHalf(true), nb::Kind::Constant);
	ExpectWellFormed(LabelBook::sparseKeyHalf(false), nb::Kind::Constant);
}

// EXCEPTION (FIDESLIB_HAZE_SCALAR_INPUTS, see LabelBook::scalarInput): a scalar uploaded as an
// input is labelled with the number its role has, whatever else is labelled. An input tagged with
// that name afterwards is named by the engine; one tagged with it before is an error that says so,
// rather than a label whose number differs from the role's.
FIDES_TEST_IF(OnHaze(), HazeLabels, ScalarInputKeepsItsNumber) {
	LabelBook labels;
	EXPECT_EQ(labels.scalarInput(0), "input:scalar_0");
	EXPECT_EQ(labels.scalarInput(3), "input:scalar_3");
	ExpectWellFormed("input:scalar_3", nb::Kind::Input);
	EXPECT_EQ(labels.input("scalar_0"), "input:untagged_0");
	EXPECT_EQ(Reported(labels), Names{ "input tagged \"scalar_0\": an earlier input has the tag; labelled input:untagged_0" });
	EXPECT_EQ(labels.input("scalar_4"), "input:scalar_4");
	try {
		labels.scalarInput(4);
		FAIL() << "a scalar input took a label an input has";
	} catch (const std::runtime_error& e) {
		EXPECT_NE(std::string(e.what()).find("an input is tagged \"scalar_4\""), std::string::npos) << e.what();
	}
}

namespace {

// The environment of a recording that runs (or, with `traceOnly`, is only written) and whose
// program directory stays for the test to read.
void RecordInto(ScopedEnv& env, const RunsDir& runs, bool traceOnly = false) {
	env.set("FIDESLIB_HAZE_RUNS_DIR", runs.root().string());
	env.set("FIDESLIB_HAZE_KEEP_RUNS", "1");
	env.unset("FIDESLIB_HAZE_PROGRAM_KEY");
	env.unset("FIDESLIB_HAZE_OMIT_INPUTS");
	env.unset("FIDESLIB_HAZE_SCALAR_INPUTS");
	if (traceOnly) {
		env.set("FIDESLIB_HAZE_TRACE_ONLY", "1");
	} else {
		env.unset("FIDESLIB_HAZE_TRACE_ONLY");
	}
}

// The written program's file with `extension`, if any.
std::optional<fs::path> Written(const fs::path& dir, const std::string& extension) {
	for (const auto& entry : fs::directory_iterator(dir))
		if (entry.path().extension() == extension)
			return entry.path();
	return std::nullopt;
}

// The binding record haze wrote for the one program under `runs`, as fhetch's reader parses it
// (which checks every rule of the format: each label well formed for its kind, and no label
// twice). No objects when there is no record, which fails the test.
nb::BindingRecord Record(const RunsDir& runs) {
	const fs::path program = runs.programDir();
	const auto record	   = program.empty() ? std::nullopt : Written(program, ".nbbr");
	if (!record) {
		ADD_FAILURE() << "no binding record in " << program;
		return {};
	}
	EXPECT_TRUE(Written(program, ".nbom").has_value()) << "no output metadata in " << program;
	return nb::BindingRecord::read(*record);
}

// The labels of the record's objects of `kind`, sorted.
Names Labels(const nb::BindingRecord& record, nb::Kind kind) {
	Names labels;
	for (const auto& object : record.objects)
		if (object.kind == kind)
			labels.push_back(object.label);
	std::sort(labels.begin(), labels.end());
	return labels;
}

// Expects the record's object `label` to have `polys` big polynomials.
void ExpectPolys(const nb::BindingRecord& record, const std::string& label, size_t polys) {
	const nb::Object* object = record.find(label);
	ASSERT_NE(object, nullptr) << label;
	EXPECT_EQ(object->poly_count, polys) << label;
}

// Records x * z for two ciphertext inputs, each tagged before it is uploaded (as one read from a
// file is) and x uploaded first, with the relinearization key, into an output tagged `tagY`. With
// `freeInputs`, both inputs are destroyed once the product is computed, so their uploads are freed
// before the readback writes the program.
nb::BindingRecord RecordProductOfTwo(const std::string& tagX, const std::string& tagZ, bool freeInputs = false, bool traceOnly = false, const std::string& tagY = "y") {
	RunsDir runs("labels-product");
	ScopedEnv env;
	RecordInto(env, runs, traceOnly);
	Context c = MakeContext();
	c.cc->SetAutoLoadCiphertexts(false);
	auto input = c.cc->MakeCKKSPackedPlaintext(kValues);
	auto x	   = c.cc->Encrypt(input, c.keys.publicKey);
	auto z	   = c.cc->Encrypt(input, c.keys.publicKey);
	x->tag	   = tagX;
	z->tag	   = tagZ;
	c.cc->LoadCiphertext(x);
	c.cc->LoadCiphertext(z);
	auto product = c.cc->EvalMult(x, z);
	product->tag = tagY;
	c.cc->MarkOutput(product);
	if (freeInputs) {
		x.reset();
		z.reset();
	}
	auto got = DecryptValues(c, product, kValues.size());
	if (!traceOnly) {
		for (size_t i = 0; i < kValues.size(); ++i)
			EXPECT_NEAR(got[i], kValues[i] * kValues[i], 1e-2) << "slot " << i;
	}
	return Record(runs);
}

// Expects the record to hold exactly these inputs and outputs, each a ciphertext of two big
// polynomials, the relinearization key and no constant: what RecordProductOfTwo leaves.
void ExpectProductRecord(const nb::BindingRecord& record, const Names& inputs, const Names& outputs) {
	EXPECT_EQ(Labels(record, nb::Kind::Input), inputs);
	EXPECT_EQ(Labels(record, nb::Kind::Output), outputs);
	EXPECT_EQ(Labels(record, nb::Kind::Key), Names{ "key:relin" });
	EXPECT_EQ(Labels(record, nb::Kind::Constant), Names{});
	for (const auto& object : record.objects) {
		if (object.kind != nb::Kind::Key)
			EXPECT_EQ(object.poly_count, 2u) << object.label;
	}
}

} // namespace

// A program whose caller tagged every input and output: the record binds each under its tag, with
// the relinearization key, and the program's fhetch_replay.json names the record and the output
// metadata, whether the program runs or is only written.
FIDES_TEST_IF(OnHaze(), HazeRoles, TaggedProgramIsBoundByItsTags) {
	for (const bool traceOnly : { false, true }) {
		SCOPED_TRACE(traceOnly ? "trace-only" : "run");
		ExpectProductRecord(RecordProductOfTwo("x", "z", false, traceOnly), { "input:x", "input:z" }, { "output:y" });
	}
	RunsDir runs("labels-config");
	ScopedEnv env;
	RecordInto(env, runs);
	Context c  = MakeContext();
	auto input = c.cc->MakeCKKSPackedPlaintext(kValues);
	auto ct	   = c.cc->Encrypt(input, c.keys.publicKey);
	auto sum   = c.cc->EvalAdd(ct, ct);
	c.cc->MarkOutput(sum);
	(void)DecryptValues(c, sum, kValues.size());
	const fs::path program = runs.programDir();
	ASSERT_FALSE(program.empty());
	const std::string config = Slurp(program / "fhetch_replay.json");
	for (const char* extension : { ".nbbr", ".nbom" }) {
		const auto file = Written(program, extension);
		ASSERT_TRUE(file.has_value()) << extension;
		EXPECT_NE(config.find(file->filename().string()), std::string::npos) << config;
	}
}

// No caller has to tag anything: a program with no tag at all has its binding record, every input
// and output under a name the engine made up, whether it runs or is only written.
FIDES_TEST_IF(OnHaze(), HazeRoles, UntaggedProgramIsNamedByTheEngine) {
	for (const bool traceOnly : { false, true }) {
		SCOPED_TRACE(traceOnly ? "trace-only" : "run");
		ExpectProductRecord(RecordProductOfTwo("", "", false, traceOnly, ""), { "input:untagged_0", "input:untagged_1" }, { "output:untagged_0" });
	}
}

// Tagged and untagged values in one program: the tagged keep their tags, the engine names the
// rest, and the record binds them all.
FIDES_TEST_IF(OnHaze(), HazeRoles, MixedProgramKeepsTagsAndNamesTheRest) {
	ExpectProductRecord(RecordProductOfTwo("x", ""), { "input:untagged_0", "input:x" }, { "output:y" });
	ExpectProductRecord(RecordProductOfTwo("x", "z", false, false, ""), { "input:x", "input:z" }, { "output:untagged_0" });
}

// A tag no label can carry, on an input and on an output, and two inputs under one tag: the
// program is written and runs all the same, with the engine's names in its record. The longest
// tags that fit are kept.
FIDES_TEST_IF(OnHaze(), HazeRoles, ReplacedTagsStillGiveABindingRecord) {
	ExpectProductRecord(RecordProductOfTwo("x", "x y", false, false, "a:b"), { "input:untagged_0", "input:x" }, { "output:untagged_0" });
	ExpectProductRecord(RecordProductOfTwo("x", "x"), { "input:untagged_0", "input:x" }, { "output:y" });
	const std::string input(kLongestInputTag, 'a'), output(kLongestOutputTag, 'b');
	ExpectProductRecord(RecordProductOfTwo("x", input, false, false, output), { "input:" + input, "input:x" }, { "output:" + output });
}

// An input's binding label is given as it is uploaded and outlives the upload: two tagged inputs
// freed before the readback writes the program are still bound in its record.
FIDES_TEST_IF(OnHaze(), HazeRoles, InputFreedBeforeTheProgramIsWrittenKeepsItsLabel) {
	ExpectProductRecord(RecordProductOfTwo("x", "z", true), { "input:x", "input:z" }, { "output:y" });
}

// Two outputs under one tag: the first keeps it and the engine names the second.
FIDES_TEST_IF(OnHaze(), HazeRoles, OutputsUnderOneTagAreEachLabelled) {
	RunsDir runs("labels-same-output-tag");
	ScopedEnv env;
	RecordInto(env, runs);
	Context c	= MakeContext();
	auto input	= c.cc->MakeCKKSPackedPlaintext(kValues);
	auto ct		= c.cc->Encrypt(input, c.keys.publicKey);
	auto sum	= c.cc->EvalAdd(ct, ct);
	auto triple = c.cc->EvalAdd(sum, ct);
	sum->tag	= "y";
	triple->tag = "y";
	c.cc->MarkOutput(sum);
	c.cc->MarkOutput(triple);
	auto got = DecryptValues(c, triple, kValues.size());
	for (size_t i = 0; i < kValues.size(); ++i)
		EXPECT_NEAR(got[i], 3.0 * kValues[i], 1e-3) << "slot " << i;
	const nb::BindingRecord record = Record(runs);
	EXPECT_EQ(Labels(record, nb::Kind::Input), Names{ "input:untagged_0" });
	EXPECT_EQ(Labels(record, nb::Kind::Output), (Names{ "output:untagged_0", "output:y" }));
}

// A tagged input freed and uploaded again under the same tag, as one read from its file a second
// time is, is two inputs the program reads, and a binding record names each object once: the first
// keeps the tag's label and the engine names the second.
FIDES_TEST_IF(OnHaze(), HazeRoles, InputUploadedAgainUnderItsTagIsNamedByTheEngine) {
	RunsDir runs("labels-uploaded-again");
	ScopedEnv env;
	RecordInto(env, runs);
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
	ExpectProductRecord(Record(runs), { "input:untagged_0", "input:x" }, { "output:y" });
}

// Nothing is recorded after the flush, so an upload then is no input of the program and takes no
// label: the record holds what was uploaded before the readback and nothing else.
FIDES_TEST_IF(OnHaze(), HazeRoles, UploadAfterTheFlushTakesNoLabel) {
	RunsDir runs("labels-after-flush");
	ScopedEnv env;
	RecordInto(env, runs);
	Context c = MakeContext();
	c.cc->SetAutoLoadCiphertexts(false);
	auto input = c.cc->MakeCKKSPackedPlaintext(kValues);
	auto x	   = c.cc->Encrypt(input, c.keys.publicKey);
	x->tag	   = "x";
	c.cc->LoadCiphertext(x);
	auto sum = c.cc->EvalAdd(x, x);
	sum->tag = "y";
	c.cc->MarkOutput(sum);
	(void)DecryptValues(c, sum, kValues.size()); // the flush
	auto late = c.cc->Encrypt(input, c.keys.publicKey);
	late->tag = "late";
	c.cc->LoadCiphertext(late);
	const nb::BindingRecord record = Record(runs);
	EXPECT_EQ(Labels(record, nb::Kind::Input), Names{ "input:x" });
	EXPECT_EQ(Labels(record, nb::Kind::Output), Names{ "output:y" });
}

// A plaintext its caller tagged is an input like a ciphertext, so the two cannot share a tag: the
// ciphertext, uploaded first, keeps it, and the engine names the plaintext, one big polynomial.
FIDES_TEST_IF(OnHaze(), HazeRoles, TaggedPlaintextSharingATagWithACiphertextIsNamedByTheEngine) {
	RunsDir runs("labels-shared-tag");
	ScopedEnv env;
	RecordInto(env, runs);
	Context c = MakeContext();
	c.cc->SetAutoLoadCiphertexts(false);
	auto input = c.cc->MakeCKKSPackedPlaintext(kValues);
	auto x	   = c.cc->Encrypt(input, c.keys.publicKey);
	x->tag	   = "x";
	c.cc->LoadCiphertext(x);
	auto weights = c.cc->MakeCKKSPackedPlaintext(std::vector<double>(kValues.size(), 2.0));
	weights->tag = "x";
	auto product = c.cc->EvalMult(x, weights);
	product->tag = "y";
	c.cc->MarkOutput(product);
	auto got = DecryptValues(c, product, kValues.size());
	for (size_t i = 0; i < kValues.size(); ++i)
		EXPECT_NEAR(got[i], 2.0 * kValues[i], 1e-3) << "slot " << i;
	const nb::BindingRecord record = Record(runs);
	EXPECT_EQ(Labels(record, nb::Kind::Input), (Names{ "input:untagged_0", "input:x" }));
	ExpectPolys(record, "input:x", 2);
	ExpectPolys(record, "input:untagged_0", 1);
	EXPECT_EQ(Labels(record, nb::Kind::Constant), Names{});
}

// A ciphertext of three components (a product not yet relinearized) is one input object of three
// big polynomials.
FIDES_TEST_IF(OnHaze(), HazeRoles, ThreeComponentInputIsOneObject) {
	RunsDir runs("labels-three-components");
	ScopedEnv env;
	RecordInto(env, runs);
	Context c = MakeContext();
	c.cc->SetAutoLoadCiphertexts(false);
	auto input = c.cc->MakeCKKSPackedPlaintext(kValues);
	auto x	   = c.cc->Encrypt(input, c.keys.publicKey);
	// Squared on the host, before anything is uploaded.
	const auto host = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(x->host);
	x->host			= host->GetCryptoContext()->EvalMultNoRelin(host, host);
	x->tag			= "square";
	c.cc->LoadCiphertext(x);
	auto relinearized = c.cc->Relinearize(x);
	relinearized->tag = "y";
	c.cc->MarkOutput(relinearized);
	auto got = DecryptValues(c, relinearized, kValues.size());
	for (size_t i = 0; i < kValues.size(); ++i)
		EXPECT_NEAR(got[i], kValues[i] * kValues[i], 1e-2) << "slot " << i;
	const nb::BindingRecord record = Record(runs);
	EXPECT_EQ(Labels(record, nb::Kind::Input), Names{ "input:square" });
	ExpectPolys(record, "input:square", 3);
	ExpectPolys(record, "output:y", 2);
	EXPECT_EQ(Labels(record, nb::Kind::Key), Names{ "key:relin" });
}

// Each kind of value has its kind of label, whether the program runs or is only written: a
// switching key is a key (the relinearization key, a rotation key under its Galois element), a
// plaintext its caller tagged is an input, and a plaintext the caller left untagged or an
// operation built (a monomial) is a constant of the program, one big polynomial each, numbered
// from 0.
FIDES_TEST_IF(OnHaze(), HazeRoles, KeysAndConstantsAreLabelledByKind) {
	for (const bool traceOnly : { false, true }) {
		SCOPED_TRACE(traceOnly ? "trace-only" : "run");
		RunsDir runs("labels-kinds");
		ScopedEnv env;
		RecordInto(env, runs, traceOnly);
		Context c		= MakeContext({ 1 });
		auto input		= c.cc->MakeCKKSPackedPlaintext(kValues);
		auto ct			= c.cc->Encrypt(input, c.keys.publicKey);
		auto constant	= c.cc->MakeCKKSPackedPlaintext(std::vector<double>(kValues.size(), 0.5));
		auto weights	= c.cc->MakeCKKSPackedPlaintext(std::vector<double>(kValues.size(), 2.0));
		weights->tag	= "weights";
		auto byConstant = c.cc->EvalMult(ct, constant);
		auto byWeights	= c.cc->EvalMult(ct, weights);
		auto shifted	= c.cc->MultByMonomial(ct, 1);
		auto rotated	= c.cc->EvalRotate(ct, 1);
		auto squared	= c.cc->EvalMult(ct, ct);
		for (auto* output : { &byConstant, &byWeights, &shifted, &rotated, &squared })
			c.cc->MarkOutput(*output);
		auto got = DecryptValues(c, byWeights, kValues.size());
		if (!traceOnly) {
			for (size_t i = 0; i < kValues.size(); ++i)
				EXPECT_NEAR(got[i], 2.0 * kValues[i], 1e-3) << "slot " << i;
		}
		const nb::BindingRecord record = Record(runs);

		EXPECT_EQ(Labels(record, nb::Kind::Input), (Names{ "input:untagged_0", "input:weights" }));
		ExpectPolys(record, "input:untagged_0", 2);
		ExpectPolys(record, "input:weights", 1);

		// A rotation by one slot is the automorphism of Galois element 5.
		const Names keys = { "key:galois:5", "key:relin" };
		EXPECT_EQ(Labels(record, nb::Kind::Key), keys);
		for (const std::string& key : keys) {
			const nb::Object* object = record.find(key);
			ASSERT_NE(object, nullptr) << key;
			EXPECT_TRUE(object->poly_count >= 2 && object->poly_count % 2 == 0) << key << " has " << object->poly_count << " big polynomials, not an a and a b for each digit";
		}

		const Names constants = { "const:op:0", "const:op:1" }; // the untagged plaintext and the monomial
		EXPECT_EQ(Labels(record, nb::Kind::Constant), constants);
		for (const std::string& constant : constants)
			ExpectPolys(record, constant, 1);

		EXPECT_EQ(Labels(record, nb::Kind::Output), (Names{ "output:untagged_0", "output:untagged_1", "output:untagged_2", "output:untagged_3", "output:untagged_4" }));
	}
}

// EXCEPTION, kept on purpose for now (see LabelBook::scalarInput): FIDESLIB_HAZE_SCALAR_INPUTS=1
// uploads the double operand of ct x double and ct + double as an input. Each is bound as an input
// of one big polynomial, under the number its role has in program order.
FIDES_TEST_IF(OnHaze(), HazeRoles, ScalarInputsAreLabelled) {
	RunsDir runs("labels-scalars");
	ScopedEnv env;
	RecordInto(env, runs);
	env.set("FIDESLIB_HAZE_SCALAR_INPUTS", "1");
	Context c = MakeContext();
	c.cc->SetAutoLoadCiphertexts(false);
	auto input = c.cc->MakeCKKSPackedPlaintext(kValues);
	auto ct	   = c.cc->Encrypt(input, c.keys.publicKey);
	ct->tag	   = "x";
	c.cc->LoadCiphertext(ct);
	auto scaled	 = c.cc->EvalMult(ct, 3.0);
	auto shifted = c.cc->EvalAdd(scaled, 1.0);
	shifted->tag = "y";
	c.cc->MarkOutput(shifted);
	auto got = DecryptValues(c, shifted, kValues.size());
	for (size_t i = 0; i < kValues.size(); ++i)
		EXPECT_NEAR(got[i], 3.0 * kValues[i] + 1.0, 1e-3) << "slot " << i;
	const nb::BindingRecord record = Record(runs);
	EXPECT_EQ(Labels(record, nb::Kind::Input), (Names{ "input:scalar_0", "input:scalar_1", "input:x" }));
	ExpectPolys(record, "input:scalar_0", 1);
	ExpectPolys(record, "input:scalar_1", 1);
	EXPECT_EQ(Labels(record, nb::Kind::Output), Names{ "output:y" });
	EXPECT_EQ(Labels(record, nb::Kind::Key), Names{});
	EXPECT_EQ(Labels(record, nb::Kind::Constant), Names{});
}

#endif // FIDESLIB_HAVE_BINDING_READER
