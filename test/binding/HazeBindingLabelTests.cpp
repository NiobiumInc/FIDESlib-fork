//
// The binding labels the haze engine gives every upload and every output of a program, checked
// with fhetch's own reader of the binding record haze wrote. This file is part of a test binary
// only where the build has that reader (the CMake target fideslib_binding_reader), so it is not
// among the sources every build's coverage check names: the haze CI job checks it against the
// binary it built, and fails if these tests are not in it.
//
#include <gtest/gtest.h>

#include <openfhe.h>

#include <algorithm>
#include <any>
#include <filesystem>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../HazeRecording.hpp"		  // ScopedEnv, RunsDir, MakeContext, ...
#include "../TestRegistration.hpp"	  // FIDES_TEST_IF, OnHaze
#include "engine/haze/HazeLabels.hpp" // hazebk::LabelBook
#include "fideslib.hpp"

#include <niobium/binding_record.h>

using namespace fideslib;
using namespace FIDESlib::Testing::HazeRecording;
using FIDESlib::Testing::OnHaze;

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

// One Galois element has one key, however the program reaches it. A rotation takes its key by
// slot step and a sum over the slots takes its keys by automorphism index: a program doing both
// with element 5 once uploaded that key twice under the one label, which the recorder refuses
// (no binding record, and no program written). The key is uploaded, and labelled, once.
FIDES_TEST_IF(OnHaze(), HazeRoles, KeyReachedByStepAndByIndexIsOneObject) {
	for (const bool traceOnly : { false, true }) {
		SCOPED_TRACE(traceOnly ? "trace-only" : "run");
		RunsDir runs("labels-one-key");
		ScopedEnv env;
		RecordInto(env, runs, traceOnly);
		Context c	 = MakeContext({ 1, 2, 3, 4, 5, 6, 7 });
		auto input	 = c.cc->MakeCKKSPackedPlaintext(kValues);
		auto ct		 = c.cc->Encrypt(input, c.keys.publicKey);
		auto rotated = c.cc->EvalRotate(ct, 1);									  // element 5, by step
		auto summed	 = c.cc->AccumulateSum(ct, static_cast<int>(kValues.size())); // element 5 and others, by index
		c.cc->MarkOutput(rotated);
		c.cc->MarkOutput(summed);
		auto gotRotated = DecryptValues(c, rotated, kValues.size());
		auto gotSummed	= DecryptValues(c, summed, kValues.size());
		if (!traceOnly) {
			double sum = 0.0;
			for (const double v : kValues)
				sum += v;
			for (size_t i = 0; i < kValues.size(); ++i)
				EXPECT_NEAR(gotRotated[i], kValues[(i + 1) % kValues.size()], 1e-3) << "slot " << i;
			EXPECT_NEAR(gotSummed[0], sum, 1e-3);
		}
		const nb::BindingRecord record = Record(runs);

		const Names keys = Labels(record, nb::Kind::Key);
		EXPECT_EQ(std::count(keys.begin(), keys.end(), "key:galois:5"), 1);
		EXPECT_GE(keys.size(), 2u) << "the sum over 8 slots uses more than one Galois element";
		for (const std::string& key : keys) {
			EXPECT_EQ(key.rfind("key:galois:", 0), 0u) << key << ": the program multiplies no two ciphertexts";
			const nb::Object* object = record.find(key);
			ASSERT_NE(object, nullptr) << key;
			EXPECT_TRUE(object->poly_count >= 2 && object->poly_count % 2 == 0) << key << " has " << object->poly_count << " big polynomials, not an a and a b for each digit";
		}
		EXPECT_EQ(Labels(record, nb::Kind::Output), (Names{ "output:untagged_0", "output:untagged_1" }));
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
