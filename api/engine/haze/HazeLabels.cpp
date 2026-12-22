#ifdef FIDESLIB_ENABLE_HAZE

#include "engine/haze/HazeLabels.hpp"

#include <algorithm>
#include <ostream>
#include <stdexcept>
#include <string_view>

namespace fideslib::hazebk {

struct LabelBook::Kind {
	std::string_view prefix, noun;
};

namespace {

constexpr size_t kMaxLabelLen = 255; // of a binding label, its kind prefix included

/// @brief Whether `name` can follow `prefix` in an input's or output's label: [A-Za-z0-9_.-] (no
/// ':'), at least one byte, and the whole label at most kMaxLabelLen.
bool isAuthorName(std::string_view prefix, std::string_view name) {
	return !name.empty() && prefix.size() + name.size() <= kMaxLabelLen && std::ranges::all_of(name, [](char ch) {
		return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '.' || ch == '-';
	});
}

} // namespace

std::string LabelBook::tagged(const Kind& kind, size_t& untagged, const std::string& tag) {
	const std::string prefix(kind.prefix);
	std::string label = prefix + tag, why;
	if (tag.empty()) {
		label.clear();
	} else if (!isAuthorName(prefix, tag)) {
		why = "no binding label can carry the tag (at most " + std::to_string(kMaxLabelLen - prefix.size()) + " bytes of [A-Za-z0-9_.-])";
	} else if (!taken_.insert(label).second) {
		// A second object under a tag (an input freed and uploaded again under it) is a second
		// object of the program, and a binding record names each object once.
		why = "an earlier " + std::string(kind.noun) + " has the tag";
	}
	if (tag.empty() || !why.empty()) {
		do { // a caller's tag may spell one of the engine's names
			label = prefix + "untagged_" + std::to_string(untagged++);
		} while (!taken_.insert(label).second);
	}
	if (!why.empty()) {
		notes_.push_back(std::string(kind.noun) + " tagged \"" + tag + "\": " + why + "; labelled " + label);
	}
	return label;
}

std::string LabelBook::input(const std::string& tag) {
	return tagged({ "input:", "input" }, untaggedInputs_, tag);
}

std::string LabelBook::output(const std::string& tag) {
	return tagged({ "output:", "output" }, untaggedOutputs_, tag);
}

std::string LabelBook::constant() {
	return "const:op:" + std::to_string(constants_++);
}

std::string LabelBook::scalarInput(size_t n) {
	const std::string name = "scalar_" + std::to_string(n);
	if (!taken_.insert("input:" + name).second) {
		throw std::runtime_error("haze backend: an input is tagged \"" + name + "\", the name scalar input " + std::to_string(n) + " takes; tag that input otherwise");
	}
	return "input:" + name;
}

std::string LabelBook::relinKey() {
	return "key:relin";
}

std::string LabelBook::galoisKey(uint32_t galois) {
	return "key:galois:" + std::to_string(galois);
}

std::string LabelBook::sparseKeyHalf(bool a) {
	return a ? "const:key_sparse_a" : "const:key_sparse_b";
}

void LabelBook::reportEngineNames(std::ostream& out) {
	for (const std::string& note : notes_) {
		out << "haze backend: named by the engine: " << note << "\n";
	}
	notes_.clear();
}

void LabelBook::clear() {
	*this = LabelBook();
}

} // namespace fideslib::hazebk

#endif // FIDESLIB_ENABLE_HAZE
