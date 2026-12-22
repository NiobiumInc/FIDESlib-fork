#ifndef API_HAZELABELS_HPP
#define API_HAZELABELS_HPP

#ifdef FIDESLIB_ENABLE_HAZE

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <set>
#include <string>
#include <vector>

namespace fideslib::hazebk {

/// @brief The big polynomial that half `a` (or b) of a switching key's digit `digit` is in the
/// key's object, by the binding record's object layout: digit j has its b at 2j and its a at
/// 2j + 1. (A ciphertext's component c is big polynomial c, and a plaintext is big polynomial 0.)
inline uint32_t keyBigPoly(size_t digit, bool a) {
	return static_cast<uint32_t>(2 * digit + (a ? 1 : 0));
}

/// @brief The binding labels of one program: one name for each object that enters the recording
/// (an input, a constant, a key) and for each output, and no two objects under one label. The
/// caller says which big polynomial of the object each upload is (hazeLabelInput, hazeLabelOutput).
///
/// A caller's tag is the name where a label can carry it and no earlier object of the kind took
/// it; otherwise the engine makes a name up, so no caller has to tag anything. A name means
/// nothing beyond its kind prefix: nothing reads a label back.
class LabelBook {
  public:
	/// @brief A ciphertext or tagged plaintext input the caller tagged `tag`: "input:<tag>", or
	/// "input:untagged_<n>".
	std::string input(const std::string& tag);
	/// @brief The same for an output: "output:<tag>", or "output:untagged_<n>".
	std::string output(const std::string& tag);
	/// @brief A constant of the program: "const:op:<n>", numbered from 0.
	std::string constant();
	/// @brief The `n`-th scalar operand uploaded as an input: "input:scalar_<n>", the number its
	/// role has. Throws when an input's tag took that name.
	///
	/// EXCEPTION, kept on purpose for now (FIDESLIB_HAZE_SCALAR_INPUTS): a scalar is an immediate
	/// in the instruction stream, not an input. It needs to be handled properly later; do not
	/// build on it.
	std::string scalarInput(size_t n);

	/// @brief The relinearization key: "key:relin".
	static std::string relinKey();
	/// @brief The automorphism key of Galois element `galois`: "key:galois:<galois>".
	static std::string galoisKey(uint32_t galois);
	/// @brief Half `a` (or b) of the sparse-secret switching key, one big polynomial each:
	/// "const:key_sparse_a", "const:key_sparse_b".
	///
	/// KNOWN EXCEPTION: a key is supplied from outside and must not be among a program's
	/// constants. It is labelled as a constant only because a key label can today name just a
	/// relinearization or a Galois key, and it must become a key label as soon as the label
	/// grammar allows one.
	static std::string sparseKeyHalf(bool a);

	/// @brief Write one line to `out` for each tag the engine replaced (a tag no label can carry,
	/// or one an earlier object took) with why and the label given instead, then forget them. An
	/// object without a tag is the ordinary case and is not listed.
	void reportEngineNames(std::ostream& out);
	/// @brief Forget everything: the next label is the first of a new program.
	void clear();

  private:
	struct Kind;
	std::string tagged(const Kind& kind, size_t& untagged, const std::string& tag);

	std::set<std::string> taken_; // every input's and output's label
	size_t untaggedInputs_ = 0, untaggedOutputs_ = 0, constants_ = 0;
	std::vector<std::string> notes_;
};

} // namespace fideslib::hazebk

#endif // FIDESLIB_ENABLE_HAZE

#endif // API_HAZELABELS_HPP
