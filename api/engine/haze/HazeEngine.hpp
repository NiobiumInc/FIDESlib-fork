#ifndef API_HAZEENGINE_HPP
#define API_HAZEENGINE_HPP

#ifdef FIDESLIB_ENABLE_HAZE

#include "engine/Engine.hpp"
#include "engine/haze/HazeKeyExtract.hpp"
#include "engine/haze/HazeLabels.hpp"
#include "engine/haze/HazePayload.hpp"
#include "engine/haze/HazeScalarEncode.hpp"

#include <map>

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fideslib {

/// @brief haze (FHETCH) record/replay backend targeting the Niobium accelerator.
///
/// haze is a recorder: compute calls append FHETCH IR and nothing executes until hazeFlush().
/// The engine records ONE program per context: H2D values are the program's
/// inputs, ciphertexts declared via MarkOutput (or implicitly by the first Decrypt of a
/// computed value) are its outputs, and every other computed value is a program-local.
/// The single flush happens at the first readback; tagging only declared outputs keeps
/// readback DMA minimal on real hardware. Any compute after the program has executed (the
/// first readback) is a hard error — flushes are exceptionally expensive in deployment.
///
/// CKKS algorithm logic (level/scale management, keyswitch, bootstrap staging) lives inside
/// this engine: haze's API is polynomial-level (per-residue MRP ops). Ciphertext data is
/// EVALUATION form, natural order, ordinary (non-Montgomery) representation, one hazeMalloc
/// allocation per RNS limb.
/// Not final: a subclass may observe the single flush by overriding recoverHostCiphertext,
/// which is how out-of-tree tooling (a benchmark harness) reads replay timing without this
/// class knowing anything about timing. Keep the protected members below available for that.
class HazeEngine : public Engine {
  public:
	/// @param reducedNoise  See CCParams::SetReducedNoise for the cross-backend contract. The
	///                      hardware data format is not selectable here — recordings are always
	///                      ordinary-form and the replay target applies its own format.
	explicit HazeEngine(bool reducedNoise) : Engine(reducedNoise) {}

	const char* name() const override {
		return "haze (FHETCH)";
	}

	Backend backend() const override {
		return Backend::HAZE;
	}

	// ---- Lifecycle + residency ----
	void loadContext(CryptoContextImpl<DCRTPoly>& ctx, const PublicKey<DCRTPoly>& publicKey) override;
	void loadPlaintext(CryptoContextImpl<DCRTPoly>& ctx, Plaintext& pt) override;
	void loadCiphertext(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct) override;
	void recoverHostCiphertext(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct) override;
	void markOutput(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct) override;

	// ---- Ciphertext backend hooks ----
	std::any cloneCiphertextBackend(CryptoContextImpl<DCRTPoly>& ctx, const CiphertextImpl<DCRTPoly>& src) override;
	size_t ciphertextLevel(CryptoContextImpl<DCRTPoly>& ctx, const CiphertextImpl<DCRTPoly>& ct) override;
	size_t ciphertextNoiseScaleDeg(CryptoContextImpl<DCRTPoly>& ctx, const CiphertextImpl<DCRTPoly>& ct) override;
	double ciphertextScalingFactor(CryptoContextImpl<DCRTPoly>& ctx, const CiphertextImpl<DCRTPoly>& ct) override;
	size_t ciphertextSlots(CryptoContextImpl<DCRTPoly>& ctx, const CiphertextImpl<DCRTPoly>& ct) override;
	/// @brief Component count of the device payload — NOT the host shadow, which is stale for any
	/// recorded value and would report 2 for a degree-2 result. The facade's degree-1 guard reads
	/// this, so without the override the guard would be vacuous on this backend. Never flushes:
	/// the component count of a Recorded payload is known without any readback.
	size_t ciphertextNumElements(CryptoContextImpl<DCRTPoly>& ctx, const CiphertextImpl<DCRTPoly>& ct) override;
	void refreshHostShadow(CryptoContextImpl<DCRTPoly>& ctx, CiphertextImpl<DCRTPoly>& ct) override;
	void setCiphertextSlots(CryptoContextImpl<DCRTPoly>& ctx, CiphertextImpl<DCRTPoly>& ct, size_t slots) override;
	void setCiphertextLevel(CryptoContextImpl<DCRTPoly>& ctx, CiphertextImpl<DCRTPoly>& ct, size_t level) override;

	// ---- Linear operations + scalar multiplication ----
	Ciphertext<DCRTPoly> evalNegate(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct) override;
	void evalNegateInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct) override;
	Ciphertext<DCRTPoly> evalAdd(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2) override;
	void evalAddInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2) override;
	Ciphertext<DCRTPoly> evalAdd(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct, Plaintext& pt) override;
	Ciphertext<DCRTPoly> evalAdd(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct, double scalar) override;
	void evalAddInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct1, Plaintext& pt) override;
	void evalAddInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct1, double scalar) override;
	Ciphertext<DCRTPoly> evalAddMany(CryptoContextImpl<DCRTPoly>& ctx, const std::vector<Ciphertext<DCRTPoly>>& ciphertexts) override;
	void evalAddManyInPlace(CryptoContextImpl<DCRTPoly>& ctx, std::vector<Ciphertext<DCRTPoly>>& ciphertexts) override;
	Ciphertext<DCRTPoly> evalSub(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2) override;
	Ciphertext<DCRTPoly> evalSub(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct, Plaintext& pt) override;
	Ciphertext<DCRTPoly> evalSub(CryptoContextImpl<DCRTPoly>& ctx, Plaintext& pt, const Ciphertext<DCRTPoly>& ct) override;
	Ciphertext<DCRTPoly> evalSub(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct, double scalar) override;
	Ciphertext<DCRTPoly> evalSub(CryptoContextImpl<DCRTPoly>& ctx, double scalar, const Ciphertext<DCRTPoly>& ct) override;
	void evalSubInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2) override;
	void evalSubInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct1, double scalar) override;
	void evalSubInPlace(CryptoContextImpl<DCRTPoly>& ctx, double scalar, Ciphertext<DCRTPoly>& ct1) override;
	Ciphertext<DCRTPoly> evalMult(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct1, double scalar) override;
	void evalMultInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct1, double scalar) override;

	// ---- Multiplication family + rescale ----
	Ciphertext<DCRTPoly> evalMult(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2) override;
	void evalMultInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2) override;
	/// @brief Tensor product only — a 3-component (degree-2) result, no relin key required
	/// (OpenFHE EvalMultNoRelin is EvalMult minus the keyswitch+fold tail).
	Ciphertext<DCRTPoly> evalMultNoRelin(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2) override;
	/// @brief Keyswitch the third component back into (c0, c1). Metadata unchanged; a degree-1
	/// input is OpenFHE's no-op (Clone + resize(2)).
	Ciphertext<DCRTPoly> relinearize(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct) override;
	void relinearizeInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct) override;
	Ciphertext<DCRTPoly> evalMult(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct1, Plaintext& pt) override;
	void evalMultInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct1, Plaintext& pt) override;
	Ciphertext<DCRTPoly> evalSquare(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct) override;
	void evalSquareInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct) override;
	Ciphertext<DCRTPoly> multByMonomial(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ciphertext, uint32_t power) override;
	void multByMonomialInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ciphertext, uint32_t power) override;
	Ciphertext<DCRTPoly> rescale(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ciphertext) override;
	void rescaleInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ciphertext) override;
	Ciphertext<DCRTPoly> compress(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ciphertext, uint32_t towersLeft, size_t noiseScaleDeg) override;

	// ---- Rotation + accumulate ----
	Ciphertext<DCRTPoly> evalRotate(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ciphertext, int32_t index) override;
	void evalRotateInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ciphertext, int32_t index) override;
	/// @brief rotateByAutoIndex with the automorphism 2N-1: the bootstrap's own conjugation, as a public op.
	Ciphertext<DCRTPoly> evalConjugate(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ciphertext) override;
	std::shared_ptr<void> evalFastRotationPrecompute(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct) override;
	Ciphertext<DCRTPoly>
	evalFastRotation(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct, const int32_t index, const uint32_t m, const std::shared_ptr<void>& precomp) override;
	Ciphertext<DCRTPoly>
	evalFastRotationExt(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct, const int32_t index, const std::shared_ptr<void>& digits, bool addFirst) override;
	std::vector<Ciphertext<DCRTPoly>>
	evalFastRotation(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct, const std::vector<int32_t>& indices, const uint32_t m, const std::shared_ptr<void>& precomp) override;
	std::vector<Ciphertext<DCRTPoly>>
	evalFastRotationExt(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct, const std::vector<int32_t>& indices, const std::shared_ptr<void>& digits, bool addFirst) override;
	Ciphertext<DCRTPoly> accumulateSum(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct, int slots, int stride) override;
	void accumulateSumInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct, int slots, int stride) override;
	void accumulateSumInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct, int slots, int stride, int start) override;

	// ---- Chebyshev series ----
	/// @brief Port of OpenFHE's EvalChebyshevSeries (linear/PS split) over the facade.
	/// Degree < 5: linear path (internalEvalChebyPolysLinear + LinearWithPrecomp).
	/// Degree >= 5: Paterson-Stockmeyer path (internalEvalChebyPolysPS + PSWithPrecomp).
	/// Coefficients and (a,b) interval handling ported exactly from
	/// deps/openfhe-src/src/pke/lib/scheme/ckksrns/ckksrns-advancedshe.cpp.
	Ciphertext<DCRTPoly> evalChebyshevSeries(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct, std::vector<double>& coeffs, double a, double b) override;
	void evalChebyshevSeriesInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct, std::vector<double>& coeffs, double a, double b) override;

	// ---- Convolution transform ----
	/// @brief Port of cpuConvolutionTransform (OpenFheEngine.cpp:443-538) over the facade.
	/// kCpuInternalGStep=8, hoisted baby steps, block giant steps, cpuTreeAccumulate.
	void convolutionTransformInPlace(CryptoContextImpl<DCRTPoly>& ctx,
	  Ciphertext<DCRTPoly>& ct,
	  int gStep,
	  int bStep,
	  const std::vector<Plaintext>& pts,
	  const std::vector<int>& indexes,
	  int stride,
	  int rowSize) override;
	/// @brief Masked variant: each giant-step result is folded with two mask rotations before
	/// the intra-block rotation (mask != nullptr path in cpuConvolutionTransform).
	void specialConvolutionTransformInPlace(CryptoContextImpl<DCRTPoly>& ctx,
	  Ciphertext<DCRTPoly>& ct,
	  int gStep,
	  int bStep,
	  const std::vector<Plaintext>& pts,
	  Plaintext& mask,
	  const std::vector<int>& indexes,
	  int stride,
	  int maskRotationStride,
	  int rowSize) override;

	// ---- Bootstrap ----
	/// @brief Replicates the CPU policy verbatim (OpenFheEngine.cpp:400-408), including its
	/// flagged pre-existing arg-slot quirk — the host setup must match the CPU oracle.
	BootstrapSetupPolicy bootstrapSetupPolicy(bool precompute, bool btsfirstboot, int32_t modEvalLevels) const override;
	void evalBootstrapKeyGen(CryptoContextImpl<DCRTPoly>& ctx, const PrivateKey<DCRTPoly>& secretKey, uint32_t slots) override;
	Ciphertext<DCRTPoly>
	evalBootstrap(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ciphertext, uint32_t numIterations, uint32_t precision, bool prescaled) override;
	void evalBootstrapInPlace(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ciphertext, uint32_t numIterations, uint32_t precision, bool prescaled) override;

	// ---- Context backend state ----
	bool isContextLoaded() const override;
	/// @brief No-op: haze records synchronously; hazeDeviceSynchronize is itself a no-op and
	/// the engine's single flush is triggered only by the first readback.
	void synchronize() const override;
	void teardown() override;
	void setDevices(const std::vector<int>& devices) override;
	std::vector<int> devices() const override;

	/// @brief Opt-in for harnesses that never read an uploaded input's host residues: drop them
	/// right after upload instead of retaining them for the run's lifetime. Results are unaffected
	/// -- their shared host shells keep metadata, only elements are cleared.
	void setDropInputHostAfterUpload(bool drop) {
		dropInputHostAfterUpload_ = drop;
	}

	~HazeEngine() override;

  private:
	// ---- one-program execution ----
	/// @brief hazeTagOutput every residue chain of every declared output, then ONE hazeFlush;
	/// mark them Flushed and set executed_. All subsequent reads of declared outputs are pure
	/// shadow D2H: N decrypts, 1 flush, declared up front.
	void materialize();
	/// @brief Op guard: the context runs exactly one program. Any compute after the single
	/// flush (the first readback) is the one-program hard error — there is no fresh-input exception;
	/// multi-step host-in-the-loop work must use a fresh context.
	void requireComputable(hazebk::HazePayload& p, const char* op);

	/// @brief Ensure ct is device-resident (lazy load) and return its payload.
	std::shared_ptr<hazebk::HazePayload> ensureCt(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct);

	/// @brief Guard for the ops that only make sense on a degree-1 ciphertext (rotation,
	/// automorphism, square, Chebyshev, bootstrap, the mult tensor). The facade applies the same
	/// guard, but bootstrap and the internal cores bypass it, so it is enforced here too.
	void requireRelinearized(const hazebk::HazePayload& p, const char* op) const;

	/// @brief Q-base prefix for the first `towers` limbs (the per-op MRP base argument).
	std::vector<uint64_t> qPrefix(size_t towers) const;

	// ---- FIXEDAUTO adjust + scalar-op cores (OpenFHE ckksrns-leveledshe is the oracle) ----

	/// @brief The basis conversion an eval-domain mod-down lifts with. OpenFHE's rescale always
	/// centers (SwitchModulus), while its keyswitch ApproxModDown follows WITH_REDUCED_NOISE.
	enum class ModDownLift { Configured, Centered };

	/// @brief Adjusted read-only view of a ciphertext payload. `towers` may be smaller than
	/// p->towers (OpenFHE LevelReduce is a view truncation here — no IR, no copy), and the
	/// metadata fields are the post-adjust values. `p` is either the operand's own payload
	/// (no adjustment recorded) or a fresh payload produced by recorded compute — a const
	/// operand is never mutated.
	struct Operand {
		std::shared_ptr<hazebk::HazePayload> p;
		size_t towers;
		size_t noiseScaleDeg;
		double scalingFactor;
		size_t slots;
	};
	Operand asOperand(const std::shared_ptr<hazebk::HazePayload>& p) const;
	/// @brief OpenFHE level of a view: |Q| − towers.
	size_t levelOf(const Operand& x) const {
		return qBase_.size() - x.towers;
	}
	/// @brief Borrowed views of the engine's scale-factor caches for HazeScalarEncode.
	hazebk::ScalarEncodeParams scalarParams() const;
	/// @brief Recorded per-residue pass-through copy of the leading `towers` limbs
	/// (epoch.cpp copy_device_to_device) — for result components an op leaves unchanged.
	hazebk::LimbChain passThroughChain(const hazebk::LimbChain& src, size_t towers);
	/// @brief Result component vector of an op that touches c0 only (scalar / plaintext addition):
	/// the computed c0 followed by a passThroughChain of every remaining component of `x`.
	std::vector<hazebk::LimbChain> passThroughTail(hazebk::LimbChain c0, const Operand& x);
	/// @brief Morph a plaintext into the SINGLE-component payload the adjust paths operate on (a
	/// recorded pass-through copy of its chain). One component == "no c1", so the component loops
	/// in the cores naturally skip it.
	std::shared_ptr<hazebk::HazePayload> morphPlaintext(const hazebk::HazePtPayload& pt);

	/// @brief One-level rescale of one chain (OpenFHE ModReduce / the CUDA NTT_RESCALE path):
	/// INTT ONLY the dropped trailing Q prime, then evalModDown lifts + NTTs it into the surviving
	/// limbs' eval domain and applies the centered subtract + q_l^{-1} there. Bit-identical to the
	/// prior INTT-all -> ModDown -> NTT-all chain.
	hazebk::LimbChain rescaleChainOneTower(const hazebk::LimbChain& src, size_t srcTowers);
	/// @brief Eval-domain mod-down shared by rescale and the keyswitch P-drop (OpenFHE
	/// ApproxModDown / CUDA NTT_RESCALE+NTT_MODDOWN). The caller INTTs only the dropped
	/// `rescaleBase` limbs (coeff, in `droppedCoeff`); `targetBase` survivors stay in eval
	/// (`survivorsEval`). Returns, per surviving prime q, (survivorsEval[q] - NTT(lift)[q])
	/// * (prod rescaleBase)^{-1} mod q in eval, lift = the basis conversion `lift` selects
	/// (droppedCoeff -> targetBase). Pointwise sub/scale commute with the NTT, so only the dropped
	/// limbs are INTT'd.
	hazebk::LimbChain evalModDown(const std::vector<const void*>& survivorsEval,
	                              const hazebk::LimbChain& droppedCoeff,
	                              const std::vector<uint64_t>& rescaleBase,
	                              const std::vector<uint64_t>& targetBase,
	                              ModDownLift lift);
	/// @brief OpenFHE EvalMultCoreInPlace analog into a fresh payload: per-limb CRT scalar
	/// multiply, NSD+1, sf ×= ScalingFactorReal[level]. No pre-rescale.
	Operand multScalarCore(const Operand& x, double operand);
	/// @brief OpenFHE ModReduceInternalInPlace (one level) analog into a fresh payload:
	/// rescale both chains, towers−1, NSD−1 (guard ≥1), sf ÷= ModReduceFactor[oldTowers−1].
	Operand rescaleCore(const Operand& x);
	/// @brief Exact EvalNegate into a fresh payload: per-limb scalar q_i − 1; metadata
	/// unchanged (do not copy CUDA's multScalar(-1.0), which bumps NSD). Every component is
	/// negated (OpenFHE loops over all elements).
	Operand negateCore(const Operand& x);
	/// @brief The per-limb q_i − 1 sign flip of ONE chain — negateCore's loop body, shared with
	/// the EvalSub tail rule (unmatched subtrahend components are negated, not copied).
	hazebk::LimbChain negateChain(const hazebk::LimbChain& src, size_t towers);
	/// @brief OpenFHE AdjustLevelsAndDepthInPlace port (all AUTO modes share one
	/// implementation, FIXEDAUTO included; compositeDegree == 1): equalize (level, NSD) of the two views via
	/// recorded compute + view truncation. FIXEDMANUAL: level-align by truncation only.
	void adjustForAddOrSub(Operand& a, Operand& b);
	/// @brief Adjust `x` toward `tgt` (the c1lvl<c2lvl branch body of
	/// AdjustLevelsAndDepthInPlace). Works on 1-component operands too (morphed
	/// plaintexts: empty c1 chains are skipped by the cores). Follows OpenFHE's operation order: the factor
	/// uses the mod-reduce factor of the operand's own top tower and the rescale comes before the level reduction.
	void adjustOperandToward(Operand& x, const Operand& tgt);
	/// @brief GPU Plaintext::adjustPlaintextToCiphertext port: adjust a plaintext operand
	/// (single chain) toward the ciphertext's (level, NSD, scalingFactor). FIXEDAUTO uses
	/// the drop/rescale rules from src/CKKS/Plaintext.cu:195-225; FLEXIBLE modes reuse
	/// adjustOperandToward. Throws when the pt is deeper than the ct (cannot raise).
	void adjustPtToward(Operand& ptOp, const Operand& ct);
	/// @brief FIXEDAUTO multScalar precheck (Ciphertext.cpp:761-775): rescale first when
	/// NSD == 2, then multScalarCore.
	Operand multScalarWithPrecheck(const Operand& x, double scalar, bool asInput = false);
	/// @brief With FIDESLIB_HAZE_SCALAR_INPUTS=1, the double operand of a public ct x double or
	/// ct +- double operation is recorded as a program input instead of an immediate: a constant
	/// polynomial holding the operand's per-limb encoding in every word, multiplied or added
	/// polynomial-wise. The result is bit-identical (a constant multiplies or adds the same
	/// either way), and the program no longer depends on the operand's value, so one recording
	/// serves every operand. The engine's own constants (the refresh's) stay immediates.
	/// Each such input is role "scalar", named "scalar:<n>" in program order, with its kind, value
	/// and per-limb factors in fideslib.input_roles.json.
	///
	/// EXCEPTION, kept on purpose for now: a scalar is an immediate in the instruction stream, and
	/// this mode alone uploads one as a labelled input ("input:scalar_<n>"). It needs to be handled
	/// properly later; do not build on it.
	bool scalarInputs_ = false;
	/// @brief FIDESLIB_HAZE_SCALAR_INPUTS=patch: the same operands stay immediates, one word per
	/// tower, so the program carries no polynomial for them. Every such operation is recorded
	/// (an addition of zero included), so the program does not depend on the operands' values;
	/// under trace-only each immediate is a sentinel, a word derived from the operand's number
	/// and tower that a runtime replaces with the launch's per-limb factor. Listed under
	/// "scalars" in fideslib.input_roles.json ("scalar:<n>", kind, value, factors, sentinels).
	bool scalarPatch_ = false;
	struct ScalarRole {
		std::string tag, kind;
		double value = 0.0;
		size_t towers = 0, noiseScaleDeg = 0;
		std::vector<uint64_t> factors, sentinels;
	};
	std::vector<ScalarRole> scalarRoles_;
	Operand scalarPatchCore(const Operand& x, const std::vector<uint64_t>& factors, bool add, double value);
	/// @brief FIDESLIB_HAZE_TRACE_ONLY=1: record the program and its input roles without its
	/// data. Keys, ciphertexts, tagged plaintexts and scalar inputs are declared, not uploaded
	/// (no words recorded or written); untagged plaintexts (constants computed from the context:
	/// masks, the refresh's tables) keep their words. The flush writes the program and does not
	/// replay it; outputs read back as zero ciphertexts with their recorded level, noise scale
	/// degree, scaling factor and slots, so the next stage can record from them.
	bool traceOnly_ = false;
	/// @brief A chain for `rows`: uploaded, or declared under trace-only.
	hazebk::LimbChain inputChain(const std::vector<std::vector<uint64_t>>& rows, const std::vector<uint64_t>& base, bool declare);
	size_t scalarCount_ = 0;
	Operand scalarInputCore(const Operand& x, const std::vector<uint64_t>& factors, bool add, double value);
	/// @brief c0 ± pt with the FIXEDAUTO rescale-if rule (Ciphertext.cpp:250-252): rescale
	/// the ct when (pt.NSD==1, ct.NSD==2, ptTowers == ctTowers−1); then require level/NSD
	/// agreement with the pt chain trimmed to the ct's towers. c1 passes through (D2D).
	Operand applyPt(const Operand& ct, const hazebk::HazePtPayload& pt, bool subtract);
	/// @brief Encode ±scalar per ElemForEvalAddOrSub (negative: per-limb q_i − e_i flip)
	/// and add it onto c0; metadata unchanged. c1 passes through (D2D).
	Operand addScalarCore(const Operand& x, double scalar);
	/// @brief addScalarCore for the public ct +- double entry points (an input with FIDESLIB_HAZE_SCALAR_INPUTS).
	Operand addScalarPublic(const Operand& x, double scalar);

	/// @brief Materialize a view as a payload: if the view truncates its payload, record
	/// nothing — build the result payload that owns fresh chains is the OPS' job; this
	/// simply packages computed chains + view metadata into a fresh Recorded payload.
	std::shared_ptr<hazebk::HazePayload> finishPayload(std::vector<hazebk::LimbChain> comps, const Operand& meta) const;
	/// @brief Rebind an existing payload's contents to a computed result (facade "InPlace"
	/// semantics: fresh chains per op result; the old chains are freed). The component
	/// count comes from `comps`, so an in-place Relinearize legitimately shrinks 3 -> 2.
	void rebindPayload(hazebk::HazePayload& dst, std::vector<hazebk::LimbChain> comps, const Operand& meta) const;
	/// @brief Ensure the plaintext is device-resident and return its payload.
	std::shared_ptr<hazebk::HazePtPayload> ensurePt(CryptoContextImpl<DCRTPoly>& ctx, Plaintext& pt);

	// ---- Hybrid keyswitch (ops.cpp hybrid_keyswitch is the verified reference) ----

	/// @brief A HYBRID keyswitch key: host limbs + the lazily-uploaded device chains
	/// (full Q∥P rows per digit; Uploaded state, never tagged, reused across epochs).
	struct KsKey {
		/// @brief The key's identity among the context's keys: "relin" or "auto:<automorphism index>".
		std::string id;
		/// @brief The key's binding label (LabelBook::relinKey or galoisKey).
		std::string label;
		hazebk::HybridKeyswitchLimbs host;
		std::vector<hazebk::LimbChain> aDigits; // [digit] -> |Q|+|P| rows
		std::vector<hazebk::LimbChain> bDigits;
		bool uploaded = false;
	};
	/// @brief H2D-upload the key's full Q∥P rows once (per-call trimming is pointer
	/// selection, not re-upload).
	void ensureKeyUploaded(KsKey& key);

	struct KsContribution {
		hazebk::LimbChain b;
		hazebk::LimbChain a;
	};

	/// @brief Hoisting handle (#19): the input-only prefix of hybridKeyswitch — the per-digit
	/// ModUp+NTT decomposition of one degree-1 component (c1), in EVAL form over Q∥P. This is the
	/// shared "ModUp once" of CUDA's rotate_hoisted (Ciphertext.cpp:965 c1.modupInto): it depends
	/// ONLY on (c1, towers), NOT on any key, so it is computed once and reused across every rotation
	/// index / key row (the per-key dot product is the cheap part). digitsEval holds numDigits
	/// blocks of qpTowers limbs; the metadata mirrors the values hybridKeyswitch would recompute.
	struct HoistedDigits {
		hazebk::LimbChain digitsEval; // [numDigits * qpTowers] EVAL-form digits over Q∥P
		size_t towers	= 0;		  // Q-prefix length the decomposition was built at
		size_t numDigits = 0;
		size_t qpTowers = 0;		  // towers + |P| (the Q∥P row count per digit)
		std::vector<uint64_t> qpBase; // Q-prefix ∥ P moduli (the per-op MRP base for step 3)
	};
	/// @brief #19 step 1-2: factor the key-independent ModUp/per-digit-NTT prefix of
	/// hybridKeyswitch out of the per-key work. `numPartQ` is the key's digit count (alpha
	/// partition is keyed off it); the result is the reusable HoistedDigits handle.
	HoistedDigits hoistedKeyswitchPrefix(const hazebk::LimbChain& src, size_t towers, size_t numPartQ);
	/// @brief #19 step 3: per-key dot product of a precomputed HoistedDigits handle against
	/// `key`, then (ext=false) ModDown(drop P)+NTT to base-Q, or (ext=true, #10) KEEP the
	/// extended Q∥P basis and SKIP the ModDown (CUDA rotate_hoisted ext=true,
	/// Ciphertext.cpp:994-998). The returned KsContribution chains are at `digits.towers` Q
	/// primes (ext=false) or `digits.qpTowers` Q∥P rows in EVAL form (ext=true).
	KsContribution hybridKeyswitchFromDigits(const HoistedDigits& digits, KsKey& key, bool ext = false);
	/// @brief Hybrid keyswitch of `src` (degree-1 component, EVAL form, first `towers` Q
	/// primes) against `key` — same math for relin (ct×ct) and automorphism (rotation)
	/// keys. Returns the (b, a) contribution in EVAL form at `towers` Q primes. Now a thin
	/// composition of hoistedKeyswitchPrefix + hybridKeyswitchFromDigits (so relin and
	/// non-hoisted rotation callers stay byte-identical).
	KsContribution hybridKeyswitch(const hazebk::LimbChain& src, size_t towers, KsKey& key);

	/// @brief OpenFHE AdjustLevelsAndDepthToOneInPlace: adjustForAddOrSub, then rescale both
	/// to NSD 1 when needed, so both enter the tensor product at depth 1.
	void adjustForMult(Operand& a, Operand& b);
	/// @brief OpenFHE EvalMultNoRelin: adjustForMult then the tensor product
	/// (d0 = a0·b0, d1 = a0·b1 + a1·b0, d2 = a1·b1) into a 3-component payload, NSD = a+b,
	/// sf = a·b, slots = max. No relin key is needed here — that is relinearizeCore's business.
	Operand multNoRelinCore(Operand a, Operand b, const char* op);
	/// @brief OpenFHE RelinearizeInPlace: keyswitch the third component against the relin key and
	/// fold it into (c0, c1); ALL metadata is unchanged. A degree-1 input is returned as-is (the
	/// OpenFHE no-op); more than 3 components throws, since only one relin key exists.
	Operand relinearizeCore(const Operand& x);
	/// @brief OpenFHE EvalAdd/EvalSubCoreInPlace: elementwise over the common components, with the
	/// larger operand's tail copied (add) or negated when it comes from the subtrahend (sub).
	/// Result component count = max(a, b).
	Operand addSubCore(Operand a, Operand b, bool subtract);
	/// @brief OpenFHE EvalPartialSumInPlace (the radix fold behind AccumulateSum), in the extended basis: per level
	/// one digit decomposition of the current c1, the rotations' key switches kept in Q∥P with the accumulated c0·P
	/// folded in before each automorphism, c0 settled by ONE mod-down at the end and c1 once per level. The
	/// association and the mod-down placement are bit-significant (the plain rotate-and-add fold gives the same
	/// numbers, not the same ciphertext).
	Operand partialSumCore(CryptoContextImpl<DCRTPoly>& ctx, const Operand& x, int stride, int size, int startFactor);
	/// @brief Rotation (ops.cpp rotate): hybridKeyswitch(c1) against the step's
	/// automorphism key, c0' = c0 + ks.b / c1' = ks.a, then AutomorphMrp BOTH (keyswitch
	/// first, automorphism last — OpenFHE EvalAtIndex order). Metadata unchanged. Steps
	/// without a pre-extracted key fall back to FindAutomorphismIndex + the lazy auto-key
	/// cache (bootstrap rotations).
	Operand rotateCore(CryptoContextImpl<DCRTPoly>& ctx, const Operand& x, int32_t step);
	/// @brief Resolve the slots-aware rotation key + automorphism index for `step` (the
	/// normalyzeIndex + rotKeyIndex_ alternate-key search from rotateCore, #7). Returns the
	/// RotKey* and its autoIndex when a pre-extracted key matches (fast-rotation path); returns
	/// nullptr when the step has no registered key (fast rotation has no host fallback — that is
	/// the plain-rotate path's job).
	struct RotKeyResolved {
		KsKey* key		   = nullptr;
		uint32_t autoIndex = 0;
	};
	RotKeyResolved resolveRotationKey(int32_t step, size_t slots);
	/// @brief Fast rotation of `x` reusing a precomputed HoistedDigits handle (#19): per index
	/// it does ONLY the cheap per-key step (hybridKeyswitchFromDigits) + the same c0+ks.b /
	/// AutomorphMrp assembly as rotateCore, so the result is byte-identical to evalRotate(x,step)
	/// while the expensive ModUp/NTT decomposition is shared across indexes. Requires a
	/// pre-extracted key for `step` (resolveRotationKey); throws if absent.
	Operand fastRotateFromDigits(CryptoContextImpl<DCRTPoly>& ctx, const Operand& x, int32_t step, const HoistedDigits& digits);
	/// @brief ct×pt with the multPt adjust rules (Ciphertext.cpp:356-421): full polynomial
	/// MulMrp of both components against the pt chain (never the slot-constant shortcut).
	Operand multPtCore(const Operand& ct, const hazebk::HazePtPayload& pt);

	// ---- keys ----
	KsKey relinKey_;
	bool haveRelinKey_ = false;
	struct RotKey {
		uint32_t autoIndex = 0;
		KsKey key;
	};
	std::map<int32_t, RotKey> rotKeys_; // slot step -> key
	/// @brief CUDA-style normalized rotation index ((step mod N/2), made positive) -> the slot
	/// step in rotKeys_. Built from rotKeys_; used by the slots-aware GetRotationKey port (#7,
	/// incl. the alternate slot-compatible key search) so rotateCore can pick CUDA's actual_index.
	std::map<int32_t, int32_t> rotKeyIndex_;
	/// @brief Automorphism index -> the slot step in rotKeys_ whose key it is. autoKeyFor looks
	/// here first, so one Galois element has one KsKey (one upload, one binding label) whether
	/// it is reached by step (rotateCore) or by index (accumulate, bootstrap).
	std::map<uint32_t, int32_t> rotKeyByAuto_;
	/// @brief Lazily-extracted automorphism keys by raw automorphism index (bootstrap
	/// rotations, conjugation 2N−1, and any rotation step not in rotKeys_). Never holds an
	/// index that rotKeyByAuto_ has.
	std::map<uint32_t, KsKey> autoKeys_;
	/// @brief The key that takes a SPARSE_ENCAPSULATED secret to its sparse key (automorphism index 2N-4):
	/// two primes, one digit, extracted at first use and uploaded once.
	struct SparseSwitchKey {
		hazebk::SparseSwitchKeyLimbs host;
		hazebk::LimbChain a; // rows over {q0, p0}
		hazebk::LimbChain b;
		bool uploaded = false;
	};
	std::optional<SparseSwitchKey> sparseKey_;
	SparseSwitchKey& sparseKeyFor(CryptoContextImpl<DCRTPoly>& ctx);
	/// @brief OpenFHE KeySwitchSparse: switch the first prime of a degree-1 ciphertext from the dense secret to the
	/// sparse one. c1 mod q0 is extended to q0*p0 (centered), multiplied by the 2N-4 key and divided by p0 back to q0;
	/// the result has one tower, the metadata of the input otherwise.
	Operand keySwitchSparseCore(CryptoContextImpl<DCRTPoly>& ctx, const Operand& x);
	/// @brief OpenFHE KeySwitchInPlace against the key registered under `autoIndex`: the hybrid keyswitch of c1, folded
	/// into (c0, c1), with no automorphism (the 2N-2 key of a SPARSE_ENCAPSULATED bootstrap, back to the dense secret).
	Operand keySwitchByAutoIndex(CryptoContextImpl<DCRTPoly>& ctx, const Operand& x, uint32_t autoIndex);
	/// @brief The modulus raise of a bootstrap: modRaiseCore, and for a SPARSE_ENCAPSULATED secret the switch to the
	/// sparse key before it and back to the dense key after it (OpenFHE EvalBootstrap).
	Operand raiseModulusCore(CryptoContextImpl<DCRTPoly>& ctx, const Operand& x, size_t targetTowers);
	std::string keyTag_;
	/// @brief Resolve (extract + cache) the automorphism key for autoIndex from the host
	/// context's key map.
	KsKey& autoKeyFor(CryptoContextImpl<DCRTPoly>& ctx, uint32_t autoIndex);
	/// @brief Keyswitch+automorph by raw automorphism index (rotateCore generalization;
	/// conjugation = autoIndex 2N−1).
	Operand rotateByAutoIndex(CryptoContextImpl<DCRTPoly>& ctx, const Operand& x, uint32_t autoIndex);

	// ---- bootstrap precomputation (extracted at loadContext per slots_bootstrap) ----
	struct BootPrecom {
		uint32_t slots = 0;
		bool isLT	   = false; // levelBudget {1,1}: one linear transform per direction
		// OpenFHE precom->BTSlotsEncoding (ckksrns-fhe.cpp:125), forwarded from btsfirstboot (default false).
		// bootstrapStaged runs the ModRaise-first circuit when false and the StC-first circuit when true, as CUDA's
		// Bootstrap() does.
		bool btSlotsEncoding = false;

		// OpenFHE precom->StCFirstSavesLevel (PR #1374), engaged exactly when the set saves a level: SlotsToCoeffs ends on the raising
		// tower with 2^-foldedCorrection in its matrix, so the input sits one level higher, two under FLEXIBLEAUTOEXT, and the raise does no adjust.
		// foldedCorrection is snapshotted at LoadContext and re-checked per bootstrap, which also reads the applied exponent, while stcSF
		// and targetSF depend only on the crypto parameters.
		struct SavedLevel {
			uint32_t foldedCorrection;
			double stcSF;
			double targetSF;
		};

		std::optional<SavedLevel> savedLevel;
		uint32_t bStep = 0;		// m_dim1 / m_paramsEnc.g; 0 -> ceil(sqrt(slots))
		uint32_t correctionFactor = 0;
		std::vector<Plaintext> u0hatTPre; // CoeffsToSlots linear-transform plaintexts (isLT)
		std::vector<Plaintext> u0Pre;	  // SlotsToCoeffs linear-transform plaintexts (isLT)

		// Multi-stage FFT precom (levelBudget != {1,1}, !isLT). Per-stage plaintext vectors
		// (m_U0hatTPreFFT / m_U0PreFFT) plus the BSGS params (m_paramsEnc / m_paramsDec). The
		// driver runs each stage through extBsgsStage. decode (StC) uses Dec.
		struct FFTParams {
			uint32_t lvlb = 0, layersCollapse = 0, remCollapse = 0;
			uint32_t numRotations = 0, b = 0, g = 0;
			uint32_t numRotationsRem = 0, bRem = 0, gRem = 0;
		};
		FFTParams paramsEnc, paramsDec;
		std::vector<std::vector<Plaintext>> u0hatTPreFFT; // CtS per-stage plaintexts (!isLT)
		std::vector<std::vector<Plaintext>> u0PreFFT;	  // StC per-stage plaintexts (!isLT)
		std::vector<double> coefficients; // Chebyshev table for the key distribution
		double k		 = 0.0;
		uint32_t numIter = 0; // double-angle iterations
	};
	std::unordered_map<uint32_t, BootPrecom> boot_;
	uint64_t plaintextModulus_ = 0;
	/// @brief Hybrid-keyswitch digit count (cryptoParams->GetNumPartQ()), a context constant
	/// shared by every relin/rotation key. Captured at loadContext so the hoisting prefix (#19)
	/// can build the shared digit decomposition without a specific key in hand.
	size_t numPartQ_ = 0;

	/// @brief Host-only extraction of the OpenFHE bootstrap precomputation for `slots`
	/// (m_bootPrecomMap fields + Chebyshev config; ExtractBootPrecom).
	void extractBootPrecom(CryptoContextImpl<DCRTPoly>& ctx, uint32_t slots);

	// ---- bootstrap cores (HazeBootstrap.cpp) ----
	/// @brief ModRaise: from the level-0 limb, INTT@{q0} → hazeBasisConvertCentered({q0}→Q) →
	/// NTT@Q on both components; towers = |Q|, NSD/sf unchanged (OpenFHE raise semantics).
	Operand modRaiseCore(const Operand& x, size_t targetTowers);
	/// @brief Integer scalar multiply (OpenFHE MultByIntegerInPlace): scalar mod q_i per
	/// limb, metadata unchanged.
	Operand multIntCore(const Operand& x, uint64_t scalar);
	/// @brief OpenFHE MultByMonomialInPlace: a pointwise multiply of every component by X^power in
	/// evaluation form. Metadata is unchanged.
	Operand multByMonomialCore(CryptoContextImpl<DCRTPoly>& ctx, const Operand& x, uint32_t power);
	/// @brief X^r over the whole Q chain in evaluation form, built on the host and uploaded once per
	/// r; a ciphertext with fewer towers multiplies by its prefix.
	const hazebk::LimbChain& monomialChain(CryptoContextImpl<DCRTPoly>& ctx, uint32_t r);
	std::map<uint32_t, hazebk::LimbChain> monomials_;
	/// @brief BSGS linear transform with precomputed plaintexts (OpenFHE EvalLinearTransform), one extBsgsStage.
	Ciphertext<DCRTPoly> linearTransform(CryptoContextImpl<DCRTPoly>& ctx, const std::vector<Plaintext>& a, const Ciphertext<DCRTPoly>& ct, uint32_t bStep);
	/// @brief Shared staged bootstrap dispatcher. Selects the ModRaise-first circuit when bp.btSlotsEncoding is
	/// false and the StC-first circuit (EvalBootstrapStCFirst port) when true.
	Ciphertext<DCRTPoly> bootstrapStaged(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ciphertext);
	/// @brief ModRaise-first (normal) bootstrap — OpenFHE EvalBootstrap, mirrored by CUDA's Bootstrap()
	/// (Bootstrap.cu:169). Selected for btSlotsEncoding=false.
	Ciphertext<DCRTPoly> bootstrapModRaiseFirst(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ciphertext);
	/// @brief StC-first (slim) bootstrap — OpenFHE EvalBootstrapStCFirst port, mirrored by CUDA's BootstrapStCFirst.
	/// Selected for btSlotsEncoding=true, on every packing, level budget and scaling technique.
	Ciphertext<DCRTPoly> bootstrapStCFirst(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ciphertext);
	/// @brief Multi-stage FFT CoeffsToSlots / SlotsToCoeffs driver (levelBudget != {1,1}),
	/// iterating the per-stage LTstep vectors (CoeffsToSlots.cu:75-151). decode=false → CtS.
	Ciphertext<DCRTPoly> evalCoeffsToSlotsFFT(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct, uint32_t slots, bool decode);

	// ---- Extended-basis (Q∥P) BSGS for the bootstrap linear transforms ----
	/// @brief P mod q_i for the first `towers` Q primes (OpenFHE cryptoParams->GetPModq();
	/// the KeySwitchExt / addFirst raise factor).
	std::vector<uint64_t> pModqPrefix(size_t towers) const;
	/// @brief OpenFHE KeySwitchDown of ONE extended component (keyswitch-hybrid.cpp:246):
	/// `ext` holds `towers` Q rows followed by |P| special rows, EVAL form; INTT only the |P|
	/// tail rows and evalModDown them into the Q survivors — the identical mod-down math (and
	/// centered-FBC shape) as hybridKeyswitchFromDigits' ext=false tail, factored for reuse.
	hazebk::LimbChain extModDownChain(const hazebk::LimbChain& ext, size_t towers);
	/// @brief ONE extended-basis BSGS linear-transform stage, the OpenFHE
	/// EvalCoeffsToSlots / EvalSlotsToCoeffs / EvalLinearTransform hoisted Horner inner loop
	/// (ckksrns-fhe.cpp:1918-2186): baby-step rotations via EvalFastRotationExt (per-key dot
	/// product only, NO per-baby ModDown), plaintext multiply + accumulation in Q∥P, and a
	/// SINGLE constant giant stride applied to the accumulator between blocks
	/// (EvalHornerGiantRotate: ModDown and ModUp of the a part, ext keyswitch, the extended b
	/// part folded in unrounded, automorph both), plus one final KeySwitchDown. rotIn has g entries
	/// (rotIn[0] = 0 = identity); numBlocks = b giant blocks are consumed from the TOP
	/// (i = b-1) downward; term k = g*i + j is included iff k < pts.size(), and the top
	/// block additionally skips k == numRotSkip (OpenFHE's (Gtop+j) != numRotations guard).
	/// giantStride 0 disables the accumulator rotation. deltaStride != 0 folds one more extended-basis
	/// rotation by that stride into the accumulator after the last block, before the final KeySwitchDown
	/// (the CtS/StC delta); 0 = none. Throws std::runtime_error when a precondition fails (input not at
	/// depth 1 and degree 1, or plaintexts not extended-encoded at the input's level): a plain-rotation
	/// stage is not oracle-exact, so there is no fallback.
	Operand extBsgsStage(CryptoContextImpl<DCRTPoly>& ctx,
	  const Operand& x,
	  const std::vector<Plaintext>& pts,
	  const std::vector<int32_t>& rotIn,
	  int32_t giantStride,
	  uint32_t numBlocks,
	  uint32_t numRotSkip,
	  int32_t deltaStride);

	// ---- Chebyshev series ----

	/// @brief OpenFHE's EvalChebyshevSeries (AdvancedSHECKKSRNS), transcribed operation for operation over the
	/// facade: the linear evaluation for degree < 5, otherwise Paterson-Stockmeyer (internalEvalChebyPolysPS,
	/// InnerEvalChebyshevPS, EvalPartialLinearWSum). The result is the same ciphertext as OpenFHE's, which the
	/// CUDA-style port above is not (it differs in the primes it divides by and in the order of its additions).
	Ciphertext<DCRTPoly> openFheChebyshevSeries(CryptoContextImpl<DCRTPoly>& ctx,
	  const Ciphertext<DCRTPoly>& ct,
	  const std::vector<double>& coeffs,
	  double a, double b);
	/// @brief FIXEDMANUAL-only level drop on a live Ciphertext (CUDA dropToLevel / OpenFHE
	/// LevelReduceInPlace analog): pure tower-count truncation, no IR emitted, no new limb
	/// chains computed. No-op if ct is already at or below targetTowers.
	void dropCiphertextToTowers(CryptoContextImpl<DCRTPoly>& ctx, Ciphertext<DCRTPoly>& ct, size_t targetTowers);
	/// @brief Current tower count of a live Ciphertext, per Haze's device-side payload.
	size_t towersOf(CryptoContextImpl<DCRTPoly>& ctx, const Ciphertext<DCRTPoly>& ct);

	/// @brief See setDropInputHostAfterUpload.
	bool dropInputHostAfterUpload_ = false;

	// ---- context state ----
	bool loaded_	  = false;
	uint64_t ringDim_ = 0;
	size_t polyBytes_ = 0;
	std::vector<uint64_t> qBase_; // Q moduli, tower order (haze table order: Q then P)
	std::vector<uint64_t> pBase_; // P moduli
	int scalingTech_ = 0;		  // lbcrypto::ScalingTechnique (int keeps openfhe out of this header)
	// Per-level scale-factor caches in OpenFHE level orientation (do NOT copy
	// FIDESlib's flipped [L-i] indexing). modReduceFactor_ is tower-indexed
	// GetModReduceFactor(i) (approxSF for FIXED modes, double(q_i) for FLEXIBLE).
	std::vector<double> sfReal_, sfRealBig_, modReduceFactor_;
	/// @brief Outputs declared via markOutput (weak: a dropped ciphertext is not an output).
	std::vector<std::weak_ptr<hazebk::HazePayload>> outputs_;
	/// @brief The caller's tag of each declared output, when it was declared (outputs_ order).
	std::vector<std::string> outputTags_;
  protected:
	// Visible to subclasses so one can tell whether a readback is the flush and where that
	// flush wrote. Nothing else about the program state is exposed.

	/// @brief The in-flight program has executed (its single flush happened).
	bool executed_ = false;
	/// @brief Program directory of this context (cleaned up at teardown unless kept).
	std::string programDir_;

	/// @brief What each uploaded input of the program is, written next to the program at its
	/// flush (fideslib.input_roles.json) so that a runtime can bind the inputs of a recorded
	/// program again: role "key" (id, digit, component a or b), "ciphertext" (component, the
	/// caller's tag) or "plaintext" (the caller's tag; an untagged one is a constant of the
	/// program), with the encoding of the value.
	struct InputRole {
		std::string name, role, id, tag;
		size_t component = 0, digit = 0, towers = 0, noiseScaleDeg = 0, slots = 0;
		double scalingFactor = 0.0;
		bool extended = false;
		bool declared = false; // recorded without words (trace-only)
		// role "scalar": "mul" or "add", the operand, its per-limb encoding
		std::string kind;
		double value = 0.0;
		std::vector<uint64_t> factors;
	};
	std::vector<InputRole> inputRoles_;
	/// @brief What each output of the program is, written beside the inputs' roles: its name
	/// in the outputs index, the ciphertext component and the caller's tag (e.g. the file the
	/// value is saved to), so that a runtime can feed it to the next program that reads it.
	struct OutputRole {
		std::string name, tag;
		size_t component = 0, towers = 0;
	};
	std::vector<OutputRole> outputRoles_;
	/// @brief Record the role of the input `chain` was just uploaded as (its haze input name), and
	/// name it to haze as big polynomial `bigPoly` of the object `label` now, while the address
	/// still names the upload: haze keeps the label once the upload is freed, which can happen
	/// before the flush.
	void noteInput(const hazebk::LimbChain& chain, InputRole role, const std::string& label, uint32_t bigPoly);
	/// @brief The binding labels of the program: each upload site and each output asks it for
	/// its object's name.
	hazebk::LabelBook labels_;
	/// @brief Write fideslib.input_roles.json; with FIDESLIB_HAZE_OMIT_INPUTS (a comma list of
	/// roles, e.g. "key"), empty the recorded words of those inputs and mark them omitted: the
	/// runtime supplies them (keys it holds resident), and the program keeps only their slots.
	void writeInputRoles();

  private:
	/// @brief haze configuration is process-global: one loaded haze context per process.
	static inline std::atomic<int> liveEngines_{ 0 };
};

} // namespace fideslib

#endif // FIDESLIB_ENABLE_HAZE
#endif // API_HAZEENGINE_HPP
