#ifndef API_HAZEINPUTSCOPE_HPP
#define API_HAZEINPUTSCOPE_HPP

#ifdef FIDESLIB_ENABLE_HAZE

#include <haze/haze.h>
#include <haze/haze_types.h>

#include <stdexcept>
#include <string>

namespace fideslib::hazebk {

/// @brief While one lives, the inputs the engine uploads are recorded fixed (hazeSetInputScope
/// FIXED): the same bytes in every serve of the written program, so a replay may keep them on
/// the device. For the engine's own deployment state only -- keyswitch keys and the bootstrap's
/// precomputed plaintexts -- never for a plaintext the caller passes to EvalAdd/EvalMult, whose
/// scope only the caller knows. It puts back the scope it found (hazeGetInputScope), so a window
/// the caller opened around the engine stays open after it.
class FixedInputWindow {
  public:
	FixedInputWindow() {
		check(hazeGetInputScope(&saved_), "hazeGetInputScope");
		check(hazeSetInputScope(HAZE_INPUT_SCOPE_FIXED), "hazeSetInputScope");
	}
	~FixedInputWindow() {
		// A scope hazeGetInputScope returned is always accepted.
		(void)hazeSetInputScope(saved_);
	}
	FixedInputWindow(const FixedInputWindow&) = delete;
	FixedInputWindow& operator=(const FixedInputWindow&) = delete;
	FixedInputWindow(FixedInputWindow&&) = delete;
	FixedInputWindow& operator=(FixedInputWindow&&) = delete;

  private:
	static void check(hazeError_t err, const char* what) {
		if (err != HAZE_SUCCESS) {
			throw std::runtime_error(std::string("haze backend: ") + what + " failed: " + hazeGetErrorString(err));
		}
	}

	hazeInputScope saved_ = HAZE_INPUT_SCOPE_PER_REQUEST;
};

} // namespace fideslib::hazebk

#endif // FIDESLIB_ENABLE_HAZE

#endif // API_HAZEINPUTSCOPE_HPP
