#include "a2_engine_dsp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

extern "C" {
#include "nam_a2full.h"
#include "nam_a2lite.h"
}

// The x86 SIMD kernels use the same operations in every lane, including
// partial tiles. Only reuse a result where we can track the FP controls too.
#if defined(A2_SIMD_GEOMETRY) && (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC) \
  && !defined(NAM_A2_SIMD_SCALAR) && !defined(__FAST_MATH__) && !defined(_M_FP_FAST)
  #include <xmmintrin.h>
  #define A2_ENGINE_CONSTANT_RUN
#endif

// With prewarm_constant, a prewarm takes about the time of one frame. Without
// it, the base class runs the prewarm samples through process().
#if defined(NAM_A2LITE_HAS_PREWARM_CONSTANT) && defined(NAM_A2FULL_HAS_PREWARM_CONSTANT)
  #define A2_ENGINE_PREWARM_CONSTANT
#endif

namespace nam_a2_engine
{
namespace
{

// The two models have the same API under different names.
struct Lite
{
  using Instance = nam_a2lite_t;
  using Weights = nam_a2lite_weights_t;
  using State = nam_a2lite_state_t;
  static constexpr int kMaxFrames = NAM_A2LITE_MAX_BUFFER_SIZE;
  static constexpr int kPrewarmSamples = NAM_A2LITE_PREWARM_SAMPLES;
  static constexpr auto init = nam_a2lite_init;
  static constexpr auto process = nam_a2lite_process;
  static constexpr auto load_weights = nam_a2lite_load_weights;
#ifdef A2_ENGINE_CONSTANT_RUN
  static constexpr auto instruction_set = nam_a2lite_instruction_set;
#endif
#ifdef A2_ENGINE_PREWARM_CONSTANT
  static constexpr auto prewarm_constant = nam_a2lite_prewarm_constant;
#endif
};

struct Full
{
  using Instance = nam_a2full_t;
  using Weights = nam_a2full_weights_t;
  using State = nam_a2full_state_t;
  static constexpr int kMaxFrames = NAM_A2FULL_MAX_BUFFER_SIZE;
  static constexpr int kPrewarmSamples = NAM_A2FULL_PREWARM_SAMPLES;
  static constexpr auto init = nam_a2full_init;
  static constexpr auto process = nam_a2full_process;
  static constexpr auto load_weights = nam_a2full_load_weights;
#ifdef A2_ENGINE_CONSTANT_RUN
  static constexpr auto instruction_set = nam_a2full_instruction_set;
#endif
#ifdef A2_ENGINE_PREWARM_CONSTANT
  static constexpr auto prewarm_constant = nam_a2full_prewarm_constant;
#endif
};

template <class Engine>
class EngineDSP : public nam::DSP
{
public:
  EngineDSP(const std::vector<float>& weights, const double sampleRate)
  : nam::DSP(1, 1, sampleRate)
  , _weights(std::make_unique<typename Engine::Weights>())
  , _state(std::make_unique<typename Engine::State>())
  , _instance(std::make_unique<typename Engine::Instance>())
  {
    if (Engine::load_weights(_weights.get(), weights.data(), static_cast<int>(weights.size())) != 0)
      throw std::runtime_error("nam_a2_engine: " + std::to_string(weights.size())
                               + " weights is not what this model takes");
    Engine::init(_instance.get(), _weights.get(), _state.get());
  }

  // The host's block, in pieces the engine takes.
  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames) override
  {
#ifdef A2_ENGINE_CONSTANT_RUN
    if (num_frames <= 0 || _reuse(input[0], output[0], num_frames))
      return;
#endif
    for (int done = 0; done < num_frames;)
    {
      const int n = std::min(num_frames - done, Engine::kMaxFrames);
      _process(input[0] + done, output[0] + done, n);
      done += n;
    }
#ifdef A2_ENGINE_CONSTANT_RUN
    if (_constantFrames == Engine::kPrewarmSamples)
      _constantOutput = output[0][num_frames - 1];
#endif
  }

  int GetPrewarmSamples() override { return Engine::kPrewarmSamples; }

#ifdef A2_ENGINE_PREWARM_CONSTANT
  void prewarm() override { prewarm(nullptr); }

  // Virtuals of DSP from NeuralAmpModelerCore 0.6.1; with an earlier core
  // these two are plain members.
  virtual void prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput = nullptr)
  {
#ifdef A2_ENGINE_CONSTANT_RUN
    // Scalar prewarm can round differently from the running kernel.
    _constantFrames = 0;
#endif
    const float input = constantInput == nullptr ? 0.0f : static_cast<float>(constantInput[0]);
    const float output = Engine::prewarm_constant(_instance.get(), input);
    if (constantOutput != nullptr)
      constantOutput[0] = output;
  }

  virtual bool ConstantInputGivesConstantOutput() const { return true; }
#endif

private:
#ifdef A2_ENGINE_CONSTANT_RUN
  // Inspect the host block before writing anything, including in-place.
  // Comparing adjacent samples as bytes distinguishes signed zeros and
  // subnormals even with denormals-are-zero enabled.
  bool _reuse(const NAM_SAMPLE* input, NAM_SAMPLE* output, const int n)
  {
    if (!_vectorKernel || std::memcmp(input, input + 1, (n - 1) * sizeof(*input)) != 0)
    {
      _constantFrames = 0;
      return false;
    }

    // Leave trapping arithmetic alone. Ignore sticky status flags, but
    // start over if rounding, FTZ or DAZ changes.
    const unsigned controls = _mm_getcsr() & ~_MM_EXCEPT_MASK;
    if ((controls & _MM_MASK_MASK) != _MM_MASK_MASK || !std::isfinite(input[0]))
    {
      _constantFrames = 0;
      return false;
    }
    if (_controls != controls || std::memcmp(&_constantInput, input, sizeof(*input)) != 0)
    {
      _constantFrames = 0;
      _constantInput = input[0];
      _controls = controls;
    }
    // After the full lookback, every live history is constant in time.
    // Moving a write position would leave exactly the same samples behind.
    if (_constantFrames == Engine::kPrewarmSamples && std::isfinite(_constantOutput))
    {
      std::fill_n(output, n, _constantOutput);
      return true;
    }
    _constantFrames += std::min(n, Engine::kPrewarmSamples - _constantFrames);
    return false;
  }

  // The C engine can be built with NAM_A2_SIMD_SCALAR independently.
  const bool _vectorKernel = std::strcmp(Engine::instruction_set(), "scalar") != 0;
  int _constantFrames = 0;
  unsigned _controls = 0;
  NAM_SAMPLE _constantInput = 0, _constantOutput = 0;
#endif

  // The engine works in float: in place when NAM_SAMPLE is float, through a
  // copy when it is double.
  void _process(const float* input, float* output, const int n)
  {
    const float* in[1] = {input};
    float* out[1] = {output};
    Engine::process(_instance.get(), in, out, n);
  }

  void _process(const double* input, double* output, const int n)
  {
    float block[Engine::kMaxFrames];
    std::copy_n(input, n, block);
    _process(block, block, n);
    std::copy_n(block, n, output);
  }

  std::unique_ptr<typename Engine::Weights> _weights;
  std::unique_ptr<typename Engine::State> _state;
  std::unique_ptr<typename Engine::Instance> _instance;
};

} // namespace

std::unique_ptr<nam::DSP> create_dsp(const int channels, const std::vector<float>& weights, const double sampleRate)
{
  if (channels == 3)
    return std::make_unique<EngineDSP<Lite>>(weights, sampleRate);
  if (channels == 8)
    return std::make_unique<EngineDSP<Full>>(weights, sampleRate);
  throw std::runtime_error("nam_a2_engine: A2 has 3 or 8 channels, not " + std::to_string(channels));
}

} // namespace nam_a2_engine
