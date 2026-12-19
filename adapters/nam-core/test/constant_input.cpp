// Compare the adapter with uninterrupted SIMD processing, or time the adapter.
#include "a2_engine_dsp.h"
#include "nam_a2full.h"
#include "nam_a2lite.h"
#include "namb_reader.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
  #include <xmmintrin.h>
#endif

namespace
{
using Sample = NAM_SAMPLE;
constexpr int kMax = 4096;

[[noreturn]] void fail(const std::string& reason)
{
  std::fprintf(stderr, "%s\n", reason.c_str());
  std::exit(1);
}

template <typename T>
std::vector<T> read_file(const std::string& path)
{
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const std::streamoff bytes = file.tellg();
  if (bytes <= 0 || bytes % sizeof(T) != 0)
    fail("Cannot read " + path);
  std::vector<T> data(bytes / sizeof(T));
  if (!file.seekg(0).read(reinterpret_cast<char*>(data.data()), bytes))
    fail("Short read from " + path);
  return data;
}

template <class Instance, class Weights, class State, class Load, class Prewarm, class Process>
void check(nam::DSP& dsp, const std::vector<float>& weights, const std::vector<float>& di, int limit,
           void (*init)(Instance*, const Weights*, State*), Load load, Prewarm prewarm, Process process)
{
  auto capture = std::make_unique<Weights>();
  auto state = std::make_unique<State>();
  Instance raw;
  if (load(capture.get(), weights.data(), static_cast<int>(weights.size())) != 0)
    fail("Wrong weight count");
  init(&raw, capture.get(), state.get());

  Sample input[kMax], output[kMax];
  float reference[kMax];
  int frames = 0, calls = 0;
  auto block = [&](int n) {
    for (int i = 0; i < n; ++i)
      reference[i] = static_cast<float>(input[i]);
    for (int i = 0; i < n; i += limit)
    {
      const float* in = reference + i;
      float* out = reference + i;
      process(&raw, &in, &out, std::min(n - i, limit));
    }
    Sample* in = input;
    Sample* out = ++calls % 2 ? input : output;
    dsp.process(&in, &out, n);
    for (int i = 0; i < n; ++i)
    {
      const Sample want = reference[i];
      if (std::memcmp(&out[i], &want, sizeof(Sample)) != 0)
        fail("Mismatch at frame " + std::to_string(frames + i) + " in block " + std::to_string(calls));
    }
    frames += n;
  };
  auto hold = [&](Sample x, int n) {
    std::fill_n(input, n, x);
    block(n);
  };
  auto active = [&] {
    std::copy_n(di.data(), kMax, input);
    block(kMax);
    std::copy_n(di.data() + kMax, kMax, input);
    block(kMax);
  };
  const int warm = dsp.GetPrewarmSamples();
  auto settle = [&](Sample x) {
    for (int left = warm - 1; left > 0; left -= 127)
      hold(x, std::min(left, 127));
    hold(x, 1);
    dsp.process(nullptr, nullptr, 0);
    for (int n : {1, 7, 48, 63, 64, 65, 257, 4096})
      hold(x, n);
  };
  for (Sample x : {0.0f, -0.0f, 0.125f, -0.0625f, 1e-10f, std::numeric_limits<float>::denorm_min()})
  {
    active();
    settle(x);
    std::fill_n(input, kMax, x);
    input[kMax - 1] = 0.25f;
    block(kMax);
    active();
  }

  settle(0);
  settle(-0.0f);
  settle(0.125f);
  dsp.SetPrewarmOnReset(false);
  dsp.Reset(48000, kMax);
  hold(0.125f, 64);
  dsp.SetPrewarmOnReset(true);
  dsp.prewarm();
  prewarm(&raw, 0);
  settle(0.125f);
  Sample dc = -0.25f, result;
  dsp.prewarm(&dc, &result);
  const Sample want = prewarm(&raw, static_cast<float>(dc));
  if (std::memcmp(&result, &want, sizeof(Sample)) != 0)
    fail("Prewarm return value changed");
  settle(0.125f);
  dsp.Reset(48000, kMax);
  prewarm(&raw, 0);
  settle(0.125f);
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
  const unsigned saved = _mm_getcsr();
  _mm_setcsr((saved & ~_MM_ROUND_MASK) | _MM_ROUND_DOWN);
  settle(0.125f);
  _mm_setcsr(saved);
  settle(0.125f);
  _mm_setcsr(saved ^ _MM_FLUSH_ZERO_MASK);
  settle(0.125f);
  _mm_setcsr(saved);
#endif
  hold(std::numeric_limits<Sample>::infinity(), 7);
  hold(std::numeric_limits<Sample>::quiet_NaN(), 1);
  settle(0);
  active();
  std::printf("  %d frames in %d calls, bit-identical\n", frames, calls);
}

void bench(nam::DSP& dsp, const std::vector<float>& di)
{
  using Clock = std::chrono::steady_clock;
  std::vector<Sample> signal(di.begin(), di.end());
  Sample silence[kMax]{}, output[kMax];
  for (int n : {64, 128, 512})
    for (bool active : {true, false})
    {
      // One settled call can be shorter than a clock tick.
      const int batch = active ? 1 : 64;
      const int runs = active ? 4096 : 512;
      std::vector<double> times(runs);
      double sum = 0;
      dsp.Reset(48000, n);
      for (int i = -256 / batch; i < runs; ++i)
      {
        Sample* in = active ? signal.data() + ((i + 256) % (signal.size() / n)) * n : silence;
        Sample* out = output;
        const auto start = Clock::now();
        for (int j = 0; j < batch; ++j)
          dsp.process(&in, &out, n);
        const auto end = Clock::now();
        if (i >= 0)
        {
          times[i] = std::chrono::duration<double, std::nano>(end - start).count() / batch;
          sum += output[n - 1];
        }
      }
      std::sort(times.begin(), times.end());
      std::printf("  %3d %-7s batch %2d  p50 %9.1f ns  p99 %9.1f ns  sum %.9g\n", n, active ? "DI" : "silence",
                  batch, times[runs / 2], times[runs * 99 / 100], sum);
    }
}
} // namespace

int main(int argc, char** argv)
{
  if (argc != 3 || (std::strcmp(argv[1], "check") && std::strcmp(argv[1], "bench")))
    fail("usage: constant_input check|bench path/to/test");
  const bool timing = std::strcmp(argv[1], "bench") == 0;
  const std::string root = argv[2];
  const auto di = read_file<float>(root + "/golden_input.raw");
  if (di.size() < 2 * kMax)
    fail("Short DI");
  std::printf("%s, %zu-bit host\n", nam_a2full_instruction_set(), sizeof(Sample) * 8);
  for (const std::string name : {"deluxe", "5153", "ac10", "ampeg", "dumble", "jc", "jcm"})
  {
    for (bool lite : {true, false})
    {
      const std::string model = name + (lite ? "-a2lite" : "-a2full");
      const auto bytes = read_file<char>(root + "/captures/" + model + ".namb");
      namb_model_t m;
      if (namb_parse(bytes.data(), bytes.size(), &m) != NAMB_OK || namb_verify_crc(bytes.data(), bytes.size()) != NAMB_OK)
        fail("Invalid capture " + model);
      const std::vector<float> weights(m.weights, m.weights + m.weight_count);
      auto dsp = nam_a2_engine::create_dsp(lite ? 3 : 8, weights, m.sample_rate);
      std::printf("%s\n", model.c_str());
      if (timing)
        bench(*dsp, di);
      else if (lite)
        check(*dsp, weights, di, NAM_A2LITE_MAX_BUFFER_SIZE, nam_a2lite_init, nam_a2lite_load_weights,
              nam_a2lite_prewarm_constant, nam_a2lite_process);
      else
        check(*dsp, weights, di, NAM_A2FULL_MAX_BUFFER_SIZE, nam_a2full_init, nam_a2full_load_weights,
              nam_a2full_prewarm_constant, nam_a2full_process);
    }
    if (timing)
      break;
  }
}
