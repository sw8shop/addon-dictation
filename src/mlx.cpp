// Whisper large-v3 or its turbo on MLX: it hears a window of at most 30 seconds, and gives the scores of the next piece.
// The weights are those of mlx-community, with the names that OpenAI's own code gives them.

#include <mlx/mlx.h>

#include <cmath>
#include <cstdio>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mx = mlx::core;
using mx::array;

namespace {

constexpr int WINDOW = 480000, FRAMES = 3000, FFT = 400, HOP = 160, MELS = 128, RATE = 16000;
constexpr int STATE = 1280, HEADS = 20, SOUND_LAYERS = 32;

/// The filters of librosa with Slaney's scale, which Whisper was trained on.
array mel_filters() {
  auto hz = [](double mel) { return mel < 15 ? mel * 200 / 3 : 1000 * std::exp((mel - 15) * std::log(6.4) / 27); };
  const double top = 15 + std::log(8.0) * 27 / std::log(6.4);
  constexpr int bins = FFT / 2 + 1;
  std::vector<float> filters(bins * MELS);
  for (int m = 0; m < MELS; m++) {
    const double low = hz(top * m / (MELS + 1)), mid = hz(top * (m + 1) / (MELS + 1)), high = hz(top * (m + 2) / (MELS + 1));
    for (int b = 0; b < bins; b++) {
      const double f = double(b) * RATE / FFT;
      const double height = std::min((f - low) / (mid - low), (high - f) / (high - mid));
      filters[b * MELS + m] = float(std::max(0.0, height) * 2 / (high - low));
    }
  }
  return array(filters.data(), {bins, MELS}, mx::float32);
}

struct Cache {
  std::optional<array> k, v, sound_k, sound_v;
};

struct Whisper {
  std::unordered_map<std::string, array> weights;
  int bits;
  /// 32, and 4 in turbo.
  int text_layers = 0;
  array filters = mel_filters();
  array places = array(0);
  array sound = array(0);
  std::vector<Cache> cache;

  explicit Whisper(const char* path) : weights(mx::load_safetensors(path).first) {
    // MLX would keep as much again as the model for its next buffers, and that makes nothing faster.
    mx::set_cache_limit(64 << 20);
    // A row of the quantized table holds STATE numbers in words of 32 bits.
    bits = weights.at("decoder.token_embedding.weight").shape(1) * 32 / STATE;
    while (weights.contains("decoder.blocks." + std::to_string(text_layers) + ".attn_ln.weight")) text_layers++;
    auto step = mx::exp(mx::arange(STATE / 2) * float(-std::log(10000.0) / (STATE / 2 - 1)));
    auto turn = mx::expand_dims(mx::arange(FRAMES / 2), 1) * step;
    places = mx::astype(mx::concatenate({mx::sin(turn), mx::cos(turn)}, 1), mx::float16);
    std::vector<array> all{filters, places};
    for (auto& [_, w] : weights) all.push_back(w);
    mx::eval(all);
  }

  const array& w(const std::string& name) const { return weights.at(name); }

  array linear(const std::string& name, const array& x) const {
    auto y = mx::quantized_matmul(x, w(name + ".weight"), w(name + ".scales"), w(name + ".biases"), true, 64, bits);
    auto bias = weights.find(name + ".bias");
    return bias == weights.end() ? y : y + bias->second;
  }

  array norm(const std::string& name, const array& x) const {
    return mx::fast::layer_norm(x, w(name + ".weight"), w(name + ".bias"), 1e-5f);
  }

  static array gelu(const array& x) {
    // One kernel instead of five, and with numbers of the type of x, or all that follows gets 32 bits.
    static const auto fused = mx::compile(
        [](const std::vector<array>& in) -> std::vector<array> {
          const auto& x = in[0];
          auto number = [&](double value) { return array(value, x.dtype()); };
          return {x * (number(1) + mx::erf(x * number(std::numbers::sqrt2 / 2))) * number(0.5)};
        },
        true);
    return fused({x})[0];
  }

  static array heads(const array& x) {
    return mx::transpose(mx::reshape(x, {1, x.shape(1), HEADS, STATE / HEADS}), {0, 2, 1, 3});
  }

  array attend(const std::string& name, const array& x, const array& k, const array& v, const std::string& mask) const {
    auto y = mx::fast::scaled_dot_product_attention(
        heads(linear(name + ".query", x)), k, v, std::pow(float(STATE / HEADS), -0.5f), -1, mask);
    return linear(name + ".out", mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {1, x.shape(1), STATE}));
  }

  array think(const std::string& block, const array& x) const {
    return x + linear(block + "mlp2", gelu(linear(block + "mlp1", norm(block + "mlp_ln", x))));
  }

  array mel(const float* sound, size_t size) const {
    std::vector<float> window(WINDOW + FFT);
    size = std::min(size, size_t(WINDOW));
    std::copy(sound, sound + size, window.begin() + FFT / 2);
    // Whisper mirrors the start.
    for (int i = 1; i <= FFT / 2; i++) window[FFT / 2 - i] = window[FFT / 2 + i];
    auto padded = array(window.data(), {int(window.size())}, mx::float32);
    auto frames = mx::as_strided(padded, {FRAMES, FFT}, {HOP, 1}, 0);
    auto hann = 0.5f * (1 - mx::cos(mx::arange(FFT) * float(2 * std::numbers::pi / FFT)));
    auto power = mx::square(mx::abs(mx::fft::rfft(frames * hann, FFT, -1)));
    auto log = mx::log10(mx::maximum(mx::matmul(power, filters), array(1e-10f)));
    log = (mx::maximum(log, mx::max(log) - 8.0f) + 4.0f) / 4.0f;
    return mx::expand_dims(mx::astype(log, mx::float16), 0);
  }

  void hear(const float* samples, size_t size) {
    auto x = gelu(mx::conv1d(mel(samples, size), w("encoder.conv1.weight"), 1, 1) + w("encoder.conv1.bias"));
    x = gelu(mx::conv1d(x, w("encoder.conv2.weight"), 2, 1) + w("encoder.conv2.bias")) + places;
    for (int i = 0; i < SOUND_LAYERS; i++) {
      const auto block = "encoder.blocks." + std::to_string(i) + ".";
      auto y = norm(block + "attn_ln", x);
      x = x + attend(block + "attn", y, heads(linear(block + "attn.key", y)), heads(linear(block + "attn.value", y)), "");
      x = think(block, x);
    }
    sound = norm("encoder.ln_post", x);
    mx::eval(sound);
  }

  /// The scores of the piece after these. `fresh`: they are the first ones of a text.
  array next(const int* pieces, int count, bool fresh) {
    if (fresh) cache.assign(text_layers, {});
    const int at = cache[0].k ? cache[0].k->shape(2) : 0;
    const std::string table = "decoder.token_embedding";
    auto ids = array(pieces, {count}, mx::int32);
    auto rows = mx::dequantize(mx::take(w(table + ".weight"), ids, 0), mx::take(w(table + ".scales"), ids, 0),
                               mx::take(w(table + ".biases"), ids, 0), 64, bits);
    auto x = mx::expand_dims(rows + mx::slice(w("decoder.positional_embedding"), {at, 0}, {at + count, STATE}), 0);
    for (int i = 0; i < text_layers; i++) {
      const auto block = "decoder.blocks." + std::to_string(i) + ".";
      auto& c = cache[i];
      auto y = norm(block + "attn_ln", x);
      auto k = heads(linear(block + "attn.key", y)), v = heads(linear(block + "attn.value", y));
      c.k = c.k ? mx::concatenate({*c.k, k}, 2) : k;
      c.v = c.v ? mx::concatenate({*c.v, v}, 2) : v;
      x = x + attend(block + "attn", y, *c.k, *c.v, count > 1 ? "causal" : "");
      if (!c.sound_k) {
        c.sound_k = heads(linear(block + "cross_attn.key", sound));
        c.sound_v = heads(linear(block + "cross_attn.value", sound));
      }
      x = x + attend(block + "cross_attn", norm(block + "cross_attn_ln", x), *c.sound_k, *c.sound_v, "");
      x = think(block, x);
    }
    x = norm("decoder.ln", mx::slice(x, {0, count - 1, 0}, {1, count, STATE}));
    auto scores = mx::quantized_matmul(x, w(table + ".weight"), w(table + ".scales"), w(table + ".biases"), true, 64, bits);
    return mx::astype(mx::reshape(scores, {-1}), mx::float32);
  }
};

/// Runs `work` and gives what went wrong to `error`.
template <typename Work>
bool guarded(char* error, size_t error_size, Work work) {
  try {
    work();
    return true;
  } catch (const std::exception& e) {
    std::snprintf(error, error_size, "%s", e.what());
    return false;
  }
}

}  // namespace

extern "C" void* dictation_load(const char* model, char* error, size_t error_size) {
  void* whisper = nullptr;
  guarded(error, error_size, [&] { whisper = new Whisper(model); });
  return whisper;
}

extern "C" void dictation_free(void* whisper) { delete static_cast<Whisper*>(whisper); }

extern "C" bool dictation_hear(void* whisper, const float* samples, size_t size, char* error, size_t error_size) {
  return guarded(error, error_size, [&] { static_cast<Whisper*>(whisper)->hear(samples, size); });
}

/// Writes one score for each of the `scores_size` pieces of the table.
extern "C" bool dictation_next(void* whisper, const int* pieces, int count, bool fresh, float* scores,
                               size_t scores_size, char* error, size_t error_size) {
  return guarded(error, error_size, [&] {
    auto next = static_cast<Whisper*>(whisper)->next(pieces, count, fresh);
    mx::eval(next);
    if (next.size() != scores_size) throw std::runtime_error("another number of text pieces");
    std::copy_n(next.data<float>(), scores_size, scores);
  });
}
