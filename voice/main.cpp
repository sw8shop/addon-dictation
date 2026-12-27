// sw8shop-voice BACKBONE DECODER VOICE: speaks with ZONOS3-Mini.
// Each line of stdin is one sentence. An empty line stops the voice at once and drops the sentences that wait.
// stdout has blocks: a 32-bit number of samples, then the samples, 32-bit floats, 44.1 kHz, mono. A block without
// samples ends a sentence, and the first one says that the models are loaded. The number 0xffffffff answers an
// empty line: all after it is new.
#include "npy.h"
#include "zac.h"
#include "zonos3.h"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <iostream>
#include <mutex>
#include <thread>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#endif

static bool quiet = true;

static void give(const std::vector<float> & sound) {
    if (quiet) return;
    const uint32_t n = (uint32_t) sound.size();
    fwrite(&n, sizeof n, 1, stdout);
    fwrite(sound.data(), sizeof(float), n, stdout);
    fflush(stdout);
}

static bool speak(const zonos3_model & model, const zac_model & decoder, const std::vector<float> & voice,
                  const std::string & text, const std::atomic<int> & stops, int before) {
    zonos3_prompt_options options;
    options.speaker_embedding = voice.data();
    zonos3_prompt prompt;
    if (!zonos3_build_prompt(model, text, options, prompt)) return false;
    // The voice starts after some rows of silence, which nobody needs to hear.
    std::vector<int32_t> codes = zonos3_prefill_codes(model, prompt);
    int rows = prompt.prefill_frames, end = -1;
    size_t skip = (size_t) rows * zac_samples_per_frame(decoder);
    // The first frames come early. The next ones wait for more, because each decoding has its own cost.
    int next = rows + 2;
    const float gain = zac_output_gain(decoder, -1);
    zac_stream stream;
    auto pass = [&](std::vector<float> & sound) {
        const size_t cut = std::min(skip, sound.size());
        skip -= cut;
        sound.erase(sound.begin(), sound.begin() + cut);
        for (float & x : sound) x *= gain;
        zonos3_soft_limit(sound.data(), sound.size());
        if (!sound.empty()) give(sound);
    };
    auto frame = [&](int, const int32_t * row, int books) {
        if (stops != before) return false;
        codes.insert(codes.end(), row, row + books);
        for (int i = 0; i < books; ++i)
            if (row[i] == (int32_t) model.hp.eoa_id && (end < 0 || rows - i < end)) end = std::max(0, rows - i);
        ++rows;
        int ready = rows - (books - 1);
        if (end >= 0) ready = std::min(ready, end);
        if (ready >= next) {
            std::vector<float> sound;
            if (!zac_stream_decode(decoder, stream, codes.data(), rows, ready, sound)) return false;
            pass(sound);
            next = ready + 4;
        }
        return true;
    };
    std::vector<int32_t> made;
    int eos = -1;
    // Another seed for each sentence, so that a sentence that came out badly can be tried again.
    static uint32_t seed = 0;
    zonos3_sampling sampling;
    sampling.seed = seed++;
    // 40 seconds. A sentence that never ends would hold the call.
    zonos3_generate(model, prompt, 600, sampling, 1.0f, made, eos, true, nullptr, frame);
    if (stops != before) return true;
    int ready = rows - ((int) model.hp.n_codebooks - 1);
    if (end >= 0) ready = std::min(ready, end);
    std::vector<float> sound;
    if (ready > stream.n_done && !zac_stream_decode(decoder, stream, codes.data(), rows, ready, sound)) return false;
    if (stream.n_done > 0 && !zac_stream_flush(decoder, stream, sound)) return false;
    pass(sound);
    return true;
}

int main(int argc, char ** argv) {
    bool gpu = true;
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
    gpu = LoadLibraryExA("vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32) != nullptr;
#endif
    zonos3_model model;
    zac_model decoder;
    std::vector<float> voice;
    std::vector<int64_t> shape;
    if (argc != 4 || !zonos3_model_load(model, argv[1], gpu) || !zac_load(decoder, argv[2], gpu) ||
        !npy::load_f32(argv[3], voice, shape) || voice.size() != model.hp.speaker_dim)
        return 1;

    std::mutex lock;
    std::condition_variable more;
    std::deque<std::string> lines;
    std::atomic<int> stops{0};
    bool open = true;
    std::thread reader([&] {
        std::string line;
        while (std::getline(std::cin, line)) {
            std::lock_guard hold(lock);
            if (line.empty()) {
                ++stops;
                // An earlier stop still needs its answer.
                std::erase_if(lines, [](const std::string& waits) { return !waits.empty(); });
            }
            lines.push_back(line);
            more.notify_one();
        }
        std::lock_guard hold(lock);
        ++stops;
        open = false;
        more.notify_one();
    });
    // The first sentence is slow, because the graphics chip gets its programs. Nobody hears it.
    speak(model, decoder, voice, "Merhaba.", stops, stops);
    quiet = false;
    give({});
    while (true) {
        std::string line;
        int before;
        {
            std::unique_lock hold(lock);
            more.wait(hold, [&] { return !open || !lines.empty(); });
            if (!open) break;
            line = lines.front();
            lines.pop_front();
            before = stops;
        }
        if (line.empty()) {
            const uint32_t stopped = 0xffffffff;
            fwrite(&stopped, sizeof stopped, 1, stdout);
            fflush(stdout);
            continue;
        }
        if (!speak(model, decoder, voice, line, stops, before)) fprintf(stderr, "sw8shop-voice: a sentence failed\n");
        give({});
    }
    reader.join();
    zac_free(decoder);
    zonos3_model_free(model);
}
