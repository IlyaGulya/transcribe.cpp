// All bins use the identity filterbank. Compare the existing scalar transform
// to the four-frame path at worker/FFT boundaries on the same PCM samples.
#include "arch/gigaam/mel.h"
#include "arch/gigaam/weights.h"

#include <cstdio>
#include <cstring>
#include <random>

int main() {
    using namespace transcribe::gigaam;
    GigaamHParams hp{};
    hp.fe_n_fft = hp.fe_win_length = 320;
    hp.fe_num_mels                 = 161;
    hp.fe_hop_length               = 160;
    GigaamMelFrontend mel;
    mel.init(hp, GigaamWeights{});
    for (int i = 0; i < 320; ++i) {
        mel.hann[i] = float((i * 73) % 319) / 319;
    }
    for (int i = 0; i < 161; ++i) {
        mel.mel_fb[i * 161 + i] = 1;
    }
    std::mt19937 rng(21);
    for (int frames : { 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 16, 17, 31, 32, 33, 113, 610, 612 }) {
        std::vector<float> pcm(320 + (frames - 1) * 160 + 73);
        for (auto & x : pcm) {
            x = float(int(rng() % 65536) - 32768) / 32768;
        }
        for (int threads : { 1, 3, 8 }) {
            std::vector<float> scalar, simd;
            int                ns = 0, nv = 0;
            if (mel.compute(pcm.data(), pcm.size(), scalar, ns, threads, false) != TRANSCRIBE_OK ||
                mel.compute(pcm.data(), pcm.size(), simd, nv, threads, true) != TRANSCRIBE_OK || ns != frames ||
                nv != frames || scalar.size() != simd.size() ||
                std::memcmp(scalar.data(), simd.data(), scalar.size() * sizeof(float))) {
                std::fprintf(stderr, "mel mismatch at %d frames, %d workers\n", frames, threads);
                return 1;
            }
        }
    }
    return 0;
}
