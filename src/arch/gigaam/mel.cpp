// arch/gigaam/mel.cpp - GigaAM log-mel feature extractor.
//
// Reference: gigaam.preprocess.FeatureExtractor (torchaudio MelSpectrogram,
// htk, n_mels=64, n_fft=win_length=320, hop=160, center=False, power=2,
// periodic Hann) followed by log(clamp(x, 1e-9, 1e9)). n_fft=320 = 2^6 * 5
// uses a mixed-radix Cooley-Tukey FFT (radix-2 down to a naive DFT leaf at N=5).

#include "mel.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "transcribe-batch-util.h"
#include "weights.h"

#if TRANSCRIBE_HAS_BLAS
#    ifdef __APPLE__
#        include <Accelerate/Accelerate.h>
#    else
#        include <cblas.h>
#    endif
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace transcribe::gigaam {

namespace {

// Naive O(N²) DFT leaf for the mixed-radix path. Used when N hits the
// odd-factor leaf (N=5 for n_fft=320).
void dft_naive(const float * in, int N, float * out, const std::vector<double> & twiddles) {
    for (int k = 0; k < N; ++k) {
        double re = 0.0, im = 0.0;
        for (int n = 0; n < N; ++n) {
            if (twiddles.empty()) {
                const double theta = -2.0 * M_PI * k * n / N;
                re += in[n] * std::cos(theta);
                im += in[n] * std::sin(theta);
            } else {
                const size_t offset = 2 * (static_cast<size_t>(k) * N + n);
                re += in[n] * twiddles[offset];
                im += in[n] * twiddles[offset + 1];
            }
        }
        out[2 * k]     = static_cast<float>(re);
        out[2 * k + 1] = static_cast<float>(im);
    }
}

// Mixed-radix Cooley-Tukey FFT. Recursively halves while N is even;
// falls back to dft_naive on the odd leaf.
//
// Buffers:
//   in : 2N floats (first N: input, second N: even/odd scratch).
//   out: 8N floats (top-level result in first 2N).
void mixed_radix_fft(float * in, int N, float * out, const GigaamMelFrontend::FftStage * stage) {
    if (N == 1) {
        out[0] = in[0];
        out[1] = 0.0f;
        return;
    }
    if (N & 1) {
        dft_naive(in, N, out, stage->dft);
        return;
    }
    const int half_N = N / 2;
    float *   even   = in + N;
    for (int i = 0; i < half_N; ++i) {
        even[i] = in[2 * i];
    }
    float * even_fft = out + 2 * N;
    mixed_radix_fft(even, half_N, even_fft, stage + 1);

    float * odd = even;
    for (int i = 0; i < half_N; ++i) {
        odd[i] = in[2 * i + 1];
    }
    float * odd_fft = even_fft + N;
    mixed_radix_fft(odd, half_N, odd_fft, stage + 1);

    for (int k = 0; k < half_N; ++k) {
        const float w_re          = stage->twiddles[2 * k];
        const float w_im          = stage->twiddles[2 * k + 1];
        const float re_odd        = odd_fft[2 * k];
        const float im_odd        = odd_fft[2 * k + 1];
        out[2 * k]                = even_fft[2 * k] + w_re * re_odd - w_im * im_odd;
        out[2 * k + 1]            = even_fft[2 * k + 1] + w_re * im_odd + w_im * re_odd;
        out[2 * (k + half_N)]     = even_fft[2 * k] - w_re * re_odd + w_im * im_odd;
        out[2 * (k + half_N) + 1] = even_fft[2 * k + 1] - w_re * im_odd - w_im * re_odd;
    }
}

#if defined(__APPLE__) && defined(__aarch64__) && defined(__clang__)
using Float4  = float __attribute__((ext_vector_type(4)));
using Double4 = double __attribute__((ext_vector_type(4)));

// The lanes are independent frames, not partial sums of one frame. Keep the
// scalar leaf's FP64 accumulation and the original FP32 butterfly expressions.
template <int N>
void four_frame_fft(const float *                       pcm,
                    const float *                       hann,
                    int                                 hop,
                    Float4 *                            out,
                    const GigaamMelFrontend::FftStage * stage) {
    constexpr int stride = 320 / N;
    if constexpr (N == 5) {
        Double4 x[5];
        for (int i = 0; i < 5; ++i) {
            const auto * p       = pcm + i * stride;
            const Float4 samples = { p[0], p[hop], p[2 * hop], p[3 * hop] };
            x[i]                 = __builtin_convertvector(samples * hann[i * stride], Double4);
        }
        for (int k = 0; k < 5; ++k) {
            Double4 re = 0, im = 0;
            for (int i = 0; i < 5; ++i) {
                re += x[i] * stage->dft[2 * (5 * k + i)];
                im += x[i] * stage->dft[2 * (5 * k + i) + 1];
            }
            out[2 * k]     = __builtin_convertvector(re, Float4);
            out[2 * k + 1] = __builtin_convertvector(im, Float4);
        }
    } else {
        four_frame_fft<N / 2>(pcm, hann, hop, out, stage + 1);
        four_frame_fft<N / 2>(pcm + stride, hann + stride, hop, out + N, stage + 1);
        for (int i = 0; i < N; i += 2) {
            const float  wr = stage->twiddles[i], wi = stage->twiddles[i + 1];
            const Float4 ar = out[i], ai = out[i + 1], br = out[i + N], bi = out[i + N + 1];
            out[i]         = ar + wr * br - wi * bi;
            out[i + 1]     = ai + wr * bi + wi * br;
            out[i + N]     = ar - wr * br + wi * bi;
            out[i + N + 1] = ai - wr * bi - wi * br;
        }
    }
}
#endif

}  // namespace

void GigaamMelFrontend::init(const GigaamHParams & hp, const GigaamWeights & w) {
    n_mels     = hp.fe_num_mels;
    n_fft      = hp.fe_n_fft;
    win_length = hp.fe_win_length;
    hop_length = hp.fe_hop_length;
    n_freq     = n_fft / 2 + 1;

    // All frames and workers share the immutable FFT coefficients. Preserve
    // the original float butterfly coefficients and double DFT coefficients.
    fft_stages.clear();
    for (int n = n_fft; n > 1; n /= 2) {
        auto & stage = fft_stages.emplace_back();
        if (n & 1) {
            // GigaAM uses a 5-point leaf. Keep unknown large odd lengths on
            // the uncached path, rather than allocating a quadratic table.
            if (n <= 16) {
                stage.dft.reserve(static_cast<size_t>(2) * n * n);
                for (int k = 0; k < n; ++k) {
                    for (int i = 0; i < n; ++i) {
                        const double theta = -2.0 * M_PI * k * i / n;
                        stage.dft.push_back(std::cos(theta));
                        stage.dft.push_back(std::sin(theta));
                    }
                }
            }
            break;
        }
        stage.twiddles.reserve(n);
        for (int k = 0; k < n / 2; ++k) {
            const double theta = -2.0 * M_PI * k / n;
            stage.twiddles.push_back(static_cast<float>(std::cos(theta)));
            stage.twiddles.push_back(static_cast<float>(std::sin(theta)));
        }
    }

    // Read the baked window and filterbank from the GGUF. The
    // converter emits frontend.window with ne=[win_length] and
    // frontend.mel_filterbank with ggml ne=[n_freq, n_mels] (Python
    // shape [n_mels, n_freq] row-major). Both are pure F32, so flat
    // readback matches numpy row-major directly.
    hann.assign(win_length, 0.0f);
    if (w.frontend_window != nullptr) {
        ggml_backend_tensor_get(w.frontend_window, hann.data(), 0, hann.size() * sizeof(float));
    }
    mel_fb.assign(static_cast<size_t>(n_mels) * n_freq, 0.0f);
    if (w.frontend_mel_filterbank != nullptr) {
        ggml_backend_tensor_get(w.frontend_mel_filterbank, mel_fb.data(), 0, mel_fb.size() * sizeof(float));
    }
}

int GigaamMelFrontend::n_frames_for(size_t n_samples) const {
    if (static_cast<int>(n_samples) < win_length) {
        return 0;
    }
    return static_cast<int>((n_samples - win_length) / hop_length) + 1;
}

transcribe_status GigaamMelFrontend::compute(const float *        pcm,
                                             size_t               n_samples,
                                             std::vector<float> & out_mel,
                                             int &                out_n_frames,
                                             int                  n_threads,
                                             bool                 four_frames) const {
    if (pcm == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    const int n_frames = n_frames_for(n_samples);
    if (n_frames <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    out_n_frames = n_frames;

    out_mel.assign(static_cast<size_t>(n_mels) * n_frames, 0.0f);

    // Frame FFTs are independent. Store their power spectra in
    // [n_frames, n_freq] so one matrix operation can project all frames.
    std::vector<float> power(static_cast<size_t>(n_frames) * n_freq);
    if (n_threads <= 0) {
        n_threads = transcribe::default_n_threads();
    }
    const int n_workers = std::max(1, std::min(n_frames, n_threads));
    auto      worker    = [&](int worker_id) {
        int first = worker_id;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__clang__)
        if (four_frames && n_fft == 320 && win_length == 320 && n_frames >= 4) {
            Float4    out[640];
            const int groups = n_frames / 4;
            for (int group = worker_id; group < groups; group += n_workers) {
                const size_t t = size_t(group) * 4;
                four_frame_fft<320>(pcm + t * hop_length, hann.data(), hop_length, out, fft_stages.data());
                for (int k = 0; k < n_freq; ++k) {
                    const Float4 re = out[2 * k], im = out[2 * k + 1];
                    const Float4 v = re * re + im * im;
                    for (int lane = 0; lane < 4; ++lane) {
                        power[(t + lane) * n_freq + k] = v[lane];
                    }
                }
            }
            if (worker_id >= n_frames % 4) {
                return;
            }
            first = groups * 4 + worker_id;
        }
#else
        (void) four_frames;
#endif
        // Each worker reuses its FFT scratch buffers across assigned frames.
        std::vector<float> fft_in(2 * n_fft);
        std::vector<float> fft_out(8 * n_fft);
        for (int t = first; t < n_frames; t += n_workers) {
            const size_t start = static_cast<size_t>(t) * hop_length;
            // Window x[start..start + win_length) with hann. GigaAM uses
            // n_fft == win_length. Keep the FFT tail zeroed for larger FFTs.
            std::fill(fft_in.begin(), fft_in.begin() + n_fft, 0.0f);
            for (int k = 0; k < win_length; ++k) {
                fft_in[k] = pcm[start + k] * hann[k];
            }
            mixed_radix_fft(fft_in.data(), n_fft, fft_out.data(), fft_stages.data());

            // power[t, k] = |X_t[k]|^2 (power=2).
            float * power_row = power.data() + static_cast<size_t>(t) * n_freq;
            for (int k = 0; k < n_freq; ++k) {
                const float re = fft_out[2 * k];
                const float im = fft_out[2 * k + 1];
                power_row[k]   = re * re + im * im;
            }
        }
    };
    transcribe::run_on_threads(n_workers, worker);

    // mel[m, t] = sum_k filterbank[m, k] * power[t, k].
#if TRANSCRIBE_HAS_BLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n_mels, n_frames, n_freq, 1.0f, mel_fb.data(), n_freq,
                power.data(), n_freq, 0.0f, out_mel.data(), n_frames);
#else
    for (int m = 0; m < n_mels; ++m) {
        const float * filter = mel_fb.data() + static_cast<size_t>(m) * n_freq;
        for (int t = 0; t < n_frames; ++t) {
            const float * power_row = power.data() + static_cast<size_t>(t) * n_freq;
            float         acc       = 0.0f;
            for (int k = 0; k < n_freq; ++k) {
                acc += filter[k] * power_row[k];
            }
            out_mel[static_cast<size_t>(m) * n_frames + t] = acc;
        }
    }
#endif

    // Finish mel[m, t] = log(clamp(mel[m, t], 1e-9, 1e9)).
    // The upper limit is not expected for normalized PCM, but it matches
    // the reference behavior.
    for (float & value : out_mel) {
        value = std::log(std::clamp(value, 1.0e-9f, 1.0e9f));
    }
    return TRANSCRIBE_OK;
}

}  // namespace transcribe::gigaam
