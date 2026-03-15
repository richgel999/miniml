// examples/srgb3.cpp -- Hybrid sRGB with dogmatic/exact boundary training points.
//
// We compute the exact linear value for each of the 256 sRGB output levels,
// plus the midpoints between consecutive levels (the rounding boundaries),
// and include all of those in the training set. This gives the network
// explicit knowledge of where the quantization boundaries are.

#include "../miniml.h"
#include <cstdio>
#include <cmath>

static float linear_to_srgb_f(float x) {
    if (x <= 0.0031308f) return 12.92f * x;
    return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

static int linear_to_srgb_u8(float x) {
    int r = (int)(linear_to_srgb_f(x) * 255.0f + 0.5f);
    return r < 0 ? 0 : (r > 255 ? 255 : r);
}

// Inverse: sRGB [0,1] -> linear [0,1]
static float srgb_to_linear(float s) {
    if (s <= 0.04045f) return s / 12.92f;
    return std::pow((s + 0.055f) / 1.055f, 2.4f);
}

static int linear_segment_u8(float x) {
    return (int)(12.92f * x * 255.0f + 0.5f);
}

static const float TRANSITION = 0.0031308f;

int main() {
    using namespace miniml;

    std::vector<Vec> train_in, train_tgt;

    // 1. Dogmatic points: the exact linear value for each sRGB byte 11-255
    //    (0-10 are handled by the linear segment)
    //    Plus the midpoints between consecutive sRGB levels (rounding boundaries)
    for (int sval = 11; sval <= 255; sval++) {
        float s_norm = (float)sval / 255.0f;
        float lin = srgb_to_linear(s_norm);
        train_in.push_back(Vec{lin, std::sqrt(lin)});
        train_tgt.push_back(Vec{s_norm});

        // Midpoint to next level (rounding boundary)
        if (sval < 255) {
            float s_mid = ((float)sval + 0.5f) / 255.0f;
            float lin_mid = srgb_to_linear(s_mid);
            train_in.push_back(Vec{lin_mid, std::sqrt(lin_mid)});
            train_tgt.push_back(Vec{s_mid});
        }
    }
    int n_dogmatic = (int)train_in.size();

    // 2. Dense near the transition
    for (int i = 0; i < 1024; i++) {
        float x = TRANSITION + (float)i / 1023.0f * 0.02f;
        train_in.push_back(Vec{x, std::sqrt(x)});
        train_tgt.push_back(Vec{linear_to_srgb_f(x)});
    }

    // 3. Uniform across the power curve range
    for (int i = 0; i < 4096; i++) {
        float x = TRANSITION + (float)i / 4095.0f * (1.0f - TRANSITION);
        train_in.push_back(Vec{x, std::sqrt(x)});
        train_tgt.push_back(Vec{linear_to_srgb_f(x)});
    }

    int N = (int)train_in.size();
    std::printf("Training samples: %d (%d dogmatic boundary points)\n", N, n_dogmatic);

    struct Config {
        const char* name;
        int h1, h2;
        float lr;
        int epochs;
    };

    Config configs[] = {
        {"2 -> 8 -> 1",        8,  0, 0.01f,  40000},
        {"2 -> 16 -> 1",      16,  0, 0.01f,  40000},
        {"2 -> 32 -> 1",      32,  0, 0.01f,  40000},
        {"2 -> 16 -> 16 -> 1",16, 16, 0.005f, 50000},
        {"2 -> 32 -> 32 -> 1",32, 32, 0.005f, 50000},
    };

    for (auto& cfg : configs) {
        std::mt19937 rng(42);

        Network net;
        net.add_dense(2, cfg.h1, Activation::ReLU, rng);
        if (cfg.h2 > 0)
            net.add_dense(cfg.h1, cfg.h2, Activation::ReLU, rng);
        net.add_dense(cfg.h2 > 0 ? cfg.h2 : cfg.h1, 1, Activation::None, rng);
        net.set_output(OutputMode::Linear, LossType::MSE);

        size_t total_params = 0;
        for (auto& l : net.layers) total_params += l->param_count();

        std::printf("\nTraining %s (%zu params)...\n", cfg.name, total_params);

        std::uniform_int_distribution<int> dist(0, N - 1);
        for (int epoch = 0; epoch < cfg.epochs; epoch++) {
            std::vector<Vec> bi, bt;
            for (int b = 0; b < 64; b++) {
                int idx = dist(rng);
                bi.push_back(train_in[idx]);
                bt.push_back(train_tgt[idx]);
            }
            float loss = net.train_batch(bi, bt, cfg.lr);

            if (epoch % 10000 == 0 || epoch == cfg.epochs - 1)
                std::printf("  epoch %5d  loss=%.10f\n", epoch, (double)loss);
        }

        // Exhaustive test
        const int NT = 100000;
        int exact = 0, off1 = 0, offmore = 0;
        float max_err = 0;
        int worst_exp = 0, worst_got = 0;
        float worst_in = 0;

        for (int i = 0; i < NT; i++) {
            float x = (float)i / (float)(NT - 1);

            int pred_u8;
            if (x <= TRANSITION) {
                pred_u8 = linear_segment_u8(x);
            } else {
                Vec pred = net.predict(Vec{x, std::sqrt(x)});
                pred_u8 = (int)(pred[0] * 255.0f + 0.5f);
                if (pred_u8 < 0) pred_u8 = 0;
                if (pred_u8 > 255) pred_u8 = 255;
            }

            int ref_u8 = linear_to_srgb_u8(x);
            int err = std::abs(pred_u8 - ref_u8);

            if (err == 0) exact++;
            else if (err == 1) off1++;
            else offmore++;

            if ((float)err > max_err) {
                max_err = (float)err;
                worst_exp = ref_u8;
                worst_got = pred_u8;
                worst_in = x;
            }
        }

        std::printf("\n── %s (%zu params) HYBRID + DOGMATIC ──\n", cfg.name, total_params);
        std::printf("  Exact match:  %6d / %d  (%.2f%%)\n", exact, NT, 100.0 * exact / NT);
        std::printf("  Off by 1:     %6d / %d  (%.2f%%)\n", off1, NT, 100.0 * off1 / NT);
        std::printf("  Off by 2+:    %6d / %d  (%.2f%%)\n", offmore, NT, 100.0 * offmore / NT);
        std::printf("  Worst case:   error=%d  (input=%.6f, expected=%d, got=%d)\n",
                    (int)max_err, (double)worst_in, worst_exp, worst_got);

        std::printf("\n  Samples:\n");
        float sv[] = {0.f, .001f, .003f, .0031308f, .005f, .01f, .05f, .1f, .25f, .5f, .75f, 1.f};
        for (float x : sv) {
            int pu;
            if (x <= TRANSITION) {
                pu = linear_segment_u8(x);
            } else {
                Vec p = net.predict(Vec{x, std::sqrt(x)});
                pu = (int)(p[0] * 255.0f + 0.5f);
                if (pu < 0) pu = 0;
                if (pu > 255) pu = 255;
            }
            int ref = linear_to_srgb_u8(x);
            const char* reg = (x <= TRANSITION) ? "exact" : "net";
            const char* st = (pu == ref) ? "ok" :
                (std::abs(pu - ref) == 1 ? "off-by-1" : "MISS");
            std::printf("    lin=%.6f  ref=%3d  pred=%3d  [%s] %s\n",
                        (double)x, ref, pu, reg, st);
        }
    }

    return 0;
}
