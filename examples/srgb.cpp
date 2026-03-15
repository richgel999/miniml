// examples/srgb.cpp -- Learn the linear-to-sRGB transfer function.
//
// Trains a small network to approximate: linear float [0,1] -> sRGB uint8 [0,255]
//
// Key insight: feeding sqrt(x) as a second input feature dramatically helps
// because the sRGB curve is roughly pow(x, 1/2.4) and sqrt(x) = pow(x, 0.5)
// gives the network a head start on the right shape.
//
// The network outputs a float in [0,1], which is scaled to [0,255] and rounded.
// We then exhaustively validate every output against the exact sRGB formula.

#include "../miniml.h"
#include <cstdio>
#include <cmath>

// ── Reference implementation ──

static float linear_to_srgb_f(float x) {
    if (x <= 0.0031308f) return 12.92f * x;
    return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

static int linear_to_srgb_u8(float x) {
    int r = (int)(linear_to_srgb_f(x) * 255.0f + 0.5f);
    return r < 0 ? 0 : (r > 255 ? 255 : r);
}

// ── Evaluate a trained network ──

static void evaluate(const char* name, miniml::Network& net, size_t total_params) {
    const int N_TEST = 100000;
    int exact = 0, off1 = 0, offmore = 0;
    float max_err = 0.f;
    int worst_expected = 0, worst_got = 0;
    float worst_input = 0.f;

    for (int i = 0; i < N_TEST; i++) {
        float x = (float)i / (float)(N_TEST - 1);
        miniml::Vec pred = net.predict(miniml::Vec{x, std::sqrt(x)});

        // Scale network output [0,1] to [0,255] and quantize
        int pred_u8 = (int)(pred[0] * 255.0f + 0.5f);
        if (pred_u8 < 0) pred_u8 = 0;
        if (pred_u8 > 255) pred_u8 = 255;

        int ref_u8 = linear_to_srgb_u8(x);
        int err = std::abs(pred_u8 - ref_u8);

        if (err == 0) exact++;
        else if (err == 1) off1++;
        else offmore++;

        if ((float)err > max_err) {
            max_err = (float)err;
            worst_expected = ref_u8;
            worst_got = pred_u8;
            worst_input = x;
        }
    }

    std::printf("\n── %s (%zu params) ──\n", name, total_params);
    std::printf("  Exact match:  %6d / %d  (%.2f%%)\n", exact, N_TEST, 100.0 * exact / N_TEST);
    std::printf("  Off by 1:     %6d / %d  (%.2f%%)\n", off1, N_TEST, 100.0 * off1 / N_TEST);
    std::printf("  Off by 2+:    %6d / %d  (%.2f%%)\n", offmore, N_TEST, 100.0 * offmore / N_TEST);
    std::printf("  Worst case:   error=%d  (input=%.6f, expected=%d, got=%d)\n",
                (int)max_err, (double)worst_input, worst_expected, worst_got);

    std::printf("\n  Sample predictions:\n");
    float samples[] = {0.0f, 0.001f, 0.005f, 0.01f, 0.05f, 0.1f, 0.25f, 0.5f, 0.75f, 1.0f};
    for (float x : samples) {
        miniml::Vec pred = net.predict(miniml::Vec{x, std::sqrt(x)});
        int pred_u8 = (int)(pred[0] * 255.0f + 0.5f);
        if (pred_u8 < 0) pred_u8 = 0;
        if (pred_u8 > 255) pred_u8 = 255;
        int ref = linear_to_srgb_u8(x);
        std::printf("    linear=%.4f  ref=%3d  pred=%3d  %s\n",
                    (double)x, ref, pred_u8,
                    (pred_u8 == ref) ? "ok" : (std::abs(pred_u8 - ref) == 1 ? "off-by-1" : "MISS"));
    }
}

int main() {
    using namespace miniml;

    // ── Generate training data ──
    // Input:  [x, sqrt(x)]  where x in [0, 1]
    // Target: srgb(x) in [0, 1]  (will be scaled to 0-255 at eval time)

    std::vector<Vec> train_in, train_tgt;

    // Dense sampling near zero (the linear/power transition is hardest here)
    for (int i = 0; i < 2048; i++) {
        float x = (float)i / 2047.0f * 0.05f;
        train_in.push_back(Vec{x, std::sqrt(x)});
        train_tgt.push_back(Vec{linear_to_srgb_f(x)});
    }

    // Uniform sampling across the full range
    for (int i = 0; i < 8192; i++) {
        float x = (float)i / 8191.0f;
        train_in.push_back(Vec{x, std::sqrt(x)});
        train_tgt.push_back(Vec{linear_to_srgb_f(x)});
    }

    int N = (int)train_in.size();
    std::printf("Training samples: %d\n", N);

    // ── Train several network sizes ──

    struct Config {
        const char* name;
        int h1;       // first hidden layer size
        int h2;       // second hidden layer size (0 = single hidden layer)
        float lr;     // learning rate
        int epochs;   // training epochs
    };

    Config configs[] = {
        {"2 -> 16 -> 1",       16,  0, 0.01f,  40000},
        {"2 -> 32 -> 1",       32,  0, 0.01f,  40000},
        {"2 -> 32 -> 32 -> 1", 32, 32, 0.005f, 50000},
    };

    for (auto& cfg : configs) {
        std::mt19937 rng(42);

        // Build network
        Network net;
        net.add_dense(2, cfg.h1, Activation::ReLU, rng);
        if (cfg.h2 > 0)
            net.add_dense(cfg.h1, cfg.h2, Activation::ReLU, rng);
        net.add_dense(cfg.h2 > 0 ? cfg.h2 : cfg.h1, 1, Activation::None, rng);
        net.set_output(OutputMode::Linear, LossType::MSE);

        size_t total_params = 0;
        for (auto& l : net.layers) total_params += l->param_count();

        std::printf("\nTraining %s (%zu params)...\n", cfg.name, total_params);

        // Train
        std::uniform_int_distribution<int> dist(0, N - 1);
        for (int epoch = 0; epoch < cfg.epochs; epoch++) {
            std::vector<Vec> batch_in, batch_tgt;
            for (int b = 0; b < 64; b++) {
                int idx = dist(rng);
                batch_in.push_back(train_in[idx]);
                batch_tgt.push_back(train_tgt[idx]);
            }
            float loss = net.train_batch(batch_in, batch_tgt, cfg.lr);

            if (epoch % 10000 == 0 || epoch == cfg.epochs - 1) {
                std::printf("  epoch %5d  loss=%.8f\n", epoch, (double)loss);
            }
        }

        // Evaluate
        evaluate(cfg.name, net, total_params);
    }

    return 0;
}
