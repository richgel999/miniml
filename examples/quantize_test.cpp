// examples/quantize_test.cpp -- Test quantization layer.
//
// 1. Verify gradient flows through the quantize layer (straight-through).
// 2. Train a small autoencoder with a quantized bottleneck on synthetic
//    8x8 images and compare reconstruction quality at different
//    quantization levels (256/8-bit, 16/4-bit, 4/2-bit).
// 3. Show reconstructions as ASCII art.

#include "../miniml.h"
#include <cstdio>
#include <cmath>

using namespace miniml;

// ── Generate synthetic 8x8 images ──

static const int H = 8, W = 8;

// Horizontal gradient: dark left, bright right
static Vec make_hgrad(float brightness, std::mt19937& rng) {
    std::normal_distribution<float> noise(0.f, 0.02f);
    Vec img(H * W);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            img[y * W + x] = ((float)x / (float)(W - 1)) * brightness + noise(rng);
    return img;
}

// Vertical gradient: dark top, bright bottom
static Vec make_vgrad(float brightness, std::mt19937& rng) {
    std::normal_distribution<float> noise(0.f, 0.02f);
    Vec img(H * W);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            img[y * W + x] = ((float)y / (float)(H - 1)) * brightness + noise(rng);
    return img;
}

// Solid block
static Vec make_solid(float value, std::mt19937& rng) {
    std::normal_distribution<float> noise(0.f, 0.02f);
    Vec img(H * W);
    for (int i = 0; i < H * W; i++)
        img[i] = value + noise(rng);
    return img;
}

// Sharp horizontal edge
static Vec make_hedge(int pos, float bright, float dark, std::mt19937& rng) {
    std::normal_distribution<float> noise(0.f, 0.02f);
    Vec img(H * W);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            img[y * W + x] = (y < pos ? bright : dark) + noise(rng);
    return img;
}

// Diagonal gradient
static Vec make_diag(float brightness, std::mt19937& rng) {
    std::normal_distribution<float> noise(0.f, 0.02f);
    Vec img(H * W);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            img[y * W + x] = ((float)(x + y) / (float)(W + H - 2)) * brightness + noise(rng);
    return img;
}

// Checkerboard
static Vec make_checker(int block_size, float bright, float dark, std::mt19937& rng) {
    std::normal_distribution<float> noise(0.f, 0.02f);
    Vec img(H * W);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            bool white = ((y / block_size) + (x / block_size)) % 2 == 0;
            img[y * W + x] = (white ? bright : dark) + noise(rng);
        }
    return img;
}

static void generate_corpus(std::vector<Vec>& images, int count, std::mt19937& rng) {
    std::uniform_real_distribution<float> bright(0.6f, 1.0f);
    std::uniform_real_distribution<float> dark(0.0f, 0.3f);
    std::uniform_int_distribution<int> pos(2, H - 2);
    std::uniform_int_distribution<int> type(0, 5);

    for (int i = 0; i < count; i++) {
        switch (type(rng)) {
            case 0: images.push_back(make_hgrad(bright(rng), rng)); break;
            case 1: images.push_back(make_vgrad(bright(rng), rng)); break;
            case 2: images.push_back(make_solid(bright(rng) * 0.5f, rng)); break;
            case 3: images.push_back(make_hedge(pos(rng), bright(rng), dark(rng), rng)); break;
            case 4: images.push_back(make_diag(bright(rng), rng)); break;
            case 5: images.push_back(make_checker(2, bright(rng), dark(rng), rng)); break;
        }
        // Clamp to [0,1]
        for (size_t j = 0; j < images.back().size(); j++) {
            float v = images.back()[j];
            images.back()[j] = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
        }
    }
}

// Print 8x8 image as ASCII art
static void print_img(const Vec& img, const char* label) {
    std::printf("  %s:\n", label);
    for (int y = 0; y < H; y++) {
        std::printf("  ");
        for (int x = 0; x < W; x++) {
            float v = img[y * W + x];
            if (v < 0.f) v = 0.f;
            if (v > 1.f) v = 1.f;
            // 5-level grayscale
            if (v > 0.8f) std::printf("##");
            else if (v > 0.6f) std::printf("%%");
            else if (v > 0.4f) std::printf("..");
            else if (v > 0.2f) std::printf("--");
            else std::printf("  ");
        }
        std::printf("\n");
    }
}

// Compute average MSE over a set of images
static float avg_mse(Network& net, const std::vector<Vec>& images) {
    float total = 0.f;
    for (auto& img : images) {
        Vec pred = net.predict(img);
        float mse = 0.f;
        for (size_t i = 0; i < img.size(); i++) {
            float d = pred[i] - img[i];
            mse += d * d;
        }
        total += mse / (float)img.size();
    }
    return total / (float)images.size();
}

// ============================================================================
//  Part 1: Gradient flow through quantize layer
// ============================================================================

static bool test_gradient_flow() {
    std::printf("=== Quantize Gradient Flow Test ===\n");
    std::mt19937 rng(42);

    // Simple network: 4 -> 4 (sigmoid) -> quantize(16 levels) -> 2
    Network net;
    net.add_dense(4, 4, Activation::Sigmoid, rng);
    net.add_quantize(4, 16);
    net.add_dense(4, 2, Activation::None, rng);
    net.set_output(OutputMode::Softmax, LossType::CrossEntropy);
    net.summary();

    Vec input = {0.5f, 0.3f, 0.8f, 0.1f};
    Vec target = {1.f, 0.f};

    // Train a few steps -- if gradient flows through quantize, loss should decrease
    float loss0 = net.train_step(input, target, 0.1f);
    float loss1 = 0.f;
    for (int i = 0; i < 50; i++) {
        loss1 = net.train_step(input, target, 0.1f);
    }

    std::printf("  Initial loss: %.4f\n", (double)loss0);
    std::printf("  After 50 steps: %.4f\n", (double)loss1);

    bool ok = loss1 < loss0;
    std::printf("  Loss decreased: %s\n\n", ok ? "YES (gradient flows)" : "NO (broken!)");
    return ok;
}

// ============================================================================
//  Part 2: Autoencoder with quantized bottleneck
// ============================================================================

static void test_quantized_autoencoder() {
    std::printf("=== Quantized Autoencoder (8x8 images) ===\n\n");
    std::mt19937 data_rng(42);

    // Generate corpus
    std::vector<Vec> train_images, test_images;
    generate_corpus(train_images, 200, data_rng);
    generate_corpus(test_images, 20, data_rng);

    std::printf("Train: %zu images, Test: %zu images\n", train_images.size(), test_images.size());
    std::printf("Image size: %dx%d = %d pixels\n\n", H, W, H * W);

    // Test at different quantization levels
    struct Config {
        const char* name;
        int levels;          // quantization levels
        int bottleneck;      // bottleneck size
    };

    Config configs[] = {
        {"No quantization (baseline)", 0, 8},
        {"8-bit (256 levels)",       256, 8},
        {"4-bit (16 levels)",         16, 8},
        {"2-bit (4 levels)",           4, 8},
        {"1-bit (2 levels)",           2, 8},
    };

    // Keep a few test images for visual comparison
    int show_indices[] = {0, 3, 7, 12};
    int n_show = 4;

    for (auto& cfg : configs) {
        std::mt19937 net_rng(123);

        Network net;
        // Encoder: 64 -> 32 (ReLU) -> bottleneck (Sigmoid to bound [0,1])
        net.add_dense(H * W, 32, Activation::ReLU, net_rng);
        net.add_dense(32, cfg.bottleneck, Activation::Sigmoid, net_rng);

        // Quantize layer (if levels > 0)
        if (cfg.levels > 0) {
            net.add_quantize(cfg.bottleneck, cfg.levels);
        }

        // Decoder: bottleneck -> 32 -> 64
        net.add_dense(cfg.bottleneck, 32, Activation::ReLU, net_rng);
        net.add_dense(32, H * W, Activation::None, net_rng);
        net.set_output(OutputMode::Sigmoid, LossType::MSE);

        std::printf("── %s (bottleneck=%d) ──\n", cfg.name, cfg.bottleneck);
        net.summary();

        // Bits per pixel
        if (cfg.levels > 0) {
            float bits_per_val = std::log2((float)cfg.levels);
            float total_bits = bits_per_val * cfg.bottleneck;
            std::printf("  Bottleneck: %d values x %.1f bits = %.0f bits (%.2f bpp)\n",
                        cfg.bottleneck, (double)bits_per_val, (double)total_bits,
                        (double)total_bits / (H * W));
        }

        // Train
        std::uniform_int_distribution<int> idx_dist(0, (int)train_images.size() - 1);
        for (int epoch = 0; epoch < 3000; epoch++) {
            std::vector<Vec> bx, bt;
            for (int b = 0; b < 32; b++) {
                int idx = idx_dist(net_rng);
                bx.push_back(train_images[idx]);
                bt.push_back(train_images[idx]);  // target = input
            }
            float loss = net.train_batch(bx, bt, 0.005f);

            if (epoch % 1000 == 0 || epoch == 2999) {
                float test_mse = avg_mse(net, test_images);
                std::printf("  epoch %4d  train_loss=%.6f  test_mse=%.6f\n",
                            epoch, (double)loss, (double)test_mse);
            }
        }

        // Show reconstructions
        std::printf("\n  Reconstructions:\n");
        for (int si = 0; si < n_show; si++) {
            int idx = show_indices[si];
            if (idx >= (int)test_images.size()) continue;

            char label_orig[32], label_recon[32];
            std::snprintf(label_orig, sizeof(label_orig), "Original [%d]", idx);
            std::snprintf(label_recon, sizeof(label_recon), "Recon [%d]", idx);

            print_img(test_images[idx], label_orig);
            print_img(net.predict(test_images[idx]), label_recon);
            std::printf("\n");
        }
    }
}

int main() {
    bool grad_ok = test_gradient_flow();
    test_quantized_autoencoder();
    return grad_ok ? 0 : 1;
}
