// examples/conv_digits.cpp -- Recognize hand-crafted 8x8 bitmap digits 0-9.
//
// We define a tiny pixel font for digits 0-9, then generate a synthetic
// dataset by applying distortions: noise, random pixel flips, brightness
// variation, and 1-pixel shifts in random directions.
//
// Conv network vs dense network comparison on this task.

#include "../miniml.h"
#include <cstdio>
#include <cmath>

using namespace miniml;

// ── 8x8 bitmap font for digits 0-9 ──
// Each digit is an 8x8 grid stored row-major. 1 = on, 0 = off.
// Designed to be visually distinct even at this tiny resolution.

static const int FONT_H = 8, FONT_W = 8;

// clang-format off
static const float font_data[10][64] = {
    // 0
    {0,0,1,1,1,1,0,0,
     0,1,0,0,0,0,1,0,
     0,1,0,0,0,1,1,0,
     0,1,0,0,1,0,1,0,
     0,1,0,1,0,0,1,0,
     0,1,1,0,0,0,1,0,
     0,1,0,0,0,0,1,0,
     0,0,1,1,1,1,0,0},
    // 1
    {0,0,0,1,1,0,0,0,
     0,0,1,1,1,0,0,0,
     0,0,0,1,1,0,0,0,
     0,0,0,1,1,0,0,0,
     0,0,0,1,1,0,0,0,
     0,0,0,1,1,0,0,0,
     0,0,0,1,1,0,0,0,
     0,0,1,1,1,1,0,0},
    // 2
    {0,0,1,1,1,1,0,0,
     0,1,0,0,0,0,1,0,
     0,0,0,0,0,0,1,0,
     0,0,0,0,0,1,0,0,
     0,0,0,0,1,0,0,0,
     0,0,0,1,0,0,0,0,
     0,0,1,0,0,0,0,0,
     0,1,1,1,1,1,1,0},
    // 3
    {0,0,1,1,1,1,0,0,
     0,1,0,0,0,0,1,0,
     0,0,0,0,0,0,1,0,
     0,0,0,1,1,1,0,0,
     0,0,0,0,0,0,1,0,
     0,0,0,0,0,0,1,0,
     0,1,0,0,0,0,1,0,
     0,0,1,1,1,1,0,0},
    // 4
    {0,0,0,0,0,1,0,0,
     0,0,0,0,1,1,0,0,
     0,0,0,1,0,1,0,0,
     0,0,1,0,0,1,0,0,
     0,1,0,0,0,1,0,0,
     0,1,1,1,1,1,1,0,
     0,0,0,0,0,1,0,0,
     0,0,0,0,0,1,0,0},
    // 5
    {0,1,1,1,1,1,1,0,
     0,1,0,0,0,0,0,0,
     0,1,0,0,0,0,0,0,
     0,1,1,1,1,1,0,0,
     0,0,0,0,0,0,1,0,
     0,0,0,0,0,0,1,0,
     0,1,0,0,0,0,1,0,
     0,0,1,1,1,1,0,0},
    // 6
    {0,0,1,1,1,1,0,0,
     0,1,0,0,0,0,0,0,
     0,1,0,0,0,0,0,0,
     0,1,1,1,1,1,0,0,
     0,1,0,0,0,0,1,0,
     0,1,0,0,0,0,1,0,
     0,1,0,0,0,0,1,0,
     0,0,1,1,1,1,0,0},
    // 7
    {0,1,1,1,1,1,1,0,
     0,0,0,0,0,0,1,0,
     0,0,0,0,0,1,0,0,
     0,0,0,0,0,1,0,0,
     0,0,0,0,1,0,0,0,
     0,0,0,0,1,0,0,0,
     0,0,0,1,0,0,0,0,
     0,0,0,1,0,0,0,0},
    // 8
    {0,0,1,1,1,1,0,0,
     0,1,0,0,0,0,1,0,
     0,1,0,0,0,0,1,0,
     0,0,1,1,1,1,0,0,
     0,1,0,0,0,0,1,0,
     0,1,0,0,0,0,1,0,
     0,1,0,0,0,0,1,0,
     0,0,1,1,1,1,0,0},
    // 9
    {0,0,1,1,1,1,0,0,
     0,1,0,0,0,0,1,0,
     0,1,0,0,0,0,1,0,
     0,0,1,1,1,1,1,0,
     0,0,0,0,0,0,1,0,
     0,0,0,0,0,0,1,0,
     0,0,0,0,0,1,0,0,
     0,0,1,1,1,0,0,0},
};
// clang-format on

// ── Distortion functions ──

// Add gaussian noise
static Vec add_noise(const Vec& img, float stddev, std::mt19937& rng) {
    std::normal_distribution<float> noise(0.f, stddev);
    Vec out(img.size());
    for (size_t i = 0; i < img.size(); i++) {
        float v = img[i] + noise(rng);
        out[i] = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
    }
    return out;
}

// Randomly flip some pixels
static Vec flip_pixels(const Vec& img, float prob, std::mt19937& rng) {
    std::uniform_real_distribution<float> roll(0.f, 1.f);
    Vec out(img.size());
    for (size_t i = 0; i < img.size(); i++) {
        if (roll(rng) < prob)
            out[i] = 1.f - img[i];
        else
            out[i] = img[i];
    }
    return out;
}

// Shift image by (dy, dx) pixels, filling empty space with 0
static Vec shift_image(const Vec& img, int dy, int dx) {
    Vec out(FONT_H * FONT_W, 0.f);
    for (int y = 0; y < FONT_H; y++) {
        for (int x = 0; x < FONT_W; x++) {
            int sy = y - dy, sx = x - dx;
            if (sy >= 0 && sy < FONT_H && sx >= 0 && sx < FONT_W)
                out[y * FONT_W + x] = img[sy * FONT_W + sx];
        }
    }
    return out;
}

// Scale brightness
static Vec scale_brightness(const Vec& img, float scale) {
    Vec out(img.size());
    for (size_t i = 0; i < img.size(); i++) {
        float v = img[i] * scale;
        out[i] = v > 1.f ? 1.f : v;
    }
    return out;
}

// Generate one distorted sample from a digit
static Vec make_sample(int digit, std::mt19937& rng) {
    // Start from the font bitmap
    Vec img(FONT_H * FONT_W);
    for (int i = 0; i < FONT_H * FONT_W; i++)
        img[i] = font_data[digit][i];

    std::uniform_real_distribution<float> roll(0.f, 1.f);
    std::uniform_int_distribution<int> shift_dist(-1, 1);
    std::uniform_real_distribution<float> bright_dist(0.6f, 1.0f);
    std::uniform_real_distribution<float> noise_dist(0.05f, 0.2f);
    std::uniform_real_distribution<float> flip_dist(0.0f, 0.1f);

    // Random shift (0 or 1 pixel in each direction)
    if (roll(rng) < 0.7f) {
        img = shift_image(img, shift_dist(rng), shift_dist(rng));
    }

    // Random brightness
    img = scale_brightness(img, bright_dist(rng));

    // Random noise
    img = add_noise(img, noise_dist(rng), rng);

    // Random pixel flips
    if (roll(rng) < 0.5f) {
        img = flip_pixels(img, flip_dist(rng), rng);
    }

    return img;
}

static Vec one_hot(int digit) {
    Vec v(10, 0.f);
    v[digit] = 1.f;
    return v;
}

static int argmax(const Vec& v) {
    int best = 0;
    for (size_t i = 1; i < v.size(); i++)
        if (v[i] > v[best]) best = (int)i;
    return best;
}

static float test_accuracy(Network& net, const std::vector<Vec>& images,
                           const std::vector<Vec>& labels) {
    int correct = 0;
    for (size_t i = 0; i < images.size(); i++) {
        Vec pred = net.predict(images[i]);
        if (argmax(pred) == argmax(labels[i])) correct++;
    }
    return 100.f * (float)correct / (float)images.size();
}

// Print an 8x8 image as ASCII art
static void print_digit(const Vec& img, int label, int predicted) {
    std::printf("  [label=%d pred=%d%s]\n", label, predicted,
                label == predicted ? "" : " WRONG");
    for (int y = 0; y < FONT_H; y++) {
        std::printf("  ");
        for (int x = 0; x < FONT_W; x++) {
            float v = img[y * FONT_W + x];
            if (v > 0.6f) std::printf("##");
            else if (v > 0.3f) std::printf("..");
            else std::printf("  ");
        }
        std::printf("\n");
    }
}

int main() {
    std::mt19937 rng(42);

    // Generate dataset
    const int TRAIN_PER_DIGIT = 200;
    const int TEST_PER_DIGIT = 50;

    std::vector<Vec> train_x, train_y, test_x, test_y;
    for (int d = 0; d < 10; d++) {
        for (int i = 0; i < TRAIN_PER_DIGIT; i++) {
            train_x.push_back(make_sample(d, rng));
            train_y.push_back(one_hot(d));
        }
        for (int i = 0; i < TEST_PER_DIGIT; i++) {
            test_x.push_back(make_sample(d, rng));
            test_y.push_back(one_hot(d));
        }
    }

    // Shuffle training set
    {
        std::vector<size_t> idx(train_x.size());
        for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
        std::shuffle(idx.begin(), idx.end(), rng);
        std::vector<Vec> sx(train_x.size()), sy(train_y.size());
        for (size_t i = 0; i < idx.size(); i++) {
            sx[i] = train_x[idx[i]];
            sy[i] = train_y[idx[i]];
        }
        train_x = sx; train_y = sy;
    }

    std::printf("Digits 0-9 recognition (8x8 bitmap font + distortions)\n");
    std::printf("Train: %zu samples, Test: %zu samples\n\n", train_x.size(), test_x.size());

    // Show a few samples
    std::printf("Sample distorted digits:\n");
    for (int d = 0; d < 3; d++) {
        Vec sample = make_sample(d, rng);
        print_digit(sample, d, d);
    }
    std::printf("\n");

    // ── Conv network ──
    // 1ch 8x8 -> conv 3x3 stride 1, 8 filters (8x8x8=512) -> conv 3x3 stride 2, 16 filters (16x4x4=256) -> dense 10
    {
        std::mt19937 net_rng(123);
        Network net;
        net.add_conv(1, FONT_H, FONT_W, 8, 3, 1, Activation::ReLU, net_rng);
        net.add_conv(8, FONT_H, FONT_W, 16, 3, 2, Activation::ReLU, net_rng);
        // output: 16 * 4 * 4 = 256
        net.add_dense(16 * 4 * 4, 32, Activation::ReLU, net_rng);
        net.add_dense(32, 10, Activation::None, net_rng);
        net.set_output(OutputMode::Softmax, LossType::CrossEntropy);

        std::printf("Conv network:\n");
        net.summary();

        std::uniform_int_distribution<int> idx_dist(0, (int)train_x.size() - 1);
        for (int epoch = 0; epoch < 1000; epoch++) {
            std::vector<Vec> bx, by;
            for (int b = 0; b < 32; b++) {
                int idx = idx_dist(net_rng);
                bx.push_back(train_x[idx]);
                by.push_back(train_y[idx]);
            }
            float loss = net.train_batch(bx, by, 0.005f);

            if (epoch % 100 == 0 || epoch == 999) {
                float acc = test_accuracy(net, test_x, test_y);
                std::printf("  epoch %4d  loss=%.4f  test_acc=%.1f%%\n",
                            epoch, (double)loss, (double)acc);
            }
        }

        // Per-digit accuracy
        std::printf("\n  Per-digit accuracy:\n");
        for (int d = 0; d < 10; d++) {
            int correct = 0;
            for (int i = 0; i < TEST_PER_DIGIT; i++) {
                Vec pred = net.predict(test_x[d * TEST_PER_DIGIT + i]);
                if (argmax(pred) == d) correct++;
            }
            std::printf("    digit %d: %d/%d (%.0f%%)\n",
                        d, correct, TEST_PER_DIGIT,
                        100.0 * correct / TEST_PER_DIGIT);
        }

        // Show some test predictions
        std::printf("\n  Sample test predictions:\n");
        std::uniform_int_distribution<int> test_dist(0, (int)test_x.size() - 1);
        for (int i = 0; i < 6; i++) {
            int idx = test_dist(net_rng);
            Vec pred = net.predict(test_x[idx]);
            int plabel = argmax(pred);
            int tlabel = argmax(test_y[idx]);
            print_digit(test_x[idx], tlabel, plabel);
        }
    }

    // ── Dense network for comparison ──
    {
        std::mt19937 net_rng(123);
        Network net;
        net.add_dense(FONT_H * FONT_W, 64, Activation::ReLU, net_rng);
        net.add_dense(64, 32, Activation::ReLU, net_rng);
        net.add_dense(32, 10, Activation::None, net_rng);
        net.set_output(OutputMode::Softmax, LossType::CrossEntropy);

        std::printf("\nDense network (comparison):\n");
        net.summary();

        std::uniform_int_distribution<int> idx_dist(0, (int)train_x.size() - 1);
        for (int epoch = 0; epoch < 1000; epoch++) {
            std::vector<Vec> bx, by;
            for (int b = 0; b < 32; b++) {
                int idx = idx_dist(net_rng);
                bx.push_back(train_x[idx]);
                by.push_back(train_y[idx]);
            }
            float loss = net.train_batch(bx, by, 0.005f);

            if (epoch % 100 == 0 || epoch == 999) {
                float acc = test_accuracy(net, test_x, test_y);
                std::printf("  epoch %4d  loss=%.4f  test_acc=%.1f%%\n",
                            epoch, (double)loss, (double)acc);
            }
        }
    }

    return 0;
}
