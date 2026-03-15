// examples/conv_test.cpp -- Test convolutional layer.
//
// 1. Numerical gradient check on a small conv network.
// 2. Spatial pattern classification: horizontal vs vertical stripes on 8x8 images.
//    A conv network should learn this easily; a comparably-sized dense network
//    should struggle more because it can't share weights across positions.

#include "../miniml.h"
#include <cstdio>
#include <cmath>

using namespace miniml;

// ============================================================================
//  Part 1: Numerical gradient check for conv layers
// ============================================================================

static float eval_loss_conv(Network& net, float* param, float delta,
                            const Vec& input, const Vec& target) {
    float original = *param;
    *param += delta;

    Vec pred = net.forward(input);
    float loss = compute_loss(pred, target, net.loss_type);

    *param = original;
    return loss;
}

static bool conv_grad_check() {
    std::printf("=== Conv Gradient Check ===\n");
    std::mt19937 rng(42);

    // Small conv network: 1-channel 6x6 input, 2 filters 3x3 stride 1, then dense to 3
    Network net;
    net.add_conv(1, 6, 6, 2, 3, 1, Activation::ReLU, rng);
    // Conv output: 2 * 6 * 6 = 72
    net.add_dense(72, 3, Activation::None, rng);
    net.set_output(OutputMode::Softmax, LossType::CrossEntropy);
    net.summary();

    // Random input and one-hot target
    Vec input(36);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (size_t i = 0; i < 36; i++) input[i] = dist(rng);
    Vec target = {1.f, 0.f, 0.f};

    // Forward + backward
    for (auto& l : net.layers) l->zero_grad();
    Vec pred = net.forward(input);
    Vec grad = loss_gradient(pred, target, net.loss_type, net.output_mode);
    for (int i = (int)net.layers.size() - 1; i >= 0; i--) {
        grad = net.layers[i]->backward(grad);
    }

    float eps = 1e-4f;
    float tol = 1e-2f;
    bool all_ok = true;

    // Check conv layer weights
    auto* conv = static_cast<ConvLayer*>(net.layers[0].get());
    std::printf("\nConv layer weight gradients (sampling 12 of %zu):\n", conv->W.numel());
    int n_check = (int)conv->W.numel();
    if (n_check > 12) n_check = 12;
    for (int idx = 0; idx < n_check; idx++) {
        float lp = eval_loss_conv(net, &conv->W.data[idx], eps, input, target);
        float lm = eval_loss_conv(net, &conv->W.data[idx], -eps, input, target);
        float numerical  = (lp - lm) / (2.f * eps);
        float analytical = conv->dW.data[idx];
        float diff  = std::fabs(numerical - analytical);
        float denom = std::fmax(std::fabs(numerical) + std::fabs(analytical), 1e-7f);
        float rel   = diff / denom;

        const char* flag = "";
        if (rel > tol && diff > 1e-3f) {
            flag = " <-- MISMATCH";
            all_ok = false;
        }
        std::printf("  W[%d]: analytical=%.6f  numerical=%.6f  rel=%.6f%s\n",
                    idx, (double)analytical, (double)numerical, (double)rel, flag);
    }

    std::printf("Conv layer bias gradients:\n");
    for (size_t idx = 0; idx < conv->b.size(); idx++) {
        float lp = eval_loss_conv(net, &conv->b.data[idx], eps, input, target);
        float lm = eval_loss_conv(net, &conv->b.data[idx], -eps, input, target);
        float numerical  = (lp - lm) / (2.f * eps);
        float analytical = conv->db[idx];
        float diff  = std::fabs(numerical - analytical);
        float denom = std::fmax(std::fabs(numerical) + std::fabs(analytical), 1e-7f);
        float rel   = diff / denom;

        const char* flag = "";
        if (rel > tol && diff > 1e-3f) {
            flag = " <-- MISMATCH";
            all_ok = false;
        }
        std::printf("  b[%zu]: analytical=%.6f  numerical=%.6f  rel=%.6f%s\n",
                    idx, (double)analytical, (double)numerical, (double)rel, flag);
    }

    // Also check the dense layer after conv
    auto* dense = static_cast<DenseLayer*>(net.layers[1].get());
    std::printf("Dense layer weight gradients (sampling 8 of %zu):\n", dense->W.numel());
    int nd = (int)dense->W.numel();
    if (nd > 8) nd = 8;
    for (int idx = 0; idx < nd; idx++) {
        float lp = eval_loss_conv(net, &dense->W.data[idx], eps, input, target);
        float lm = eval_loss_conv(net, &dense->W.data[idx], -eps, input, target);
        float numerical  = (lp - lm) / (2.f * eps);
        float analytical = dense->dW.data[idx];
        float diff  = std::fabs(numerical - analytical);
        float denom = std::fmax(std::fabs(numerical) + std::fabs(analytical), 1e-7f);
        float rel   = diff / denom;

        const char* flag = "";
        if (rel > tol && diff > 1e-3f) {
            flag = " <-- MISMATCH";
            all_ok = false;
        }
        std::printf("  W[%d]: analytical=%.6f  numerical=%.6f  rel=%.6f%s\n",
                    idx, (double)analytical, (double)numerical, (double)rel, flag);
    }

    std::printf("\n%s\n", all_ok ? "Conv gradient check PASSED." : "Conv gradient check FAILED!");
    return all_ok;
}

// ============================================================================
//  Part 2: Spatial pattern classification (horizontal vs vertical stripes)
// ============================================================================

static Vec make_hstripes(int h, int w, int stripe_width, std::mt19937& rng) {
    std::normal_distribution<float> noise(0.f, 0.05f);
    Vec img(h * w);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            img[y * w + x] = ((y / stripe_width) % 2 == 0 ? 0.9f : 0.1f) + noise(rng);
    return img;
}

static Vec make_vstripes(int h, int w, int stripe_width, std::mt19937& rng) {
    std::normal_distribution<float> noise(0.f, 0.05f);
    Vec img(h * w);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            img[y * w + x] = ((x / stripe_width) % 2 == 0 ? 0.9f : 0.1f) + noise(rng);
    return img;
}

static void stripe_classification() {
    std::printf("\n=== Stripe Classification (Conv vs Dense) ===\n");
    std::mt19937 rng(123);

    const int H = 8, W = 8;

    // Generate dataset: horizontal stripes (class 0) vs vertical stripes (class 1)
    std::vector<Vec> train_x, train_y, test_x, test_y;

    for (int i = 0; i < 200; i++) {
        int sw = (i % 3) + 1;  // varying stripe widths 1-3
        train_x.push_back(make_hstripes(H, W, sw, rng));
        train_y.push_back(Vec{1.f, 0.f});
        train_x.push_back(make_vstripes(H, W, sw, rng));
        train_y.push_back(Vec{0.f, 1.f});
    }
    for (int i = 0; i < 50; i++) {
        int sw = (i % 3) + 1;
        test_x.push_back(make_hstripes(H, W, sw, rng));
        test_y.push_back(Vec{1.f, 0.f});
        test_x.push_back(make_vstripes(H, W, sw, rng));
        test_y.push_back(Vec{0.f, 1.f});
    }

    std::printf("Train: %zu samples, Test: %zu samples\n", train_x.size(), test_x.size());

    // --- Conv network ---
    // 1ch 8x8 -> conv 3x3 stride 2, 4 filters -> 4x4x4=64 -> dense -> 2
    {
        std::mt19937 crng(42);
        Network net;
        net.add_conv(1, H, W, 4, 3, 2, Activation::ReLU, crng);
        net.add_dense(4 * 4 * 4, 2, Activation::None, crng);
        net.set_output(OutputMode::Softmax, LossType::CrossEntropy);

        std::printf("\nConv network:\n");
        net.summary();

        std::uniform_int_distribution<int> idx_dist(0, (int)train_x.size() - 1);
        for (int epoch = 0; epoch < 500; epoch++) {
            std::vector<Vec> bx, by;
            for (int b = 0; b < 32; b++) {
                int idx = idx_dist(crng);
                bx.push_back(train_x[idx]);
                by.push_back(train_y[idx]);
            }
            float loss = net.train_batch(bx, by, 0.01f);
            if (epoch % 100 == 0 || epoch == 499) {
                int correct = 0;
                for (size_t i = 0; i < test_x.size(); i++) {
                    Vec pred = net.predict(test_x[i]);
                    int pc = pred[0] > pred[1] ? 0 : 1;
                    int tc = test_y[i][0] > test_y[i][1] ? 0 : 1;
                    if (pc == tc) correct++;
                }
                std::printf("  epoch %3d  loss=%.4f  test_acc=%.1f%%\n",
                            epoch, (double)loss, 100.0 * correct / test_x.size());
            }
        }
    }

    // --- Dense network (comparable param count) ---
    {
        std::mt19937 drng(42);
        Network net;
        net.add_dense(H * W, 16, Activation::ReLU, drng);
        net.add_dense(16, 2, Activation::None, drng);
        net.set_output(OutputMode::Softmax, LossType::CrossEntropy);

        std::printf("\nDense network (for comparison):\n");
        net.summary();

        std::uniform_int_distribution<int> idx_dist(0, (int)train_x.size() - 1);
        for (int epoch = 0; epoch < 500; epoch++) {
            std::vector<Vec> bx, by;
            for (int b = 0; b < 32; b++) {
                int idx = idx_dist(drng);
                bx.push_back(train_x[idx]);
                by.push_back(train_y[idx]);
            }
            float loss = net.train_batch(bx, by, 0.01f);
            if (epoch % 100 == 0 || epoch == 499) {
                int correct = 0;
                for (size_t i = 0; i < test_x.size(); i++) {
                    Vec pred = net.predict(test_x[i]);
                    int pc = pred[0] > pred[1] ? 0 : 1;
                    int tc = test_y[i][0] > test_y[i][1] ? 0 : 1;
                    if (pc == tc) correct++;
                }
                std::printf("  epoch %3d  loss=%.4f  test_acc=%.1f%%\n",
                            epoch, (double)loss, 100.0 * correct / test_x.size());
            }
        }
    }
}

int main() {
    bool grad_ok = conv_grad_check();
    stripe_classification();
    return grad_ok ? 0 : 1;
}
