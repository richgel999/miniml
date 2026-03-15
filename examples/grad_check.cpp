// examples/grad_check.cpp -- Numerical gradient verification.
// Compares analytical gradients (backprop) against finite-difference.

#include "../miniml.h"
#include <cstdio>
#include <cmath>

using namespace miniml;

static float eval_loss(Network& net, DenseLayer& layer, size_t param_idx,
                       float delta, const Vec& input, const Vec& target, bool is_bias) {
    float original;
    if (is_bias) {
        original = layer.b[param_idx];
        layer.b[param_idx] += delta;
    } else {
        original = layer.W.data[param_idx];
        layer.W.data[param_idx] += delta;
    }

    // Use forward() not predict() -- we just need the loss value,
    // and we'll restore the weight immediately.
    Vec pred = net.forward(input);
    float loss = compute_loss(pred, target, net.loss_type);

    if (is_bias) layer.b[param_idx] = original;
    else         layer.W.data[param_idx] = original;

    return loss;
}

int main() {
    std::mt19937 rng(42);

    Network net;
    net.add_dense(3, 4, Activation::ReLU, rng);
    net.add_dense(4, 2, Activation::None, rng);
    net.set_output(OutputMode::Softmax, LossType::CrossEntropy);

    Vec input  = {0.5f, -0.3f, 0.8f};
    Vec target = {1.f, 0.f};

    // Forward + backward to get analytical gradients
    for (auto& l : net.layers) l->zero_grad();
    Vec pred = net.forward(input);
    Vec grad = loss_gradient(pred, target, net.loss_type, net.output_mode);
    for (int i = (int)net.layers.size() - 1; i >= 0; i--) {
        grad = net.layers[i]->backward(grad);
    }

    float eps = 1e-4f;
    bool all_ok = true;
    // Tolerance: ReLU kink can cause larger relative error on near-zero gradients
    float tol = 1e-2f;

    for (size_t li = 0; li < net.layers.size(); li++) {
        // We know all layers are DenseLayer in this test.
        auto* dense = static_cast<DenseLayer*>(net.layers[li].get());

        char desc[256];
        dense->describe(desc, sizeof(desc));
        std::printf("Layer %zu: %s\n", li, desc);

        int checks = (int)dense->W.numel();
        if (checks > 12) checks = 12;

        std::printf("  Weight gradients:\n");
        for (int idx = 0; idx < checks; idx++) {
            float lp = eval_loss(net, *dense, idx, eps, input, target, false);
            float lm = eval_loss(net, *dense, idx, -eps, input, target, false);
            float numerical  = (lp - lm) / (2.f * eps);
            float analytical = dense->dW.data[idx];
            float diff  = std::fabs(numerical - analytical);
            float denom = std::fmax(std::fabs(numerical) + std::fabs(analytical), 1e-7f);
            float rel   = diff / denom;

            const char* flag = "";
            // Combined check: fail only if BOTH absolute and relative error are large.
            // Near the ReLU kink, gradients are tiny and finite-difference is noisy,
            // so large relative error on small absolute values is expected.
            if (rel > tol && diff > 1e-3f) {
                flag = " <-- MISMATCH";
                all_ok = false;
            }
            std::printf("    W[%d]: analytical=%.6f  numerical=%.6f  rel=%.6f%s\n",
                        idx, (double)analytical, (double)numerical, (double)rel, flag);
        }

        std::printf("  Bias gradients:\n");
        for (size_t idx = 0; idx < dense->b.size(); idx++) {
            float lp = eval_loss(net, *dense, idx, eps, input, target, true);
            float lm = eval_loss(net, *dense, idx, -eps, input, target, true);
            float numerical  = (lp - lm) / (2.f * eps);
            float analytical = dense->db[idx];
            float diff  = std::fabs(numerical - analytical);
            float denom = std::fmax(std::fabs(numerical) + std::fabs(analytical), 1e-7f);
            float rel   = diff / denom;

            const char* flag = "";
            if (rel > tol && diff > 1e-3f) {
                flag = " <-- MISMATCH";
                all_ok = false;
            }
            std::printf("    b[%zu]: analytical=%.6f  numerical=%.6f  rel=%.6f%s\n",
                        idx, (double)analytical, (double)numerical, (double)rel, flag);
        }
    }

    std::printf("\n%s\n", all_ok ? "All gradient checks passed." : "Some gradients have mismatches!");
    return all_ok ? 0 : 1;
}
