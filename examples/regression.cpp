// examples/regression.cpp -- Fit a sine curve with a small dense network.

#include "../miniml.h"
#include <cstdio>
#include <cmath>

int main() {
    using namespace miniml;
    std::mt19937 rng(123);

    const int N = 64;
    const float PI2 = 2.f * 3.14159265f;
    std::vector<Vec> inputs, targets;
    for (int i = 0; i < N; i++) {
        float x = (float)i / (float)(N - 1) * PI2;
        inputs.push_back(Vec{x / PI2});   // normalize to [0,1]
        targets.push_back(Vec{std::sin(x)});
    }

    Network net;
    net.add_dense(1, 32, Activation::ReLU, rng);
    net.add_dense(32, 16, Activation::ReLU, rng);
    net.add_dense(16, 1, Activation::None, rng);
    net.set_output(OutputMode::Linear, LossType::MSE);
    net.summary();

    std::printf("\nTraining sine regression...\n");
    std::uniform_int_distribution<int> idx_dist(0, N - 1);

    for (int epoch = 0; epoch < 5000; epoch++) {
        std::vector<Vec> batch_in, batch_tgt;
        for (int b = 0; b < 16; b++) {
            int idx = idx_dist(rng);
            batch_in.push_back(inputs[idx]);
            batch_tgt.push_back(targets[idx]);
        }
        float loss = net.train_batch(batch_in, batch_tgt, 0.01f);

        if (epoch % 500 == 0 || epoch == 4999) {
            std::printf("  epoch %4d  loss=%.6f\n", epoch, (double)loss);
        }
    }

    std::printf("\nSample predictions:\n");
    for (int i = 0; i < N; i += 8) {
        float x_real = inputs[i][0] * PI2;
        Vec pred = net.predict(inputs[i]);
        std::printf("  x=%.2f  sin(x)=%.4f  pred=%.4f\n",
                    (double)x_real, (double)targets[i][0], (double)pred[0]);
    }

    return 0;
}
