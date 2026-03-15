// examples/autoencoder.cpp -- 8D -> 3D -> 8D bottleneck autoencoder.

#include "../miniml.h"
#include <cstdio>

int main() {
    using namespace miniml;
    std::mt19937 rng(99);

    std::vector<Vec> data;
    for (int i = 0; i < 8; i++) {
        Vec v(8, 0.f);
        v[i] = 1.f;
        data.push_back(v);
    }

    Network net;
    net.add_dense(8, 3, Activation::ReLU, rng);
    net.add_dense(3, 8, Activation::None, rng);
    net.set_output(OutputMode::Sigmoid, LossType::MSE);
    net.summary();

    std::printf("\nTraining autoencoder...\n");
    for (int epoch = 0; epoch < 5000; epoch++) {
        float loss = net.train_batch(data, data, 0.5f);
        if (epoch % 500 == 0 || epoch == 4999) {
            std::printf("  epoch %4d  loss=%.6f\n", epoch, (double)loss);
        }
    }

    std::printf("\nReconstructions:\n");
    for (int i = 0; i < 8; i++) {
        Vec pred = net.predict(data[i]);
        std::printf("  input %d: [", i);
        for (int j = 0; j < 8; j++) {
            if (j) std::printf(", ");
            std::printf("%.2f", (double)pred[j]);
        }
        int best = 0;
        for (int j = 1; j < 8; j++) if (pred[j] > pred[best]) best = j;
        std::printf("]  argmax=%d %s\n", best, best == i ? "OK" : "FAIL");
    }

    return 0;
}
