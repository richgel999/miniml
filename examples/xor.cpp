// examples/xor.cpp -- Learn the XOR function.

#include "../miniml.h"
#include <cstdio>

int main() {
    using namespace miniml;
    std::mt19937 rng(42);

    std::vector<Vec> inputs  = {{0,0}, {0,1}, {1,0}, {1,1}};
    std::vector<Vec> targets = {{0},   {1},   {1},   {0}};

    Network net;
    net.add_dense(2, 8, Activation::ReLU, rng);
    net.add_dense(8, 1, Activation::None, rng);
    net.set_output(OutputMode::Sigmoid, LossType::MSE);
    net.summary();

    std::printf("\nTraining XOR...\n");
    for (int epoch = 0; epoch < 2000; epoch++) {
        float loss = net.train_batch(inputs, targets, 0.5f);
        if (epoch % 200 == 0 || epoch == 1999) {
            std::printf("  epoch %4d  loss=%.6f\n", epoch, (double)loss);
        }
    }

    std::printf("\nResults:\n");
    for (size_t i = 0; i < inputs.size(); i++) {
        Vec pred = net.predict(inputs[i]);
        std::printf("  %.0f XOR %.0f -> %.6f  (target %.0f)\n",
                    (double)inputs[i][0], (double)inputs[i][1],
                    (double)pred[0], (double)targets[i][0]);
    }

    return 0;
}
