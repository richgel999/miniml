// examples/classify.cpp -- Multi-class classification on synthetic 2D data.

#include "../miniml.h"
#include <cstdio>

int main() {
    using namespace miniml;
    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.f, 0.15f);

    // 3 clusters in 2D
    float centers[3][2] = {{0.f, 2.f}, {2.f, -1.f}, {-2.f, -1.f}};

    struct Sample { Vec input; Vec target; };
    std::vector<Sample> dataset;

    for (int c = 0; c < 3; c++) {
        Vec one_hot(3, 0.f);
        one_hot[c] = 1.f;
        for (int i = 0; i < 30; i++) {
            Vec inp = {centers[c][0] + noise(rng), centers[c][1] + noise(rng)};
            dataset.push_back({inp, one_hot});
        }
    }
    std::shuffle(dataset.begin(), dataset.end(), rng);

    std::vector<Vec> train_x, train_y, test_x, test_y;
    for (size_t i = 0; i < dataset.size(); i++) {
        if (i < 70) {
            train_x.push_back(dataset[i].input);
            train_y.push_back(dataset[i].target);
        } else {
            test_x.push_back(dataset[i].input);
            test_y.push_back(dataset[i].target);
        }
    }

    Network net;
    net.add_dense(2, 16, Activation::ReLU, rng);
    net.add_dense(16, 8, Activation::ReLU, rng);
    net.add_dense(8, 3, Activation::None, rng);
    net.set_output(OutputMode::Softmax, LossType::CrossEntropy);
    net.summary();

    std::printf("\nTraining classifier...\n");
    for (int epoch = 0; epoch < 1000; epoch++) {
        for (size_t b = 0; b + 10 <= train_x.size(); b += 10) {
            std::vector<Vec> bx(train_x.begin() + b, train_x.begin() + b + 10);
            std::vector<Vec> by(train_y.begin() + b, train_y.begin() + b + 10);
            net.train_batch(bx, by, 0.05f);
        }

        if (epoch % 100 == 0 || epoch == 999) {
            int correct = 0;
            float total_loss = 0.f;
            for (size_t i = 0; i < test_x.size(); i++) {
                Vec pred = net.predict(test_x[i]);
                total_loss += compute_loss(pred, test_y[i], LossType::CrossEntropy);
                int pred_class = 0, true_class = 0;
                for (int c = 1; c < 3; c++) {
                    if (pred[c] > pred[pred_class]) pred_class = c;
                    if (test_y[i][c] > test_y[i][true_class]) true_class = c;
                }
                if (pred_class == true_class) correct++;
            }
            std::printf("  epoch %4d  test_loss=%.6f  accuracy=%.1f%%\n",
                        epoch, (double)(total_loss / test_x.size()),
                        (double)correct / test_x.size() * 100.0);
        }
    }

    return 0;
}
