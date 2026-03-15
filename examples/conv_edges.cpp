// examples/conv_edges.cpp -- Edge detection with conv network.
//
// Generate 10x10 grayscale images with a sharp edge (bright on one side,
// dark on the other). Four classes based on where the bright region is:
//   0 = left   (vertical edge, bright on left)
//   1 = right  (vertical edge, bright on right)
//   2 = top    (horizontal edge, bright on top)
//   3 = bottom (horizontal edge, bright on bottom)
//
// The edge position varies randomly within the image, and noise is added.
// A conv network should learn generic edge filters that work regardless
// of the exact edge position -- this is exactly the kind of spatial
// feature extraction that convolution is built for.

#include "../miniml.h"
#include <cstdio>
#include <cmath>

using namespace miniml;

static const int H = 10, W = 10;

// Generate an image with a vertical edge at column 'pos'.
// If flip=false, left side is bright. If flip=true, right side is bright.
static Vec make_vedge(int pos, bool flip, float bright, float dark, std::mt19937& rng) {
    std::normal_distribution<float> noise(0.f, 0.05f);
    Vec img(H * W);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            bool left_side = x < pos;
            float base = (left_side != flip) ? bright : dark;
            img[y * W + x] = base + noise(rng);
        }
    return img;
}

// Generate an image with a horizontal edge at row 'pos'.
// If flip=false, top side is bright. If flip=true, bottom side is bright.
static Vec make_hedge(int pos, bool flip, float bright, float dark, std::mt19937& rng) {
    std::normal_distribution<float> noise(0.f, 0.05f);
    Vec img(H * W);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            bool top_side = y < pos;
            float base = (top_side != flip) ? bright : dark;
            img[y * W + x] = base + noise(rng);
        }
    return img;
}

static void generate_dataset(std::vector<Vec>& images, std::vector<Vec>& labels,
                             int samples_per_class, std::mt19937& rng) {
    std::uniform_int_distribution<int> vpos_dist(3, W - 3);  // edge not too near border
    std::uniform_int_distribution<int> hpos_dist(3, H - 3);
    std::uniform_real_distribution<float> bright_dist(0.7f, 1.0f);
    std::uniform_real_distribution<float> dark_dist(0.0f, 0.3f);

    for (int i = 0; i < samples_per_class; i++) {
        float bright = bright_dist(rng);
        float dark = dark_dist(rng);

        // Class 0: bright on left
        Vec l0(4, 0.f); l0[0] = 1.f;
        images.push_back(make_vedge(vpos_dist(rng), false, bright, dark, rng));
        labels.push_back(l0);

        // Class 1: bright on right
        Vec l1(4, 0.f); l1[1] = 1.f;
        images.push_back(make_vedge(vpos_dist(rng), true, bright, dark, rng));
        labels.push_back(l1);

        // Class 2: bright on top
        Vec l2(4, 0.f); l2[2] = 1.f;
        images.push_back(make_hedge(hpos_dist(rng), false, bright, dark, rng));
        labels.push_back(l2);

        // Class 3: bright on bottom
        Vec l3(4, 0.f); l3[3] = 1.f;
        images.push_back(make_hedge(hpos_dist(rng), true, bright, dark, rng));
        labels.push_back(l3);
    }

    // Shuffle
    std::vector<size_t> idx(images.size());
    for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
    std::shuffle(idx.begin(), idx.end(), rng);
    std::vector<Vec> si(images.size()), sl(labels.size());
    for (size_t i = 0; i < idx.size(); i++) {
        si[i] = images[idx[i]];
        sl[i] = labels[idx[i]];
    }
    images = si;
    labels = sl;
}

static float test_accuracy(Network& net, const std::vector<Vec>& images,
                           const std::vector<Vec>& labels) {
    int correct = 0;
    for (size_t i = 0; i < images.size(); i++) {
        Vec pred = net.predict(images[i]);
        int pc = 0, tc = 0;
        for (int c = 1; c < 4; c++) {
            if (pred[c] > pred[pc]) pc = c;
            if (labels[i][c] > labels[i][tc]) tc = c;
        }
        if (pc == tc) correct++;
    }
    return 100.f * (float)correct / (float)images.size();
}

int main() {
    std::mt19937 rng(42);

    // Generate data
    std::vector<Vec> train_x, train_y, test_x, test_y;
    generate_dataset(train_x, train_y, 150, rng);  // 600 total train
    generate_dataset(test_x, test_y, 50, rng);      // 200 total test

    std::printf("Train: %zu samples, Test: %zu samples\n", train_x.size(), test_x.size());
    std::printf("Image size: %dx%d, 4 classes (left/right/top/bottom edge)\n\n", H, W);

    const char* class_names[] = {"left", "right", "top", "bottom"};

    // ── Conv network ──
    // 1ch 10x10 -> conv 3x3 stride 2, 8 filters (5x5x8=200) -> dense 32 -> dense 4
    {
        std::mt19937 net_rng(123);
        Network net;
        net.add_conv(1, H, W, 8, 3, 2, Activation::ReLU, net_rng);
        // output: 8 * 5 * 5 = 200
        net.add_dense(8 * 5 * 5, 32, Activation::ReLU, net_rng);
        net.add_dense(32, 4, Activation::None, net_rng);
        net.set_output(OutputMode::Softmax, LossType::CrossEntropy);

        std::printf("Conv network:\n");
        net.summary();

        std::uniform_int_distribution<int> idx_dist(0, (int)train_x.size() - 1);
        for (int epoch = 0; epoch < 500; epoch++) {
            std::vector<Vec> bx, by;
            for (int b = 0; b < 32; b++) {
                int idx = idx_dist(net_rng);
                bx.push_back(train_x[idx]);
                by.push_back(train_y[idx]);
            }
            float loss = net.train_batch(bx, by, 0.005f);

            if (epoch % 50 == 0 || epoch == 499) {
                float acc = test_accuracy(net, test_x, test_y);
                std::printf("  epoch %3d  loss=%.4f  test_acc=%.1f%%\n",
                            epoch, (double)loss, (double)acc);
            }
        }

        // Show some predictions
        std::printf("\n  Sample predictions:\n");
        for (int i = 0; i < 12; i++) {
            Vec pred = net.predict(test_x[i]);
            int pc = 0, tc = 0;
            for (int c = 1; c < 4; c++) {
                if (pred[c] > pred[pc]) pc = c;
                if (test_y[i][c] > test_y[i][tc]) tc = c;
            }
            std::printf("    true=%-6s  pred=%-6s  conf=%.2f  %s\n",
                        class_names[tc], class_names[pc],
                        (double)pred[pc], pc == tc ? "ok" : "WRONG");
        }
    }

    // ── Dense network for comparison ──
    {
        std::mt19937 net_rng(123);
        Network net;
        net.add_dense(H * W, 64, Activation::ReLU, net_rng);
        net.add_dense(64, 32, Activation::ReLU, net_rng);
        net.add_dense(32, 4, Activation::None, net_rng);
        net.set_output(OutputMode::Softmax, LossType::CrossEntropy);

        std::printf("\nDense network (comparison):\n");
        net.summary();

        std::uniform_int_distribution<int> idx_dist(0, (int)train_x.size() - 1);
        for (int epoch = 0; epoch < 500; epoch++) {
            std::vector<Vec> bx, by;
            for (int b = 0; b < 32; b++) {
                int idx = idx_dist(net_rng);
                bx.push_back(train_x[idx]);
                by.push_back(train_y[idx]);
            }
            float loss = net.train_batch(bx, by, 0.005f);

            if (epoch % 50 == 0 || epoch == 499) {
                float acc = test_accuracy(net, test_x, test_y);
                std::printf("  epoch %3d  loss=%.4f  test_acc=%.1f%%\n",
                            epoch, (double)loss, (double)acc);
            }
        }
    }

    return 0;
}
