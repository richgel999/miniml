// examples/serialize_test.cpp -- Test save/load of trained networks.
//
// 1. Train a dense network, save it, load it, verify identical predictions.
// 2. Train a conv network, save it, load it, verify identical predictions.
// 3. Train a network with a quantize layer, save/load, verify.
// 4. Verify that loading a corrupted/truncated file fails gracefully.

#include "../miniml.h"
#include <cstdio>
#include <cmath>

using namespace miniml;

// Compare two Vecs for exact equality
static bool vecs_equal(const Vec& a, const Vec& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i] != b[i]) return false;  // exact float comparison
    }
    return true;
}

// ── Test 1: Dense network round-trip ──

static bool test_dense_roundtrip() {
    std::printf("=== Dense Network Save/Load ===\n");
    std::mt19937 rng(42);

    // Build and train a small classifier
    Network net;
    net.add_dense(4, 16, Activation::ReLU, rng);
    net.add_dense(16, 8, Activation::ReLU, rng);
    net.add_dense(8, 3, Activation::None, rng);
    net.set_output(OutputMode::Softmax, LossType::CrossEntropy);

    // Train briefly
    std::normal_distribution<float> dist(0.f, 1.f);
    for (int i = 0; i < 100; i++) {
        Vec input(4);
        for (int j = 0; j < 4; j++) input[j] = dist(rng);
        Vec target(3, 0.f);
        target[i % 3] = 1.f;
        net.train_step(input, target, 0.01f);
    }

    // Generate test inputs and get predictions BEFORE save
    std::vector<Vec> test_inputs;
    std::vector<Vec> expected_outputs;
    for (int i = 0; i < 20; i++) {
        Vec input(4);
        for (int j = 0; j < 4; j++) input[j] = dist(rng);
        test_inputs.push_back(input);
        expected_outputs.push_back(net.predict(input));
    }

    // Save
    const char* path = "/tmp/miniml_test_dense.bin";
    bool save_ok = save_network(net, path);
    std::printf("  Save: %s\n", save_ok ? "OK" : "FAILED");

    // Load into a fresh network
    Network loaded;
    bool load_ok = load_network(loaded, path);
    std::printf("  Load: %s\n", load_ok ? "OK" : "FAILED");

    if (!save_ok || !load_ok) return false;

    // Verify structure
    std::printf("  Layer count: saved=%zu loaded=%zu\n",
                net.layers.size(), loaded.layers.size());

    // Verify predictions are identical
    bool all_match = true;
    for (size_t i = 0; i < test_inputs.size(); i++) {
        Vec loaded_pred = loaded.predict(test_inputs[i]);
        if (!vecs_equal(expected_outputs[i], loaded_pred)) {
            std::printf("  MISMATCH at test input %zu!\n", i);
            expected_outputs[i].print("    expected");
            loaded_pred.print("    got     ");
            all_match = false;
        }
    }

    std::printf("  Predictions match: %s\n\n", all_match ? "YES" : "NO");
    std::remove(path);
    return save_ok && load_ok && all_match;
}

// ── Test 2: Conv network round-trip ──

static bool test_conv_roundtrip() {
    std::printf("=== Conv Network Save/Load ===\n");
    std::mt19937 rng(123);

    Network net;
    net.add_conv(1, 8, 8, 4, 3, 2, Activation::ReLU, rng);
    net.add_dense(4 * 4 * 4, 16, Activation::ReLU, rng);
    net.add_dense(16, 3, Activation::None, rng);
    net.set_output(OutputMode::Softmax, LossType::CrossEntropy);

    // Train briefly
    std::normal_distribution<float> dist(0.f, 1.f);
    for (int i = 0; i < 100; i++) {
        Vec input(64);
        for (int j = 0; j < 64; j++) input[j] = dist(rng);
        Vec target(3, 0.f);
        target[i % 3] = 1.f;
        net.train_step(input, target, 0.005f);
    }

    // Get predictions before save
    std::vector<Vec> test_inputs, expected;
    for (int i = 0; i < 20; i++) {
        Vec input(64);
        for (int j = 0; j < 64; j++) input[j] = dist(rng);
        test_inputs.push_back(input);
        expected.push_back(net.predict(input));
    }

    const char* path = "/tmp/miniml_test_conv.bin";
    bool save_ok = save_network(net, path);
    std::printf("  Save: %s\n", save_ok ? "OK" : "FAILED");

    Network loaded;
    bool load_ok = load_network(loaded, path);
    std::printf("  Load: %s\n", load_ok ? "OK" : "FAILED");

    if (!save_ok || !load_ok) return false;

    std::printf("  Layer count: saved=%zu loaded=%zu\n",
                net.layers.size(), loaded.layers.size());

    // Verify
    bool all_match = true;
    for (size_t i = 0; i < test_inputs.size(); i++) {
        Vec loaded_pred = loaded.predict(test_inputs[i]);
        if (!vecs_equal(expected[i], loaded_pred)) {
            std::printf("  MISMATCH at test input %zu!\n", i);
            all_match = false;
        }
    }

    std::printf("  Predictions match: %s\n\n", all_match ? "YES" : "NO");
    std::remove(path);
    return save_ok && load_ok && all_match;
}

// ── Test 3: Network with quantize layer round-trip ──

static bool test_quantize_roundtrip() {
    std::printf("=== Quantize Network Save/Load ===\n");
    std::mt19937 rng(99);

    Network net;
    net.add_dense(8, 4, Activation::Sigmoid, rng);
    net.add_quantize(4, 16);
    net.add_dense(4, 8, Activation::None, rng);
    net.set_output(OutputMode::Sigmoid, LossType::MSE);

    // Train briefly (autoencoder-style)
    std::uniform_real_distribution<float> dist(0.f, 1.f);
    for (int i = 0; i < 200; i++) {
        Vec input(8);
        for (int j = 0; j < 8; j++) input[j] = dist(rng);
        net.train_step(input, input, 0.01f);
    }

    // Get predictions
    std::vector<Vec> test_inputs, expected;
    for (int i = 0; i < 20; i++) {
        Vec input(8);
        for (int j = 0; j < 8; j++) input[j] = dist(rng);
        test_inputs.push_back(input);
        expected.push_back(net.predict(input));
    }

    const char* path = "/tmp/miniml_test_quantize.bin";
    bool save_ok = save_network(net, path);
    std::printf("  Save: %s\n", save_ok ? "OK" : "FAILED");

    Network loaded;
    bool load_ok = load_network(loaded, path);
    std::printf("  Load: %s\n", load_ok ? "OK" : "FAILED");

    if (!save_ok || !load_ok) return false;

    std::printf("  Layer count: saved=%zu loaded=%zu\n",
                net.layers.size(), loaded.layers.size());

    // Verify the quantize layer config was preserved
    loaded.summary();

    bool all_match = true;
    for (size_t i = 0; i < test_inputs.size(); i++) {
        Vec loaded_pred = loaded.predict(test_inputs[i]);
        if (!vecs_equal(expected[i], loaded_pred)) {
            std::printf("  MISMATCH at test input %zu!\n", i);
            all_match = false;
        }
    }

    std::printf("  Predictions match: %s\n\n", all_match ? "YES" : "NO");
    std::remove(path);
    return save_ok && load_ok && all_match;
}

// ── Test 4: Error handling ──

static bool test_error_handling() {
    std::printf("=== Error Handling ===\n");
    bool all_ok = true;

    // Load from nonexistent file
    {
        Network net;
        bool ok = load_network(net, "/tmp/miniml_nonexistent_file.bin");
        std::printf("  Load nonexistent file: %s\n", !ok ? "correctly failed" : "SHOULD HAVE FAILED");
        if (ok) all_ok = false;
    }

    // Load from truncated file
    {
        const char* path = "/tmp/miniml_test_truncated.bin";
        FILE* f = std::fopen(path, "wb");
        if (f) {
            // Write just the magic, nothing else
            uint32_t magic = 0x4D4C4E4E;
            std::fwrite(&magic, sizeof(magic), 1, f);
            std::fclose(f);

            Network net;
            bool ok = load_network(net, path);
            std::printf("  Load truncated file: %s\n", !ok ? "correctly failed" : "SHOULD HAVE FAILED");
            if (ok) all_ok = false;
            std::remove(path);
        }
    }

    // Load from file with wrong magic
    {
        const char* path = "/tmp/miniml_test_badmagic.bin";
        FILE* f = std::fopen(path, "wb");
        if (f) {
            uint32_t bad_magic = 0xDEADBEEF;
            uint32_t zeros[4] = {0, 0, 0, 0};
            std::fwrite(&bad_magic, sizeof(bad_magic), 1, f);
            std::fwrite(zeros, sizeof(zeros), 1, f);
            std::fclose(f);

            Network net;
            bool ok = load_network(net, path);
            std::printf("  Load bad magic: %s\n", !ok ? "correctly failed" : "SHOULD HAVE FAILED");
            if (ok) all_ok = false;
            std::remove(path);
        }
    }

    std::printf("  Error handling: %s\n\n", all_ok ? "ALL PASSED" : "SOME FAILED");
    return all_ok;
}

// ── Test 5: File size sanity check ──

static bool test_file_size() {
    std::printf("=== File Size Check ===\n");
    std::mt19937 rng(42);

    Network net;
    net.add_dense(10, 20, Activation::ReLU, rng);
    net.add_dense(20, 5, Activation::None, rng);
    net.set_output(OutputMode::Softmax, LossType::CrossEntropy);

    const char* path = "/tmp/miniml_test_size.bin";
    save_network(net, path);

    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long size = std::ftell(f);
    std::fclose(f);

    // Expected: header (5 * 4 = 20 bytes)
    //   Dense 10->20: type(4) + config(3*4=12) + W(10*20*4=800) + b(20*4=80) = 896
    //   Dense 20->5:  type(4) + config(3*4=12) + W(20*5*4=400) + b(5*4=20) = 436
    // Total: 20 + 896 + 436 = 1352 bytes
    long expected = 20 + (4 + 12 + 800 + 80) + (4 + 12 + 400 + 20);

    std::printf("  File size: %ld bytes (expected %ld)\n", size, expected);
    std::printf("  Match: %s\n\n", (size == expected) ? "YES" : "NO");

    std::remove(path);
    return size == expected;
}

int main() {
    int pass = 0, fail = 0;

    if (test_dense_roundtrip())    pass++; else fail++;
    if (test_conv_roundtrip())     pass++; else fail++;
    if (test_quantize_roundtrip()) pass++; else fail++;
    if (test_error_handling())     pass++; else fail++;
    if (test_file_size())          pass++; else fail++;

    std::printf("=== RESULTS: %d passed, %d failed ===\n", pass, fail);
    return fail;
}
