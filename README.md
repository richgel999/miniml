*Note: This is just some experimental code I put together with Claude and OpenAI. Use at your own risk, it's not been tested by a human yet for anything.*

# miniml

A compact, single-header C++17 neural network library for experimentation. No external dependencies, no exceptions, no RTTI, no iostream. Everything is float32, row-major, contiguous. Builds clean on Linux (gcc/clang) and Windows (MSVC).

## Quick Start

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build .
```

Or using the newer CMake form:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

On Windows with Visual Studio:

```bash
mkdir build && cd build
cmake .. -G "Visual Studio 17 2022"
cmake --build . --config Release
```

Binaries go to `build/bin/`.

Or just include `miniml.h` in your own project — it's a single header with no dependencies beyond the C++ standard library.

## What's In the Library

Everything lives in `miniml.h` inside the `miniml` namespace. The library has four main components:

**Linear algebra** (`Vec` and `Mat`): contiguous float arrays with element-wise operations, matrix-vector multiply, matrix-matrix multiply, transpose, outer product, and dot product. All operations assert dimension compatibility.

**Layers**: composable building blocks that implement forward, backward, and parameter update.

- `DenseLayer` — fully connected layer with configurable activation
- `ConvLayer` — 2D convolution via im2col, with configurable kernel size, stride, and activation. Uses clamp-to-edge border handling.
- `QuantizeLayer` — simulates fixed-point quantization with straight-through gradient estimation. No trainable parameters. Supports uniform or per-position quantization levels.

**Network**: a sequential stack of layers with training and inference methods.

**Activations, losses, and output modes**: ReLU, Sigmoid, Tanh activations. MSE, Binary Cross-Entropy, and Categorical Cross-Entropy losses. Linear, Sigmoid, and Softmax output modes.

## Building a Network

```cpp
#include "miniml.h"
using namespace miniml;

std::mt19937 rng(42);  // reproducible initialization

Network net;
net.add_dense(784, 128, Activation::ReLU, rng);
net.add_dense(128, 64, Activation::ReLU, rng);
net.add_dense(64, 10, Activation::None, rng);
net.set_output(OutputMode::Softmax, LossType::CrossEntropy);

net.summary();  // prints architecture and parameter counts
```

The last layer before a non-linear output mode (Softmax or Sigmoid) must use `Activation::None`. The library asserts this.

## Supported Output/Loss Combinations

| Output Mode | Loss Type | Use Case |
|---|---|---|
| Linear | MSE | Regression |
| Sigmoid | MSE | Bounded regression (e.g., pixel values) |
| Sigmoid | BinaryCrossEntropy | Binary or multi-label classification |
| Softmax | CrossEntropy | Multi-class classification |

Other combinations are rejected by `set_output()`. The gradients for each supported combination are implemented explicitly and documented in the source.

## Training

Single sample:

```cpp
float loss = net.train_step(input, target, learning_rate);
```

Mini-batch (recommended):

```cpp
float loss = net.train_batch(inputs, targets, learning_rate);
```

Both methods zero gradients before accumulating, update parameters, then zero gradients again. The layer internally averages gradients over the batch, so the learning rate doesn't need to be adjusted for batch size.

## Inference

```cpp
Vec output = net.predict(input);
```

`predict()` uses a separate non-caching forward path that does not corrupt the backpropagation state. It's safe to call between training steps for test-set evaluation.

## Convolutional Layers

Input and output are flat `Vec` objects in CHW order (channels, height, width).

```cpp
// 1 channel, 28x28 input, 8 filters, 3x3 kernel, stride 2, ReLU
net.add_conv(1, 28, 28, 8, 3, 2, Activation::ReLU, rng);
// Output: 8 channels, 14x14 = 8*14*14 = 1568 values

// Follow with a dense layer (sizes must match)
net.add_dense(1568, 64, Activation::ReLU, rng);
```

The convolution uses clamp-to-edge border handling (duplicate border pixels, not zero padding). Stride controls spatial downsampling: stride 1 preserves dimensions, stride 2 halves them. Only odd kernel sizes are supported (3, 5, 7, etc.).

**Note:** when chaining layers, `Network::add()` only checks that the total flat size matches between consecutive layers, not the logical (C,H,W) shape. This means it's possible to connect layers with the right element count but the wrong spatial interpretation. Be careful to match conv output dimensions when wiring up conv-to-conv or conv-to-dense connections.

## Quantization Layer

Simulates storing bottleneck values at reduced precision. Place after a sigmoid-activated layer that bounds values to [0,1].

```cpp
// Encoder
net.add_dense(64, 8, Activation::Sigmoid, rng);  // bottleneck, bounded [0,1]
net.add_quantize(8, 16);                          // 4-bit: 16 levels

// Decoder
net.add_dense(8, 64, Activation::ReLU, rng);
```

The forward pass clamps to [0,1] and rounds to the nearest quantization grid point. The backward pass uses the straight-through estimator (STE): gradients pass through the rounding unchanged. This is deterministic fake quantization, not noise-based quantization. The network learns to produce values that land on grid points.

Uniform quantization (all positions get the same levels):

```cpp
net.add_quantize(8, 16);  // 8 values, 16 levels each (4-bit)
```

Per-position quantization (different precision per coefficient):

```cpp
net.add_quantize(8, {32, 32, 16, 16, 8, 8, 4, 4});  // more bits for important positions
```

## Serialization

Save a trained network to a binary file and load it back. Uses C-style file I/O with error checking. Native endianness (not portable across architectures, but simple and robust on the same machine).

```cpp
// Save after training
bool ok = save_network(net, "model.bin");

// Load into a new network
Network loaded;
bool ok = load_network(loaded, "model.bin");

// Use for inference — predictions will be bit-exact identical
Vec output = loaded.predict(input);
```

The format stores a magic number and version for validation, the network's output mode and loss type, and for each layer its type tag, configuration, and trained weights. QuantizeLayer configuration (levels, enabled flag) is preserved. Gradient accumulators and cached state are not saved — only what's needed for inference.

`load_network` validates the magic number, version, and layer dimension chain. It returns false on any failure (file not found, truncated, corrupted, wrong format) and leaves the network empty. It never crashes on bad input.

All three layer types are supported: DenseLayer, ConvLayer, and QuantizeLayer.

## Initialization

Dense and conv layers automatically select the appropriate initialization:

- **He initialization** for ReLU activations: `stddev = sqrt(2 / fan_in)`
- **Xavier initialization** for Sigmoid/Tanh/None: `stddev = sqrt(2 / (fan_in + fan_out))`

The `std::mt19937` RNG is passed to each layer constructor for reproducibility.

## Assertions

The library uses `assert()` extensively for safety during development. All of these compile away in release builds (`-DNDEBUG`). Protected operations include:

- Vec/Mat element access (bounds checking)
- All element-wise operations (dimension matching)
- Matrix multiply (inner dimension compatibility)
- Network layer chaining (output size matches next input size)
- Output/loss combination validity
- Last layer activation compatibility with output mode
- Forward before backward (cached state exists)
- Empty network (forward/predict on network with no layers)

## Examples

### Core functionality

**`xor.cpp`** — XOR classification. The simplest possible non-linear problem. Verifies that a small dense network with ReLU can learn a function that's impossible for a single linear layer. Uses Sigmoid output with MSE loss.

**`regression.cpp`** — Sine curve fitting. Trains a 1→32→16→1 dense network to approximate sin(x) over [0, 2π]. Uses Linear output with MSE loss. Demonstrates mini-batch training with random sampling.

**`classify.cpp`** — Three-class classification on synthetic 2D clusters. Uses Softmax output with Cross-Entropy loss. Reports test accuracy per epoch. Demonstrates the standard classification pipeline.

**`autoencoder.cpp`** — Bottleneck autoencoder. Compresses 8-dimensional one-hot vectors through a 3-dimensional bottleneck and reconstructs them. Input equals target. Demonstrates learned compression and the encoder/decoder architecture.

**`grad_check.cpp`** — Numerical gradient verification. Compares analytical gradients from backpropagation against finite-difference approximations for every weight and bias. This is the primary correctness test for the dense layer math.

### Function approximation

**`srgb.cpp`** — Train a network to approximate the linear-to-sRGB transfer function. Uses `sqrt(x)` as a second input feature to help with the power curve shape. Exhaustively validates all 100,000 test points against the exact formula and reports exact match rate, off-by-one rate, and worst-case error.

**`srgb_hybrid.cpp`** — Improved version that uses exact closed-form math for the linear segment below 0.0031308 and the network only for the power curve region above it. Also includes dogmatic training points at the exact quantization boundaries (the linear values corresponding to each sRGB byte value). Demonstrates hybrid approaches: use known math where it's cheap, learned approximation where it adds value.

### Convolutional networks

**`conv_test.cpp`** — Two-part conv validation. Part 1: numerical gradient check for a conv+dense network, verifying im2col/col2im correctness. Part 2: horizontal vs vertical stripe classification, comparing a conv network (170 params) against a dense network (1074 params) on the same spatial task.

**`conv_edges.cpp`** — Edge detection. Classifies 10×10 images by edge orientation (left/right/top/bottom bright region). Edge position varies randomly. Compares conv vs dense. The conv network reaches 100% accuracy faster with fewer parameters because 3×3 edge filters generalize across positions.

**`conv_digits.cpp`** — Digit recognition on a custom 8×8 bitmap font. Generates distorted versions of digits 0-9 (noise, pixel flips, shifts, brightness variation) and trains a two-layer CNN to classify them. Reports per-digit accuracy and shows ASCII art of predictions. The most demanding test — 10 classes, heavy distortion, small images.

### Quantization

**`quantize_test.cpp`** — Quantization layer validation. Part 1: verifies gradient flow through the quantize layer (straight-through estimator works). Part 2: trains autoencoders with quantized bottlenecks at different bit depths (8-bit, 4-bit, 2-bit, 1-bit) on synthetic 8×8 images and compares reconstruction quality. Shows ASCII art reconstructions.

### Serialization

**`serialize_test.cpp`** — Save/load round-trip tests. Trains dense, conv, and quantize networks, saves to binary files, loads into fresh networks, and verifies bit-exact identical predictions across 20 test inputs per network. Also tests error handling: nonexistent files, truncated files, and wrong magic numbers all fail gracefully. Verifies file sizes match expected byte counts.

## Design Decisions

**Single header**: easy to integrate, no build system complexity. Just `#include "miniml.h"`.

**No exceptions, no RTTI**: builds with `-fno-exceptions -fno-rtti` (or `/GR- /EHs-c-` on MSVC). Compatible with game engine and embedded coding standards.

**printf, not iostream**: all output uses `printf`/`snprintf`. No sticky formatting state, no operator<< overloads.

**Asserts, not error codes**: this is an experimentation library. Misuse should crash loudly during development, not return error codes that get ignored. All asserts compile away in release.

**Gradient averaging in the layer**: each layer averages accumulated gradients by the number of backward() calls since the last zero_grad(). This means the learning rate is independent of batch size — both `train_step` (1 sample) and `train_batch` (N samples) produce correctly scaled updates.

**Clamp-to-edge convolution**: border pixels are duplicated, not zero-padded. This avoids artificial edges at borders, which matters for texture-related work. It does not match the default padding behavior of PyTorch or TensorFlow.

**im2col for convolution**: converts the convolution into a matrix multiply, reusing the existing `Mat::mul`. Correctness and clarity over performance — the patch matrix duplicates data but the conv becomes a single matmul that's easy to verify.

## What This Library Does Not Do

- GPU acceleration
- Automatic differentiation (gradients are hand-coded per layer type)
- Optimizers beyond vanilla SGD (no momentum, Adam, etc.)
- Batch normalization, dropout, or pooling layers
- Multi-threading
- Large-scale training

It's an experimentation framework for small models. For production ML, use PyTorch or TensorFlow. For understanding how neural networks work at the matrix level, or for training tiny learned predictors to embed in other software, this is the right tool.

## Extending the Library

Add a new layer by implementing the `Layer` interface:

```cpp
struct MyLayer : Layer {
    Vec forward(const Vec& input) override;             // cache what backward needs
    Vec forward_infer(const Vec& input) const override;  // no caching
    Vec backward(const Vec& grad_output) override;       // return dL/d(input)
    void update(float lr) override;                      // SGD step
    void zero_grad() override;                           // reset accumulators
    size_t input_size() const override;
    size_t output_size() const override;
    size_t param_count() const override;
    int describe(char* buf, size_t buf_size) const override;
    Activation activation() const override;              // if applicable
};
```

Then add it to a network with `net.add(std::make_unique<MyLayer>(...))`.

## License

Released under the MIT License.
