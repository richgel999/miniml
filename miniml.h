#pragma once
// miniml.h -- Single-header neural network library for experimentation.
//
// C++17, no exceptions, no iostream, no RTTI required.
// Everything is float32, row-major, contiguous.
//
// Fixes vs. prior version:
//   - predict() does NOT corrupt backprop cache (separate non-caching path)
//   - train_step() zeros gradients before accumulating (consistent with train_batch)
//   - Last layer activation must be None when using output_mode; asserted at add time
//   - loss_gradient asserts on unsupported combos (linear+CE) instead of silent zeros
//   - Vec::max_val() asserts non-empty
//   - All element-wise ops assert matching dimensions
//   - apply() is a template (no std::function overhead)
//   - All output uses printf, no iostream/iomanip
//   - ASCII-only strings (no UTF-8 arrows)

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cassert>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <memory>

namespace miniml {

// ============================================================================
//  Vec -- 1D contiguous float array
// ============================================================================

struct Vec {
    std::vector<float> data;

    Vec() = default;
    explicit Vec(size_t n, float val = 0.f) : data(n, val) {}
    Vec(std::initializer_list<float> il) : data(il) {}

    size_t size()  const { return data.size(); }
    bool   empty() const { return data.empty(); }
    float& operator[](size_t i)       { assert(i < size()); return data[i]; }
    float  operator[](size_t i) const { assert(i < size()); return data[i]; }
    float* ptr()             { return data.data(); }
    const float* ptr() const { return data.data(); }

    void fill(float v) { std::fill(data.begin(), data.end(), v); }
    void resize(size_t n, float v = 0.f) { data.resize(n, v); }

    // -- Element-wise ops (all assert matching size) --

    Vec operator+(const Vec& o) const {
        assert(size() == o.size());
        Vec r(size());
        for (size_t i = 0; i < size(); i++) r[i] = data[i] + o[i];
        return r;
    }
    Vec operator-(const Vec& o) const {
        assert(size() == o.size());
        Vec r(size());
        for (size_t i = 0; i < size(); i++) r[i] = data[i] - o[i];
        return r;
    }
    Vec operator*(const Vec& o) const {
        assert(size() == o.size());
        Vec r(size());
        for (size_t i = 0; i < size(); i++) r[i] = data[i] * o[i];
        return r;
    }
    Vec operator*(float s) const {
        Vec r(size());
        for (size_t i = 0; i < size(); i++) r[i] = data[i] * s;
        return r;
    }

    Vec& operator+=(const Vec& o) { assert(size() == o.size()); for (size_t i = 0; i < size(); i++) data[i] += o[i]; return *this; }
    Vec& operator-=(const Vec& o) { assert(size() == o.size()); for (size_t i = 0; i < size(); i++) data[i] -= o[i]; return *this; }
    Vec& operator*=(float s)      { for (size_t i = 0; i < size(); i++) data[i] *= s; return *this; }

    // Fused: this[i] += other[i] * s.  Avoids allocating a temporary.
    void add_scaled(const Vec& o, float s) {
        assert(size() == o.size());
        for (size_t i = 0; i < size(); i++) data[i] += o[i] * s;
    }

    float dot(const Vec& o) const {
        assert(size() == o.size());
        float s = 0.f;
        for (size_t i = 0; i < size(); i++) s += data[i] * o[i];
        return s;
    }

    float sum() const {
        return std::accumulate(data.begin(), data.end(), 0.f);
    }

    float max_val() const {
        assert(!empty());
        return *std::max_element(data.begin(), data.end());
    }

    // Apply a function element-wise (template, zero overhead).
    template<typename Fn>
    Vec apply(Fn fn) const {
        Vec r(size());
        for (size_t i = 0; i < size(); i++) r[i] = fn(data[i]);
        return r;
    }

    void print(const char* label = nullptr) const {
        if (label) std::printf("%s: ", label);
        std::printf("[");
        for (size_t i = 0; i < size(); i++) {
            if (i) std::printf(", ");
            std::printf("%.4f", (double)data[i]);
        }
        std::printf("]\n");
    }
};

inline Vec operator*(float s, const Vec& v) { return v * s; }

// ============================================================================
//  Mat -- 2D row-major float array (rows x cols)
// ============================================================================

struct Mat {
    size_t rows = 0, cols = 0;
    std::vector<float> data;

    Mat() = default;
    Mat(size_t r, size_t c, float val = 0.f) : rows(r), cols(c), data(r * c, val) {}

    size_t numel() const { return rows * cols; }
    float& operator()(size_t r, size_t c)       { assert(r < rows && c < cols); return data[r * cols + c]; }
    float  operator()(size_t r, size_t c) const { assert(r < rows && c < cols); return data[r * cols + c]; }
    float* ptr()             { return data.data(); }
    const float* ptr() const { return data.data(); }

    void fill(float v) { std::fill(data.begin(), data.end(), v); }
    void resize(size_t r, size_t c, float v = 0.f) {
        rows = r; cols = c; data.assign(r * c, v);
    }

    Vec row(size_t i) const {
        assert(i < rows);
        Vec v(cols);
        std::memcpy(v.ptr(), &data[i * cols], cols * sizeof(float));
        return v;
    }

    void set_row(size_t i, const Vec& v) {
        assert(i < rows);
        assert(v.size() == cols);
        std::memcpy(&data[i * cols], v.ptr(), cols * sizeof(float));
    }

    // -- Matrix-vector multiply: y = M * x  (rows x cols . cols -> rows) --
    Vec mul(const Vec& x) const {
        assert(x.size() == cols);
        Vec y(rows);
        for (size_t r = 0; r < rows; r++) {
            float s = 0.f;
            for (size_t c = 0; c < cols; c++) s += (*this)(r, c) * x[c];
            y[r] = s;
        }
        return y;
    }

    // -- Matrix-matrix multiply: C = A * B --
    Mat mul(const Mat& B) const {
        assert(cols == B.rows);
        Mat C(rows, B.cols);
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < cols; k++) {
                float a = (*this)(r, k);
                for (size_t c = 0; c < B.cols; c++)
                    C(r, c) += a * B(k, c);
            }
        return C;
    }

    Mat T() const {
        Mat t(cols, rows);
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < cols; c++)
                t(c, r) = (*this)(r, c);
        return t;
    }

    // -- Element-wise ops (assert matching dimensions) --

    Mat operator+(const Mat& o) const {
        assert(rows == o.rows && cols == o.cols);
        Mat r(rows, cols);
        for (size_t i = 0; i < numel(); i++) r.data[i] = data[i] + o.data[i];
        return r;
    }
    Mat operator-(const Mat& o) const {
        assert(rows == o.rows && cols == o.cols);
        Mat r(rows, cols);
        for (size_t i = 0; i < numel(); i++) r.data[i] = data[i] - o.data[i];
        return r;
    }
    Mat operator*(float s) const {
        Mat r(rows, cols);
        for (size_t i = 0; i < numel(); i++) r.data[i] = data[i] * s;
        return r;
    }

    Mat& operator+=(const Mat& o) {
        assert(rows == o.rows && cols == o.cols);
        for (size_t i = 0; i < numel(); i++) data[i] += o.data[i];
        return *this;
    }
    Mat& operator-=(const Mat& o) {
        assert(rows == o.rows && cols == o.cols);
        for (size_t i = 0; i < numel(); i++) data[i] -= o.data[i];
        return *this;
    }
    Mat& operator*=(float s) {
        for (size_t i = 0; i < numel(); i++) data[i] *= s;
        return *this;
    }

    // Fused: this[i] += other[i] * s.  Avoids allocating a temporary.
    void add_scaled(const Mat& o, float s) {
        assert(rows == o.rows && cols == o.cols);
        for (size_t i = 0; i < numel(); i++) data[i] += o.data[i] * s;
    }

    void print(const char* label = nullptr) const {
        if (label) std::printf("%s:\n", label);
        for (size_t r = 0; r < rows; r++) {
            std::printf("  [");
            for (size_t c = 0; c < cols; c++) {
                if (c) std::printf(", ");
                std::printf("%.4f", (double)(*this)(r, c));
            }
            std::printf("]\n");
        }
    }
};

inline Mat operator*(float s, const Mat& m) { return m * s; }

// -- Outer product: a(m) x b(n) -> M(m x n) --
inline Mat outer(const Vec& a, const Vec& b) {
    Mat m(a.size(), b.size());
    for (size_t r = 0; r < a.size(); r++)
        for (size_t c = 0; c < b.size(); c++)
            m(r, c) = a[r] * b[c];
    return m;
}

// -- M^T * x without materializing the transpose --
inline Vec mul_transpose(const Mat& M, const Vec& x) {
    assert(x.size() == M.rows);
    Vec y(M.cols);
    for (size_t c = 0; c < M.cols; c++) {
        float s = 0.f;
        for (size_t r = 0; r < M.rows; r++) s += M(r, c) * x[r];
        y[c] = s;
    }
    return y;
}

// -- Initialization --
// Xavier (Glorot): stddev = sqrt(2 / (fan_in + fan_out)).
// For weight matrix W(n_out x n_in): fan_in = cols, fan_out = rows.
// Good default for sigmoid/tanh.
inline void xavier_init(Mat& m, std::mt19937& rng) {
    float scale = std::sqrt(2.0f / (float)(m.rows + m.cols));
    std::normal_distribution<float> dist(0.f, scale);
    for (size_t i = 0; i < m.numel(); i++) m.data[i] = dist(rng);
}

// He: for ReLU. fan_in = cols (because W is n_out x n_in).
inline void he_init(Mat& m, size_t fan_in, std::mt19937& rng) {
    float scale = std::sqrt(2.0f / (float)fan_in);
    std::normal_distribution<float> dist(0.f, scale);
    for (size_t i = 0; i < m.numel(); i++) m.data[i] = dist(rng);
}

// ============================================================================
//  Enums
// ============================================================================

enum class Activation { None, ReLU, Sigmoid, Tanh };
enum class OutputMode { Linear, Sigmoid, Softmax };
enum class LossType   { MSE, BinaryCrossEntropy, CrossEntropy };

inline const char* activation_name(Activation a) {
    switch (a) {
        case Activation::ReLU:    return "ReLU";
        case Activation::Sigmoid: return "Sigmoid";
        case Activation::Tanh:    return "Tanh";
        default:                  return "None";
    }
}

inline const char* output_mode_name(OutputMode m) {
    switch (m) {
        case OutputMode::Sigmoid: return "Sigmoid";
        case OutputMode::Softmax: return "Softmax";
        default:                  return "Linear";
    }
}

inline const char* loss_type_name(LossType l) {
    switch (l) {
        case LossType::BinaryCrossEntropy: return "BinaryCE";
        case LossType::CrossEntropy:       return "CrossEntropy";
        default:                           return "MSE";
    }
}

// ============================================================================
//  Activation helpers
// ============================================================================

inline Vec apply_activation(const Vec& z, Activation act) {
    switch (act) {
        case Activation::ReLU:
            return z.apply([](float x) { return x > 0.f ? x : 0.f; });
        case Activation::Sigmoid:
            return z.apply([](float x) { return 1.f / (1.f + std::exp(-x)); });
        case Activation::Tanh:
            return z.apply([](float x) { return std::tanh(x); });
        default:
            return z;
    }
}

inline Vec activation_derivative(const Vec& z, const Vec& a, Activation act) {
    assert(z.size() == a.size());
    size_t n = z.size();
    Vec d(n);
    switch (act) {
        case Activation::ReLU:
            for (size_t i = 0; i < n; i++) d[i] = z[i] > 0.f ? 1.f : 0.f;
            break;
        case Activation::Sigmoid:
            for (size_t i = 0; i < n; i++) d[i] = a[i] * (1.f - a[i]);
            break;
        case Activation::Tanh:
            for (size_t i = 0; i < n; i++) d[i] = 1.f - a[i] * a[i];
            break;
        default:
            d.fill(1.f);
            break;
    }
    return d;
}

// ============================================================================
//  Output activation
// ============================================================================

inline Vec apply_output(const Vec& z, OutputMode mode) {
    switch (mode) {
        case OutputMode::Sigmoid:
            return z.apply([](float x) { return 1.f / (1.f + std::exp(-x)); });
        case OutputMode::Softmax: {
            assert(!z.empty());
            float mx = z.max_val();
            Vec e = z.apply([mx](float x) { return std::exp(x - mx); });
            float s = e.sum();
            assert(s > 0.f);
            return e * (1.f / s);
        }
        default:
            return z;
    }
}

// ============================================================================
//  Loss functions
// ============================================================================

inline float compute_loss(const Vec& pred, const Vec& target, LossType loss) {
    assert(pred.size() == target.size());
    size_t n = pred.size();
    switch (loss) {
        case LossType::MSE: {
            float s = 0.f;
            for (size_t i = 0; i < n; i++) {
                float d = pred[i] - target[i];
                s += d * d;
            }
            return s / (float)n;
        }
        case LossType::BinaryCrossEntropy: {
            // -sum[ y*log(p) + (1-y)*log(1-p) ] / n
            float s = 0.f;
            for (size_t i = 0; i < n; i++) {
                float p = std::max(std::min(pred[i], 1.f - 1e-7f), 1e-7f);
                s -= target[i] * std::log(p) + (1.f - target[i]) * std::log(1.f - p);
            }
            return s / (float)n;
        }
        case LossType::CrossEntropy: {
            // -sum[ y*log(p) ]  (categorical, for use with softmax + one-hot targets)
            float s = 0.f;
            for (size_t i = 0; i < n; i++) {
                float p = std::max(pred[i], 1e-7f);
                s -= target[i] * std::log(p);
            }
            return s;
        }
        default:
            assert(false);  // unreachable: all LossType values handled
            return 0.f;
    }
}

// dL/d(pre-output-activation) -- gradient fed into the last layer's backward.
//
// Supported combinations and their gradients:
//   Linear  + MSE             : 2/n * (pred - target)
//   Sigmoid + MSE             : 2/n * (pred - target) * pred * (1 - pred)
//   Sigmoid + BinaryCE        : (pred - target) / n   [simplified]
//   Softmax + CrossEntropy    : pred - target          [simplified]
//
// The simplified forms for sigmoid+BCE and softmax+CE already account
// for the output activation derivative -- no separate chain rule needed.
inline Vec loss_gradient(const Vec& pred, const Vec& target,
                         LossType loss, OutputMode out_mode) {
    assert(pred.size() == target.size());
    size_t n = pred.size();
    Vec grad(n);

    if (loss == LossType::CrossEntropy) {
        // Categorical cross-entropy: only valid with softmax
        assert(out_mode == OutputMode::Softmax);
        for (size_t i = 0; i < n; i++) grad[i] = pred[i] - target[i];
        return grad;
    }

    if (loss == LossType::BinaryCrossEntropy) {
        // Binary cross-entropy: only valid with sigmoid
        // Simplified gradient: (pred - target) / n
        // (The 1/n matches the 1/n normalization in compute_loss)
        assert(out_mode == OutputMode::Sigmoid);
        for (size_t i = 0; i < n; i++) grad[i] = (pred[i] - target[i]) / (float)n;
        return grad;
    }

    // MSE
    assert(loss == LossType::MSE);

    if (out_mode == OutputMode::Sigmoid) {
        // Chain rule through sigmoid: dL/dz = dL/dsig * dsig/dz
        for (size_t i = 0; i < n; i++)
            grad[i] = 2.f * (pred[i] - target[i]) / (float)n * pred[i] * (1.f - pred[i]);
        return grad;
    }

    // Linear + MSE
    assert(out_mode == OutputMode::Linear);
    for (size_t i = 0; i < n; i++) grad[i] = 2.f * (pred[i] - target[i]) / (float)n;
    return grad;
}

// ============================================================================
//  Layer -- abstract base
// ============================================================================

struct Layer {
    virtual ~Layer() = default;

    // Forward pass (caches intermediate values needed for backward).
    virtual Vec forward(const Vec& input) = 0;

    // Forward pass for inference only (does NOT touch cached state).
    virtual Vec forward_infer(const Vec& input) const = 0;

    // Backward: takes dL/d(output), returns dL/d(input). Accumulates param grads.
    virtual Vec backward(const Vec& grad_output) = 0;

    virtual void update(float /*lr*/) {}
    virtual void zero_grad() {}

    virtual size_t input_size()  const = 0;
    virtual size_t output_size() const = 0;
    virtual size_t param_count() const { return 0; }

    // Print layer description to buf. Returns chars written.
    virtual int describe(char* buf, size_t buf_size) const = 0;

    // What activation does this layer apply? Used by Network::set_output()
    // to guard against misconfiguration. Default: None.
    virtual Activation activation() const { return Activation::None; }

    // Layer type tag for serialization.
    enum class Type : uint32_t { Dense = 1, Conv = 2, Quantize = 3 };
    virtual Type layer_type() const = 0;
};

// ============================================================================
//  DenseLayer -- fully connected
//  y = activation(W * x + b)
//  W: (n_out x n_in),  b: (n_out),  x: (n_in),  y: (n_out)
// ============================================================================

struct DenseLayer : Layer {
    size_t n_in, n_out;
    Activation act;

    // Parameters
    Mat W;   // (n_out x n_in)
    Vec b;   // (n_out)

    // Gradient accumulators
    Mat dW;  // (n_out x n_in)
    Vec db;  // (n_out)

    // Cached values for backprop (only written by forward(), not forward_infer())
    Vec cached_input;  // x
    Vec cached_z;      // W*x + b   (pre-activation)
    Vec cached_a;      // act(z)    (post-activation)

    size_t grad_count = 0;

    DenseLayer(size_t in, size_t out, Activation activation, std::mt19937& rng)
        : n_in(in), n_out(out), act(activation),
          W(out, in), b(out, 0.f),
          dW(out, in, 0.f), db(out, 0.f)
    {
        if (act == Activation::ReLU) {
            he_init(W, /*fan_in=*/in, rng);
        } else {
            xavier_init(W, rng);
        }
    }

    Vec forward(const Vec& input) override {
        assert(input.size() == n_in);
        cached_input = input;
        cached_z = W.mul(input) + b;
        cached_a = apply_activation(cached_z, act);
        return cached_a;
    }

    Vec forward_infer(const Vec& input) const override {
        assert(input.size() == n_in);
        Vec z = W.mul(input) + b;
        return apply_activation(z, act);
    }

    Vec backward(const Vec& grad_output) override {
        assert(grad_output.size() == n_out);
        assert(cached_input.size() == n_in);  // ensure forward() was called

        // dL/dz = dL/da * da/dz
        Vec dz = grad_output * activation_derivative(cached_z, cached_a, act);

        // Accumulate parameter gradients:  dL/dW += dz (x) x^T
        dW += outer(dz, cached_input);
        db += dz;
        grad_count++;

        // Propagate: dL/dx = W^T * dz
        return mul_transpose(W, dz);
    }

    // Apply SGD step. Gradients are averaged over the number of backward()
    // calls since the last zero_grad(). This means both train_step() (1 sample)
    // and train_batch() (N samples) produce correctly scaled updates without
    // the caller needing to adjust lr for batch size.
    void update(float lr) override {
        if (grad_count > 0) {
            float scale = -lr / (float)grad_count;
            W.add_scaled(dW, scale);
            b.add_scaled(db, scale);
        }
    }

    void zero_grad() override {
        dW.fill(0.f);
        db.fill(0.f);
        grad_count = 0;
    }

    size_t input_size()  const override { return n_in; }
    size_t output_size() const override { return n_out; }
    size_t param_count() const override { return n_in * n_out + n_out; }

    int describe(char* buf, size_t buf_size) const override {
        return std::snprintf(buf, buf_size, "Dense(%zu -> %zu, %s)",
                             n_in, n_out, activation_name(act));
    }

    Activation activation() const override { return act; }
    Type layer_type() const override { return Type::Dense; }
};

// ============================================================================
//  ConvLayer -- 2D convolution via im2col
//
//  Input:  flat Vec in CHW order (channels, height, width)
//  Output: flat Vec in CHW order (n_filters, out_h, out_w)
//
//  The convolution is converted to a matrix multiply using im2col:
//    1. Extract all (kernel x kernel x in_channels) patches into rows of a matrix
//    2. Multiply: output = col * W^T, where W is (n_filters x patch_size)
//    3. Add bias per filter, apply activation, flatten to Vec
//
//  Border handling: clamp-to-edge (duplicate border pixels).
//  Stride controls spatial downsampling (stride=2 halves each dimension).
// ============================================================================

// Compute output dimension for one axis with clamp-to-edge padding.
// With clamp-to-edge, the input is not extended -- the kernel just reads
// clamped values at the borders. This means the output dimension depends
// only on input size and stride, not on kernel size. The kernel size
// affects which input pixels each patch reads (in im2col), but not how
// many output positions there are.
// Result: ceil(in_dim / stride). Stride=1 preserves size, stride=2 halves it.
inline size_t conv_out_dim(size_t in_dim, size_t kernel, size_t stride) {
    assert(in_dim > 0 && kernel > 0 && stride > 0);
    assert(kernel % 2 == 1);  // only odd kernels (3x3, 5x5, etc.)
    (void)kernel;  // kernel affects patch content, not output count
    return (in_dim + stride - 1) / stride;
}

// im2col: extract patches from a CHW image into a matrix.
// Output: Mat of shape (n_patches, kernel * kernel * channels)
// Each row is one flattened patch. Patches are in row-major spatial order.
// Border uses clamp-to-edge.
inline Mat im2col(const Vec& input, size_t channels, size_t h, size_t w,
                  size_t kernel, size_t stride) {
    assert(input.size() == channels * h * w);
    assert(kernel % 2 == 1);

    size_t out_h = conv_out_dim(h, kernel, stride);
    size_t out_w = conv_out_dim(w, kernel, stride);
    size_t patch_size = kernel * kernel * channels;
    int pad = (int)(kernel / 2);  // e.g., 1 for 3x3, 2 for 5x5

    Mat col(out_h * out_w, patch_size);

    size_t row = 0;
    for (size_t oy = 0; oy < out_h; oy++) {
        for (size_t ox = 0; ox < out_w; ox++) {
            // Center of this patch in the input
            int cy = (int)(oy * stride);
            int cx = (int)(ox * stride);

            size_t col_idx = 0;
            for (size_t c = 0; c < channels; c++) {
                for (int ky = -pad; ky <= pad; ky++) {
                    for (int kx = -pad; kx <= pad; kx++) {
                        // Clamp-to-edge
                        int sy = cy + ky;
                        int sx = cx + kx;
                        if (sy < 0) sy = 0;
                        if (sy >= (int)h) sy = (int)h - 1;
                        if (sx < 0) sx = 0;
                        if (sx >= (int)w) sx = (int)w - 1;

                        col(row, col_idx) = input[c * h * w + (size_t)sy * w + (size_t)sx];
                        col_idx++;
                    }
                }
            }
            assert(col_idx == patch_size);
            row++;
        }
    }
    assert(row == out_h * out_w);
    return col;
}

// col2im: scatter patch gradients back to an input-shaped Vec.
// grad_col: (n_patches, patch_size) -- same shape as im2col output.
// Accumulates into the output (handles overlapping patches from clamp-to-edge).
inline Vec col2im(const Mat& grad_col, size_t channels, size_t h, size_t w,
                  size_t kernel, size_t stride) {
    size_t out_h = conv_out_dim(h, kernel, stride);
    size_t out_w = conv_out_dim(w, kernel, stride);
    int pad = (int)(kernel / 2);

    assert(grad_col.rows == out_h * out_w);
    assert(grad_col.cols == kernel * kernel * channels);

    Vec grad_input(channels * h * w, 0.f);

    size_t row = 0;
    for (size_t oy = 0; oy < out_h; oy++) {
        for (size_t ox = 0; ox < out_w; ox++) {
            int cy = (int)(oy * stride);
            int cx = (int)(ox * stride);

            size_t col_idx = 0;
            for (size_t c = 0; c < channels; c++) {
                for (int ky = -pad; ky <= pad; ky++) {
                    for (int kx = -pad; kx <= pad; kx++) {
                        int sy = cy + ky;
                        int sx = cx + kx;
                        if (sy < 0) sy = 0;
                        if (sy >= (int)h) sy = (int)h - 1;
                        if (sx < 0) sx = 0;
                        if (sx >= (int)w) sx = (int)w - 1;

                        grad_input[c * h * w + (size_t)sy * w + (size_t)sx] += grad_col(row, col_idx);
                        col_idx++;
                    }
                }
            }
            assert(col_idx == kernel * kernel * channels);
            row++;
        }
    }
    assert(row == out_h * out_w);
    return grad_input;
}

struct ConvLayer : Layer {
    size_t in_c, in_h, in_w;        // input channels, height, width
    size_t n_filters;                // number of output filters (= output channels)
    size_t kernel;                   // kernel size (odd: 3, 5, etc.)
    size_t stride;                   // stride (1 = same size, 2 = halve)
    Activation act;

    size_t out_h, out_w;             // computed output spatial dims
    size_t patch_size;               // kernel * kernel * in_c

    // Parameters
    Mat W;   // (n_filters x patch_size)
    Vec b;   // (n_filters)

    // Gradient accumulators
    Mat dW;  // (n_filters x patch_size)
    Vec db;  // (n_filters)

    // Cached for backprop
    Mat cached_col;   // im2col output: (n_patches x patch_size)
    Vec cached_z;     // pre-activation: (n_filters * out_h * out_w)
    Vec cached_a;     // post-activation

    size_t grad_count = 0;

    ConvLayer(size_t in_channels, size_t in_height, size_t in_width,
              size_t filters, size_t kern, size_t strd,
              Activation activation, std::mt19937& rng)
        : in_c(in_channels), in_h(in_height), in_w(in_width),
          n_filters(filters), kernel(kern), stride(strd), act(activation)
    {
        assert(kern % 2 == 1);    // odd kernels only
        assert(strd >= 1);
        assert(in_h > 0 && in_w > 0 && in_c > 0 && filters > 0);

        out_h = conv_out_dim(in_h, kernel, stride);
        out_w = conv_out_dim(in_w, kernel, stride);
        patch_size = kernel * kernel * in_c;

        W.resize(n_filters, patch_size, 0.f);
        b.resize(n_filters, 0.f);
        dW.resize(n_filters, patch_size, 0.f);
        db.resize(n_filters, 0.f);

        // He init with fan_in = patch_size (number of inputs per neuron)
        if (act == Activation::ReLU) {
            he_init(W, /*fan_in=*/patch_size, rng);
        } else {
            xavier_init(W, rng);
        }
    }

    Vec forward(const Vec& input) override {
        assert(input.size() == in_c * in_h * in_w);

        cached_col = im2col(input, in_c, in_h, in_w, kernel, stride);
        // cached_col: (n_patches x patch_size), W: (n_filters x patch_size)
        // output = cached_col * W^T => (n_patches x n_filters)
        Mat out = cached_col.mul(W.T());

        size_t n_patches = out_h * out_w;
        assert(out.rows == n_patches && out.cols == n_filters);

        // Add bias and flatten to CHW Vec
        // out is in (spatial, filters) order; we need CHW = (filters, spatial)
        Vec z(n_filters * n_patches);
        for (size_t f = 0; f < n_filters; f++) {
            for (size_t p = 0; p < n_patches; p++) {
                z[f * n_patches + p] = out(p, f) + b[f];
            }
        }

        cached_z = z;
        cached_a = apply_activation(z, act);
        return cached_a;
    }

    Vec forward_infer(const Vec& input) const override {
        assert(input.size() == in_c * in_h * in_w);

        Mat col = im2col(input, in_c, in_h, in_w, kernel, stride);
        Mat out = col.mul(W.T());

        size_t n_patches = out_h * out_w;
        Vec z(n_filters * n_patches);
        for (size_t f = 0; f < n_filters; f++) {
            for (size_t p = 0; p < n_patches; p++) {
                z[f * n_patches + p] = out(p, f) + b[f];
            }
        }

        return apply_activation(z, act);
    }

    Vec backward(const Vec& grad_output) override {
        size_t n_patches = out_h * out_w;
        assert(grad_output.size() == n_filters * n_patches);
        assert(cached_col.rows == n_patches);  // ensure forward() was called

        // Gradient through activation
        Vec dz = grad_output * activation_derivative(cached_z, cached_a, act);

        // Reshape dz from CHW vec (n_filters, n_patches) to Mat (n_patches, n_filters)
        Mat dz_mat(n_patches, n_filters);
        for (size_t f = 0; f < n_filters; f++) {
            for (size_t p = 0; p < n_patches; p++) {
                dz_mat(p, f) = dz[f * n_patches + p];
            }
        }

        // Parameter gradients:
        // dW += dz_mat^T * cached_col => (n_filters x n_patches) * (n_patches x patch_size) = (n_filters x patch_size)
        dW += dz_mat.T().mul(cached_col);

        // db += sum of dz across spatial positions, per filter
        for (size_t f = 0; f < n_filters; f++) {
            float s = 0.f;
            for (size_t p = 0; p < n_patches; p++) s += dz_mat(p, f);
            db[f] += s;
        }
        grad_count++;

        // Input gradient:
        // grad_col = dz_mat * W => (n_patches x n_filters) * (n_filters x patch_size) = (n_patches x patch_size)
        Mat grad_col = dz_mat.mul(W);

        // col2im scatters patch gradients back to input shape
        return col2im(grad_col, in_c, in_h, in_w, kernel, stride);
    }

    // Same averaging pattern as DenseLayer.
    void update(float lr) override {
        if (grad_count > 0) {
            float scale = -lr / (float)grad_count;
            W.add_scaled(dW, scale);
            b.add_scaled(db, scale);
        }
    }

    void zero_grad() override {
        dW.fill(0.f);
        db.fill(0.f);
        grad_count = 0;
    }

    size_t input_size()  const override { return in_c * in_h * in_w; }
    size_t output_size() const override { return n_filters * out_h * out_w; }
    size_t param_count() const override { return n_filters * patch_size + n_filters; }

    int describe(char* buf, size_t buf_size) const override {
        return std::snprintf(buf, buf_size,
            "Conv(%zux%zu, %zu->%zu filters, stride %zu, %zux%zux%zu -> %zux%zux%zu, %s)",
            kernel, kernel, in_c, n_filters, stride,
            in_c, in_h, in_w, n_filters, out_h, out_w,
            activation_name(act));
    }

    Activation activation() const override { return act; }
    Type layer_type() const override { return Type::Conv; }
};

// ============================================================================
//  QuantizeLayer -- simulate fixed-point quantization with straight-through
//
//  Forward:  clamp input to [0,1], round to nearest quantization level.
//  Backward: straight-through estimator (pass gradient unchanged).
//
//  This layer has NO trainable parameters. It simulates the effect of
//  storing values at reduced precision (e.g., 4-bit = 16 levels,
//  8-bit = 256 levels). The preceding layer should use sigmoid activation
//  to bound values to [0,1] before quantization.
//
//  The straight-through estimator means backprop treats the rounding as
//  if it didn't happen. The network learns to produce values that land
//  close to quantization grid points, minimizing the rounding error.
//
//  Optionally, each position can have a different number of levels
//  (non-uniform bit allocation). Pass a single int for uniform levels,
//  or a vector for per-position levels.
// ============================================================================

struct QuantizeLayer : Layer {
    size_t n;                      // number of values (= input size = output size)
    std::vector<int> levels;       // quantization levels per position (e.g., 16 for 4-bit)
    bool enabled = true;           // can disable quantization for comparison experiments

    // Uniform quantization: all positions get the same number of levels.
    QuantizeLayer(size_t size, int uniform_levels)
        : n(size), levels(size, uniform_levels)
    {
        assert(size > 0);
        assert(uniform_levels >= 2);  // at least 2 levels (binary)
    }

    // Per-position quantization: each position gets its own level count.
    QuantizeLayer(size_t size, const std::vector<int>& per_position_levels)
        : n(size), levels(per_position_levels)
    {
        assert(size > 0);
        assert(per_position_levels.size() == size);
        for (size_t i = 0; i < size; i++) assert(per_position_levels[i] >= 2);
    }

    Vec forward(const Vec& input) override {
        assert(input.size() == n);
        if (!enabled) return input;

        Vec out(n);
        for (size_t i = 0; i < n; i++) {
            float v = input[i];
            // Clamp to [0, 1]
            if (v < 0.f) v = 0.f;
            if (v > 1.f) v = 1.f;
            // Round to nearest quantization level
            float scale = (float)(levels[i] - 1);
            out[i] = std::round(v * scale) / scale;
        }
        return out;
    }

    Vec forward_infer(const Vec& input) const override {
        assert(input.size() == n);
        if (!enabled) return input;

        Vec out(n);
        for (size_t i = 0; i < n; i++) {
            float v = input[i];
            if (v < 0.f) v = 0.f;
            if (v > 1.f) v = 1.f;
            float scale = (float)(levels[i] - 1);
            out[i] = std::round(v * scale) / scale;
        }
        return out;
    }

    // Straight-through estimator: gradient passes through unchanged.
    // The network learns to produce values near quantization grid points.
    Vec backward(const Vec& grad_output) override {
        assert(grad_output.size() == n);
        return grad_output;
    }

    // No parameters, no update, no zero_grad needed.
    size_t input_size()  const override { return n; }
    size_t output_size() const override { return n; }

    int describe(char* buf, size_t buf_size) const override {
        // Check if all levels are the same
        bool uniform = true;
        for (size_t i = 1; i < levels.size(); i++) {
            if (levels[i] != levels[0]) { uniform = false; break; }
        }
        if (uniform) {
            return std::snprintf(buf, buf_size, "Quantize(%zu, %d levels%s)",
                                 n, levels[0], enabled ? "" : ", DISABLED");
        }
        return std::snprintf(buf, buf_size, "Quantize(%zu, mixed levels%s)",
                             n, enabled ? "" : ", DISABLED");
    }

    Type layer_type() const override { return Type::Quantize; }
};

// ============================================================================
//  Network -- sequential stack of layers
// ============================================================================

struct Network {
    std::vector<std::unique_ptr<Layer>> layers;
    OutputMode output_mode = OutputMode::Linear;
    LossType   loss_type   = LossType::MSE;

    // Add a generic layer. Asserts dimension compatibility.
    void add(std::unique_ptr<Layer> layer) {
        if (!layers.empty()) {
            assert(layers.back()->output_size() == layer->input_size());
        }
        layers.push_back(std::move(layer));
    }

    // Convenience: add a dense layer.
    // NOTE: if this is the final layer before a non-Linear output_mode, its
    // activation MUST be None. set_output() enforces this after the fact, but
    // you can also just pass Activation::None here for the last layer.
    void add_dense(size_t in, size_t out, Activation act, std::mt19937& rng) {
        add(std::make_unique<DenseLayer>(in, out, act, rng));
    }

    // Convenience: add a convolutional layer.
    void add_conv(size_t in_c, size_t in_h, size_t in_w,
                  size_t filters, size_t kernel, size_t stride,
                  Activation act, std::mt19937& rng) {
        add(std::make_unique<ConvLayer>(in_c, in_h, in_w, filters, kernel, stride, act, rng));
    }

    // Convenience: add a quantization layer (uniform levels).
    // Typically placed after a sigmoid-activated dense layer.
    void add_quantize(size_t size, int levels) {
        add(std::make_unique<QuantizeLayer>(size, levels));
    }

    // Convenience: add a quantization layer (per-position levels).
    void add_quantize(size_t size, const std::vector<int>& per_position_levels) {
        add(std::make_unique<QuantizeLayer>(size, per_position_levels));
    }

    // Set output mode and loss. Only these combinations are supported:
    //   Linear  + MSE              (regression)
    //   Sigmoid + MSE              (bounded regression)
    //   Sigmoid + BinaryCE         (binary/multi-label classification)
    //   Softmax + CrossEntropy     (multi-class classification)
    //
    // The last layer's activation must be None when using a non-linear
    // output mode, because the combined gradients already account for
    // the output nonlinearity.
    void set_output(OutputMode om, LossType lt) {
        // Enforce valid pairings
        bool valid = false;
        if (om == OutputMode::Linear  && lt == LossType::MSE)                valid = true;
        if (om == OutputMode::Sigmoid && lt == LossType::MSE)                valid = true;
        if (om == OutputMode::Sigmoid && lt == LossType::BinaryCrossEntropy) valid = true;
        if (om == OutputMode::Softmax && lt == LossType::CrossEntropy)       valid = true;
        assert(valid);
        (void)valid;

        output_mode = om;
        loss_type = lt;
        if (om != OutputMode::Linear) {
            assert(!layers.empty());
            assert(layers.back()->activation() == Activation::None);
        }
    }

    // -- Forward (training): caches intermediate state for backward --
    Vec forward(const Vec& input) {
        assert(!layers.empty());
        Vec x = input;
        for (auto& layer : layers) x = layer->forward(x);
        return apply_output(x, output_mode);
    }

    // -- Forward (inference): does NOT touch cached state --
    // Safe to call between training steps (e.g., for test-set evaluation)
    // without corrupting gradient computation.
    Vec predict(const Vec& input) const {
        assert(!layers.empty());
        Vec x = input;
        for (auto& layer : layers) x = layer->forward_infer(x);
        return apply_output(x, output_mode);
    }

    // -- Single-sample SGD step --
    float train_step(const Vec& input, const Vec& target, float lr) {
        // Zero grads first (consistent with train_batch)
        for (auto& layer : layers) layer->zero_grad();

        Vec pred = forward(input);
        float loss_val = compute_loss(pred, target, loss_type);

        Vec grad = loss_gradient(pred, target, loss_type, output_mode);
        for (int i = (int)layers.size() - 1; i >= 0; i--) {
            grad = layers[i]->backward(grad);
        }

        for (auto& layer : layers) {
            layer->update(lr);
            layer->zero_grad();
        }
        return loss_val;
    }

    // -- Mini-batch SGD: accumulate gradients across samples, then update --
    float train_batch(const std::vector<Vec>& inputs,
                      const std::vector<Vec>& targets,
                      float lr) {
        assert(inputs.size() == targets.size());
        assert(!inputs.empty());

        for (auto& layer : layers) layer->zero_grad();

        float total_loss = 0.f;
        for (size_t i = 0; i < inputs.size(); i++) {
            Vec pred = forward(inputs[i]);
            total_loss += compute_loss(pred, targets[i], loss_type);
            Vec grad = loss_gradient(pred, targets[i], loss_type, output_mode);
            for (int l = (int)layers.size() - 1; l >= 0; l--) {
                grad = layers[l]->backward(grad);
            }
        }

        for (auto& layer : layers) {
            layer->update(lr);
            layer->zero_grad();
        }

        return total_loss / (float)inputs.size();
    }

    void summary() const {
        std::printf("Network summary:\n");
        size_t total = 0;
        char buf[256];
        for (size_t i = 0; i < layers.size(); i++) {
            size_t p = layers[i]->param_count();
            total += p;
            layers[i]->describe(buf, sizeof(buf));
            std::printf("  [%zu] %s  params=%zu\n", i, buf, p);
        }
        std::printf("  Output: %s\n", output_mode_name(output_mode));
        std::printf("  Loss:   %s\n", loss_type_name(loss_type));
        std::printf("  Total parameters: %zu\n", total);
    }
};

// ============================================================================
//  Serialization -- save/load a trained network to/from a binary file
//
//  Format (all values native endianness):
//    Header:
//      uint32_t magic        = 0x4D4C4E4E ("MLNN")
//      uint32_t version      = 1
//      uint32_t output_mode  (enum cast to uint32)
//      uint32_t loss_type    (enum cast to uint32)
//      uint32_t layer_count
//    Per layer:
//      uint32_t layer_type   (Layer::Type enum)
//      ... layer-specific config and weights (see below)
//
//  DenseLayer:
//      uint32_t n_in, n_out, activation
//      float[n_out * n_in]  W (row-major)
//      float[n_out]         b
//
//  ConvLayer:
//      uint32_t in_c, in_h, in_w, n_filters, kernel, stride, activation
//      float[n_filters * kernel * kernel * in_c]  W (row-major)
//      float[n_filters]                           b
//
//  QuantizeLayer:
//      uint32_t n, enabled
//      int32_t[n]  levels (per-position)
//
//  Uses C-style fopen/fwrite/fread/fclose with error checking.
//  Returns true on success, false on failure.
// ============================================================================

inline constexpr uint32_t MINIML_MAGIC   = 0x4D4C4E4E;  // "MLNN"
inline constexpr uint32_t MINIML_VERSION = 1;

// ── Helper: write/read with error checking ──

inline bool write_u32(FILE* f, uint32_t v) { return std::fwrite(&v, sizeof(v), 1, f) == 1; }
inline bool write_i32(FILE* f, int32_t v)  { return std::fwrite(&v, sizeof(v), 1, f) == 1; }
inline bool write_floats(FILE* f, const float* data, size_t count) {
    return std::fwrite(data, sizeof(float), count, f) == count;
}

inline bool read_u32(FILE* f, uint32_t* v) { return std::fread(v, sizeof(*v), 1, f) == 1; }
inline bool read_i32(FILE* f, int32_t* v)  { return std::fread(v, sizeof(*v), 1, f) == 1; }
inline bool read_floats(FILE* f, float* data, size_t count) {
    return std::fread(data, sizeof(float), count, f) == count;
}

// ── Save ──

inline bool save_network(const Network& net, const char* path) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;

    // Header
    bool ok = true;
    ok = ok && write_u32(f, MINIML_MAGIC);
    ok = ok && write_u32(f, MINIML_VERSION);
    ok = ok && write_u32(f, (uint32_t)net.output_mode);
    ok = ok && write_u32(f, (uint32_t)net.loss_type);
    ok = ok && write_u32(f, (uint32_t)net.layers.size());

    // Layers
    for (size_t i = 0; i < net.layers.size() && ok; i++) {
        const Layer& layer = *net.layers[i];
        ok = ok && write_u32(f, (uint32_t)layer.layer_type());

        switch (layer.layer_type()) {
            case Layer::Type::Dense: {
                const auto& d = static_cast<const DenseLayer&>(layer);
                ok = ok && write_u32(f, (uint32_t)d.n_in);
                ok = ok && write_u32(f, (uint32_t)d.n_out);
                ok = ok && write_u32(f, (uint32_t)d.act);
                ok = ok && write_floats(f, d.W.ptr(), d.W.numel());
                ok = ok && write_floats(f, d.b.ptr(), d.b.size());
                break;
            }
            case Layer::Type::Conv: {
                const auto& c = static_cast<const ConvLayer&>(layer);
                ok = ok && write_u32(f, (uint32_t)c.in_c);
                ok = ok && write_u32(f, (uint32_t)c.in_h);
                ok = ok && write_u32(f, (uint32_t)c.in_w);
                ok = ok && write_u32(f, (uint32_t)c.n_filters);
                ok = ok && write_u32(f, (uint32_t)c.kernel);
                ok = ok && write_u32(f, (uint32_t)c.stride);
                ok = ok && write_u32(f, (uint32_t)c.act);
                ok = ok && write_floats(f, c.W.ptr(), c.W.numel());
                ok = ok && write_floats(f, c.b.ptr(), c.b.size());
                break;
            }
            case Layer::Type::Quantize: {
                const auto& q = static_cast<const QuantizeLayer&>(layer);
                ok = ok && write_u32(f, (uint32_t)q.n);
                ok = ok && write_u32(f, (uint32_t)(q.enabled ? 1 : 0));
                for (size_t j = 0; j < q.n && ok; j++) {
                    ok = ok && write_i32(f, (int32_t)q.levels[j]);
                }
                break;
            }
            default:
                ok = false;  // unknown layer type
                break;
        }
    }

    std::fclose(f);
    if (!ok) std::remove(path);  // don't leave a corrupt file on disk
    return ok;
}

// ── Load ──
// Reconstructs the full network from a saved file.
// A dummy RNG is used for layer construction (weights are overwritten immediately).

inline bool load_network(Network& net, const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;

    bool ok = true;
    uint32_t magic = 0, version = 0, out_mode = 0, loss_t = 0, layer_count = 0;

    ok = ok && read_u32(f, &magic);
    ok = ok && read_u32(f, &version);
    ok = ok && read_u32(f, &out_mode);
    ok = ok && read_u32(f, &loss_t);
    ok = ok && read_u32(f, &layer_count);

    if (!ok || magic != MINIML_MAGIC || version != MINIML_VERSION) {
        std::fclose(f);
        return false;
    }

    // Validate enum ranges
    if (out_mode > (uint32_t)OutputMode::Softmax) { std::fclose(f); return false; }
    if (loss_t > (uint32_t)LossType::CrossEntropy) { std::fclose(f); return false; }

    OutputMode loaded_om = (OutputMode)out_mode;
    LossType   loaded_lt = (LossType)loss_t;

    // Validate output/loss pairing (same rules as set_output)
    {
        bool valid = false;
        if (loaded_om == OutputMode::Linear  && loaded_lt == LossType::MSE)                valid = true;
        if (loaded_om == OutputMode::Sigmoid && loaded_lt == LossType::MSE)                valid = true;
        if (loaded_om == OutputMode::Sigmoid && loaded_lt == LossType::BinaryCrossEntropy) valid = true;
        if (loaded_om == OutputMode::Softmax && loaded_lt == LossType::CrossEntropy)       valid = true;
        if (!valid) { std::fclose(f); return false; }
    }

    // Load layers into a temporary vector -- only commit to net on full success
    std::vector<std::unique_ptr<Layer>> temp_layers;
    std::mt19937 dummy_rng(0);

    for (uint32_t i = 0; i < layer_count && ok; i++) {
        uint32_t type_tag = 0;
        ok = ok && read_u32(f, &type_tag);
        if (!ok) break;

        switch ((Layer::Type)type_tag) {
            case Layer::Type::Dense: {
                uint32_t n_in = 0, n_out = 0, act = 0;
                ok = ok && read_u32(f, &n_in);
                ok = ok && read_u32(f, &n_out);
                ok = ok && read_u32(f, &act);
                if (!ok) break;

                // Validate activation enum range
                if (act > (uint32_t)Activation::Tanh) { ok = false; break; }

                auto layer = std::make_unique<DenseLayer>(
                    (size_t)n_in, (size_t)n_out, (Activation)act, dummy_rng);

                ok = ok && read_floats(f, layer->W.ptr(), layer->W.numel());
                ok = ok && read_floats(f, layer->b.ptr(), layer->b.size());
                if (ok) temp_layers.push_back(std::move(layer));
                break;
            }
            case Layer::Type::Conv: {
                uint32_t in_c = 0, in_h = 0, in_w = 0;
                uint32_t n_filters = 0, kernel = 0, stride = 0, act = 0;
                ok = ok && read_u32(f, &in_c);
                ok = ok && read_u32(f, &in_h);
                ok = ok && read_u32(f, &in_w);
                ok = ok && read_u32(f, &n_filters);
                ok = ok && read_u32(f, &kernel);
                ok = ok && read_u32(f, &stride);
                ok = ok && read_u32(f, &act);
                if (!ok) break;

                // Validate activation and conv constraints
                if (act > (uint32_t)Activation::Tanh) { ok = false; break; }
                if (kernel == 0 || kernel % 2 == 0) { ok = false; break; }
                if (stride == 0) { ok = false; break; }
                if (in_c == 0 || in_h == 0 || in_w == 0 || n_filters == 0) { ok = false; break; }

                auto layer = std::make_unique<ConvLayer>(
                    (size_t)in_c, (size_t)in_h, (size_t)in_w,
                    (size_t)n_filters, (size_t)kernel, (size_t)stride,
                    (Activation)act, dummy_rng);

                ok = ok && read_floats(f, layer->W.ptr(), layer->W.numel());
                ok = ok && read_floats(f, layer->b.ptr(), layer->b.size());
                if (ok) temp_layers.push_back(std::move(layer));
                break;
            }
            case Layer::Type::Quantize: {
                uint32_t n = 0, enabled_u32 = 0;
                ok = ok && read_u32(f, &n);
                ok = ok && read_u32(f, &enabled_u32);
                if (!ok) break;
                if (n == 0) { ok = false; break; }

                std::vector<int> levels(n);
                for (uint32_t j = 0; j < n && ok; j++) {
                    int32_t lv = 0;
                    ok = ok && read_i32(f, &lv);
                    if (lv < 2) { ok = false; break; }
                    levels[j] = (int)lv;
                }
                if (!ok) break;

                auto layer = std::make_unique<QuantizeLayer>((size_t)n, levels);
                layer->enabled = (enabled_u32 != 0);
                if (ok) temp_layers.push_back(std::move(layer));
                break;
            }
            default:
                ok = false;
                break;
        }
    }

    std::fclose(f);

    // Validate layer chain dimensions
    if (ok) {
        for (size_t i = 1; i < temp_layers.size(); i++) {
            if (temp_layers[i-1]->output_size() != temp_layers[i]->input_size()) {
                ok = false;
                break;
            }
        }
    }

    // Validate last-layer activation compatibility with output mode
    if (ok && loaded_om != OutputMode::Linear && !temp_layers.empty()) {
        if (temp_layers.back()->activation() != Activation::None) {
            ok = false;
        }
    }

    // Only commit to net on full success -- original net is untouched on failure
    if (ok) {
        net.layers = std::move(temp_layers);
        net.output_mode = loaded_om;
        net.loss_type = loaded_lt;
    }

    return ok;
}

} // namespace miniml
