// tiny math helpers for the transformer, no deps
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace minfer {

// row-major matrix, rows x cols
struct Mat {
    int rows = 0;
    int cols = 0;
    std::vector<float> w;

    float at(int r, int c) const { return w[(size_t)r * cols + c]; }
};

// y = W x
inline void matvec(const Mat& m, const float* x, float* y) {
    for (int r = 0; r < m.rows; r++) {
        const float* row = &m.w[(size_t)r * m.cols];
        float s = 0;
        for (int c = 0; c < m.cols; c++) s += row[c] * x[c];
        y[r] = s;
    }
}

// x = x / rms(x) * gamma
inline void rmsnorm(const float* x, const float* gamma, int n, float eps, float* out) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * gamma[i];
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }

// softmax in place, max subtracted for stability
inline void softmax(float* x, int n) {
    float m = x[0];
    for (int i = 1; i < n; i++) m = std::max(m, x[i]);
    float s = 0;
    for (int i = 0; i < n; i++) { x[i] = std::exp(x[i] - m); s += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= s;
}

// rotate pairs in place, rotary position embedding
inline void rope(float* x, int pos, int hd, float theta = 10000.0f) {
    for (int i = 0; i < hd; i += 2) {
        float freq = 1.0f / std::pow(theta, (float)i / (float)hd);
        float ang = (float)pos * freq;
        float c = std::cos(ang), s = std::sin(ang);
        float x0 = x[i], x1 = x[i + 1];
        x[i] = x0 * c - x1 * s;
        x[i + 1] = x0 * s + x1 * c;
    }
}

// greedy argmax
inline int argmax(const float* x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}

// sample one token from logits with temp, top-k, top-p
inline int sample_token(const float* logits, int n, float temp, int top_k, float top_p, std::mt19937_64& rng) {
    if (temp <= 0) return argmax(logits, n);
    std::vector<float> p(logits, logits + n);
    for (int i = 0; i < n; i++) p[i] /= temp;
    if (top_k > 0 && top_k < n) {
        std::vector<int> idx(n);
        for (int i = 0; i < n; i++) idx[i] = i;
        std::nth_element(idx.begin(), idx.begin() + top_k, idx.end(),
            [&](int a, int b) { return p[a] > p[b]; });
        float cut = p[idx[top_k]];
        for (int i = 0; i < n; i++) if (p[i] < cut) p[i] = -1e30f;
    }
    softmax(p.data(), n);
    if (top_p > 0 && top_p < 1.0f) {
        std::vector<int> idx(n);
        for (int i = 0; i < n; i++) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return p[a] > p[b]; });
        float cum = 0;
        for (int t = 0; t < n; t++) {
            cum += p[idx[t]];
            if (cum >= top_p) {
                for (int u = t + 1; u < n; u++) p[idx[u]] = 0;
                break;
            }
        }
    }
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    float r = uni(rng);
    float cum = 0;
    for (int i = 0; i < n; i++) {
        cum += p[i];
        if (r < cum) return i;
    }
    return n - 1;
}

} // namespace minfer
