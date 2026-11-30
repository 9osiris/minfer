// tiny transformer: weights, checkpoint format, kv cache, generate
#pragma once

#include <string>
#include <vector>
#include "minfer.h"

namespace minfer {

struct Config {
    int vocab = 256;
    int d = 128;
    int layers = 2;
    int heads = 4;
    int mlp = 512;
    int max_ctx = 256;
    float eps = 1e-5f;

    int head_dim() const { return d / heads; }
    bool valid() const {
        return vocab > 0 && d > 0 && layers > 0 && heads > 0 && mlp > 0
            && max_ctx > 0 && d % heads == 0 && head_dim() % 2 == 0 && eps > 0;
    }
};

struct LayerW {
    Mat wq, wk, wv, wo; // d x d
    Mat w1, w3;         // mlp x d
    Mat w2;             // d x mlp
    std::vector<float> attn_norm; // d
    std::vector<float> mlp_norm;  // d
};

struct Weights {
    Config cfg;
    Mat tok_emb; // vocab x d, also the lm head (tied)
    std::vector<float> final_norm; // d
    std::vector<LayerW> layers;

    void random_init(const Config& c, uint64_t seed);
    bool save(const std::string& path) const;
    bool load(const std::string& path);
    long param_count() const;
};

class Transformer {
public:
    explicit Transformer(Weights w);
    const Config& config() const { return w_.cfg; }

    // full forward, logits for the last token, empty when tokens empty
    std::vector<float> forward(const std::vector<int>& tokens);
    // incremental decode, call reset() first
    void reset();
    // one token in, logits for it out, empty past max_ctx
    std::vector<float> step(int tok);
    int pos() const { return pos_; }

    std::vector<int> generate(const std::vector<int>& prompt, int n, float temp, int top_k, float top_p, uint64_t seed);

private:
    std::vector<float> step_impl(int tok);
    Weights w_;
    std::vector<std::vector<float>> k_cache_; // per layer: max_ctx * d
    std::vector<std::vector<float>> v_cache_;
    int pos_ = 0;
};

} // namespace minfer
