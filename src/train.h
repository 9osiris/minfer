// training for the tiny transformer: full backprop and adam
#pragma once

#include <cstdint>
#include <vector>
#include "model.h"

namespace minfer {

// grads mirror weights, same shapes, all zeros
struct Grads {
    Mat tok_emb; // vocab x d
    std::vector<float> final_norm; // d
    std::vector<LayerW> layers;

    void init_like(const Weights& w);
    void zero();
    void scale(float s);
};

struct TrainConfig {
    int seq_len = 64;
    int batch = 8;
    int steps = 100;
    float lr = 0.005f;
    int log_every = 10; // 0 means quiet
    uint64_t seed = 42;
};

struct TrainResult {
    float first_loss = 0;
    float last_loss = 0;
};

// mean cross entropy of seq under w, no side effects
float sequence_loss(const Weights& w, const std::vector<int>& seq);

// loss of seq, grads added into g (init_like first, zero between steps)
float compute_grads(const Weights& w, const std::vector<int>& seq, Grads& g);

// one adam step in place, m and v hold optimizer state, sized by param_count
void adam_step(Weights& w, const Grads& g, std::vector<float>& m,
               std::vector<float>& v, int step, float lr);

// train w on data (raw bytes as tokens), returns first and last mean loss
TrainResult train_model(Weights& w, const std::vector<int>& data, const TrainConfig& tc);

} // namespace minfer
