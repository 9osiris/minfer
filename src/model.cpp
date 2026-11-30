// transformer weights and forward pass
#include "model.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <utility>

namespace minfer {

namespace {

// one matrix of random values
Mat rand_mat(int rows, int cols, std::mt19937_64& rng, float scale) {
    Mat m;
    m.rows = rows;
    m.cols = cols;
    m.w.resize((size_t)rows * cols);
    std::normal_distribution<float> dist(0.0f, scale);
    for (size_t i = 0; i < m.w.size(); i++) m.w[i] = dist(rng);
    return m;
}

void write_f32(std::ofstream& f, float v) { f.write((const char*)&v, 4); }
void write_i32(std::ofstream& f, int32_t v) { f.write((const char*)&v, 4); }
void write_u32(std::ofstream& f, uint32_t v) { f.write((const char*)&v, 4); }

bool read_f32(std::ifstream& f, float& v) { return (bool)f.read((char*)&v, 4); }
bool read_i32(std::ifstream& f, int32_t& v) { return (bool)f.read((char*)&v, 4); }
bool read_u32(std::ifstream& f, uint32_t& v) { return (bool)f.read((char*)&v, 4); }

bool write_mat(std::ofstream& f, const Mat& m) {
    f.write((const char*)m.w.data(), (std::streamsize)(m.w.size() * 4));
    return (bool)f;
}

bool read_mat(std::ifstream& f, Mat& m) {
    m.w.resize((size_t)m.rows * m.cols);
    f.read((char*)m.w.data(), (std::streamsize)(m.w.size() * 4));
    return (bool)f;
}

bool write_vec(std::ofstream& f, const std::vector<float>& v) {
    f.write((const char*)v.data(), (std::streamsize)(v.size() * 4));
    return (bool)f;
}

bool read_vec(std::ifstream& f, std::vector<float>& v, size_t n) {
    v.resize(n);
    f.read((char*)v.data(), (std::streamsize)(n * 4));
    return (bool)f;
}

} // namespace

void Weights::random_init(const Config& c, uint64_t seed) {
    cfg = c;
    std::mt19937_64 rng(seed);
    tok_emb = rand_mat(c.vocab, c.d, rng, 0.02f);
    final_norm.assign(c.d, 1.0f);
    layers.resize(c.layers);
    for (int l = 0; l < c.layers; l++) {
        LayerW& lw = layers[l];
        float s = 1.0f / std::sqrt((float)c.d);
        lw.wq = rand_mat(c.d, c.d, rng, s);
        lw.wk = rand_mat(c.d, c.d, rng, s);
        lw.wv = rand_mat(c.d, c.d, rng, s);
        lw.wo = rand_mat(c.d, c.d, rng, s);
        float sm = 1.0f / std::sqrt((float)c.mlp);
        lw.w1 = rand_mat(c.mlp, c.d, rng, sm);
        lw.w3 = rand_mat(c.mlp, c.d, rng, sm);
        lw.w2 = rand_mat(c.d, c.mlp, rng, sm);
        lw.attn_norm.assign(c.d, 1.0f);
        lw.mlp_norm.assign(c.d, 1.0f);
    }
}

long Weights::param_count() const {
    long n = (long)tok_emb.w.size() + (long)final_norm.size();
    for (const LayerW& lw : layers) {
        n += (long)lw.wq.w.size() + lw.wk.w.size() + lw.wv.w.size() + lw.wo.w.size();
        n += (long)lw.w1.w.size() + lw.w3.w.size() + lw.w2.w.size();
        n += (long)lw.attn_norm.size() + lw.mlp_norm.size();
    }
    return n;
}

// checkpoint layout: magic MINF, u32 version, 6 x i32 config,
// f32 eps, then every float in fixed order, no padding
bool Weights::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write("MINF", 4);
    write_u32(f, 1);
    write_i32(f, cfg.vocab);
    write_i32(f, cfg.d);
    write_i32(f, cfg.layers);
    write_i32(f, cfg.heads);
    write_i32(f, cfg.mlp);
    write_i32(f, cfg.max_ctx);
    write_f32(f, cfg.eps);
    if (!write_mat(f, tok_emb)) return false;
    if (!write_vec(f, final_norm)) return false;
    for (const LayerW& lw : layers) {
        if (!write_vec(f, lw.attn_norm)) return false;
        if (!write_mat(f, lw.wq)) return false;
        if (!write_mat(f, lw.wk)) return false;
        if (!write_mat(f, lw.wv)) return false;
        if (!write_mat(f, lw.wo)) return false;
        if (!write_vec(f, lw.mlp_norm)) return false;
        if (!write_mat(f, lw.w1)) return false;
        if (!write_mat(f, lw.w3)) return false;
        if (!write_mat(f, lw.w2)) return false;
    }
    return (bool)f;
}

bool Weights::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4];
    if (!f.read(magic, 4)) return false;
    if (std::memcmp(magic, "MINF", 4) != 0) return false;
    uint32_t ver = 0;
    if (!read_u32(f, ver) || ver != 1) return false;
    Config c;
    int32_t v = 0;
    if (!read_i32(f, v)) return false;
    c.vocab = v;
    if (!read_i32(f, v)) return false;
    c.d = v;
    if (!read_i32(f, v)) return false;
    c.layers = v;
    if (!read_i32(f, v)) return false;
    c.heads = v;
    if (!read_i32(f, v)) return false;
    c.mlp = v;
    if (!read_i32(f, v)) return false;
    c.max_ctx = v;
    if (!read_f32(f, c.eps)) return false;
    if (!c.valid()) return false;
    cfg = c;
    tok_emb.rows = c.vocab;
    tok_emb.cols = c.d;
    if (!read_mat(f, tok_emb)) return false;
    if (!read_vec(f, final_norm, c.d)) return false;
    layers.resize(c.layers);
    for (int l = 0; l < c.layers; l++) {
        LayerW& lw = layers[l];
        if (!read_vec(f, lw.attn_norm, c.d)) return false;
        lw.wq.rows = c.d; lw.wq.cols = c.d;
        lw.wk.rows = c.d; lw.wk.cols = c.d;
        lw.wv.rows = c.d; lw.wv.cols = c.d;
        lw.wo.rows = c.d; lw.wo.cols = c.d;
        if (!read_mat(f, lw.wq)) return false;
        if (!read_mat(f, lw.wk)) return false;
        if (!read_mat(f, lw.wv)) return false;
        if (!read_mat(f, lw.wo)) return false;
        if (!read_vec(f, lw.mlp_norm, c.d)) return false;
        lw.w1.rows = c.mlp; lw.w1.cols = c.d;
        lw.w3.rows = c.mlp; lw.w3.cols = c.d;
        lw.w2.rows = c.d; lw.w2.cols = c.mlp;
        if (!read_mat(f, lw.w1)) return false;
        if (!read_mat(f, lw.w3)) return false;
        if (!read_mat(f, lw.w2)) return false;
    }
    // trailing bytes mean the file is not ours
    char extra = 0;
    if (f.read(&extra, 1)) return false;
    return true;
}

Transformer::Transformer(Weights w) : w_(std::move(w)) {
    const Config& c = w_.cfg;
    k_cache_.assign(c.layers, std::vector<float>((size_t)c.max_ctx * c.d, 0.0f));
    v_cache_.assign(c.layers, std::vector<float>((size_t)c.max_ctx * c.d, 0.0f));
}

void Transformer::reset() { pos_ = 0; }

std::vector<float> Transformer::forward(const std::vector<int>& tokens) {
    reset();
    std::vector<float> logits;
    for (int t : tokens) {
        logits = step(t);
        if (logits.empty()) break;
    }
    return logits;
}

std::vector<float> Transformer::step(int tok) {
    const Config& c = w_.cfg;
    if (tok < 0 || tok >= c.vocab) return {};
    if (pos_ >= c.max_ctx) return {};
    return step_impl(tok);
}

std::vector<float> Transformer::step_impl(int tok) {
    const Config& c = w_.cfg;
    int d = c.d, hd = c.head_dim();
    std::vector<float> x(d), tmp(d), xn(d);
    for (int i = 0; i < d; i++) x[i] = w_.tok_emb.at(tok, i);
    for (int l = 0; l < c.layers; l++) {
        const LayerW& lw = w_.layers[l];
        rmsnorm(x.data(), lw.attn_norm.data(), d, c.eps, xn.data());
        std::vector<float> q(d), k(d), v(d);
        matvec(lw.wq, xn.data(), q.data());
        matvec(lw.wk, xn.data(), k.data());
        matvec(lw.wv, xn.data(), v.data());
        for (int h = 0; h < c.heads; h++) {
            rope(&q[(size_t)h * hd], pos_, hd);
            rope(&k[(size_t)h * hd], pos_, hd);
        }
        float* kc = &k_cache_[l][(size_t)pos_ * d];
        float* vc = &v_cache_[l][(size_t)pos_ * d];
        for (int i = 0; i < d; i++) { kc[i] = k[i]; vc[i] = v[i]; }
        // causal attention over the cache, one head at a time
        std::vector<float> attn(d, 0.0f);
        std::vector<float> scores(pos_ + 1);
        float scale = 1.0f / std::sqrt((float)hd);
        for (int h = 0; h < c.heads; h++) {
            const float* qh = &q[(size_t)h * hd];
            for (int t = 0; t <= pos_; t++) {
                const float* kt = &k_cache_[l][(size_t)t * d + (size_t)h * hd];
                float s = 0;
                for (int i = 0; i < hd; i++) s += qh[i] * kt[i];
                scores[t] = s * scale;
            }
            softmax(scores.data(), pos_ + 1);
            float* out = &attn[(size_t)h * hd];
            for (int t = 0; t <= pos_; t++) {
                const float* vt = &v_cache_[l][(size_t)t * d + (size_t)h * hd];
                float a = scores[t];
                for (int i = 0; i < hd; i++) out[i] += a * vt[i];
            }
        }
        matvec(lw.wo, attn.data(), tmp.data());
        for (int i = 0; i < d; i++) x[i] += tmp[i];
        // swiglu mlp
        rmsnorm(x.data(), lw.mlp_norm.data(), d, c.eps, xn.data());
        std::vector<float> a(c.mlp), b(c.mlp);
        matvec(lw.w1, xn.data(), a.data());
        matvec(lw.w3, xn.data(), b.data());
        for (int i = 0; i < c.mlp; i++) a[i] = silu(a[i]) * b[i];
        matvec(lw.w2, a.data(), tmp.data());
        for (int i = 0; i < d; i++) x[i] += tmp[i];
    }
    rmsnorm(x.data(), w_.final_norm.data(), d, c.eps, xn.data());
    std::vector<float> logits(c.vocab);
    matvec(w_.tok_emb, xn.data(), logits.data());
    pos_++;
    return logits;
}

std::vector<int> Transformer::generate(const std::vector<int>& prompt, int n, float temp, int top_k, float top_p, uint64_t seed) {
    std::mt19937_64 rng(seed);
    reset();
    std::vector<float> logits;
    for (int t : prompt) {
        logits = step(t);
        if (logits.empty()) return {};
    }
    std::vector<int> out;
    for (int i = 0; i < n; i++) {
        if (logits.empty()) break;
        int tok = sample_token(logits.data(), (int)logits.size(), temp, top_k, top_p, rng);
        if (tok == 0) break; // byte 0 is eos
        out.push_back(tok);
        logits = step(tok);
    }
    return out;
}

} // namespace minfer
