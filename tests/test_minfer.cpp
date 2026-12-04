// checks for minfer
#include <cmath>
#include <cstdio>
#include <vector>
#include "model.h"
#include "minfer.h"
#include "train.h"

using namespace minfer;

static int passed = 0, failed = 0;

#define CHECK(cond) do { \
    if (cond) { passed++; } \
    else { failed++; std::printf("FAIL line %d: %s\n", __LINE__, #cond); } \
} while (0)

static bool near(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

static float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); i++) {
        float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

// weights with every matrix zero and every norm one, for known answers
static Weights zero_weights(const Config& c) {
    Weights w;
    w.cfg = c;
    w.tok_emb.rows = c.vocab;
    w.tok_emb.cols = c.d;
    w.tok_emb.w.assign((size_t)c.vocab * c.d, 0.0f);
    w.final_norm.assign(c.d, 1.0f);
    w.layers.resize(c.layers);
    for (int l = 0; l < c.layers; l++) {
        LayerW& lw = w.layers[l];
        lw.wq.rows = c.d; lw.wq.cols = c.d; lw.wq.w.assign((size_t)c.d * c.d, 0.0f);
        lw.wk.rows = c.d; lw.wk.cols = c.d; lw.wk.w.assign((size_t)c.d * c.d, 0.0f);
        lw.wv.rows = c.d; lw.wv.cols = c.d; lw.wv.w.assign((size_t)c.d * c.d, 0.0f);
        lw.wo.rows = c.d; lw.wo.cols = c.d; lw.wo.w.assign((size_t)c.d * c.d, 0.0f);
        lw.w1.rows = c.mlp; lw.w1.cols = c.d; lw.w1.w.assign((size_t)c.mlp * c.d, 0.0f);
        lw.w3.rows = c.mlp; lw.w3.cols = c.d; lw.w3.w.assign((size_t)c.mlp * c.d, 0.0f);
        lw.w2.rows = c.d; lw.w2.cols = c.mlp; lw.w2.w.assign((size_t)c.d * c.mlp, 0.0f);
        lw.attn_norm.assign(c.d, 1.0f);
        lw.mlp_norm.assign(c.d, 1.0f);
    }
    return w;
}

static void test_math() {
    // matvec, known values
    Mat m;
    m.rows = 3; m.cols = 2;
    m.w = {1, 2, 3, 4, 5, 6};
    float x[2] = {1, 1};
    float y[3] = {0, 0, 0};
    matvec(m, x, y);
    CHECK(y[0] == 3 && y[1] == 7 && y[2] == 11);
    // matvec with zeros stays zero
    float z[2] = {0, 0};
    matvec(m, z, y);
    CHECK(y[0] == 0 && y[1] == 0 && y[2] == 0);
    // rmsnorm of a constant vector is all ones (gamma 1)
    float v[4] = {2, 2, 2, 2};
    float g[4] = {1, 1, 1, 1};
    float o[4];
    rmsnorm(v, g, 4, 1e-5f, o);
    CHECK(near(o[0], 1.0f, 1e-4f) && near(o[3], 1.0f, 1e-4f));
    // rmsnorm output has unit mean square
    float w2[4] = {1, 2, 3, 4};
    rmsnorm(w2, g, 4, 1e-5f, o);
    float ss = 0;
    for (int i = 0; i < 4; i++) ss += o[i] * o[i];
    CHECK(near(ss / 4, 1.0f, 1e-4f));
    // silu
    CHECK(silu(0.0f) == 0.0f);
    CHECK(near(silu(10.0f), 10.0f, 1e-3f));
    CHECK(near(silu(-10.0f), 0.0f, 1e-3f));
    // softmax sums to one and is shift invariant
    float s1[3] = {0, 0, 0};
    softmax(s1, 3);
    CHECK(near(s1[0], 1.0f / 3, 1e-6f) && near(s1[1] + s1[2], 2.0f / 3, 1e-6f));
    float s2[2] = {1000, 1001};
    float s3[2] = {0, 1};
    softmax(s2, 2);
    softmax(s3, 2);
    CHECK(near(s2[0], s3[0], 1e-6f) && near(s2[1], s3[1], 1e-6f));
    // rope at pos 0 is identity
    float r[4] = {1, 2, 3, 4};
    rope(r, 0, 4);
    CHECK(r[0] == 1 && r[1] == 2 && r[2] == 3 && r[3] == 4);
    // rope preserves the norm
    float r2[4] = {0.5f, -1.5f, 2.0f, 0.25f};
    float before = 0;
    for (int i = 0; i < 4; i++) before += r2[i] * r2[i];
    rope(r2, 7, 4);
    float after = 0;
    for (int i = 0; i < 4; i++) after += r2[i] * r2[i];
    CHECK(near(before, after, 1e-5f));
    // rope at different positions gives different vectors
    float r3[4] = {1, 0, 0, 0};
    float r4[4] = {1, 0, 0, 0};
    rope(r3, 1, 4);
    rope(r4, 2, 4);
    CHECK(r3[0] != r4[0] || r3[1] != r4[1]);
    // argmax
    float a[4] = {1, 5, 3, 5};
    CHECK(argmax(a, 4) == 1);
}

static void test_config() {
    Config c;
    CHECK(c.valid());
    CHECK(c.head_dim() == 32);
    Config bad = c;
    bad.heads = 3;
    CHECK(!bad.valid());
    Config bad2 = c;
    bad2.d = 6;
    bad2.heads = 2;
    CHECK(!bad2.valid()); // head dim 3 is odd, rope needs pairs
    Config bad3 = c;
    bad3.layers = 0;
    CHECK(!bad3.valid());
}

static void test_known_answer() {
    // identity embedding, zero layer weights: the block is a no-op,
    // so logits for token 2 are just the rmsnormed one-hot row
    Config c;
    c.vocab = 4; c.d = 4; c.layers = 1; c.heads = 1; c.mlp = 4; c.max_ctx = 16;
    Weights w = zero_weights(c);
    for (int i = 0; i < 4; i++) w.tok_emb.w[(size_t)i * 4 + i] = 1.0f;
    Transformer t(std::move(w));
    std::vector<float> lg = t.forward({2});
    CHECK(lg.size() == 4);
    CHECK(near(lg[0], 0.0f, 1e-3f) && near(lg[1], 0.0f, 1e-3f)
        && near(lg[2], 2.0f, 1e-3f) && near(lg[3], 0.0f, 1e-3f));
    std::vector<float> lg0 = t.forward({0});
    CHECK(near(lg0[0], 2.0f, 1e-3f) && near(lg0[1], 0.0f, 1e-3f)
        && near(lg0[2], 0.0f, 1e-3f) && near(lg0[3], 0.0f, 1e-3f));
    // empty forward returns nothing
    CHECK(t.forward({}).empty());
    // token out of vocab returns nothing
    t.reset();
    CHECK(t.step(99).empty());
}

static void test_forward_and_cache() {
    Config c;
    c.vocab = 256; c.d = 16; c.layers = 1; c.heads = 2; c.mlp = 32; c.max_ctx = 64;
    Weights w;
    w.random_init(c, 123);
    Transformer t(std::move(w));
    std::vector<int> prompt = {65, 66, 67, 68, 69, 70, 71, 72};
    std::vector<float> full = t.forward(prompt);
    CHECK(full.size() == 256);
    // step by step decode must match the full forward
    t.reset();
    std::vector<float> last;
    for (int tok : prompt) last = t.step(tok);
    CHECK(max_diff(full, last) < 1e-4f);
    // second token logits differ from the first, attention sees history
    t.reset();
    std::vector<float> first = t.step(65);
    std::vector<float> second = t.step(66);
    CHECK(max_diff(first, second) > 1e-3f);
    // past max ctx, step gives up cleanly
    Config tiny = c;
    tiny.max_ctx = 2;
    Weights w2;
    w2.random_init(tiny, 5);
    Transformer t2(std::move(w2));
    t2.reset();
    CHECK(!t2.step(65).empty());
    CHECK(!t2.step(66).empty());
    CHECK(t2.step(67).empty());
}

static void test_checkpoint() {
    Config c;
    c.vocab = 256; c.d = 16; c.layers = 2; c.heads = 2; c.mlp = 32; c.max_ctx = 32;
    Weights w;
    w.random_init(c, 99);
    const char* path = "test_roundtrip.bin";
    CHECK(w.save(path));
    Weights w2;
    CHECK(w2.load(path));
    CHECK(w2.cfg.d == 16 && w2.cfg.layers == 2 && w2.cfg.heads == 2);
    CHECK(w.param_count() == w2.param_count());
    Transformer t1(std::move(w));
    Transformer t2(std::move(w2));
    std::vector<int> prompt = {72, 101, 108, 108, 111};
    CHECK(max_diff(t1.forward(prompt), t2.forward(prompt)) < 1e-6f);
    std::remove(path);
    // garbage file fails cleanly
    FILE* f = std::fopen("test_junk.bin", "wb");
    std::fwrite("junkjunk", 1, 8, f);
    std::fclose(f);
    Weights w3;
    CHECK(!w3.load("test_junk.bin"));
    std::remove("test_junk.bin");
    // missing file fails cleanly
    Weights w4;
    CHECK(!w4.load("test_nope.bin"));
}

static void test_generate() {
    Config c;
    c.vocab = 256; c.d = 16; c.layers = 1; c.heads = 2; c.mlp = 32; c.max_ctx = 64;
    Weights w;
    w.random_init(c, 7);
    Transformer t(std::move(w));
    std::vector<int> prompt = {104, 105};
    std::vector<int> g1 = t.generate(prompt, 16, 0.8f, 40, 0.9f, 7);
    std::vector<int> g2 = t.generate(prompt, 16, 0.8f, 40, 0.9f, 7);
    CHECK(g1 == g2); // same seed, same tokens
    CHECK(!g1.empty() && g1.size() <= 16);
    // greedy is deterministic too
    std::vector<int> gg1 = t.generate(prompt, 8, 0.0f, 0, 0.0f, 1);
    std::vector<int> gg2 = t.generate(prompt, 8, 0.0f, 0, 0.0f, 999);
    CHECK(gg1 == gg2);
    // top-k 1 is greedy
    float lg[5] = {0.1f, 3.0f, 1.0f, 2.0f, 0.5f};
    std::mt19937_64 rng(1);
    CHECK(sample_token(lg, 5, 1.0f, 1, 0.0f, rng) == 1);
    CHECK(sample_token(lg, 5, 0.0f, 0, 0.0f, rng) == 1);
}

static void test_gradcheck() {
    // central differences on a tiny model, every grad must match
    Config c;
    c.vocab = 16; c.d = 8; c.layers = 1; c.heads = 2; c.mlp = 16; c.max_ctx = 16;
    Weights w;
    w.random_init(c, 3);
    std::vector<int> seq = {1, 5, 9, 3};
    Grads g;
    g.init_like(w);
    g.zero();
    float loss = compute_grads(w, seq, g);
    CHECK(loss > 0 && loss < 10);
    // every grad is finite
    for (float x : g.tok_emb.w) CHECK(std::isfinite(x));
    for (float x : g.final_norm) CHECK(std::isfinite(x));
    for (float x : g.layers[0].wq.w) CHECK(std::isfinite(x));
    for (float x : g.layers[0].w1.w) CHECK(std::isfinite(x));
    // perturb a fixed spread of params and compare analytic vs numeric
    struct Slot { float* p; float* gp; int n; };
    std::vector<Slot> slots = {
        {w.tok_emb.w.data(), g.tok_emb.w.data(), (int)w.tok_emb.w.size()},
        {w.final_norm.data(), g.final_norm.data(), (int)w.final_norm.size()},
        {w.layers[0].wq.w.data(), g.layers[0].wq.w.data(), (int)w.layers[0].wq.w.size()},
        {w.layers[0].wk.w.data(), g.layers[0].wk.w.data(), (int)w.layers[0].wk.w.size()},
        {w.layers[0].wv.w.data(), g.layers[0].wv.w.data(), (int)w.layers[0].wv.w.size()},
        {w.layers[0].wo.w.data(), g.layers[0].wo.w.data(), (int)w.layers[0].wo.w.size()},
        {w.layers[0].w1.w.data(), g.layers[0].w1.w.data(), (int)w.layers[0].w1.w.size()},
        {w.layers[0].w3.w.data(), g.layers[0].w3.w.data(), (int)w.layers[0].w3.w.size()},
        {w.layers[0].w2.w.data(), g.layers[0].w2.w.data(), (int)w.layers[0].w2.w.size()},
        {w.layers[0].attn_norm.data(), g.layers[0].attn_norm.data(), (int)w.layers[0].attn_norm.size()},
        {w.layers[0].mlp_norm.data(), g.layers[0].mlp_norm.data(), (int)w.layers[0].mlp_norm.size()},
    };
    const float h = 1e-3f;
    // perturb 4 fixed indices per array and compare analytic vs numeric
    int checked = 0;
    for (const Slot& s : slots) {
        std::vector<int> idxs = {0, s.n / 3, (2 * s.n) / 3, s.n - 1};
        for (int idx : idxs) {
            // slots point into w, so find the same array in each copy by slot order
            Weights wp = w, wm = w;
            size_t si = (size_t)(&s - &slots[0]);
            auto get_ptr = [&](Weights& ww) -> float* {
                switch (si) {
                    case 0: return ww.tok_emb.w.data();
                    case 1: return ww.final_norm.data();
                    case 2: return ww.layers[0].wq.w.data();
                    case 3: return ww.layers[0].wk.w.data();
                    case 4: return ww.layers[0].wv.w.data();
                    case 5: return ww.layers[0].wo.w.data();
                    case 6: return ww.layers[0].w1.w.data();
                    case 7: return ww.layers[0].w3.w.data();
                    case 8: return ww.layers[0].w2.w.data();
                    case 9: return ww.layers[0].attn_norm.data();
                    default: return ww.layers[0].mlp_norm.data();
                }
            };
            get_ptr(wp)[idx] += h;
            get_ptr(wm)[idx] -= h;
            float num = (sequence_loss(wp, seq) - sequence_loss(wm, seq)) / (2 * h);
            float ana = s.gp[idx];
            CHECK(std::fabs(num - ana) <= 2e-3f + 0.05f * std::fabs(ana));
            checked++;
        }
    }
    CHECK(checked == 44);
}

static void test_training() {
    // a repetitive corpus, loss must fall and weights must move
    Config c;
    c.vocab = 256; c.d = 16; c.layers = 1; c.heads = 2; c.mlp = 32; c.max_ctx = 64;
    Weights w;
    w.random_init(c, 11);
    std::string piece = "the quick brown fox jumps over the lazy dog. ";
    std::string text;
    for (int i = 0; i < 10; i++) text += piece;
    std::vector<int> data;
    for (unsigned char ch : text) data.push_back((int)ch);
    std::vector<float> before = w.tok_emb.w;
    TrainConfig tc;
    tc.seq_len = 16; tc.batch = 4; tc.steps = 40; tc.lr = 0.02f; tc.log_every = 0;
    tc.seed = 5;
    TrainResult r = train_model(w, data, tc);
    CHECK(r.first_loss > 4.0f); // near random, ln(256) is 5.5
    CHECK(r.last_loss < r.first_loss * 0.8f);
    CHECK(r.last_loss < 4.0f);
    float moved = 0;
    for (size_t i = 0; i < before.size(); i++) moved += std::fabs(w.tok_emb.w[i] - before[i]);
    CHECK(moved > 0.01f);
    // trained weights save and reload with the same loss
    const char* path = "test_trained.bin";
    CHECK(w.save(path));
    Weights w2;
    CHECK(w2.load(path));
    std::vector<int> seq(data.begin(), data.begin() + 16);
    CHECK(near(sequence_loss(w, seq), sequence_loss(w2, seq), 1e-6f));
    std::remove(path);
    // one adam step on a zero grad leaves weights alone
    Weights w3;
    w3.random_init(c, 11);
    Grads gz;
    gz.init_like(w3);
    std::vector<float> m((size_t)w3.param_count(), 0.0f);
    std::vector<float> v((size_t)w3.param_count(), 0.0f);
    std::vector<float> w3_before = w3.tok_emb.w;
    adam_step(w3, gz, m, v, 1, 0.01f);
    CHECK(w3.tok_emb.w == w3_before);
}

static void test_shipped_checkpoint() {
    // the trained checkpoint in examples/ is the one from the readme
    Weights w;
    bool ok = w.load("examples/tiny.minf");
    if (!ok) ok = w.load("../examples/tiny.minf");
    CHECK(ok);
    if (!ok) return;
    CHECK(w.cfg.d == 64 && w.cfg.layers == 1 && w.cfg.heads == 2);
    CHECK(w.cfg.mlp == 128);
    CHECK(w.param_count() == 57536);
    // greedy generate is deterministic and learned the corpus shape
    Transformer t(std::move(w));
    std::string prompt = "the little engine";
    std::vector<int> ptoks;
    for (unsigned char ch : prompt) ptoks.push_back((int)ch);
    std::vector<int> g1 = t.generate(ptoks, 32, 0.0f, 0, 0.0f, 1);
    std::vector<int> g2 = t.generate(ptoks, 32, 0.0f, 0, 0.0f, 999);
    CHECK(!g1.empty() && g1 == g2);
    std::string text;
    for (int tok : g1) text += (char)tok;
    CHECK(text.find("and") != std::string::npos);
}

int main() {
    test_math();
    test_config();
    test_known_answer();
    test_forward_and_cache();
    test_checkpoint();
    test_generate();
    test_gradcheck();
    test_training();
    test_shipped_checkpoint();
    std::printf("%d passed, %d failed\n", passed, failed);
    return failed ? 1 : 0;
}
