// minfer cli: init, train, generate, bench, verify, info
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>
#include "model.h"
#include "train.h"

using namespace minfer;

static const char* VERSION = "1.1.0";

static void usage() {
    std::printf("minfer %s - tiny transformer inference engine\n", VERSION);
    std::printf("usage:\n");
    std::printf("  minfer init [--out FILE] [--seed N] [--d N] [--layers N] [--heads N] [--mlp N] [--ctx N]\n");
    std::printf("  minfer train --data FILE [--out FILE] [--init FILE] [--steps N] [--seq N] [--batch N] [--lr F] [--log N] [--seed N] [--d N] [--layers N] [--heads N] [--mlp N] [--ctx N]\n");
    std::printf("  minfer generate --prompt TEXT [--model FILE] [--tokens N] [--temp F] [--top-k N] [--top-p F] [--seed N]\n");
    std::printf("  minfer bench [--model FILE] [--prompt TEXT] [--tokens N]\n");
    std::printf("  minfer verify [--model FILE]\n");
    std::printf("  minfer info [--model FILE]\n");
}

// tiny flag parser, supports --key value and --key=value
struct Flags {
    std::vector<std::string> rest;
    std::string get(const std::string& key, const std::string& def) const {
        for (size_t i = 0; i + 1 < rest.size(); i++) {
            if (rest[i] == key) return rest[i + 1];
        }
        for (const std::string& s : rest) {
            if (s.rfind(key + "=", 0) == 0) return s.substr(key.size() + 1);
        }
        return def;
    }
    bool has(const std::string& key) const {
        for (const std::string& s : rest) {
            if (s == key || s.rfind(key + "=", 0) == 0) return true;
        }
        return false;
    }
    int get_int(const std::string& key, int def) const {
        std::string v = get(key, "");
        if (v.empty()) return def;
        return std::atoi(v.c_str());
    }
    float get_float(const std::string& key, float def) const {
        std::string v = get(key, "");
        if (v.empty()) return def;
        return (float)std::atof(v.c_str());
    }
};

static bool load_model(const std::string& path, Weights& w) {
    if (!w.load(path)) {
        std::fprintf(stderr, "minfer: cannot load model %s\n", path.c_str());
        return false;
    }
    return true;
}

static std::vector<int> encode_bytes(const std::string& s) {
    std::vector<int> toks;
    for (unsigned char c : s) toks.push_back((int)c);
    return toks;
}

static std::string decode_bytes(const std::vector<int>& toks) {
    std::string s;
    for (int t : toks) s.push_back((char)(unsigned char)t);
    return s;
}

static int cmd_init(const Flags& f) {
    Config c;
    c.d = f.get_int("--d", 128);
    c.layers = f.get_int("--layers", 2);
    c.heads = f.get_int("--heads", 4);
    c.mlp = f.get_int("--mlp", 512);
    c.max_ctx = f.get_int("--ctx", 256);
    if (!c.valid()) {
        std::fprintf(stderr, "minfer: bad config, d must split evenly across heads and head dim must be even\n");
        return 2;
    }
    uint64_t seed = (uint64_t)std::atoll(f.get("--seed", "42").c_str());
    std::string out = f.get("--out", "minfer.bin");
    Weights w;
    w.random_init(c, seed);
    if (!w.save(out)) {
        std::fprintf(stderr, "minfer: cannot write %s\n", out.c_str());
        return 1;
    }
    std::printf("wrote %s (%ld params, d=%d layers=%d heads=%d mlp=%d ctx=%d)\n",
        out.c_str(), w.param_count(), c.d, c.layers, c.heads, c.mlp, c.max_ctx);
    return 0;
}

static int cmd_train(const Flags& f) {
    std::string data_path = f.get("--data", "");
    if (data_path.empty()) {
        std::fprintf(stderr, "minfer: --data is required\n");
        return 2;
    }
    std::ifstream in(data_path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "minfer: cannot read %s\n", data_path.c_str());
        return 1;
    }
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<int> data;
    for (unsigned char ch : raw) data.push_back((int)ch);
    TrainConfig tc;
    tc.seq_len = f.get_int("--seq", 64);
    tc.batch = f.get_int("--batch", 8);
    tc.steps = f.get_int("--steps", 100);
    tc.lr = f.get_float("--lr", 0.005f);
    tc.log_every = f.get_int("--log", 10);
    tc.seed = (uint64_t)std::atoll(f.get("--seed", "42").c_str());
    std::string out = f.get("--out", "trained.bin");
    Weights w;
    std::string init_path = f.get("--init", "");
    if (!init_path.empty()) {
        if (!load_model(init_path, w)) return 1;
    } else {
        Config c;
        c.d = f.get_int("--d", 128);
        c.layers = f.get_int("--layers", 2);
        c.heads = f.get_int("--heads", 4);
        c.mlp = f.get_int("--mlp", 512);
        c.max_ctx = f.get_int("--ctx", 256);
        if (!c.valid()) {
            std::fprintf(stderr, "minfer: bad config, d must split evenly across heads and head dim must be even\n");
            return 2;
        }
        w.random_init(c, tc.seed);
    }
    if (tc.seq_len < 2 || tc.seq_len > w.cfg.max_ctx || tc.batch < 1 || tc.steps < 1 || tc.lr <= 0) {
        std::fprintf(stderr, "minfer: bad train args, need 2 <= --seq <= ctx, --batch >= 1, --steps >= 1, --lr > 0\n");
        return 2;
    }
    if ((int)data.size() < tc.seq_len) {
        std::fprintf(stderr, "minfer: data file is %d bytes, shorter than --seq %d\n",
            (int)data.size(), tc.seq_len);
        return 2;
    }
    std::printf("training on %d bytes, seq %d batch %d steps %d lr %g\n",
        (int)data.size(), tc.seq_len, tc.batch, tc.steps, (double)tc.lr);
    auto start = std::chrono::steady_clock::now();
    TrainResult r = train_model(w, data, tc);
    auto end = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    if (!w.save(out)) {
        std::fprintf(stderr, "minfer: cannot write %s\n", out.c_str());
        return 1;
    }
    std::printf("loss %.4f -> %.4f over %d steps (%.1f ms), wrote %s\n",
        (double)r.first_loss, (double)r.last_loss, tc.steps, ms, out.c_str());
    return 0;
}

static int cmd_generate(const Flags& f) {
    std::string prompt = f.get("--prompt", "");
    if (prompt.empty()) {
        std::fprintf(stderr, "minfer: --prompt is required\n");
        return 2;
    }
    Weights w;
    if (!load_model(f.get("--model", "minfer.bin"), w)) return 1;
    Transformer t(std::move(w));
    int n = f.get_int("--tokens", 64);
    float temp = f.get_float("--temp", 0.8f);
    int top_k = f.get_int("--top-k", 40);
    float top_p = f.get_float("--top-p", 0.9f);
    uint64_t seed = (uint64_t)std::atoll(f.get("--seed", "1234").c_str());
    std::vector<int> ptoks = encode_bytes(prompt);
    auto start = std::chrono::steady_clock::now();
    std::vector<int> out = t.generate(ptoks, n, temp, top_k, top_p, seed);
    auto end = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::string text = prompt + decode_bytes(out);
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::printf("\n");
    std::fprintf(stderr, "%d tokens in %.1f ms (%.1f tok/s)\n", (int)out.size(), ms,
        out.empty() ? 0.0 : (double)out.size() / (ms / 1000.0));
    return 0;
}

static int cmd_bench(const Flags& f) {
    Weights w;
    if (!load_model(f.get("--model", "minfer.bin"), w)) return 1;
    Transformer t(std::move(w));
    std::string prompt = f.get("--prompt", "the quick brown fox");
    int n = f.get_int("--tokens", 128);
    std::vector<int> ptoks = encode_bytes(prompt);
    auto start = std::chrono::steady_clock::now();
    std::vector<int> out = t.generate(ptoks, n, 0.0f, 0, 0.0f, 1);
    auto end = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::printf("bench: %d tokens in %.1f ms, %.2f ms/token, %.1f tok/s\n",
        (int)out.size(), ms, out.empty() ? 0.0 : ms / out.size(),
        out.empty() ? 0.0 : (double)out.size() / (ms / 1000.0));
    return 0;
}

static float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); i++) {
        float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static int cmd_verify(const Flags& f) {
    Weights w;
    if (!load_model(f.get("--model", "minfer.bin"), w)) return 1;
    // roundtrip first, before w moves into the transformer
    const char* tmp = "minfer_verify_tmp.bin";
    if (!w.save(tmp)) {
        std::fprintf(stderr, "minfer: cannot write %s\n", tmp);
        return 1;
    }
    Weights w2;
    if (!w2.load(tmp)) {
        std::fprintf(stderr, "minfer: cannot reload %s\n", tmp);
        std::remove(tmp);
        return 1;
    }
    std::remove(tmp);
    Transformer t(std::move(w));
    Transformer t2(std::move(w2));
    std::vector<int> prompt = encode_bytes("hello minfer");
    // 1. full forward vs step by step decode must agree
    std::vector<float> full = t.forward(prompt);
    t.reset();
    std::vector<float> last;
    for (int tok : prompt) last = t.step(tok);
    float d = max_diff(full, last);
    std::printf("prefill vs decode max diff: %.8f %s\n", d, d < 1e-4f ? "ok" : "FAIL");
    if (d >= 1e-4f) return 1;
    // 2. same seed, same tokens
    std::vector<int> g1 = t.generate(prompt, 16, 0.8f, 40, 0.9f, 7);
    std::vector<int> g2 = t.generate(prompt, 16, 0.8f, 40, 0.9f, 7);
    bool det = g1 == g2;
    std::printf("determinism: %s\n", det ? "ok" : "FAIL");
    if (!det) return 1;
    // 3. checkpoint roundtrip keeps the logits
    std::vector<float> again = t2.forward(prompt);
    float d2 = max_diff(full, again);
    std::printf("checkpoint roundtrip max diff: %.8f %s\n", d2, d2 < 1e-6f ? "ok" : "FAIL");
    if (d2 >= 1e-6f) return 1;
    std::printf("verify ok\n");
    return 0;
}

static int cmd_info(const Flags& f) {
    Weights w;
    if (!load_model(f.get("--model", "minfer.bin"), w)) return 1;
    const Config& c = w.cfg;
    std::printf("vocab %d\nd %d\nlayers %d\nheads %d (head dim %d)\nmlp %d\nmax ctx %d\neps %g\nparams %ld\n",
        c.vocab, c.d, c.layers, c.heads, c.head_dim(), c.mlp, c.max_ctx, (double)c.eps, w.param_count());
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 2; }
    std::string cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") { usage(); return 0; }
    if (cmd == "--version" || cmd == "-V") { std::printf("minfer %s\n", VERSION); return 0; }
    Flags f;
    for (int i = 2; i < argc; i++) f.rest.push_back(argv[i]);
    if (cmd == "init") return cmd_init(f);
    if (cmd == "train") return cmd_train(f);
    if (cmd == "generate") return cmd_generate(f);
    if (cmd == "bench") return cmd_bench(f);
    if (cmd == "verify") return cmd_verify(f);
    if (cmd == "info") return cmd_info(f);
    std::fprintf(stderr, "minfer: unknown command %s\n", cmd.c_str());
    usage();
    return 2;
}
