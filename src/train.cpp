// full backprop through the transformer, adam on top
#include "train.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <utility>

namespace minfer {

namespace {

// dW += dy outer x, W is rows x cols
void matvec_grad_w(const Mat& m, const float* dy, const float* x, Mat& dw) {
    for (int r = 0; r < m.rows; r++) {
        float* row = &dw.w[(size_t)r * m.cols];
        for (int c = 0; c < m.cols; c++) row[c] += dy[r] * x[c];
    }
}

// dx += W^T dy
void matvec_t_add(const Mat& m, const float* dy, float* dx) {
    for (int c = 0; c < m.cols; c++) {
        float s = 0;
        for (int r = 0; r < m.rows; r++) s += m.w[(size_t)r * m.cols + c] * dy[r];
        dx[c] += s;
    }
}

// y = rmsnorm(x, gamma), add dx and dgamma from dy
void rmsnorm_bwd(const float* x, const float* gamma, const float* dy, int n,
                 float eps, float* dx, float* dgamma) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / std::sqrt(ss / n + eps);
    float dot = 0;
    for (int i = 0; i < n; i++) {
        dot += dy[i] * gamma[i] * x[i];
        dgamma[i] += dy[i] * x[i] * r;
    }
    float coeff = dot * r * r * r / n;
    for (int i = 0; i < n; i++) dx[i] += r * gamma[i] * dy[i] - x[i] * coeff;
}

// undo a rope rotation, same pairs, angle negated
void rope_bwd(float* x, int pos, int hd, float theta = 10000.0f) {
    for (int i = 0; i < hd; i += 2) {
        float freq = 1.0f / std::pow(theta, (float)i / (float)hd);
        float ang = (float)pos * freq;
        float c = std::cos(ang), s = std::sin(ang);
        float g0 = x[i], g1 = x[i + 1];
        x[i] = g0 * c + g1 * s;
        x[i + 1] = -g0 * s + g1 * c;
    }
}

float silu_grad(float u) {
    float s = sigmoid(u);
    return s * (1.0f + u * (1.0f - s));
}

// every activation the backward pass needs, per position
struct Acts {
    int T = 0, L = 0, d = 0, hd = 0, heads = 0, mlp = 0, vocab = 0;
    std::vector<std::vector<float>> x0; // per layer: T*d, residual in
    std::vector<std::vector<float>> xna; // per layer: T*d, after attn norm
    std::vector<std::vector<float>> q, k, v; // per layer: T*d, q/k post rope
    std::vector<std::vector<float>> prob; // per layer: T*heads*T
    std::vector<std::vector<float>> attn; // per layer: T*d
    std::vector<std::vector<float>> x1; // per layer: T*d, after attn residual
    std::vector<std::vector<float>> xnm; // per layer: T*d, after mlp norm
    std::vector<std::vector<float>> u, g; // per layer: T*mlp
    std::vector<std::vector<float>> h; // per layer: T*mlp, silu(u)*g
    std::vector<float> xfin; // T*d
    std::vector<float> xnfin; // T*d
    std::vector<float> logits; // T*vocab
};

void forward_train(const Weights& w, const std::vector<int>& seq, Acts& a) {
    const Config& c = w.cfg;
    int T = (int)seq.size();
    int d = c.d, hd = c.head_dim(), mlp = c.mlp;
    a.T = T; a.L = c.layers; a.d = d; a.hd = hd; a.heads = c.heads; a.mlp = mlp;
    a.vocab = c.vocab;
    auto layer_buf = [&](int n) {
        std::vector<std::vector<float>> b(c.layers, std::vector<float>((size_t)T * n, 0.0f));
        return b;
    };
    a.x0 = layer_buf(d); a.xna = layer_buf(d);
    a.q = layer_buf(d); a.k = layer_buf(d); a.v = layer_buf(d);
    a.prob.assign(c.layers, std::vector<float>((size_t)T * c.heads * T, 0.0f));
    a.attn = layer_buf(d); a.x1 = layer_buf(d); a.xnm = layer_buf(d);
    a.u = layer_buf(mlp); a.g = layer_buf(mlp); a.h = layer_buf(mlp);
    a.xfin.assign((size_t)T * d, 0.0f);
    a.xnfin.assign((size_t)T * d, 0.0f);
    a.logits.assign((size_t)T * c.vocab, 0.0f);

    std::vector<float> x((size_t)T * d);
    for (int p = 0; p < T; p++)
        for (int i = 0; i < d; i++) x[(size_t)p * d + i] = w.tok_emb.at(seq[p], i);

    for (int l = 0; l < c.layers; l++) {
        const LayerW& lw = w.layers[l];
        for (int p = 0; p < T; p++) {
            float* xp = &x[(size_t)p * d];
            float* x0p = &a.x0[l][(size_t)p * d];
            for (int i = 0; i < d; i++) x0p[i] = xp[i];
            rmsnorm(x0p, lw.attn_norm.data(), d, c.eps, &a.xna[l][(size_t)p * d]);
            matvec(lw.wq, &a.xna[l][(size_t)p * d], &a.q[l][(size_t)p * d]);
            matvec(lw.wk, &a.xna[l][(size_t)p * d], &a.k[l][(size_t)p * d]);
            matvec(lw.wv, &a.xna[l][(size_t)p * d], &a.v[l][(size_t)p * d]);
            for (int h = 0; h < c.heads; h++) {
                rope(&a.q[l][(size_t)p * d + (size_t)h * hd], p, hd);
                rope(&a.k[l][(size_t)p * d + (size_t)h * hd], p, hd);
            }
        }
        float scale = 1.0f / std::sqrt((float)hd);
        for (int p = 0; p < T; p++) {
            float* scores = &a.prob[l][(size_t)p * c.heads * T];
            for (int h = 0; h < c.heads; h++) {
                const float* qh = &a.q[l][(size_t)p * d + (size_t)h * hd];
                float* ph = scores + (size_t)h * T;
                for (int t = 0; t <= p; t++) {
                    const float* kt = &a.k[l][(size_t)t * d + (size_t)h * hd];
                    float s = 0;
                    for (int i = 0; i < hd; i++) s += qh[i] * kt[i];
                    ph[t] = s * scale;
                }
                for (int t = p + 1; t < T; t++) ph[t] = 0;
                softmax(ph, p + 1);
                float* out = &a.attn[l][(size_t)p * d + (size_t)h * hd];
                for (int t = 0; t <= p; t++) {
                    const float* vt = &a.v[l][(size_t)t * d + (size_t)h * hd];
                    float ap = ph[t];
                    for (int i = 0; i < hd; i++) out[i] += ap * vt[i];
                }
            }
            std::vector<float> tmp(d);
            matvec(lw.wo, &a.attn[l][(size_t)p * d], tmp.data());
            float* x1p = &a.x1[l][(size_t)p * d];
            for (int i = 0; i < d; i++) x1p[i] = a.x0[l][(size_t)p * d + i] + tmp[i];
            rmsnorm(x1p, lw.mlp_norm.data(), d, c.eps, &a.xnm[l][(size_t)p * d]);
            matvec(lw.w1, &a.xnm[l][(size_t)p * d], &a.u[l][(size_t)p * mlp]);
            matvec(lw.w3, &a.xnm[l][(size_t)p * d], &a.g[l][(size_t)p * mlp]);
            for (int i = 0; i < mlp; i++)
                a.h[l][(size_t)p * mlp + i] = silu(a.u[l][(size_t)p * mlp + i]) * a.g[l][(size_t)p * mlp + i];
            matvec(lw.w2, &a.h[l][(size_t)p * mlp], tmp.data());
            float* xp = &x[(size_t)p * d];
            for (int i = 0; i < d; i++) xp[i] = x1p[i] + tmp[i];
        }
    }
    for (int p = 0; p < T; p++) {
        float* xp = &x[(size_t)p * d];
        for (int i = 0; i < d; i++) a.xfin[(size_t)p * d + i] = xp[i];
        rmsnorm(xp, w.final_norm.data(), d, c.eps, &a.xnfin[(size_t)p * d]);
        matvec(w.tok_emb, &a.xnfin[(size_t)p * d], &a.logits[(size_t)p * c.vocab]);
    }
}

// mean cross entropy, position p predicts seq[p+1]
float cross_entropy(const Acts& a, const std::vector<int>& seq) {
    int T = a.T;
    float loss = 0;
    for (int p = 0; p + 1 < T; p++) {
        const float* lg = &a.logits[(size_t)p * a.vocab];
        float m = lg[0];
        for (int i = 1; i < a.vocab; i++) m = std::max(m, lg[i]);
        float s = 0;
        for (int i = 0; i < a.vocab; i++) s += std::exp(lg[i] - m);
        loss += (m + std::log(s)) - lg[seq[p + 1]];
    }
    return loss / (T - 1);
}

void backward(const Weights& w, const std::vector<int>& seq, const Acts& a, Grads& g) {
    const Config& c = w.cfg;
    int T = a.T, d = c.d, hd = c.head_dim(), mlp = c.mlp;
    int npos = T - 1; // positions with a target
    // dlogits, then the tied head and final norm
    std::vector<float> dxnfin((size_t)T * d, 0.0f);
    std::vector<float> dlogits((size_t)T * c.vocab, 0.0f);
    for (int p = 0; p < npos; p++) {
        const float* lg = &a.logits[(size_t)p * c.vocab];
        std::vector<float> pr(lg, lg + c.vocab);
        softmax(pr.data(), c.vocab);
        pr[seq[p + 1]] -= 1.0f;
        for (int i = 0; i < c.vocab; i++) dlogits[(size_t)p * c.vocab + i] = pr[i] / npos;
    }
    for (int p = 0; p < npos; p++) {
        matvec_grad_w(w.tok_emb, &dlogits[(size_t)p * c.vocab], &a.xnfin[(size_t)p * d], g.tok_emb);
        matvec_t_add(w.tok_emb, &dlogits[(size_t)p * c.vocab], &dxnfin[(size_t)p * d]);
    }
    std::vector<float> dx((size_t)T * d, 0.0f); // grad wrt residual stream
    for (int p = 0; p < T; p++)
        rmsnorm_bwd(&a.xfin[(size_t)p * d], w.final_norm.data(), &dxnfin[(size_t)p * d],
                    d, c.eps, &dx[(size_t)p * d], g.final_norm.data());

    std::vector<float> dK((size_t)T * d, 0.0f), dV((size_t)T * d, 0.0f);
    std::vector<float> tmp(d), tmp2(d);
    std::vector<float> dattn(d), dq(d), dk(d), dv(d);
    std::vector<float> dh(mlp), du(mlp), dg(mlp);
    for (int l = c.layers - 1; l >= 0; l--) {
        const LayerW& lw = w.layers[l];
        LayerW& gl = g.layers[l];
        std::fill(dK.begin(), dK.end(), 0.0f);
        std::fill(dV.begin(), dV.end(), 0.0f);
        for (int p = T - 1; p >= 0; p--) {
            // mlp block, dx[p] is grad wrt x2
            std::vector<float> dx2(&dx[(size_t)p * d], &dx[(size_t)p * d] + d);
            matvec_grad_w(lw.w2, dx2.data(), &a.h[l][(size_t)p * mlp], gl.w2);
            std::fill(dh.begin(), dh.end(), 0.0f);
            matvec_t_add(lw.w2, dx2.data(), dh.data());
            for (int i = 0; i < mlp; i++) {
                float uu = a.u[l][(size_t)p * mlp + i];
                float gg = a.g[l][(size_t)p * mlp + i];
                du[i] = dh[i] * gg * silu_grad(uu);
                dg[i] = dh[i] * silu(uu);
            }
            matvec_grad_w(lw.w1, du.data(), &a.xnm[l][(size_t)p * d], gl.w1);
            matvec_grad_w(lw.w3, dg.data(), &a.xnm[l][(size_t)p * d], gl.w3);
            std::vector<float> dxnm(d, 0.0f);
            matvec_t_add(lw.w1, du.data(), dxnm.data());
            matvec_t_add(lw.w3, dg.data(), dxnm.data());
            std::vector<float> dx1 = dx2; // residual: x2 = x1 + w2 h
            rmsnorm_bwd(&a.x1[l][(size_t)p * d], lw.mlp_norm.data(), dxnm.data(),
                        d, c.eps, dx1.data(), gl.mlp_norm.data());
            // attn block, dx1 is grad wrt x1
            matvec_grad_w(lw.wo, dx1.data(), &a.attn[l][(size_t)p * d], gl.wo);
            std::fill(dattn.begin(), dattn.end(), 0.0f);
            matvec_t_add(lw.wo, dx1.data(), dattn.data());
            std::vector<float> dx0 = dx1; // residual: x1 = x0 + wo attn
            float scale = 1.0f / std::sqrt((float)hd);
            for (int h = 0; h < c.heads; h++) {
                const float* ph = &a.prob[l][(size_t)p * c.heads * T + (size_t)h * T];
                const float* qh = &a.q[l][(size_t)p * d + (size_t)h * hd];
                const float* dhh = &dattn[(size_t)h * hd];
                float* dqh = &dq[(size_t)h * hd];
                std::fill(dqh, dqh + hd, 0.0f);
                // dp per key and its prob-weighted sum, for the softmax backward
                std::vector<float> dp_buf(p + 1);
                float dot = 0;
                for (int t = 0; t <= p; t++) {
                    const float* vt = &a.v[l][(size_t)t * d + (size_t)h * hd];
                    float dpv = 0;
                    for (int i = 0; i < hd; i++) dpv += dhh[i] * vt[i];
                    dp_buf[t] = dpv;
                    dot += ph[t] * dpv;
                    float* dvt = &dV[(size_t)t * d + (size_t)h * hd];
                    for (int i = 0; i < hd; i++) dvt[i] += ph[t] * dhh[i];
                }
                for (int t = 0; t <= p; t++) {
                    float ds = ph[t] * (dp_buf[t] - dot) * scale;
                    const float* kt = &a.k[l][(size_t)t * d + (size_t)h * hd];
                    for (int i = 0; i < hd; i++) dqh[i] += ds * kt[i];
                    float* dkt = &dK[(size_t)t * d + (size_t)h * hd];
                    for (int i = 0; i < hd; i++) dkt[i] += ds * qh[i];
                }
            }
            // dK/dV at p are complete now, q only ever attends at p
            for (int i = 0; i < d; i++) {
                dk[i] = dK[(size_t)p * d + i];
                dv[i] = dV[(size_t)p * d + i];
            }
            for (int h = 0; h < c.heads; h++) {
                rope_bwd(&dq[(size_t)h * hd], p, hd);
                rope_bwd(&dk[(size_t)h * hd], p, hd);
            }
            matvec_grad_w(lw.wq, dq.data(), &a.xna[l][(size_t)p * d], gl.wq);
            matvec_grad_w(lw.wk, dk.data(), &a.xna[l][(size_t)p * d], gl.wk);
            matvec_grad_w(lw.wv, dv.data(), &a.xna[l][(size_t)p * d], gl.wv);
            std::vector<float> dxna(d, 0.0f);
            matvec_t_add(lw.wq, dq.data(), dxna.data());
            matvec_t_add(lw.wk, dk.data(), dxna.data());
            matvec_t_add(lw.wv, dv.data(), dxna.data());
            rmsnorm_bwd(&a.x0[l][(size_t)p * d], lw.attn_norm.data(), dxna.data(),
                        d, c.eps, dx0.data(), gl.attn_norm.data());
            // dx0 is the grad wrt this layer's input, the next layer down reads it
            for (int i = 0; i < d; i++) dx[(size_t)p * d + i] = dx0[i];
            if (l == 0) {
                for (int i = 0; i < d; i++)
                    g.tok_emb.w[(size_t)seq[p] * d + i] += dx0[i];
            }
        }
    }
}

// one flat list of (param, grad, count) in a fixed order
struct ParamRef { float* p; const float* g; int n; };
std::vector<ParamRef> param_refs(Weights& w, const Grads& g) {
    std::vector<ParamRef> out;
    auto mat = [&](Mat& m, const Mat& gm) {
        out.push_back({m.w.data(), gm.w.data(), (int)m.w.size()});
    };
    auto vec = [&](std::vector<float>& v, const std::vector<float>& gv) {
        out.push_back({v.data(), gv.data(), (int)v.size()});
    };
    mat(w.tok_emb, g.tok_emb);
    vec(w.final_norm, g.final_norm);
    for (size_t l = 0; l < w.layers.size(); l++) {
        LayerW& lw = w.layers[l];
        const LayerW& gl = g.layers[l];
        vec(lw.attn_norm, gl.attn_norm);
        mat(lw.wq, gl.wq); mat(lw.wk, gl.wk); mat(lw.wv, gl.wv); mat(lw.wo, gl.wo);
        vec(lw.mlp_norm, gl.mlp_norm);
        mat(lw.w1, gl.w1); mat(lw.w3, gl.w3); mat(lw.w2, gl.w2);
    }
    return out;
}

} // namespace

void Grads::init_like(const Weights& w) {
    tok_emb.rows = w.tok_emb.rows;
    tok_emb.cols = w.tok_emb.cols;
    tok_emb.w.assign(w.tok_emb.w.size(), 0.0f);
    final_norm.assign(w.final_norm.size(), 0.0f);
    layers.resize(w.layers.size());
    for (size_t l = 0; l < w.layers.size(); l++) {
        const LayerW& lw = w.layers[l];
        LayerW& gl = layers[l];
        auto zmat = [](const Mat& m) {
            Mat z; z.rows = m.rows; z.cols = m.cols;
            z.w.assign(m.w.size(), 0.0f);
            return z;
        };
        gl.wq = zmat(lw.wq); gl.wk = zmat(lw.wk); gl.wv = zmat(lw.wv); gl.wo = zmat(lw.wo);
        gl.w1 = zmat(lw.w1); gl.w3 = zmat(lw.w3); gl.w2 = zmat(lw.w2);
        gl.attn_norm.assign(lw.attn_norm.size(), 0.0f);
        gl.mlp_norm.assign(lw.mlp_norm.size(), 0.0f);
    }
}

void Grads::zero() {
    std::fill(tok_emb.w.begin(), tok_emb.w.end(), 0.0f);
    std::fill(final_norm.begin(), final_norm.end(), 0.0f);
    for (LayerW& gl : layers) {
        std::fill(gl.wq.w.begin(), gl.wq.w.end(), 0.0f);
        std::fill(gl.wk.w.begin(), gl.wk.w.end(), 0.0f);
        std::fill(gl.wv.w.begin(), gl.wv.w.end(), 0.0f);
        std::fill(gl.wo.w.begin(), gl.wo.w.end(), 0.0f);
        std::fill(gl.w1.w.begin(), gl.w1.w.end(), 0.0f);
        std::fill(gl.w3.w.begin(), gl.w3.w.end(), 0.0f);
        std::fill(gl.w2.w.begin(), gl.w2.w.end(), 0.0f);
        std::fill(gl.attn_norm.begin(), gl.attn_norm.end(), 0.0f);
        std::fill(gl.mlp_norm.begin(), gl.mlp_norm.end(), 0.0f);
    }
}

void Grads::scale(float s) {
    auto sc = [&](std::vector<float>& v) { for (float& x : v) x *= s; };
    sc(tok_emb.w);
    sc(final_norm);
    for (LayerW& gl : layers) {
        sc(gl.wq.w); sc(gl.wk.w); sc(gl.wv.w); sc(gl.wo.w);
        sc(gl.w1.w); sc(gl.w3.w); sc(gl.w2.w);
        sc(gl.attn_norm); sc(gl.mlp_norm);
    }
}

float sequence_loss(const Weights& w, const std::vector<int>& seq) {
    if (seq.size() < 2) return 0.0f;
    Acts a;
    forward_train(w, seq, a);
    return cross_entropy(a, seq);
}

float compute_grads(const Weights& w, const std::vector<int>& seq, Grads& g) {
    if (seq.size() < 2) return 0.0f;
    Acts a;
    forward_train(w, seq, a);
    float loss = cross_entropy(a, seq);
    backward(w, seq, a, g);
    return loss;
}

void adam_step(Weights& w, const Grads& g, std::vector<float>& m,
               std::vector<float>& v, int step, float lr) {
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - std::pow(b1, (float)step);
    float bc2 = 1.0f - std::pow(b2, (float)step);
    size_t off = 0;
    for (const ParamRef& pr : param_refs(w, g)) {
        for (int i = 0; i < pr.n; i++) {
            float grad = pr.g[i];
            m[off + i] = b1 * m[off + i] + (1.0f - b1) * grad;
            v[off + i] = b2 * v[off + i] + (1.0f - b2) * grad * grad;
            float mh = m[off + i] / bc1;
            float vh = v[off + i] / bc2;
            pr.p[i] -= lr * mh / (std::sqrt(vh) + eps);
        }
        off += pr.n;
    }
}

TrainResult train_model(Weights& w, const std::vector<int>& data, const TrainConfig& tc) {
    TrainResult res;
    std::mt19937_64 rng(tc.seed);
    Grads g;
    g.init_like(w);
    std::vector<float> m((size_t)w.param_count(), 0.0f);
    std::vector<float> v((size_t)w.param_count(), 0.0f);
    std::uniform_int_distribution<int> start(0, (int)data.size() - tc.seq_len);
    for (int step = 1; step <= tc.steps; step++) {
        g.zero();
        float loss_sum = 0;
        for (int b = 0; b < tc.batch; b++) {
            int s0 = start(rng);
            std::vector<int> seq(data.begin() + s0, data.begin() + s0 + tc.seq_len);
            loss_sum += compute_grads(w, seq, g);
        }
        g.scale(1.0f / tc.batch);
        adam_step(w, g, m, v, step, tc.lr);
        float mean = loss_sum / tc.batch;
        if (step == 1) res.first_loss = mean;
        res.last_loss = mean;
        if (tc.log_every > 0 && (step % tc.log_every == 0 || step == tc.steps))
            std::printf("step %d loss %.4f\n", step, mean);
    }
    return res;
}

} // namespace minfer
