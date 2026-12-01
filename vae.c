#include "vae.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Optional BLAS (-DVAE_BLAS): the linear layers become cblas_sgemm / cblas_dgemm calls.
// Without it the plain loops below are used; both compute the same thing.
#ifdef VAE_BLAS
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
// pick the routine that matches `real`
#define gemm(...) _Generic((real)0, float: cblas_sgemm, double: cblas_dgemm)(__VA_ARGS__)
#endif

#include <tgmath.h>

static const double LOG_2PI = 1.837877066409345483560659472811;

/* ---- scalar helpers ---------------------------------------------------- */

static inline real softplus(real a)
{
        return a > 20 ? a : log1p(exp(a));   // same threshold as torch.nn.Softplus
}

static inline real sigmoid(real a)
{
        if (a >= 0)
                return 1 / (1 + exp(-a));
        real e = exp(a);
        return e / (1 + e);
}

static void relu(real *v, size_t n)
{
        for (size_t i = 0; i < n; i++)
                v[i] = v[i] > 0 ? v[i] : 0;
}

// g *= (act > 0); act is the post-ReLU activation, so act > 0 <=> pre-activation > 0.
static void relu_bwd(real *g, const real *act, size_t n)
{
        for (size_t i = 0; i < n; i++)
                g[i] = act[i] > 0 ? g[i] : 0;
}

/* ---- linear layer ------------------------------------------------------ */

// y[b][o] = b[o] + sum_i x[b][i] * w[o][i]
static void linear_fwd(const Linear *l, const real *x, real *y, size_t batch)
{
#ifdef VAE_BLAS
        for (size_t b = 0; b < batch; b++)
                memcpy(y + b * l->out, l->b, l->out * sizeof(real));
        // Y (batch x out) += X (batch x in) * W^T, W is out x in
        gemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)batch, (int)l->out, (int)l->in,
             1, x, (int)l->in, l->w, (int)l->in, 1, y, (int)l->out);
#else
        for (size_t b = 0; b < batch; b++) {
                const real *xb = x + b * l->in;
                real *yb = y + b * l->out;
                for (size_t o = 0; o < l->out; o++) {
                        const real *wo = l->w + o * l->in;
                        real acc = 0;
                        for (size_t i = 0; i < l->in; i++)
                                acc += xb[i] * wo[i];
                        yb[o] = acc + l->b[o];
                }
        }
#endif
}

// Accumulates gw, gb. If gx is not NULL it is overwritten with gy * w.
static void linear_bwd(Linear *l, const real *x, const real *gy, real *gx, size_t batch)
{
#ifdef VAE_BLAS
        for (size_t b = 0; b < batch; b++)
                for (size_t o = 0; o < l->out; o++)
                        l->gb[o] += gy[b * l->out + o];
        // gW (out x in) += gY^T (out x batch) * X (batch x in)
        gemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)l->out, (int)l->in, (int)batch,
             1, gy, (int)l->out, x, (int)l->in, 1, l->gw, (int)l->in);
        // gX (batch x in) = gY (batch x out) * W (out x in)
        if (gx)
                gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)batch, (int)l->in, (int)l->out,
                     1, gy, (int)l->out, l->w, (int)l->in, 0, gx, (int)l->in);
#else
        for (size_t b = 0; b < batch; b++) {
                const real *xb = x + b * l->in;
                const real *gyb = gy + b * l->out;
                real *gxb = gx ? gx + b * l->in : NULL;
                if (gxb)
                        memset(gxb, 0, l->in * sizeof(real));
                for (size_t o = 0; o < l->out; o++) {
                        real g = gyb[o];
                        real *gwo = l->gw + o * l->in;
                        l->gb[o] += g;
                        for (size_t i = 0; i < l->in; i++)
                                gwo[i] += g * xb[i];
                        if (gxb) {
                                const real *wo = l->w + o * l->in;
                                for (size_t i = 0; i < l->in; i++)
                                        gxb[i] += g * wo[i];
                        }
                }
        }
#endif
}

/* ---- model ------------------------------------------------------------- */

VaeStatus vae_init(Vae *m, size_t data, size_t latent, size_t hidden, Rng *rng)
{
        size_t dims[6][2] = {
                {data, hidden}, {hidden, hidden}, {hidden, 2 * latent},   // enc
                {latent, hidden}, {hidden, hidden}, {hidden, data},       // dec
        };

        m->data = data;
        m->latent = latent;
        m->hidden = hidden;

        size_t n = 0;
        for (int k = 0; k < 6; k++)
                n += dims[k][0] * dims[k][1] + dims[k][1];
        m->n_params = n;
        m->params = calloc(n, sizeof(real));
        m->grads = calloc(n, sizeof(real));
        if (!m->params || !m->grads) {
                vae_free(m);
                return VAE_ERR_NOMEM;
        }

        real *p = m->params;
        real *g = m->grads;
        for (int k = 0; k < 6; k++) {
                Linear *l = k < 3 ? &m->enc[k] : &m->dec[k - 3];
                l->in = dims[k][0];
                l->out = dims[k][1];
                l->w = p;
                l->gw = g;
                p += l->in * l->out;
                g += l->in * l->out;
                l->b = p;
                l->gb = g;
                p += l->out;
                g += l->out;

                double bound = 1.0 / sqrt((double)l->in);
                for (real *q = l->w; q < l->b + l->out; q++)   // w then b are contiguous
                        *q = (real)((2 * rng_uniform(rng) - 1) * bound);
        }
        return VAE_OK;
}

void vae_free(Vae *m)
{
        free(m->params);
        free(m->grads);
        m->params = m->grads = NULL;
}

void vae_zero_grad(Vae *m)
{
        memset(m->grads, 0, m->n_params * sizeof(real));
}

enum { VAE_FILE_MAGIC = 0x32454156 };   // "VAE2", little endian
enum { VAE_FILE_MAX_DIM = 1 << 16 };

VaeStatus vae_save(const Vae *m, const char *path)
{
        FILE *f = fopen(path, "wb");
        if (!f)
                return VAE_ERR_IO;
        uint32_t hdr[5] = {VAE_FILE_MAGIC, (uint32_t)m->data, (uint32_t)m->latent, (uint32_t)m->hidden,
                           (uint32_t)sizeof(real)};
        int ok = fwrite(hdr, sizeof hdr[0], 5, f) == 5
                 && fwrite(m->params, sizeof(real), m->n_params, f) == m->n_params;
        if (fclose(f) != 0)
                ok = 0;
        return ok ? VAE_OK : VAE_ERR_IO;
}

VaeStatus vae_load(Vae *m, const char *path)
{
        FILE *f = fopen(path, "rb");
        if (!f)
                return VAE_ERR_IO;
        uint32_t hdr[5];
        if (fread(hdr, sizeof hdr[0], 5, f) != 5 || hdr[0] != VAE_FILE_MAGIC || hdr[4] != sizeof(real)
            || hdr[1] == 0 || hdr[1] > VAE_FILE_MAX_DIM || hdr[2] == 0 || hdr[2] > VAE_FILE_MAX_DIM
            || hdr[3] == 0 || hdr[3] > VAE_FILE_MAX_DIM) {
                fclose(f);
                return VAE_ERR_IO;
        }
        Rng rng;   // initial values are overwritten below
        rng_seed(&rng, 0);
        VaeStatus s = vae_init(m, hdr[1], hdr[2], hdr[3], &rng);
        if (s != VAE_OK) {
                fclose(f);
                return s;
        }
        // the file must hold exactly n_params values
        if (fread(m->params, sizeof(real), m->n_params, f) != m->n_params || fgetc(f) != EOF) {
                fclose(f);
                vae_free(m);
                return VAE_ERR_IO;
        }
        fclose(f);
        return VAE_OK;
}

VaeStatus vae_work_init(VaeWork *w, const Vae *m, size_t cap)
{
        size_t D = m->data, L = m->latent, H = m->hidden;
        struct {
                real **p;
                size_t n;
        } slots[] = {
                {&w->eps, cap * L}, {&w->h1, cap * H}, {&w->h2, cap * H}, {&w->out, cap * 2 * L},
                {&w->scale, cap * L}, {&w->z, cap * L}, {&w->d1, cap * H}, {&w->d2, cap * H},
                {&w->logits, cap * D}, {&w->log_w, cap}, {&w->rec, cap}, {&w->kl, cap},
                {&w->g_logits, cap * D}, {&w->g_d2, cap * H}, {&w->g_d1, cap * H}, {&w->g_z, cap * L},
                {&w->g_out, cap * 2 * L}, {&w->g_h2, cap * H}, {&w->g_h1, cap * H},
        };
        size_t n_slots = sizeof slots / sizeof slots[0];

        size_t total = 0;
        for (size_t i = 0; i < n_slots; i++)
                total += slots[i].n;
        w->mem = calloc(total, sizeof(real));
        w->acc = calloc(3 * cap, sizeof(double));
        if (!w->mem || !w->acc) {
                vae_work_free(w);
                return VAE_ERR_NOMEM;
        }
        w->cap = cap;
        w->beta = 1;

        real *p = w->mem;
        for (size_t i = 0; i < n_slots; i++) {
                *slots[i].p = p;
                p += slots[i].n;
        }
        return VAE_OK;
}

void vae_work_free(VaeWork *w)
{
        free(w->mem);
        free(w->acc);
        w->mem = NULL;
        w->acc = NULL;
}

void vae_draw_eps(VaeWork *w, const Vae *m, size_t batch, Rng *rng)
{
        for (size_t i = 0; i < batch * m->latent; i++)
                w->eps[i] = (real)rng_normal(rng);
}

void vae_encode(const Vae *m, VaeWork *w, const real *x, size_t batch)
{
        size_t L = m->latent, H = m->hidden;

        linear_fwd(&m->enc[0], x, w->h1, batch);
        relu(w->h1, batch * H);
        linear_fwd(&m->enc[1], w->h1, w->h2, batch);
        relu(w->h2, batch * H);
        linear_fwd(&m->enc[2], w->h2, w->out, batch);

        for (size_t b = 0; b < batch; b++) {
                const real *scale_arg = w->out + b * 2 * L + L;
                for (size_t j = 0; j < L; j++)
                        w->scale[b * L + j] = softplus(scale_arg[j]);
        }
}

void vae_decode(const Vae *m, VaeWork *w, const real *z, size_t batch)
{
        size_t H = m->hidden;

        linear_fwd(&m->dec[0], z, w->d1, batch);
        relu(w->d1, batch * H);
        linear_fwd(&m->dec[1], w->d1, w->d2, batch);
        relu(w->d2, batch * H);
        linear_fwd(&m->dec[2], w->d2, w->logits, batch);
}

void vae_log_weights(const Vae *m, VaeWork *w, const real *x, size_t batch)
{
        size_t D = m->data, L = m->latent;

        // reparameterised sample
        for (size_t b = 0; b < batch; b++) {
                const real *loc = w->out + b * 2 * L;
                for (size_t j = 0; j < L; j++) {
                        size_t k = b * L + j;
                        w->z[k] = loc[j] + w->scale[k] * w->eps[k];
                }
        }

        vae_decode(m, w, w->z, batch);

        // log_w = log p(z) + log p(x | z) - log q(z | x), summed in double
        for (size_t b = 0; b < batch; b++) {
                double log_pz = 0, log_qz = 0, log_px = 0;
                for (size_t j = 0; j < L; j++) {
                        double z = w->z[b * L + j];
                        double e = w->eps[b * L + j];
                        double s = w->scale[b * L + j];
                        log_pz += -0.5 * LOG_2PI - 0.5 * z * z;
                        // N(z; loc, s^2) at z = loc + s * e
                        log_qz += -0.5 * LOG_2PI - log(s) - 0.5 * e * e;
                }
                const real *lg = w->logits + b * D;
                const real *xb = x + b * D;
                for (size_t i = 0; i < D; i++) {
                        // negative BCE-with-logits
                        double l = lg[i];
                        log_px += l * xb[i] - (l > 0 ? l : 0) - log1p(exp(-fabs(l)));
                }
                double kl = log_qz - log_pz;
                w->rec[b] = (real)log_px;
                w->kl[b] = (real)kl;
                w->log_w[b] = (real)(log_px - kl);
        }
}

void vae_forward(const Vae *m, VaeWork *w, const real *x, size_t batch)
{
        vae_encode(m, w, x, batch);
        vae_log_weights(m, w, x, batch);
}

void vae_backward(Vae *m, VaeWork *w, const real *x, size_t batch)
{
        size_t D = m->data, L = m->latent, H = m->hidden;

        // d(-log p(x | z))/d logits = sigmoid(logits) - x
        for (size_t i = 0; i < batch * D; i++)
                w->g_logits[i] = sigmoid(w->logits[i]) - x[i];

        // generative network, down to z
        linear_bwd(&m->dec[2], w->d2, w->g_logits, w->g_d2, batch);
        relu_bwd(w->g_d2, w->d2, batch * H);
        linear_bwd(&m->dec[1], w->d1, w->g_d2, w->g_d1, batch);
        relu_bwd(w->g_d1, w->d1, batch * H);
        linear_bwd(&m->dec[0], w->z, w->g_d1, w->g_z, batch);

        // loss = -log p(x | z) + beta * (log q(z | x) - log p(z)), z = loc + scale * eps.
        // dL/dz = g_z + beta * z   (the beta * z is from -beta * log p(z)).
        // Total derivative of log q(z | x) w.r.t. loc is 0 and w.r.t. scale is -1/scale
        // (the z-path and the explicit path cancel), so
        //   dL/dloc = dL/dz,   dL/dscale = dL/dz * eps - beta/scale,
        // and scale = softplus(scale_arg) gives d scale / d scale_arg = sigmoid(scale_arg).
        const real beta = w->beta;
        for (size_t b = 0; b < batch; b++) {
                const real *scale_arg = w->out + b * 2 * L + L;
                real *g_loc = w->g_out + b * 2 * L;
                real *g_scale_arg = g_loc + L;
                for (size_t j = 0; j < L; j++) {
                        size_t k = b * L + j;
                        real gz = w->g_z[k] + beta * w->z[k];
                        g_loc[j] = gz;
                        g_scale_arg[j] = (gz * w->eps[k] - beta / w->scale[k]) * sigmoid(scale_arg[j]);
                }
        }

        // inference network
        linear_bwd(&m->enc[2], w->h2, w->g_out, w->g_h2, batch);
        relu_bwd(w->g_h2, w->h2, batch * H);
        linear_bwd(&m->enc[1], w->h1, w->g_h2, w->g_h1, batch);
        relu_bwd(w->g_h1, w->h1, batch * H);
        linear_bwd(&m->enc[0], x, w->g_h1, NULL, batch);
}

double vae_loss(const VaeWork *w, size_t batch)
{
        double s = 0;
        for (size_t b = 0; b < batch; b++)
                s += (double)w->beta * w->kl[b] - w->rec[b];
        return s;
}

void vae_eval(const Vae *m, VaeWork *w, const real *x, size_t batch, size_t n_samples, Rng *rng,
              double *elbo, double *log_px)
{
        double *max = w->acc;              // running max of log_w
        double *sum = w->acc + batch;      // running sum of exp(log_w - max)
        double *tot = w->acc + 2 * batch;  // running sum of log_w

        vae_encode(m, w, x, batch);
        for (size_t s = 0; s < n_samples; s++) {
                vae_draw_eps(w, m, batch, rng);
                vae_log_weights(m, w, x, batch);
                for (size_t b = 0; b < batch; b++) {
                        double lw = w->log_w[b];
                        if (s == 0) {
                                max[b] = lw;
                                sum[b] = 1;
                                tot[b] = lw;
                        } else {
                                tot[b] += lw;
                                if (lw > max[b]) {
                                        sum[b] = sum[b] * exp(max[b] - lw) + 1;
                                        max[b] = lw;
                                } else {
                                        sum[b] += exp(lw - max[b]);
                                }
                        }
                }
        }
        for (size_t b = 0; b < batch; b++) {
                *elbo += tot[b] / (double)n_samples;
                *log_px += max[b] + log(sum[b]) - log((double)n_samples);
        }
}
