#ifndef VAE_H
#define VAE_H

#include <stddef.h>
#include "rng.h"

// Port of the mean-field model in altosaar/variational-autoencoder
// (train_variational_autoencoder_pytorch.py). Hidden size is 2 * latent, as there.
//
//   generative:  z ~ N(0, I);  x | z ~ Bernoulli(logits = dec(z))
//   inference:   q(z | x) = N(loc, softplus(scale_arg)^2),  [loc | scale_arg] = enc(x)
//   per-example estimate: log_w = log p(z) + log p(x | z) - log q(z | x),
//   with z = loc + scale * eps (reparameterised).

#ifndef VAE_REAL
#define VAE_REAL float
#endif
typedef VAE_REAL real;

typedef enum {
        VAE_OK,
        VAE_ERR_NOMEM,
        VAE_ERR_IO,
} VaeStatus;

typedef struct {
        size_t in, out;
        real *w, *b;     // w: out x in, row-major (torch nn.Linear layout)
        real *gw, *gb;   // gradients, same shapes
} Linear;

typedef struct {
        size_t data, latent, hidden;
        Linear enc[3];   // data -> hidden -> hidden -> 2 * latent
        Linear dec[3];   // latent -> hidden -> hidden -> data
        size_t n_params;
        real *params;    // all weights and biases, contiguous
        real *grads;     // same layout as params
} Vae;

// Activations and gradient buffers for up to `cap` examples. Input: eps.
// Output of vae_forward: log_w (single-sample ELBO estimate = rec - kl), with
// rec = log p(x | z) and kl = log q(z | x) - log p(z) kept separately.
typedef struct {
        size_t cap;
        real *mem;
        real *eps;                 // cap x latent, standard normal noise (caller fills)
        real *h1, *h2, *out;       // encoder: hidden, hidden, [loc | scale_arg]
        real *scale, *z;           // softplus(scale_arg), loc + scale * eps
        real *d1, *d2, *logits;    // decoder
        real *log_w, *rec, *kl;    // cap each
        real beta;                 // weight of kl in the training objective (vae_loss, vae_backward); 1 = ELBO
        real *g_logits, *g_d2, *g_d1, *g_z, *g_out, *g_h2, *g_h1;
        double *acc;               // 3 * cap, scratch for vae_eval
} VaeWork;

// nn.Linear-style init: weights and biases ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in)).
// `hidden` is the width of both hidden layers (the original script uses 2 * latent).
[[nodiscard]] VaeStatus vae_init(Vae *m, size_t data, size_t latent, size_t hidden, Rng *rng);
void vae_free(Vae *m);
void vae_zero_grad(Vae *m);

[[nodiscard]] VaeStatus vae_work_init(VaeWork *w, const Vae *m, size_t cap);
void vae_work_free(VaeWork *w);

// Model file: 20-byte header (magic "VAE2", data, latent, hidden, sizeof(real) as uint32, native
// byte order), then the parameters. vae_load allocates *m from the header; release it with vae_free.
[[nodiscard]] VaeStatus vae_save(const Vae *m, const char *path);
[[nodiscard]] VaeStatus vae_load(Vae *m, const char *path);

// Fill w->eps for `batch` examples.
void vae_draw_eps(VaeWork *w, const Vae *m, size_t batch, Rng *rng);

// Generative network only: w->logits (batch x data) = dec(z), z: batch x latent.
void vae_decode(const Vae *m, VaeWork *w, const real *z, size_t batch);

// x: batch x data, values in {0, 1}.
// vae_forward = vae_encode + vae_log_weights. The split lets vae_eval encode once and
// then draw many samples of z per example.
void vae_encode(const Vae *m, VaeWork *w, const real *x, size_t batch);        // writes w->out, w->scale
void vae_log_weights(const Vae *m, VaeWork *w, const real *x, size_t batch);   // reads w->eps, writes w->log_w
void vae_forward(const Vae *m, VaeWork *w, const real *x, size_t batch);

// Accumulates d(loss)/d(params) into m->grads, where loss = vae_loss(w, batch).
// Must follow vae_forward on the same x and w; call vae_zero_grad first.
void vae_backward(Vae *m, VaeWork *w, const real *x, size_t batch);

// sum_b (beta * kl[b] - rec[b]): the training objective vae_backward differentiates.
// With w->beta = 1 (the default) this is -sum_b log_w[b]; beta < 1 is KL warm-up.
// vae_eval always uses the true ELBO and ignores beta.
double vae_loss(const VaeWork *w, size_t batch);

// Evaluation with n_samples draws of z per example, q(z | x) as the proposal. Adds to
//   *elbo   : sum over examples of mean_s log_w
//   *log_px : sum over examples of logsumexp_s(log_w) - log(n_samples)   (importance sampling)
// Uses w->eps as scratch; draws noise from rng.
void vae_eval(const Vae *m, VaeWork *w, const real *x, size_t batch, size_t n_samples, Rng *rng,
              double *elbo, double *log_px);

#endif
