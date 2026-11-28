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
// Output of vae_forward: log_w.
typedef struct {
        size_t cap;
        real *mem;
        real *eps;                 // cap x latent, standard normal noise (caller fills)
        real *h1, *h2, *out;       // encoder: hidden, hidden, [loc | scale_arg]
        real *scale, *z;           // softplus(scale_arg), loc + scale * eps
        real *d1, *d2, *logits;    // decoder
        real *log_w;               // cap
        real *g_logits, *g_d2, *g_d1, *g_z, *g_out, *g_h2, *g_h1;
} VaeWork;

// nn.Linear-style init: weights and biases ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in)).
[[nodiscard]] VaeStatus vae_init(Vae *m, size_t data, size_t latent, Rng *rng);
void vae_free(Vae *m);
void vae_zero_grad(Vae *m);

[[nodiscard]] VaeStatus vae_work_init(VaeWork *w, const Vae *m, size_t cap);
void vae_work_free(VaeWork *w);

// Fill w->eps for `batch` examples.
void vae_draw_eps(VaeWork *w, const Vae *m, size_t batch, Rng *rng);

// x: batch x data, values in {0, 1}. Reads w->eps, writes w->log_w.
void vae_forward(const Vae *m, VaeWork *w, const real *x, size_t batch);

// Accumulates d(loss)/d(params) into m->grads, where loss = -sum_b log_w[b].
// Must follow vae_forward on the same x and w; call vae_zero_grad first.
void vae_backward(Vae *m, VaeWork *w, const real *x, size_t batch);

// -sum_b log_w[b] (the quantity vae_backward differentiates).
double vae_loss(const VaeWork *w, size_t batch);

#endif
