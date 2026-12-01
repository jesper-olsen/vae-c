// Checks vae_forward against textbook formulas, vae_backward against central finite
// differences, vae_eval against a brute-force two-pass computation, and the model file round trip.
// Build with double precision: make gradcheck

#include "vae.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static_assert(sizeof(real) == sizeof(double), "build with -DVAE_REAL=double");

static const double PI = 3.14159265358979323846264338327950288;
static const double TOLERANCE = 1e-5;   // worst relative gradient error accepted

static const char *param_name(const Vae *m, size_t idx, char *buf, size_t n)
{
        const real *p = m->params + idx;
        for (int k = 0; k < 6; k++) {
                const Linear *l = k < 3 ? &m->enc[k] : &m->dec[k - 3];
                if (p >= l->w && p < l->w + l->in * l->out) {
                        snprintf(buf, n, "%s%d.w", k < 3 ? "enc" : "dec", k % 3);
                        return buf;
                }
                if (p >= l->b && p < l->b + l->out) {
                        snprintf(buf, n, "%s%d.b", k < 3 ? "enc" : "dec", k % 3);
                        return buf;
                }
        }
        return "?";
}

// log_w from the plain definitions: N(z; 0, 1), N(z; loc, scale^2), Bernoulli(sigmoid(logit)).
static double reference_log_w(const Vae *m, const VaeWork *w, const real *x, size_t b)
{
        size_t D = m->data, L = m->latent;
        double log_pz = 0, log_qz = 0, log_px = 0;
        for (size_t j = 0; j < L; j++) {
                double z = w->z[b * L + j];
                double loc = w->out[b * 2 * L + j];
                double var = (double)w->scale[b * L + j] * w->scale[b * L + j];
                log_pz += -0.5 * log(2 * PI) - 0.5 * z * z;
                log_qz += -0.5 * log(2 * PI * var) - (z - loc) * (z - loc) / (2 * var);
        }
        for (size_t i = 0; i < D; i++) {
                double p = 1 / (1 + exp(-(double)w->logits[b * D + i]));
                double xi = x[b * D + i];
                log_px += xi * log(p) + (1 - xi) * log(1 - p);
        }
        return log_pz + log_px - log_qz;
}

// Central difference of vae_loss w.r.t. params[idx] with step h (same x and eps).
static double fd_deriv(Vae *m, VaeWork *w, const real *x, size_t batch, size_t idx, double h)
{
        real orig = m->params[idx];
        m->params[idx] = orig + h;
        vae_forward(m, w, x, batch);
        double lp = vae_loss(w, batch);
        m->params[idx] = orig - h;
        vae_forward(m, w, x, batch);
        double lm = vae_loss(w, batch);
        m->params[idx] = orig;
        return (lp - lm) / (2 * h);
}

static double rel_err(double a, double num)
{
        return fabs(a - num) / (fabs(a) + fabs(num) + 1e-3);
}

// n_probe == 0: check every parameter; otherwise a random sample of n_probe.
static int check(const char *name, size_t data, size_t latent, size_t hidden, size_t batch, size_t n_probe,
                 uint64_t seed, real beta)
{
        Rng rng;
        Vae m;
        VaeWork w;
        rng_seed(&rng, seed);
        if (vae_init(&m, data, latent, hidden, &rng) != VAE_OK || vae_work_init(&w, &m, batch) != VAE_OK) {
                fprintf(stderr, "out of memory\n");
                return 1;
        }

        w.beta = beta;   // the loss being differentiated is vae_loss = sum(beta * kl - rec)
        real *x = malloc(batch * data * sizeof(real));
        real *analytic = malloc(m.n_params * sizeof(real));
        if (!x || !analytic) {
                fprintf(stderr, "out of memory\n");
                return 1;
        }
        for (size_t i = 0; i < batch * data; i++)
                x[i] = rng_uniform(&rng) < 0.5 ? 1 : 0;
        vae_draw_eps(&w, &m, batch, &rng);

        // forward
        vae_forward(&m, &w, x, batch);
        double fwd_err = 0;
        for (size_t b = 0; b < batch; b++) {
                double ref = reference_log_w(&m, &w, x, b);
                double e = fabs(ref - w.log_w[b]) / fabs(ref);
                if (e > fwd_err)
                        fwd_err = e;
        }

        // backward
        vae_zero_grad(&m);
        vae_backward(&m, &w, x, batch);
        for (size_t i = 0; i < m.n_params; i++)
                analytic[i] = m.grads[i];

        // finite differences on the same x and eps
        const double h = 1e-4;   // rounding noise ~ eps * |loss| / h dominates truncation here
        size_t n = n_probe ? n_probe : m.n_params;
        double worst = 0;
        size_t worst_idx = 0;
        for (size_t t = 0; t < n; t++) {
                size_t idx = t;
                if (n_probe) {   // round-robin over the 12 blocks, random element within
                        const Linear *l = (t / 2) % 6 < 3 ? &m.enc[(t / 2) % 6] : &m.dec[(t / 2) % 6 - 3];
                        const real *base = t % 2 ? l->b : l->w;
                        size_t size = t % 2 ? l->out : l->in * l->out;
                        idx = (size_t)(base - m.params) + rng_next(&rng) % size;
                }
                double a = analytic[idx];
                double err = rel_err(a, fd_deriv(&m, &w, x, batch, idx, h));
                // A ReLU kink inside the +-h stencil makes the central difference wrong at this step but not
                // at a smaller one; a real gradient error persists. So retry once with h / 10.
                if (err > TOLERANCE)
                        err = fmin(err, rel_err(a, fd_deriv(&m, &w, x, batch, idx, h / 10)));
                if (err > worst) {
                        worst = err;
                        worst_idx = idx;
                }
        }

        char buf[16];
        int ok = fwd_err < 1e-12 && worst < TOLERANCE;
        printf("%-28s params %-7zu probed %-7zu forward rel err %.1e  grad worst err %.1e (%s)  %s\n",
               name, m.n_params, n, fwd_err, worst, param_name(&m, worst_idx, buf, sizeof buf),
               ok ? "ok" : "FAIL");

        free(x);
        free(analytic);
        vae_work_free(&w);
        vae_free(&m);
        return !ok;
}

// vae_eval (encode once, streaming logsumexp) against explicitly stored log_w from
// vae_forward, drawing the same noise stream.
static int check_eval(void)
{
        enum { DATA = 20, LATENT = 5, BATCH = 4, S = 50 };
        Rng rng, r1, r2;
        Vae m;
        VaeWork w;
        rng_seed(&rng, 11);
        if (vae_init(&m, DATA, LATENT, 2 * LATENT, &rng) != VAE_OK || vae_work_init(&w, &m, BATCH) != VAE_OK) {
                fprintf(stderr, "out of memory\n");
                return 1;
        }

        real x[BATCH * DATA];
        double lw[S][BATCH];
        for (size_t i = 0; i < BATCH * DATA; i++)
                x[i] = rng_uniform(&rng) < 0.5 ? 1 : 0;

        double elbo = 0, log_px = 0;
        rng_seed(&r1, 7);
        vae_eval(&m, &w, x, BATCH, S, &r1, &elbo, &log_px);

        rng_seed(&r2, 7);
        for (size_t s = 0; s < S; s++) {
                vae_draw_eps(&w, &m, BATCH, &r2);
                vae_forward(&m, &w, x, BATCH);
                for (size_t b = 0; b < BATCH; b++)
                        lw[s][b] = w.log_w[b];
        }
        double elbo_ref = 0, log_px_ref = 0;
        for (size_t b = 0; b < BATCH; b++) {
                double mx = lw[0][b], sum = 0, tot = 0;
                for (size_t s = 0; s < S; s++)
                        mx = lw[s][b] > mx ? lw[s][b] : mx;
                for (size_t s = 0; s < S; s++) {
                        sum += exp(lw[s][b] - mx);
                        tot += lw[s][b];
                }
                elbo_ref += tot / S;
                log_px_ref += mx + log(sum) - log((double)S);
        }

        double e1 = fabs(elbo - elbo_ref) / fabs(elbo_ref);
        double e2 = fabs(log_px - log_px_ref) / fabs(log_px_ref);
        int ok = e1 < 1e-12 && e2 < 1e-12 && log_px >= elbo;   // Jensen: log mean exp >= mean log
        printf("%-28s samples %-6d elbo rel err %.1e  log p(x) rel err %.1e  log p(x) >= elbo: %s  %s\n",
               "eval vs two-pass", S, e1, e2, log_px >= elbo ? "yes" : "NO", ok ? "ok" : "FAIL");

        vae_work_free(&w);
        vae_free(&m);
        return !ok;
}

// vae_save / vae_load: parameters (and the hidden width) come back bit-exact, and the loaded model gives
// the same log_w.
static int check_save_load(void)
{
        enum { DATA = 20, LATENT = 5, HIDDEN = 9, BATCH = 4 };
        const char *path = "gradcheck.tmp";
        Rng rng;
        Vae a, b;
        VaeWork wa, wb;
        rng_seed(&rng, 5);
        if (vae_init(&a, DATA, LATENT, HIDDEN, &rng) != VAE_OK || vae_work_init(&wa, &a, BATCH) != VAE_OK) {
                fprintf(stderr, "out of memory\n");
                return 1;
        }
        int ok = vae_save(&a, path) == VAE_OK && vae_load(&b, path) == VAE_OK;
        double max_diff = -1, max_lw = -1;
        if (ok) {
                ok = b.data == a.data && b.latent == a.latent && b.hidden == HIDDEN && b.n_params == a.n_params
                     && vae_work_init(&wb, &b, BATCH) == VAE_OK;
        }
        if (ok) {
                real x[BATCH * DATA];
                for (size_t i = 0; i < BATCH * DATA; i++)
                        x[i] = rng_uniform(&rng) < 0.5 ? 1 : 0;
                vae_draw_eps(&wa, &a, BATCH, &rng);
                for (size_t i = 0; i < BATCH * LATENT; i++)
                        wb.eps[i] = wa.eps[i];
                vae_forward(&a, &wa, x, BATCH);
                vae_forward(&b, &wb, x, BATCH);
                max_diff = 0;
                for (size_t i = 0; i < a.n_params; i++)
                        max_diff = fmax(max_diff, fabs(a.params[i] - b.params[i]));
                max_lw = 0;
                for (size_t i = 0; i < BATCH; i++)
                        max_lw = fmax(max_lw, fabs(wa.log_w[i] - wb.log_w[i]));
                ok = max_diff == 0 && max_lw == 0;
                vae_work_free(&wb);
                vae_free(&b);
        }
        // a file with extra bytes after the parameters must be rejected
        FILE *f = fopen(path, "ab");
        int trailing_rejected = 0;
        if (f) {
                fputc(0, f);
                fclose(f);
                Vae c;
                trailing_rejected = vae_load(&c, path) != VAE_OK;
        }
        remove(path);
        ok = ok && trailing_rejected;
        printf("%-28s params max diff %.1e  log_w max diff %.1e  hidden kept, trailing byte rejected: %s  %s\n",
               "save/load round trip", max_diff, max_lw, trailing_rejected ? "yes" : "NO", ok ? "ok" : "FAIL");
        vae_work_free(&wa);
        vae_free(&a);
        return !ok;
}

int main(void)
{
        int fail = 0;
        for (uint64_t seed = 1; seed <= 3; seed++)
                fail |= check("tiny, all parameters", 20, 5, 10, 4, 0, seed, 1);
        for (uint64_t seed = 1; seed <= 2; seed++)
                fail |= check("mnist size, 600 stratified", 784, 128, 256, 3, 600, seed, 1);
        // KL warm-up: the same checks with the KL term down-weighted
        fail |= check("tiny, beta 0.3", 20, 5, 10, 4, 0, 1, (real)0.3);
        fail |= check("mnist size, beta 0.5", 784, 128, 256, 3, 600, 3, (real)0.5);
        // hidden width other than 2 * latent: no layer is square any more
        fail |= check("tiny, hidden 7", 20, 5, 7, 4, 0, 1, 1);
        fail |= check("mnist size, hidden 300", 784, 128, 300, 3, 600, 4, 1);
        fail |= check_eval();
        fail |= check_save_load();
        puts(fail ? "FAIL" : "PASS");
        return fail;
}
