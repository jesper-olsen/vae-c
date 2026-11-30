// Demo of a trained model (from `./train <mnist-dir> --save FILE`). Writes, for --out PREFIX:
//
//   PREFIX_recon.dat     4 x 10 tiles, one column per digit 0-9: original | binarized input |
//                        decoded from the posterior mean | decoded from one sample of q(z | x)
//   PREFIX_samples.dat   6 x 10 tiles decoded from z ~ N(0, I)
//   PREFIX_morph.dat     6 x 11 tiles: straight line in latent space between the posterior means
//                        of two test digits (the digit pairs are listed in PREFIX_morph.txt)
//   PREFIX_traverse.dat  8 x 9 tiles: one latent dimension at a time swept from -3 to 3, all others
//                        0 (dimension and its mean KL per row listed in PREFIX_traverse.txt)
//   PREFIX_latents.f32   posterior means and std devs of all test images, for plots.py:
//                        uint32 n, uint32 latent, then n records of float32 (label, mean[latent],
//                        std[latent])
//
// The .dat files are text matrices of 28 x 28 tiles (gnuplot `matrix`); decoded tiles show the
// Bernoulli probabilities sigmoid(logits), not sampled pixels. Digits are taken from the test set:
// the (OFFSET + 1)-th image of each digit. Render with demo.gp (gnuplot) and plots.py (matplotlib).
//
// usage: ./demo <model-file> <mnist-dir> [--seed N] [--out PREFIX] [--offset N]

#define MNIST_IMPLEMENTATION
#include "mnist.h"

#include "rng.h"
#include "vae.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tgmath.h>

enum {
        N_COLS = 10, RECON_ROWS = 4, SAMPLE_ROWS = 6,
        N_PAIRS = 6, MORPH_STEPS = 11,
        N_TRAVERSE = 8, TRAVERSE_STEPS = 9,
        WORK_CAP = 500,   // images per encoder batch; also >= every decode batch below
};
static const int PAIRS[N_PAIRS][2] = {{3, 8}, {1, 7}, {0, 6}, {4, 9}, {2, 7}, {5, 3}};
static const double TRAVERSE_RANGE = 3;   // dimensions are swept over [-3, 3]

typedef struct {
        size_t n, latent;
        real *mu, *sigma;   // n x latent: posterior means and std devs
        double *kl;         // latent: KL(q(z_j | x) || N(0, 1)) averaged over the images
} Latents;

static real sigmoid(real a)
{
        if (a >= 0)
                return 1 / (1 + exp(-a));
        real e = exp(a);
        return e / (1 + e);
}

// dst (n x data) = sigmoid(dec(z)), z: n x latent
static void decode_tiles(const Vae *m, VaeWork *w, const real *z, size_t n, real *dst)
{
        vae_decode(m, w, z, n);
        for (size_t i = 0; i < n * m->data; i++)
                dst[i] = sigmoid(w->logits[i]);
}

// Encodes n images (n x data, values in {0, 1}); fills mu, sigma and the mean KL per dimension.
static bool encode_all(const Vae *m, VaeWork *w, const real *x, size_t n, Latents *lat)
{
        size_t L = m->latent;
        lat->n = n;
        lat->latent = L;
        lat->mu = malloc(n * L * sizeof(real));
        lat->sigma = malloc(n * L * sizeof(real));
        lat->kl = calloc(L, sizeof(double));
        if (!lat->mu || !lat->sigma || !lat->kl)
                return false;
        for (size_t i = 0; i < n; i += w->cap) {
                size_t b = n - i < w->cap ? n - i : w->cap;
                vae_encode(m, w, x + i * m->data, b);
                for (size_t k = 0; k < b; k++)
                        for (size_t j = 0; j < L; j++) {
                                double mu = w->out[k * 2 * L + j];
                                double s = w->scale[k * L + j];
                                lat->mu[(i + k) * L + j] = (real)mu;
                                lat->sigma[(i + k) * L + j] = (real)s;
                                lat->kl[j] += 0.5 * (mu * mu + s * s - 1) - log(s);
                        }
        }
        for (size_t j = 0; j < L; j++)
                lat->kl[j] /= (double)n;
        return true;
}

static void free_latents(Latents *lat)
{
        free(lat->mu);
        free(lat->sigma);
        free(lat->kl);
}

// first test image index of each digit at position `offset` (0 = the first one)
static bool pick_digits(const Mnist *m, size_t offset, size_t idx[N_COLS])
{
        size_t count[N_COLS] = {};
        size_t found = 0;
        for (size_t i = 0; i < m->n_test && found < N_COLS; i++) {
                uint8_t d = m->test_labels[i];
                if (d < N_COLS && count[d]++ == offset) {
                        idx[d] = i;
                        found++;
                }
        }
        return found == N_COLS;
}

// Writes rows x cols tiles of 28 x 28 values as one text matrix (gnuplot `matrix`).
// Tile (r, c) is tiles[(r * cols + c) * MNIST_PIXELS ...].
static bool write_grid(const char *path, const real *tiles, size_t rows, size_t cols)
{
        FILE *f = fopen(path, "w");
        if (!f)
                return false;
        for (size_t r = 0; r < rows; r++) {
                for (size_t y = 0; y < MNIST_ROWS; y++) {
                        for (size_t c = 0; c < cols; c++) {
                                const real *t = tiles + (r * cols + c) * MNIST_PIXELS + y * MNIST_COLS;
                                for (size_t x = 0; x < MNIST_COLS; x++)
                                        fprintf(f, "%s%.3f", c || x ? " " : "", (double)t[x]);
                        }
                        fputc('\n', f);
                }
        }
        return fclose(f) == 0;
}

static bool write_latents(const char *path, const Latents *lat, const uint8_t *labels)
{
        size_t L = lat->latent, rec_len = 1 + 2 * L;
        FILE *f = fopen(path, "wb");
        if (!f)
                return false;
        uint32_t hdr[2] = {(uint32_t)lat->n, (uint32_t)L};
        bool ok = fwrite(hdr, sizeof hdr[0], 2, f) == 2;
        float *rec = malloc(rec_len * sizeof(float));
        if (!rec) {
                fclose(f);
                return false;
        }
        for (size_t i = 0; i < lat->n && ok; i++) {
                rec[0] = labels[i];
                for (size_t j = 0; j < L; j++) {
                        rec[1 + j] = (float)lat->mu[i * L + j];
                        rec[1 + L + j] = (float)lat->sigma[i * L + j];
                }
                ok = fwrite(rec, sizeof(float), rec_len, f) == rec_len;
        }
        free(rec);
        return fclose(f) == 0 && ok;
}

static bool write_grid_named(const char *prefix, const char *suffix, const real *tiles, size_t rows,
                             size_t cols)
{
        char path[512];
        snprintf(path, sizeof path, "%s_%s.dat", prefix, suffix);
        if (!write_grid(path, tiles, rows, cols)) {
                fprintf(stderr, "could not write %s\n", path);
                return false;
        }
        printf("wrote %s\n", path);
        return true;
}

int main(int argc, char **argv)
{
        const char *prefix = "vae";
        uint64_t seed = 1;
        size_t offset = 0;
        bool args_ok = argc >= 3 && argv[1][0] != '-' && argv[2][0] != '-' && (argc - 3) % 2 == 0;
        for (int i = 3; args_ok && i < argc; i += 2) {
                char *end;
                if (!strcmp(argv[i], "--seed")) {
                        seed = strtoull(argv[i + 1], &end, 10);
                        args_ok = *argv[i + 1] && !*end;
                } else if (!strcmp(argv[i], "--offset")) {
                        offset = strtoull(argv[i + 1], &end, 10);
                        args_ok = *argv[i + 1] && !*end;
                } else if (!strcmp(argv[i], "--out"))
                        prefix = argv[i + 1];
                else
                        args_ok = false;
        }
        if (!args_ok) {
                fprintf(stderr, "usage: %s <model-file> <mnist-dir> [--seed N] [--out PREFIX] [--offset N]\n",
                        argv[0]);
                return 2;
        }

        int rc = 1;
        Vae model = {};
        VaeWork work = {};
        Mnist mnist = {};
        Latents lat = {};
        real *x = nullptr, *z = nullptr, *recon = nullptr, *samples = nullptr, *morph = nullptr;
        real *traverse = nullptr;
        char path[512];

        if (vae_load(&model, argv[1]) != VAE_OK) {
                fprintf(stderr, "could not read model file %s\n", argv[1]);
                return 1;
        }
        if (model.data != MNIST_PIXELS) {
                fprintf(stderr, "model has %zu inputs, MNIST has %d\n", model.data, MNIST_PIXELS);
                goto done;
        }
        MnistError e = mnist_load(&mnist, argv[2]);
        if (e.kind != MNIST_OK) {
                char msg[256];
                mnist_error_format(msg, sizeof msg, &e);
                fprintf(stderr, "loading %s failed: %s\n", argv[2], msg);
                goto done;
        }
        size_t idx[N_COLS];
        if (!pick_digits(&mnist, offset, idx)) {
                fprintf(stderr, "test set does not have %zu images of every digit\n", offset + 1);
                goto done;
        }

        const size_t P = MNIST_PIXELS, L = model.latent, n = mnist.n_test;
        const size_t n_samples = SAMPLE_ROWS * N_COLS, n_morph = N_PAIRS * MORPH_STEPS;
        const size_t n_trav = L < N_TRAVERSE ? L : N_TRAVERSE, n_trav_tiles = n_trav * TRAVERSE_STEPS;
        x = malloc(n * P * sizeof(real));
        z = malloc(WORK_CAP * L * sizeof(real));
        recon = malloc(RECON_ROWS * N_COLS * P * sizeof(real));
        samples = malloc(n_samples * P * sizeof(real));
        morph = malloc(n_morph * P * sizeof(real));
        traverse = malloc(n_trav_tiles * P * sizeof(real));
        if (!x || !z || !recon || !samples || !morph || !traverse
            || vae_work_init(&work, &model, WORK_CAP) != VAE_OK) {
                fprintf(stderr, "out of memory\n");
                goto done;
        }
        Rng rng;
        rng_seed(&rng, seed);

        // binarize the test set (pixel ~ Bernoulli(intensity / 255), as in training) and encode it
        for (size_t i = 0; i < n; i++)
                for (size_t j = 0; j < P; j++)
                        x[i * P + j] = rng_uniform(&rng) * 255 < mnist.test_images[i].pixels[j];
        if (!encode_all(&model, &work, x, n, &lat)) {
                fprintf(stderr, "out of memory\n");
                goto done;
        }

        // reconstructions: original | binarized | decode(mean) | decode(one sample of q)
        for (size_t c = 0; c < N_COLS; c++)
                for (size_t j = 0; j < P; j++) {
                        recon[(0 * N_COLS + c) * P + j] = (real)mnist.test_images[idx[c]].pixels[j] / 255;
                        recon[(1 * N_COLS + c) * P + j] = x[idx[c] * P + j];
                }
        for (size_t c = 0; c < N_COLS; c++)
                memcpy(z + c * L, lat.mu + idx[c] * L, L * sizeof(real));
        decode_tiles(&model, &work, z, N_COLS, recon + 2 * N_COLS * P);
        for (size_t c = 0; c < N_COLS; c++)
                for (size_t j = 0; j < L; j++)
                        z[c * L + j] = lat.mu[idx[c] * L + j]
                                       + lat.sigma[idx[c] * L + j] * (real)rng_normal(&rng);
        decode_tiles(&model, &work, z, N_COLS, recon + 3 * N_COLS * P);

        // images made up from the prior
        for (size_t i = 0; i < n_samples * L; i++)
                z[i] = (real)rng_normal(&rng);
        decode_tiles(&model, &work, z, n_samples, samples);

        // latent-space morphs between the posterior means of two digits
        for (size_t r = 0; r < N_PAIRS; r++) {
                const real *za = lat.mu + idx[PAIRS[r][0]] * L, *zb = lat.mu + idx[PAIRS[r][1]] * L;
                for (size_t s = 0; s < MORPH_STEPS; s++) {
                        real t = (real)s / (MORPH_STEPS - 1);
                        for (size_t j = 0; j < L; j++)
                                z[(r * MORPH_STEPS + s) * L + j] = (1 - t) * za[j] + t * zb[j];
                }
        }
        decode_tiles(&model, &work, z, n_morph, morph);

        // traversals of the n_trav dimensions with the highest mean KL
        size_t top[N_TRAVERSE];
        bool *used = calloc(L, sizeof(bool));
        if (!used) {
                fprintf(stderr, "out of memory\n");
                goto done;
        }
        for (size_t r = 0; r < n_trav; r++) {
                size_t best = L;
                for (size_t j = 0; j < L; j++)
                        if (!used[j] && (best == L || lat.kl[j] > lat.kl[best]))
                                best = j;
                used[best] = true;
                top[r] = best;
        }
        free(used);
        memset(z, 0, n_trav_tiles * L * sizeof(real));
        for (size_t r = 0; r < n_trav; r++)
                for (size_t s = 0; s < TRAVERSE_STEPS; s++)
                        z[(r * TRAVERSE_STEPS + s) * L + top[r]]
                                = (real)(TRAVERSE_RANGE * (2.0 * (double)s / (TRAVERSE_STEPS - 1) - 1));
        decode_tiles(&model, &work, z, n_trav_tiles, traverse);

        if (!write_grid_named(prefix, "recon", recon, RECON_ROWS, N_COLS)
            || !write_grid_named(prefix, "samples", samples, SAMPLE_ROWS, N_COLS)
            || !write_grid_named(prefix, "morph", morph, N_PAIRS, MORPH_STEPS)
            || !write_grid_named(prefix, "traverse", traverse, n_trav, TRAVERSE_STEPS))
                goto done;

        snprintf(path, sizeof path, "%s_morph.txt", prefix);
        FILE *f = fopen(path, "w");
        if (!f) {
                fprintf(stderr, "could not write %s\n", path);
                goto done;
        }
        for (size_t r = 0; r < N_PAIRS; r++)
                fprintf(f, "%d %d\n", PAIRS[r][0], PAIRS[r][1]);
        fclose(f);
        snprintf(path, sizeof path, "%s_traverse.txt", prefix);
        f = fopen(path, "w");
        if (!f) {
                fprintf(stderr, "could not write %s\n", path);
                goto done;
        }
        fprintf(f, "# dim  mean_kl   (rows of %s_traverse.dat, sweep %+g .. %+g)\n", prefix, -TRAVERSE_RANGE,
                TRAVERSE_RANGE);
        for (size_t r = 0; r < n_trav; r++)
                fprintf(f, "%zu %.4f\n", top[r], lat.kl[top[r]]);
        fclose(f);

        snprintf(path, sizeof path, "%s_latents.f32", prefix);
        if (!write_latents(path, &lat, mnist.test_labels)) {
                fprintf(stderr, "could not write %s\n", path);
                goto done;
        }
        printf("wrote %s_morph.txt, %s_traverse.txt, %s\n", prefix, prefix, path);
        if (strcmp(prefix, "vae"))
                printf("render: gnuplot -e \"prefix='%s'\" demo.gp; python3 plots.py %s\n", prefix, prefix);
        else
                printf("render: gnuplot demo.gp; python3 plots.py\n");
        rc = 0;

done:
        free(x);
        free(z);
        free(recon);
        free(samples);
        free(morph);
        free(traverse);
        free_latents(&lat);
        vae_work_free(&work);
        vae_free(&model);
        mnist_free(&mnist);
        return rc;
}
