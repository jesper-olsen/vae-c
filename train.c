// Mean-field VAE on binarized MNIST - port of train_variational_autoencoder_pytorch.py
// (altosaar/variational-autoencoder, --variational mean-field).
//
// usage: ./train <mnist-dir> [--latent_size N] [--batch_size N] [--test_batch_size N]
//                [--max_iterations N] [--log_interval N] [--n_samples N]
//                [--learning_rate X] [--seed N] [--save FILE] [--hidden_size N]
//                [--lr_final X] [--kl_warmup N] [--validate_last 0|1]
//
// --hidden_size N sets the width of both hidden layers of encoder and decoder (default 2 * latent_size,
// as in the original script).
//
// --save writes the best-validation model (see vae_save); ./demo reads it.
//
// Optional training changes, all off by default (the defaults are the original script):
//   --lr_final X        learning rate decays exponentially from --learning_rate to X over the run
//   --kl_warmup N       weight of the KL term ramps linearly from 0 to 1 over the first N steps
//   --validate_last 1   also validate after the last step (the original only validates at multiples
//                       of --log_interval, so the end of a decayed run would never be considered)
// Validation and test numbers always use the true ELBO / log p(x).
//
// Differences from the repo: MNIST is binarized once (pixel ~ Bernoulli(intensity / 255), seeded)
// instead of using Larochelle's binarization, with the same 50000 / 10000 / 10000 split (train and
// validation are the first and last parts of the 60000 training images).

#define MNIST_IMPLEMENTATION
#include "mnist.h"

#include "opt.h"
#include "rng.h"
#include "vae.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_TRAIN = 50000, N_VALID = 10000, N_TEST = 10000 };

typedef struct {
        const char *data_dir;
        const char *save_path;
        size_t latent_size, hidden_size, batch_size, test_batch_size;   // hidden_size 0 = 2 * latent_size
        size_t max_iterations, log_interval, n_samples;
        double learning_rate;
        double lr_final;       // 0 = constant learning rate
        size_t kl_warmup;      // 0 = no warm-up
        bool validate_last;
        uint64_t seed;
} Config;

static bool parse_count(const char *s, size_t *out)   // >= 0
{
        char *end;
        unsigned long long v = strtoull(s, &end, 10);
        *out = (size_t)v;
        return *s && !*end;
}

static bool parse_size(const char *s, size_t *out)   // > 0
{
        return parse_count(s, out) && *out > 0;
}

static bool parse_args(int argc, char **argv, Config *c)
{
        *c = (Config) {
                .latent_size = 128, .batch_size = 128, .test_batch_size = 512,
                .max_iterations = 30000, .log_interval = 10000, .n_samples = 1000,
                .learning_rate = 0.001, .seed = 582838,
        };
        if (argc < 2 || argv[1][0] == '-' || (argc - 2) % 2 != 0)
                return false;
        c->data_dir = argv[1];
        for (int i = 2; i < argc; i += 2) {
                const char *k = argv[i], *v = argv[i + 1];
                size_t seed;
                char *end;
                bool ok = true;
                if (!strcmp(k, "--latent_size"))
                        ok = parse_size(v, &c->latent_size);
                else if (!strcmp(k, "--hidden_size"))
                        ok = parse_size(v, &c->hidden_size);
                else if (!strcmp(k, "--batch_size"))
                        ok = parse_size(v, &c->batch_size);
                else if (!strcmp(k, "--test_batch_size"))
                        ok = parse_size(v, &c->test_batch_size);
                else if (!strcmp(k, "--max_iterations"))
                        ok = parse_size(v, &c->max_iterations);
                else if (!strcmp(k, "--log_interval"))
                        ok = parse_size(v, &c->log_interval);
                else if (!strcmp(k, "--n_samples"))
                        ok = parse_size(v, &c->n_samples);
                else if (!strcmp(k, "--learning_rate")) {
                        c->learning_rate = strtod(v, &end);
                        ok = *v && !*end && c->learning_rate > 0;
                } else if (!strcmp(k, "--seed")) {
                        ok = parse_size(v, &seed);
                        c->seed = seed;
                } else if (!strcmp(k, "--save")) {
                        c->save_path = v;
                } else if (!strcmp(k, "--lr_final")) {
                        c->lr_final = strtod(v, &end);
                        ok = *v && !*end && c->lr_final > 0;
                } else if (!strcmp(k, "--kl_warmup")) {
                        ok = parse_count(v, &c->kl_warmup);
                } else if (!strcmp(k, "--validate_last")) {
                        size_t flag;
                        ok = parse_count(v, &flag) && flag <= 1;
                        c->validate_last = flag;
                } else
                        ok = false;
                if (!ok) {
                        fprintf(stderr, "bad argument: %s %s\n", k, v);
                        return false;
                }
        }
        return true;
}

// learning rate at `step`: exponential decay from learning_rate to lr_final at the last step
static double lr_at(const Config *c, size_t step)
{
        if (c->lr_final <= 0 || c->max_iterations < 2)
                return c->learning_rate;
        double t = (double)step / (double)(c->max_iterations - 1);
        return c->learning_rate * pow(c->lr_final / c->learning_rate, t);
}

// weight of the KL term at `step`: linear ramp from 0 to 1 over the first kl_warmup steps
static double beta_at(const Config *c, size_t step)
{
        if (c->kl_warmup == 0 || step >= c->kl_warmup)
                return 1;
        return (double)step / (double)c->kl_warmup;
}

static double now(void)
{
        struct timespec ts;
        timespec_get(&ts, TIME_UTC);
        return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

// pixel ~ Bernoulli(intensity / 255), in place. P(u * 255 < p) = p / 255.
static void binarize(MnistImage *imgs, size_t n, Rng *rng)
{
        for (size_t i = 0; i < n; i++)
                for (int j = 0; j < MNIST_PIXELS; j++)
                        imgs[i].pixels[j] = rng_uniform(rng) * 255 < imgs[i].pixels[j];
}

static double mean_pixel(const MnistImage *imgs, size_t n)
{
        double s = 0;
        for (size_t i = 0; i < n; i++)
                for (int j = 0; j < MNIST_PIXELS; j++)
                        s += imgs[i].pixels[j];
        return s / ((double)n * MNIST_PIXELS);
}

static void load_batch(real *x, const MnistImage *imgs, const size_t *idx, size_t n)
{
        for (size_t i = 0; i < n; i++) {
                const MnistImage *img = imgs + (idx ? idx[i] : i);
                for (int j = 0; j < MNIST_PIXELS; j++)
                        x[i * MNIST_PIXELS + j] = img->pixels[j];
        }
}

static void shuffle(size_t *idx, size_t n, Rng *rng)
{
        for (size_t i = n - 1; i > 0; i--) {
                size_t j = (size_t)(rng_uniform(rng) * (double)(i + 1));
                size_t t = idx[i];
                idx[i] = idx[j];
                idx[j] = t;
        }
}

// mean ELBO and mean importance-sampled log p(x) over imgs[0..n)
static void evaluate(const Vae *m, VaeWork *w, const MnistImage *imgs, size_t n, size_t batch,
                     size_t n_samples, Rng *rng, real *x, double *elbo, double *log_px)
{
        *elbo = *log_px = 0;
        for (size_t i = 0; i < n; i += batch) {
                size_t b = n - i < batch ? n - i : batch;
                load_batch(x, imgs + i, nullptr, b);
                vae_eval(m, w, x, b, n_samples, rng, elbo, log_px);
        }
        *elbo /= (double)n;
        *log_px /= (double)n;
}

int main(int argc, char **argv)
{
        Config cfg;
        if (!parse_args(argc, argv, &cfg)) {
                fprintf(stderr,
                        "usage: %s <mnist-dir> [--latent_size N] [--batch_size N] [--test_batch_size N]\n"
                        "          [--max_iterations N] [--log_interval N] [--n_samples N]\n"
                        "          [--learning_rate X] [--seed N] [--save FILE] [--hidden_size N]\n"
                        "          [--lr_final X] [--kl_warmup N] [--validate_last 0|1]\n", argv[0]);
                return 2;
        }

        int rc = 1;
        Mnist mnist = {};
        Vae model = {};
        VaeWork work = {};
        RmsProp opt = {};
        real *x = nullptr, *best = nullptr;
        size_t *perm = nullptr;

        double start_time = now();
        Rng rng;
        rng_seed(&rng, cfg.seed);

        MnistError e = mnist_load(&mnist, cfg.data_dir);
        if (e.kind != MNIST_OK) {
                char msg[256];
                mnist_error_format(msg, sizeof msg, &e);
                fprintf(stderr, "loading %s failed: %s\n", cfg.data_dir, msg);
                return 1;
        }
        if (mnist.n_train != N_TRAIN + N_VALID || mnist.n_test != N_TEST) {
                fprintf(stderr, "expected 60000 training and 10000 test images, got %zu and %zu\n",
                        mnist.n_train, mnist.n_test);
                goto done;
        }

        binarize(mnist.train_images, mnist.n_train, &rng);
        binarize(mnist.test_images, mnist.n_test, &rng);
        const MnistImage *train = mnist.train_images;
        const MnistImage *valid = mnist.train_images + N_TRAIN;
        const MnistImage *test = mnist.test_images;
        printf("Binarized MNIST: %d train, %d valid, %d test; mean pixel %.4f / %.4f / %.4f\n",
               N_TRAIN, N_VALID, N_TEST, mean_pixel(train, N_TRAIN), mean_pixel(valid, N_VALID),
               mean_pixel(test, N_TEST));

        size_t cap = cfg.batch_size > cfg.test_batch_size ? cfg.batch_size : cfg.test_batch_size;
        size_t hidden = cfg.hidden_size ? cfg.hidden_size : 2 * cfg.latent_size;
        x = malloc(cap * MNIST_PIXELS * sizeof(real));
        perm = malloc(N_TRAIN * sizeof(size_t));
        if (!x || !perm || vae_init(&model, MNIST_PIXELS, cfg.latent_size, hidden, &rng) != VAE_OK
            || vae_work_init(&work, &model, cap) != VAE_OK
            || !rmsprop_init(&opt, model.n_params, (real)cfg.learning_rate)) {
                fprintf(stderr, "out of memory\n");
                goto done;
        }
        best = malloc(model.n_params * sizeof(real));
        if (!best) {
                fprintf(stderr, "out of memory\n");
                goto done;
        }
        printf("Model: latent %zu, hidden %zu, %zu parameters\n", model.latent, model.hidden, model.n_params);
        for (size_t i = 0; i < N_TRAIN; i++)
                perm[i] = i;
        shuffle(perm, N_TRAIN, &rng);

        double best_valid_elbo = -1e300;
        long best_step = -1;
        size_t pos = 0;
        size_t examples = 0;
        double train_time = 0;
        double t0 = now();

        for (size_t step = 0; step < cfg.max_iterations; step++) {
                // shuffled epochs; the last batch of an epoch may be smaller (as torch's DataLoader)
                if (pos == N_TRAIN) {
                        shuffle(perm, N_TRAIN, &rng);
                        pos = 0;
                }
                size_t b = N_TRAIN - pos < cfg.batch_size ? N_TRAIN - pos : cfg.batch_size;
                load_batch(x, train, perm + pos, b);
                pos += b;

                opt.lr = (real)lr_at(&cfg, step);
                work.beta = (real)beta_at(&cfg, step);
                vae_zero_grad(&model);
                vae_draw_eps(&work, &model, b, &rng);
                vae_forward(&model, &work, x, b);
                vae_backward(&model, &work, x, b);
                rmsprop_step(&opt, model.params, model.grads);
                examples += b;

                bool last = step + 1 == cfg.max_iterations;
                if (step % cfg.log_interval == 0 || (cfg.validate_last && last)) {
                        train_time += now() - t0;
                        double train_elbo = 0;   // true ELBO of the last minibatch only
                        for (size_t k = 0; k < b; k++)
                                train_elbo += work.log_w[k];
                        train_elbo /= (double)b;
                        double valid_elbo, valid_log_px;
                        evaluate(&model, &work, valid, N_VALID, cfg.test_batch_size, cfg.n_samples,
                                 &rng, x, &valid_elbo, &valid_log_px);
                        printf("Step %-10zu\tTrain ELBO estimate: %-5.3f\tValidation ELBO estimate: %-5.3f\t"
                               "Validation log p(x) estimate: %-5.3f\tSpeed: %-5.2e examples/s",
                               step, train_elbo, valid_elbo, valid_log_px,
                               train_time > 0 ? (double)examples / train_time : 0.0);
                        if (cfg.lr_final > 0 || cfg.kl_warmup > 0)
                                printf("\tlr: %.2e\tbeta: %.2f", (double)opt.lr, (double)work.beta);
                        printf("\n");
                        fflush(stdout);
                        if (valid_elbo > best_valid_elbo) {
                                best_valid_elbo = valid_elbo;
                                best_step = (long)step;
                                memcpy(best, model.params, model.n_params * sizeof(real));
                        }
                        t0 = now();
                }
        }

        if (best_step < 0) {
                fprintf(stderr, "no usable checkpoint (validation ELBO was never finite)\n");
                goto done;
        }
        memcpy(model.params, best, model.n_params * sizeof(real));
        double test_elbo, test_log_px;
        evaluate(&model, &work, test, N_TEST, cfg.test_batch_size, cfg.n_samples, &rng, x,
                 &test_elbo, &test_log_px);
        printf("Best checkpoint: step %ld\tTest ELBO estimate: %-5.3f\tTest log p(x) estimate: %-5.3f\n",
               best_step, test_elbo, test_log_px);
        if (cfg.save_path) {
                if (vae_save(&model, cfg.save_path) != VAE_OK) {
                        fprintf(stderr, "could not write %s\n", cfg.save_path);
                        goto done;
                }
                printf("Saved best checkpoint (step %ld) to %s\n", best_step, cfg.save_path);
        }
        printf("Total time: %.2f minutes\n", (now() - start_time) / 60);
        rc = 0;

done:
        free(x);
        free(best);
        free(perm);
        rmsprop_free(&opt);
        vae_work_free(&work);
        vae_free(&model);
        mnist_free(&mnist);
        return rc;
}
