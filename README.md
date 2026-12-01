# vae-c

A C23 port of the mean-field VAE in
[altosaar/variational-autoencoder](https://github.com/altosaar/variational-autoencoder)
(`train_variational_autoencoder_pytorch.py --variational mean-field`), trained on binarized MNIST.
Backpropagation is written by hand; there is no framework, and BLAS is optional.

## Build

Needs a C23 compiler (clang) and `mnist.h` from [mnist-c](https://github.com/jesper-olsen/mnist-c).

    make                 # train, demo, gradcheck (mnist.h is looked up in MNIST_DIR=../mnist-c)
    make test            # gradient check and self-tests

BLAS for the linear layers is on by default on macOS (Accelerate). On Linux use `make OPENBLAS=1`;
`make BLAS=0` uses plain C loops (about 4x slower).

## Run

    ./train MNIST --save vae.model       # MNIST: directory with the four idx files
    ./demo vae.model MNIST --out run1    # writes the data files for the figures
    gnuplot -e "prefix='run1'" demo.gp   # run1_recon.png, run1_samples.png
    uv run plots.py run1                 # run1_morph/traverse/scatter/tsne.png + metrics

`train` defaults match the original script: 30000 steps, batch 128, 128 latent dimensions, centered
RMSprop at 1e-3, and a 1000-sample importance-sampled log p(x). `--n_samples 100` makes evaluation
much faster. Other options: `--latent_size --batch_size --test_batch_size --max_iterations
--log_interval --learning_rate --seed`, `--hidden_size` (width of the hidden layers, default
2 x latent size as in the original), and the training tweaks below. `demo` takes `--seed` and
`--offset N` (use the N+1-th test image of each digit).

`plots.py` declares its dependencies (numpy, matplotlib, scikit-learn) inline, so `uv run` sets them
up; with plain `python3 plots.py run1` install them yourself (t-SNE is skipped without scikit-learn).
It reads only the files `demo` writes, so it does not depend on the model architecture.

## Training tweaks

Not in the original script and off by default, so a plain `./train` is still the original. The best
configuration so far (about 4 minutes on a MacBook Air):

    ./train MNIST --max_iterations 60000 --lr_final 1e-4 --kl_warmup 10000 --hidden_size 512 \
                  --log_interval 10000 --validate_last 1 --n_samples 100 --save vae.model

- `--lr_final X` decays the learning rate exponentially from `--learning_rate` to X over the run.
  Decaying fast in a short run freezes an under-trained model; use it with a long enough run.
- `--kl_warmup N` ramps the weight of the KL term linearly from 0 to 1 over the first N steps.
  Validation and test numbers always use the true ELBO.
- `--validate_last 1` also validates after the last step. The original only validates at multiples
  of `--log_interval`, so without this the end of a decayed run is never considered.

Evaluation dominates the run time (about a minute per 1000-sample pass), hence `--n_samples 100`
above; drop it for the 1000-sample log p(x) used elsewhere. Compare runs with the `plots.py`
metrics: KL warm-up mainly changes how much information the latent code carries, while width and
training length mainly improve the fit.

## Figures

| File | Shows |
|---|---|
| `*_recon.png` | test digits: original, binarized input, decoded from the posterior mean, decoded from a posterior sample |
| `*_samples.png` | images decoded from z ~ N(0, I) |
| `*_morph.png` | straight line in latent space between two digits, decoded |
| `*_traverse.png` | one latent dimension at a time swept from -3 to 3, others 0 |
| `*_scatter.png`, `*_tsne.png` | posterior means of the test set, coloured by digit |

`plots.py` also prints numbers that are handy for comparing models: KL per image, how many latent
dimensions are active, and the 5-NN accuracy of the posterior means.

![recon](run1_recon.png)
![samples](run1_samples.png)
![morph](run1_morph.png)
![traverse](run1_traverse.png)
![scatter](run1_scatter.png)
![tsne](run1_tsne.png)

## Files

| File | Contents |
|---|---|
| `vae.c/.h` | model: forward, hand-written backward, importance-sampled evaluation, save/load |
| `opt.c/.h` | centered RMSprop, as `torch.optim.RMSprop(centered=True)` |
| `rng.c/.h` | xoshiro256** with uniform and normal samplers |
| `train.c` | binarization, 50000/10000/10000 split, training loop, evaluation, `--save` |
| `demo.c`, `demo.gp`, `plots.py` | figure data and plotting |
| `gradcheck.c` | finite-difference gradient check (also with the KL weight below 1 and non-default hidden widths), forward against textbook formulas, evaluator against a two-pass computation, model file round trip |

## Results

Test ELBO and test log p(x), one run each, 30000 steps unless stated, MacBook Air (Apple Silicon).
Each of the last three rows adds the option shown to the row above.

| | test ELBO | test log p(x) | time |
|---|---|---|---|
| original, PyTorch (default seed / `--seed 1`) | -107.7 / -105.9 | -100.6 / -99.1 | 3.3 min |
| vae-c defaults, BLAS | -106.0 | -99.1 | 5.1 min |
| vae-c defaults, plain loops | -104.4 | -97.6 | 20.5 min |
| BLAS, `--lr_final 1e-4 --kl_warmup 10000` | -97.9 | -92.3 | 6.0 min |
| + `--max_iterations 60000` | -96.8 | -90.9 | 7.0 min |
| + `--hidden_size 512` | -96.4 | -90.7\* | 3.8 min\* |

\* 100-sample evaluation (`--n_samples 100`): its log p(x) is slightly looser than the 1000-sample
estimate in the other rows, and it is much faster. The ELBO does not depend on the sample count.

The two vae-c default runs differ only in floating-point rounding. The two PyTorch runs differ by
1.5 nats, as do those two vae-c runs, so run-to-run noise is about 1.5 nats: the first improvement
(about 6 nats) is clear, while the last two (1.1 and 0.5 nats) are within noise.

## Differences from the original

- MNIST is binarized once with a seeded Bernoulli(intensity/255) draw, not Larochelle's fixed
  binarization, with the same 50000/10000/10000 split. Numbers are close to, not identical with, the
  original's.
- The original validates only at multiples of `--log_interval` and keeps the best of those
  checkpoints; so does this. `train` prints which step the test result comes from.
- The random number streams differ from PyTorch's, so the same seed does not reproduce the same run.

## Known limits

This is the original's baseline model: a small MLP with a Bernoulli decoder. In a default 30000-step
run only 9 of the 128 latent dimensions were active (17.7 nats of KL per image, 93.9% 5-NN accuracy
on the posterior means); with the recipe above 20 are active (26.3 nats, 95.4%). KL warm-up is what
changes these numbers; width and training length improve the fit but leave them unchanged. Samples
from the prior are the weakest part (see `*_samples.png`). Gains beyond an ELBO of about -96 would
need structural changes: a richer posterior, a learned prior, or convolutional layers.
