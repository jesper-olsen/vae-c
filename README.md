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
    python3 plots.py run1                # run1_morph/traverse/scatter/tsne.png + metrics

`train` defaults match the original script: 30000 steps, batch 128, 128 latent dimensions, centered
RMSprop at 1e-3, and a 1000-sample importance-sampled log p(x). `--n_samples 100` makes evaluation
much faster. Other options: `--latent_size --batch_size --test_batch_size --max_iterations
--log_interval --learning_rate --seed`. `demo` takes `--seed` and `--offset N` (use the N+1-th test
image of each digit).

`plots.py` needs numpy and matplotlib (scikit-learn for t-SNE). It reads only the files `demo`
writes, so it does not depend on the model architecture.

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

![PNG](https://raw.githubusercontent.com/jesper-olsen/vae-c/run1_recon.png)
![PNG](https://raw.githubusercontent.com/jesper-olsen/vae-c/run1_samples.png)
![PNG](https://raw.githubusercontent.com/jesper-olsen/vae-c/run1_morph.png)
![PNG](https://raw.githubusercontent.com/jesper-olsen/vae-c/run1_traverse.png)
![PNG](https://raw.githubusercontent.com/jesper-olsen/vae-c/run1_scatter.png)

## Files

| File | Contents |
|---|---|
| `vae.c/.h` | model: forward, hand-written backward, importance-sampled evaluation, save/load |
| `opt.c/.h` | centered RMSprop, as `torch.optim.RMSprop(centered=True)` |
| `rng.c/.h` | xoshiro256** with uniform and normal samplers |
| `train.c` | binarization, 50000/10000/10000 split, training loop, evaluation, `--save` |
| `demo.c`, `demo.gp`, `plots.py` | figure data and plotting |
| `gradcheck.c` | finite-difference gradient check, forward against textbook formulas, evaluator against a two-pass computation, model file round trip |

## Results

Test log p(x) after 30000 steps, one run each, MacBook Air (Apple Silicon):

| | test log p(x) | time |
|---|---|---|
| original, PyTorch (default seed / `--seed 1`) | -100.6 / -99.1 | 3.3 min |
| vae-c, BLAS | -99.1 | 5.1 min |
| vae-c, plain loops | -97.6 | 20.5 min |

The two vae-c runs differ only in floating-point rounding. The two PyTorch runs differ by 1.5 nats,
as do the two vae-c runs, so the single-run differences above are within noise.

## Differences from the original

- MNIST is binarized once with a seeded Bernoulli(intensity/255) draw, not Larochelle's fixed
  binarization, with the same 50000/10000/10000 split. Numbers are close to, not identical with, the
  original's.
- The original validates only at multiples of `--log_interval` and keeps the best of those
  checkpoints; so does this. `train` prints which step the test result comes from.
- The random number streams differ from PyTorch's, so the same seed does not reproduce the same run.

## Known limits

This is the original's baseline model: a small MLP with a Bernoulli decoder. Samples from the prior
are often smeared. In a 10000-step run, the 10 most informative of the 128 latent dimensions carried
95% of the KL (17.6 nats per image in total). The `plots.py` metrics and figures are meant to show
whether a model change improves on that.
