#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy", "matplotlib", "scikit-learn"]
# ///
"""Latent-space figures and a few comparison numbers for a model run through ./demo.

    python3 plots.py [PREFIX]            (default PREFIX = vae)

Reads  PREFIX_morph.dat/.txt, PREFIX_traverse.dat/.txt, PREFIX_latents.f32   (written by ./demo)
Writes PREFIX_morph.png, PREFIX_traverse.png, PREFIX_scatter.png, PREFIX_tsne.png

It only reads those files, so it does not depend on the model architecture: anything that
./demo can encode and decode with works. `uv run plots.py PREFIX` installs the dependencies
(numpy, matplotlib, scikit-learn) from the header above; with plain python3 install them yourself.
t-SNE needs scikit-learn and is skipped without it.
"""
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

TILE = 28
ACTIVE_VAR = 0.01  # a latent dimension is "active" if its posterior mean varies more than this
prefix = sys.argv[1] if len(sys.argv) > 1 else "vae"


def load_grid(name):
    return np.loadtxt(f"{prefix}_{name}.dat")


def load_pairs():
    return [tuple(map(int, line.split())) for line in open(f"{prefix}_morph.txt") if line.strip()]


def load_traverse_info():
    lines = open(f"{prefix}_traverse.txt").read().splitlines()
    m = re.search(r"sweep ([+-]?[\d.]+) \.\. ([+-]?[\d.]+)", lines[0])
    lo, hi = (float(m.group(1)), float(m.group(2))) if m else (-3.0, 3.0)
    dims = [(int(a), float(b)) for a, b in (l.split() for l in lines if l.strip() and l[0] != "#")]
    return dims, lo, hi


def load_latents():
    n, latent = np.fromfile(f"{prefix}_latents.f32", np.uint32, count=2)
    a = np.fromfile(f"{prefix}_latents.f32", np.float32, offset=8).reshape(n, 1 + 2 * latent)
    return a[:, 0].astype(int), a[:, 1 : 1 + latent], a[:, 1 + latent :]


def kl_per_dim(mu, sd):
    return (0.5 * (mu**2 + sd**2 - 1) - np.log(sd)).mean(axis=0)


def tile_ticks(count):
    return [TILE * (i + 0.5) - 0.5 for i in range(count)]


def fig_morph():
    g, pairs = load_grid("morph"), load_pairs()
    rows, cols = len(pairs), g.shape[1] // TILE
    fig, ax = plt.subplots(figsize=(9, 0.85 * rows + 1))
    ax.imshow(g, cmap="gray", vmin=0, vmax=1)
    ax.set_yticks(tile_ticks(rows), [f"{a} → {b}" for a, b in pairs])
    ax.set_xticks([tile_ticks(cols)[i] for i in (0, cols // 2, cols - 1)], ["t = 0", "t = 0.5", "t = 1"])
    ax.tick_params(length=0)
    ax.set_title("straight line between the posterior means of two test digits, decoded", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{prefix}_morph.png", dpi=80)
    plt.close(fig)


def fig_traverse():
    g = load_grid("traverse")
    dims, lo, hi = load_traverse_info()
    rows, cols = len(dims), g.shape[1] // TILE
    values = np.linspace(lo, hi, cols)
    fig, ax = plt.subplots(figsize=(9.5, 0.95 * rows + 1.6))
    ax.imshow(g, cmap="gray", vmin=0, vmax=1)
    ax.set_yticks(tile_ticks(rows), [f"dim {d}\nKL {k:.1f}" for d, k in dims], fontsize=8)
    ax.set_xticks(tile_ticks(cols), ["0" if v == 0 else f"{v:+.2f}" for v in values], fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    if np.any(values == 0):  # every dimension at 0: the same image in every row
        c = int(np.argmin(np.abs(values)))
        ax.add_patch(Rectangle((TILE * c - 0.5, -0.5), TILE, TILE * rows, fill=False, ec="#d33", lw=1.5))
    fig.suptitle(
        "each ROW sweeps one latent dimension (highest KL first), all other dimensions held at 0\n"
        "red column: every dimension at 0, i.e. the decoder's output at the prior mean",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(f"{prefix}_traverse.png", dpi=80)
    plt.close(fig)


def class_legend(ax):
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab10(d / 9), label=str(d)) for d in range(10)
    ]
    ax.legend(handles=handles, fontsize=7, ncol=2)


def fig_scatter(lab, mu, sd):
    top = np.argsort(kl_per_dim(mu, sd))[::-1][:2]
    centred = mu - mu.mean(axis=0)
    pc = centred @ np.linalg.svd(centred, full_matrices=False)[2][:2].T
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    axs[0].scatter(mu[:, top[0]], mu[:, top[1]], c=lab, cmap="tab10", s=3)
    axs[0].set_title(f"posterior means on the two highest-KL dims ({top[0]}, {top[1]})", fontsize=10)
    axs[1].scatter(pc[:, 0], pc[:, 1], c=lab, cmap="tab10", s=3)
    axs[1].set_title("PCA of the posterior means (first 2 components)", fontsize=10)
    class_legend(axs[1])
    for ax in axs:
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(f"{prefix}_scatter.png", dpi=80)
    plt.close(fig)


def fig_tsne(lab, mu, n=4000):
    """Returns False (and writes nothing) if scikit-learn is missing."""
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("scikit-learn not installed: skipping t-SNE")
        return False
    n = min(n, len(mu))
    y = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(mu[:n])
    fig, ax = plt.subplots(figsize=(6.2, 6))
    ax.scatter(y[:, 0], y[:, 1], c=lab[:n], cmap="tab10", s=4)
    class_legend(ax)
    ax.set_title(f"t-SNE of the posterior means ({n} test digits)", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(f"{prefix}_tsne.png", dpi=80)
    plt.close(fig)
    return True


def knn_accuracy(x, y, k=5, chunk=1000):
    """Leave-one-out k-NN accuracy within x (squared Euclidean distance, majority vote)."""
    sq = (x**2).sum(axis=1)
    correct = 0
    for i in range(0, len(x), chunk):
        d = sq[None, :] - 2 * x[i : i + chunk] @ x.T
        d[np.arange(len(d)), np.arange(i, i + len(d))] = np.inf  # exclude the point itself
        nn = np.argpartition(d, k, axis=1)[:, :k]
        pred = np.array([np.bincount(v, minlength=10).argmax() for v in y[nn]])
        correct += int((pred == y[i : i + chunk]).sum())
    return correct / len(x)


def print_metrics(lab, mu, sd):
    kl = kl_per_dim(mu, sd)
    srt = np.sort(kl)[::-1]
    print(f"{len(mu)} test images, latent size {mu.shape[1]}")
    print(f"KL per image:             {kl.sum():.1f} nats; the top 10 dims carry {100 * srt[:10].sum() / kl.sum():.0f}%")
    print(f"active dims (var of posterior mean > {ACTIVE_VAR}): {(mu.var(axis=0) > ACTIVE_VAR).sum()} of {mu.shape[1]}")
    print(f"5-NN accuracy on the posterior means (leave-one-out, test set): {100 * knn_accuracy(mu, lab):.1f}%")


def main():
    lab, mu, sd = load_latents()
    print_metrics(lab, mu, sd)
    fig_morph()
    fig_traverse()
    fig_scatter(lab, mu, sd)
    written = [f"{prefix}_{name}.png" for name in ("morph", "traverse", "scatter")]
    if fig_tsne(lab, mu):
        written.append(f"{prefix}_tsne.png")
    print("wrote " + ", ".join(written))


if __name__ == "__main__":
    main()
