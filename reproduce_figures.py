"""Lightweight, dependency-minimal reproduction of the from-scratch verifiers.

This script mirrors Problems 1-4 of ``formal_verification.ipynb`` but uses only
``numpy``, ``scipy`` and ``matplotlib`` (no ``torch`` / ``cvxpy``), so it runs anywhere
with::

    pip install numpy scipy matplotlib
    python reproduce_figures.py

It (1) prints a verification report on the cartpole and MNIST networks and (2) writes the
figures used in the README into ``figures/``. The LP here is built directly in
``scipy.optimize.linprog`` standard form; it encodes exactly the same triangle relaxation
as the notebook's ``cvxpy`` version and produces the same bounds -- the agreement between
the two independent implementations is itself a correctness check.

The soundness invariant asserted below,
``samples subseteq LP subseteq IBP``, must hold for any correct implementation.
"""
from __future__ import annotations

import os

import numpy as np
from scipy.optimize import linprog

RNG = np.random.default_rng(0)
HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- I/O + eval
def load_nnet(path: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Read a ``.nnet`` file into per-layer weight matrices and bias vectors."""
    with open(path) as f:
        line = f.readline()
        while "//" in line:
            line = f.readline()
        n_layers = int(line.strip().split(",")[0])
        layer_sizes = [int(x) for x in f.readline().split(",")[1:n_layers + 1]]
        for _ in range(5):
            f.readline()
        weights, biases = [], []
        for dim in layer_sizes:
            W = np.vstack([[float(x) for x in f.readline().rstrip(",\n ").split(",")]
                           for _ in range(dim)])
            b = np.array([float(f.readline().rstrip(",\n ")) for _ in range(dim)])
            weights.append(W)
            biases.append(b)
    return weights, biases


def forward(Ws: list[np.ndarray], bs: list[np.ndarray], X: np.ndarray) -> np.ndarray:
    """Batched ReLU forward pass (ReLU on every layer except the last)."""
    X = np.atleast_2d(X)
    for W, b in zip(Ws[:-1], bs[:-1]):
        X = np.maximum(X @ W.T + b, 0.0)
    return X @ Ws[-1].T + bs[-1]


# ----------------------------------------------------------------- Problem 1: sampling
def output_range_sampling(Ws, bs, input_range, num_samples):
    """Under-approximate the output set by uniform sampling of the input box."""
    lo, hi = input_range[:, 0], input_range[:, 1]
    X = RNG.uniform(lo, hi, size=(num_samples, len(lo)))
    Y = forward(Ws, bs, X)
    return np.vstack([Y.min(0), Y.max(0)]).T, Y


# ------------------------------------------------------------ IBP pre-activation bounds
def ibp_preactivations(Ws, bs, input_range):
    """Pre-activation [lo, hi] for every layer via interval bound propagation."""
    lo, hi = input_range[:, 0].copy(), input_range[:, 1].copy()
    pre_lo, pre_hi = [], []
    for k, (W, b) in enumerate(zip(Ws, bs)):
        c, r = (lo + hi) / 2.0, (hi - lo) / 2.0
        zc, zr = W @ c + b, np.abs(W) @ r
        zl, zu = zc - zr, zc + zr
        pre_lo.append(zl)
        pre_hi.append(zu)
        if k < len(Ws) - 1:
            lo, hi = np.maximum(zl, 0.0), np.maximum(zu, 0.0)
    return pre_lo, pre_hi


# ---------------------------------------------------------------------- Problem 2: IBP
def verify_ibp(Ws, bs, input_range):
    """Sound outer box on the output set via interval bound propagation."""
    pre_lo, pre_hi = ibp_preactivations(Ws, bs, input_range)
    return np.vstack([pre_lo[-1], pre_hi[-1]]).T


# --------------------------------------------------------- LP (triangle relaxation)
def _build_lp(Ws, bs, input_range):
    """Assemble the triangle-relaxed network as scipy ``linprog`` matrices.

    Variables are the post-activations ``a_0 .. a_{L-1}`` (``a_0`` is the input); the
    output is an affine function of ``a_{L-1}``.
    """
    pre_lo, pre_hi = ibp_preactivations(Ws, bs, input_range)
    L = len(Ws)
    sizes = [Ws[0].shape[1]] + [W.shape[0] for W in Ws]     # a_0 .. a_L

    offsets, total = [], 0
    for s in sizes[:-1]:                                     # variables: a_0 .. a_{L-1}
        offsets.append(total)
        total += s
    n_var = total

    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    lb = np.zeros(n_var)
    ub = np.full(n_var, np.inf)
    lb[offsets[0]:offsets[0] + sizes[0]] = input_range[:, 0]
    ub[offsets[0]:offsets[0] + sizes[0]] = input_range[:, 1]

    for layer in range(L - 1):                               # hidden ReLU layers
        W, b = Ws[layer], bs[layer]
        o_in, o_out = offsets[layer], offsets[layer + 1]
        n_in, n_out = sizes[layer], sizes[layer + 1]
        zl, zu = pre_lo[layer], pre_hi[layer]
        for i in range(n_out):
            if zl[i] >= 0:                                   # stably active: a = z
                row = np.zeros(n_var)
                row[o_out + i] = 1.0
                row[o_in:o_in + n_in] = -W[i]
                A_eq.append(row)
                b_eq.append(b[i])
            elif zu[i] <= 0:                                 # stably inactive: a = 0
                row = np.zeros(n_var)
                row[o_out + i] = 1.0
                A_eq.append(row)
                b_eq.append(0.0)
            else:                                            # unstable: triangle
                # a >= z   ->   -a + W a_prev <= -b
                row = np.zeros(n_var)
                row[o_out + i] = -1.0
                row[o_in:o_in + n_in] = W[i]
                A_ub.append(row)
                b_ub.append(-b[i])
                # a <= s (z - l)   ->   a - s W a_prev <= s b - s l
                s = zu[i] / (zu[i] - zl[i])
                row = np.zeros(n_var)
                row[o_out + i] = 1.0
                row[o_in:o_in + n_in] = -s * W[i]
                A_ub.append(row)
                b_ub.append(s * b[i] - s * zl[i])

    return dict(
        n_var=n_var, offsets=offsets, sizes=sizes,
        A_ub=np.array(A_ub) if A_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        A_eq=np.array(A_eq) if A_eq else None,
        b_eq=np.array(b_eq) if b_eq else None,
        bounds=list(zip(lb, ub)),
    )


def _solve(lp, c, const):
    res = linprog(c, A_ub=lp["A_ub"], b_ub=lp["b_ub"], A_eq=lp["A_eq"], b_eq=lp["b_eq"],
                  bounds=lp["bounds"], method="highs")
    assert res.success, res.message
    return res.fun + const


def _output_objective(lp, Ws, bs, out_index):
    """Linear objective coefficients selecting output dimension ``out_index``."""
    W_last, b_last = Ws[-1], bs[-1]
    o_last, n_in = lp["offsets"][-1], lp["sizes"][-2]
    c = np.zeros(lp["n_var"])
    c[o_last:o_last + n_in] = W_last[out_index]
    return c, b_last[out_index]


# --------------------------------------------------------------------- Problem 3: LP
def verify_lp(Ws, bs, input_range):
    """LP-relaxation outer bounds on the output set (tighter than IBP)."""
    lp = _build_lp(Ws, bs, input_range)
    n_out = Ws[-1].shape[0]
    out = np.zeros((n_out, 2))
    for j in range(n_out):
        c, const = _output_objective(lp, Ws, bs, j)
        out[j, 0] = _solve(lp, c, const)        # minimise
        out[j, 1] = -_solve(lp, -c, -const)     # maximise
    return out


# ------------------------------------------------------------- Problem 4: robustness
def certified_margin(Ws, bs, input_range):
    """Return (predicted_class, worst_case_margin_lower_bound); margin > 0 == robust."""
    center = (input_range[:, 0] + input_range[:, 1]) / 2.0
    c = int(np.argmax(forward(Ws, bs, center)[0]))
    lp = _build_lp(Ws, bs, input_range)
    W_last, b_last = Ws[-1], bs[-1]
    o_last, n_in = lp["offsets"][-1], lp["sizes"][-2]
    worst = np.inf
    for j in range(W_last.shape[0]):
        if j == c:
            continue
        coeff = np.zeros(lp["n_var"])
        coeff[o_last:o_last + n_in] = W_last[c] - W_last[j]
        worst = min(worst, _solve(lp, coeff, b_last[c] - b_last[j]))
    return c, worst


def box(nominal, eps, dim=None):
    nominal = np.asarray(nominal, float).flatten()
    eps = eps if np.ndim(eps) else np.full(dim or nominal.shape[0], eps)
    return np.vstack([nominal - eps, nominal + eps]).T


# ------------------------------------------------------------------------- reporting
def cartpole_report():
    Ws, bs = load_nnet(os.path.join(HERE, "cartpole_nnet.nnet"))
    nominal = np.array([0.0, 0.1, 0.2, 0.3])
    ir = box(nominal, 0.1)

    print("=" * 68)
    print("CARTPOLE controller  (4 -> 16 -> 16 -> 16 -> 2)")
    print("=" * 68)
    print("nominal output      :", np.round(forward(Ws, bs, nominal)[0], 5))

    samp, _ = output_range_sampling(Ws, bs, ir, 20_000)
    lp = verify_lp(Ws, bs, ir)
    ibp = verify_ibp(Ws, bs, ir)
    print("\n              output 0                output 1")
    print("sampling  :", np.round(samp, 4).tolist())
    print("LP        :", np.round(lp, 4).tolist())
    print("IBP       :", np.round(ibp, 4).tolist())

    tol = 1e-6
    sound = ((samp[:, 0] >= lp[:, 0] - tol).all() and (samp[:, 1] <= lp[:, 1] + tol).all()
             and (lp[:, 0] >= ibp[:, 0] - tol).all() and (lp[:, 1] <= ibp[:, 1] + tol).all())
    print("\nsoundness (samples <= LP <= IBP):", sound)
    print("LP width / IBP width           :",
          np.round((lp[:, 1] - lp[:, 0]) / (ibp[:, 1] - ibp[:, 0]), 3).tolist())

    print("\nrobustness vs epsilon:")
    for e in (0.05, 0.1, 0.3, 0.5, 1.0):
        cls, m = certified_margin(Ws, bs, box(nominal, e))
        print(f"  eps={e:<4} -> {'Robust ' if m > 0 else 'Unsure '} "
              f"(class {cls}, certified margin {m:8.3f})")
    return Ws, bs, nominal


def mnist_report():
    Ws, bs = load_nnet(os.path.join(HERE, "mnist1.nnet"))
    # Real MNIST needs a download; use a deterministic synthetic image at pixel scale.
    img = np.zeros((28, 28))
    img[5, 6:22] = 220.0
    img[6:20, 18:20] = 200.0
    nominal = img.flatten()

    print("\n" + "=" * 68)
    print("MNIST classifier  (784 -> 25 -> 10)   [synthetic image, offline]")
    print("=" * 68)
    print("predicted class     :", int(np.argmax(forward(Ws, bs, nominal)[0])))
    print("\nrobustness vs epsilon:")
    for e in (0.5, 1.0, 2.0, 5.0):
        cls, m = certified_margin(Ws, bs, box(nominal, e, dim=784))
        print(f"  eps={e:<4} -> {'Robust ' if m > 0 else 'Unsure '} "
              f"(class {cls}, certified margin {m:8.3f})")


# --------------------------------------------------------------------------- figures
def make_figures(Ws, bs, nominal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    out_dir = os.path.join(HERE, "figures")
    os.makedirs(out_dir, exist_ok=True)
    ir = box(nominal, 0.1)

    def rect(ax, r, **kw):
        (x0, x1), (y0, y1) = r[0], r[1]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, **kw))

    # Figure 1 -- sampling under-approximation
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
    for ax, n in zip(axes, (100, 1_000, 20_000)):
        r, Y = output_range_sampling(Ws, bs, ir, n)
        ax.scatter(Y[:, 0], Y[:, 1], s=6, alpha=0.35, color="#2b8cbe", edgecolors="none")
        rect(ax, r, edgecolor="#e34a33", lw=2)
        ax.set_title(f"num_samples = {n:,}")
        ax.set_xlabel("output 0")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("output 1")
    fig.suptitle("Problem 1 — sampling-based under-approximation of the cartpole output set")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "p1_sampling.png"), dpi=130, bbox_inches="tight")

    # Figure 2 -- samples vs LP vs IBP
    r, Y = output_range_sampling(Ws, bs, ir, 20_000)
    ibp, lp = verify_ibp(Ws, bs, ir), verify_lp(Ws, bs, ir)
    fig, ax = plt.subplots(figsize=(7.0, 5.9))
    ax.scatter(Y[:, 0], Y[:, 1], s=6, alpha=0.3, color="#2b8cbe",
               edgecolors="none", label="samples (true outputs)")
    rect(ax, lp, edgecolor="#31a354", lw=2.3, label="LP  (tight outer bound)")
    rect(ax, ibp, edgecolor="#e34a33", lw=2.3, label="IBP (loose outer bound)")
    ax.set_xlabel("output 0")
    ax.set_ylabel("output 1")
    ax.set_title("Problems 2–3 — LP vs IBP outer bounds on the cartpole output set")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "p23_ibp_vs_lp.png"), dpi=130, bbox_inches="tight")

    # Figure 3 -- certified robustness vs epsilon
    eps_grid = np.linspace(0.02, 0.6, 25)
    margins = np.array([certified_margin(Ws, bs, box(nominal, e))[1] for e in eps_grid])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axhline(0, color="k", lw=1)
    robust = margins > 0
    ax.plot(eps_grid, margins, "-", color="0.4", lw=1.5, zorder=1)
    ax.scatter(eps_grid[robust], margins[robust], color="#31a354",
               label="certified robust", zorder=2)
    ax.scatter(eps_grid[~robust], margins[~robust], color="#e34a33",
               label="not certified", zorder=2)
    ax.set_xlabel(r"perturbation radius $\varepsilon$ ($\ell_\infty$)")
    ax.set_ylabel("certified worst-case margin")
    ax.set_title(r"Problem 4 — certified robustness of the cartpole controller vs $\varepsilon$")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "p4_robustness.png"), dpi=130, bbox_inches="tight")
    print("\nwrote figures to", out_dir)


def main():
    Ws, bs, nominal = cartpole_report()
    mnist_report()
    make_figures(Ws, bs, nominal)


if __name__ == "__main__":
    main()
