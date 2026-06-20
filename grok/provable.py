"""Provable grokking core: underdetermined ridge regression under gradient flow.

Setup (realizable, over-parameterised):
  train inputs  X in R^{n x d} with d > n and rank(X) = n,
  true weights  w* in Row(X)   (the generalising solution lies in the row space),
  labels        y = X w*       (realisable, zero noise),
  objective     L(w) = (1/2)||X w - y||^2 + (lambda/2)||w||^2,   (sum-of-squares; matches the code
                and manuscript Eq. 1 -- no 1/n, so the row-space fit rate is sigma_min^2(X) = O(1)),
  gradient flow dw/dt = -X^T (X w - y) - lambda w,   discretised by GD with step `lr`.

Decompose w = w_R + w_N with w_R in Row(X), w_N in Null(X), and P_N = I - X^T (X X^T)^{-1} X the
orthogonal projector onto Null(X) (computable from TRAIN INPUTS ALONE).

Key facts (proved in the manuscript; verified numerically in scripts/run_provable.py):
  (a) The data term of the gradient lies in Row(X), so the null-space component obeys the EXACT,
      data-independent recursion w_N(k+1) = (1 - lr*lambda) w_N(k), i.e. ||P_N w(k)|| decays
      geometrically and is invisible to the train loss.
  (b) The train loss depends only on w_R and contracts at rate >= (sigma_min^2(X) + lambda); when
      sigma_min^2(X) >> lambda it fits FAST while the null-space noise decays SLOWLY -> delayed
      generalisation (grokking).
  (c) With a test margin gamma, a test point is classified correctly once the memorisation noise
      |<P_N w(k), x_test>| < gamma; test accuracy transitions from chance to ~1 at the closed-form
      step t* = ln(s/gamma) / (-ln(1 - lr*lambda)), where s = median_test |<P_N w(0), x_test>|.
  (d) The TRAIN-SIDE certificate B(k) = ||P_N w(k)|| = (1-lr*lambda)^k ||P_N w(0)|| crosses the
      threshold tau_B = gamma * ||P_N w(0)|| / s at exactly t = t* -- it forecasts the transition
      using only train inputs and current weights (no test set, no labels, no t*).
"""
import numpy as np


def make_problem(n, d, seed=0, init_scale=8.0, n_test=400):
    """Realisable underdetermined regression with a large null-space (memorisation) component at init.

    Returns X (n x d train inputs), y, w_star (in Row(X)), w0 (init), Xte (test inputs), P_N.
    """
    assert d > n
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)) / np.sqrt(d)
    # row-space projector / null-space projector from the TRAIN inputs only
    XXt_inv = np.linalg.inv(X @ X.T)
    P_R = X.T @ XXt_inv @ X          # onto Row(X)
    P_N = np.eye(d) - P_R            # onto Null(X)
    w_star = P_R @ (rng.standard_normal(d))         # generalising target lives in Row(X)
    y = X @ w_star
    # initialise at the (fast-reachable) interpolating row-space part plus a large null-space blob:
    # this is the "memorising" component -- fits nothing on train, harms test, decays only by wd.
    w_null0 = P_N @ rng.standard_normal(d)
    w_null0 = init_scale * w_null0 / np.linalg.norm(w_null0)
    w0 = w_null0.copy()                              # start row-space part at 0 (learned fast)
    Xte = rng.standard_normal((n_test, d)) / np.sqrt(d)
    return X, y, w_star, w0, Xte, P_N


def gd_trajectory(X, y, w0, lam, lr, steps):
    """Plain full-batch GD on the (sum-of-squares) ridge objective L=1/2||Xw-y||^2+lam/2||w||^2.

    Sum-of-squares (not mean) keeps the row-space fit rate ~ sigma_min^2(X) = O(1) so the model fits
    train FAST while the null-space decays slowly at rate lambda -> a clean delayed-generalisation gap.
    Returns the weight trajectory (steps+1, d).
    """
    w = w0.astype(float).copy()
    W = [w.copy()]
    for _ in range(steps):
        grad = X.T @ (X @ w - y) + lam * w
        w = w - lr * grad
        W.append(w.copy())
    return np.array(W)


def train_loss(X, y, W):
    r = W @ X.T - y[None, :]
    return 0.5 * (r ** 2).sum(axis=1)


def certificate(W, P_N):
    """Train-side certificate B(k) = ||P_N w(k)|| -- uses train inputs (via P_N) and weights only."""
    return np.linalg.norm(W @ P_N.T, axis=1)


def test_accuracy(X_full_weight_traj, w_star, Xte, P_N, gamma):
    """Margin accuracy on the test set: correct iff |prediction error| < gamma.

    Prediction error at step k on test point x is <w(k) - w*, x>.  We pass the FULL weights so the
    (fast) row-space convergence to w* and the (slow) null-space decay are both reflected honestly.
    """
    W = X_full_weight_traj
    err = (W - w_star[None, :]) @ Xte.T          # (steps+1, n_test)
    return (np.abs(err) < gamma).mean(axis=1)


def closed_form_tstar(w0, Xte, P_N, gamma, lam, lr):
    """t* (in GD steps) and the certificate threshold tau_B, both in closed form."""
    s = np.median(np.abs((P_N @ w0) @ Xte.T))    # median |<P_N w0, x_test>| -- the noise scale
    decay = -np.log(1.0 - lr * lam)
    t_star = np.log(s / gamma) / decay
    tau_B = gamma * np.linalg.norm(P_N @ w0) / s
    return t_star, tau_B, s


def crossing_step(values, threshold):
    """First step index at which a decreasing sequence drops below `threshold` (linear interp)."""
    v = np.asarray(values)
    below = np.where(v < threshold)[0]
    if len(below) == 0:
        return float(len(v) - 1)
    k = below[0]
    if k == 0:
        return 0.0
    v0, v1 = v[k - 1], v[k]                       # interpolate the crossing in log space
    f = (np.log(v0) - np.log(threshold)) / (np.log(v0) - np.log(v1) + 1e-12)
    return (k - 1) + float(np.clip(f, 0, 1))
