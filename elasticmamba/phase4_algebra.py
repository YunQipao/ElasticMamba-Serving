"""Small controls for residual invariance, nonlinear Conv absorption and lost state."""
import json

import numpy as np


def main():
    rng = np.random.default_rng(420316)
    n, r = 16, 8
    q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    x = rng.normal(size=(8, n))
    gamma = rng.uniform(.1, 4, size=n)
    e = rng.normal(size=(36, n))

    def rms(h):
        return h / np.sqrt(np.mean(h*h, axis=-1, keepdims=True) + 1.e-5)

    def silu(h):
        return h / (1 + np.exp(-h))

    # Avoid platform-specific BLAS floating exception flags on exact small products.
    mm = lambda a, b: np.einsum("ik,kj->ij", a, b)
    gold = mm(rms(x)*gamma, e.T)
    final_scale = mm(q.T, gamma[:, None]*q)
    h = rms(mm(x, q))
    eq = mm(e, q)
    tied = mm(mm(h,final_scale),eq.T)
    untied = mm(h,mm(e*gamma,q).T)
    negative = mm(h*np.diag(final_scale),eq.T)
    null = q[:, r]
    row = {"dimension":n,"full_tied_dense_max_abs":float(np.max(np.abs(gold-tied))),
           "full_untied_max_abs":float(np.max(np.abs(gold-untied))),
           "diagonal_approximation_max_abs":float(np.max(np.abs(gold-negative))),
           "post_vs_pre_silu_rmse":float(np.sqrt(np.mean((mm(silu(x),q)-silu(mm(x,q)))**2))),
           "null_projection_norm":float(np.linalg.norm(q[:,:r].T@null)),
           "known_read_difference":float(abs(q[:,0]@null)),
           "future_read_differences_1_16_64":[float(abs(null@((.97**t)*null))) for t in (1,16,64)]}
    print(json.dumps(row,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
