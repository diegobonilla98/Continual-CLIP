from itertools import combinations

import numpy as np

from research.final_study.experiment import softmax, unit_kernel


BASE_LAMBDA = .15
NAMES = ("joint", "slot0", "slot1", "slot2", "product01", "product02", "product12",
         "symmetric01", "symmetric02", "symmetric12", "affinity01", "affinity02", "affinity12", "product012")


def bank(vectors):
    slots = np.moveaxis(vectors, 1, 0)
    cosine = slots @ np.swapaxes(slots, -1, -2)
    rbf = lambda value: np.exp(5 * (value - 1))
    own = rbf(cosine)
    pair, symmetric, affinity = [], [], []
    for i, j in combinations(range(3), 2):
        same = own[i] * own[j]
        cross = rbf(slots[i] @ slots[j].T)
        pair.append(same)
        symmetric.append(unit_kernel((same + cross * cross.T) / 2))
        inner = np.einsum("nd,nd->n", slots[i], slots[j])
        affinity.append(np.exp(-10 * (inner[:, None] - inner[None, :]) ** 2))
    joint = rbf(cosine.mean(axis=0))
    return np.stack((joint, *own, *pair, *symmetric, *affinity, own.prod(axis=0))), cosine.mean(axis=0)


def fit(cov, y, ridge=BASE_LAMBDA):
    return np.linalg.solve(cov.astype(np.float64) + ridge * np.eye(len(y)), y)


def fitted(ks, y):
    n = len(y)
    cov = ks[:, :n, :n].astype(np.float64)
    inverse = np.linalg.solve(cov + BASE_LAMBDA * np.eye(n),
                              np.broadcast_to(np.eye(n), cov.shape))
    coefficients = inverse @ y
    loo = y - coefficients / np.diagonal(inverse, axis1=1, axis2=2)
    weight = softmax(-np.logaddexp(0., -4 * y * loo).sum(axis=1))
    out = (ks[:, n:, :n] @ coefficients[..., None]).squeeze(-1)
    return weight, out
