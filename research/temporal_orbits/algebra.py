from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Signature:
    first: np.ndarray
    second: np.ndarray
    third: np.ndarray

    def then(self, other):
        a, b = self.first, other.first
        return Signature(a + b, self.second + other.second + np.outer(a, b),
                         self.third + other.third + self.second[:, :, None] * b +
                         a[:, None, None] * other.second)

    def coordinates(self, degree):
        components = [self.first, self.second.ravel(), self.third.ravel()][:degree]
        return np.concatenate([v / max(1e-12, np.linalg.norm(v)) for v in components]) / np.sqrt(degree)


def signature(increments):
    v = np.asarray(increments, dtype=np.float64)
    prefix = np.cumsum(v, axis=0) - v
    second_steps = (prefix + .5 * v)[:, :, None] * v[:, None, :]
    second_before = np.cumsum(second_steps, axis=0) - second_steps
    third_left = np.einsum("tij,tk->ijk", second_before, v, optimize=True)
    third_right = np.einsum("ti,tj,tk->ijk", .5 * prefix + v / 6, v, v, optimize=True)
    return Signature(v.sum(axis=0), second_steps.sum(axis=0), third_left + third_right)

def compose(atoms, word):
    result = atoms[word[0]]
    for symbol in word[1:]:
        result = result.then(atoms[symbol])
    return result
