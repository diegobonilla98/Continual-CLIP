from dataclasses import dataclass

import numpy as np


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, 1e-10)


def area(path):
    lifted = path.astype(np.float64) - path[..., :1, :]
    product = np.swapaxes(lifted[..., :-1, :], -1, -2) @ np.diff(lifted, axis=-2)
    a, b = np.triu_indices(path.shape[-1], 1)
    return (0.5 * (product[..., a, b] - product[..., b, a])).astype(np.float32)


def project(views, parity):
    return unit(views[..., 0, :] + parity * views[..., 1, :])


@dataclass(frozen=True)
class Program:
    parity: int
    direction: np.ndarray

    def score(self, views):
        return project(views, self.parity) @ self.direction

    def save(self, path):
        np.savez(path, parity=np.int8(self.parity), direction=self.direction)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(int(data["parity"]), data["direction"].copy())


def enroll(views, labels, forced=None):
    if views.ndim != 3 or views.shape[1] != 2 or set(np.unique(labels)) != {-1, 1}:
        raise ValueError("Both signed classes and paired observed/reflected views are required")
    programs, agreements = [], []
    for parity in ((1, -1) if forced is None else (forced,)):
        readout = (labels[:, None] * project(views, parity)).mean(axis=0)
        programs.append(Program(parity, unit(readout)))
        agreements.append(np.linalg.norm(readout))
    return programs[int(np.argmax(agreements))]


def centroid(train, labels, test):
    features = unit(train)
    delta = unit(features[labels == 1].mean(axis=0)) - unit(features[labels == -1].mean(axis=0))
    return unit(test) @ delta


def correct(scores, labels):
    return (1 + np.sign(scores) * labels) / 2
