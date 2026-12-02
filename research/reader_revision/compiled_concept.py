import io
import json
import time
import tracemalloc
from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.grammar import assignments
from research.confirmation.tasks import CELLS
from research.reader_diagnosis.cube import TABLES
from research.reader_diagnosis.food_study import write_json
from research.reader_revision.datasets import FEATURE_CACHE, ROOT
from research.reader_revision.geometry import SOURCE, sources_and_cells
from research.reader_revision.posterior_utility import build_priors
from research.reader_revision.soft_posterior import possible_teaching_events, query_probabilities


@dataclass(frozen=True)
class Concept:
    center: np.ndarray
    axis: np.ndarray
    scale: float
    positive_mass: np.ndarray
    negative_mass: np.ndarray

    def probability(self, query):
        belief = cell_weights(query, self.center, self.axis, self.scale)
        numerator = belief @ self.positive_mass
        total = numerator + belief @ self.negative_mass
        return np.divide(numerator, total, out=np.full(len(query), .5), where=total > 0)

    def serialize(self):
        stream = io.BytesIO()
        np.savez_compressed(stream, center=self.center, axis=self.axis, scale=self.scale,
                            positive_mass=self.positive_mass, negative_mass=self.negative_mass)
        return stream.getvalue()

    @classmethod
    def restore(cls, contents):
        with np.load(io.BytesIO(contents), allow_pickle=False) as data:
            return cls(data["center"], data["axis"], float(data["scale"]), data["positive_mass"],
                       data["negative_mass"])


def cell_weights(vectors, center, axis, scale):
    projection = (vectors-center) @ axis
    p = 1/(1+np.exp(-np.clip(3*projection/scale, -40, 40)))
    return np.where(CELLS[None, :, :],p[:,None,:],1-p[:,None,:]).prod(axis=2)


def fit_concept(support, labels, event):
    assert len(labels) == len(support) == 8 and np.sum(labels == 1) == 4
    vectors = support.reshape(-1, support.shape[-1])
    center = vectors.mean(axis=0)
    centered = vectors-center
    lead = np.linalg.eigh(centered @ centered.T)[1][:,-1]
    axis = centered.T @ lead
    axis /= max(np.linalg.norm(axis),1e-8)
    scale = max(float(np.median(abs(centered @ axis))),1e-5)
    membership = cell_weights(support, center, axis, scale)
    positive, negative, withheld, prior = event
    weights = prior * (membership[labels == 1] @ positive).prod(axis=0) * (membership[labels == -1] @ negative).prod(axis=0)
    positive_mass = np.bincount(withheld[:,0], weights=weights, minlength=8)
    negative_mass = np.bincount(withheld[:,1], weights=weights, minlength=8)
    norm = positive_mass.sum()+negative_mass.sum()
    return Concept(center, axis, scale, positive_mass/norm, negative_mass/norm)


def timings():
    structure = json.loads((ROOT / "structure.json").read_bytes())
    priors = build_priors(np.asarray(structure["npn"]))
    hypothesis = possible_teaching_events(priors["uniform_orbits"])
    manifest = json.loads(SOURCE.read_bytes())
    blocks = [b for b in manifest["blocks"] if b["phase"] == "development"][:6]
    with np.load(FEATURE_CACHE / "inat_development.npz") as data:
        vectors = data["siglip"].astype(np.float64)
    receipts = []
    start = 0
    for block in blocks:
        rows = block["rows"]
        end = start+len(rows)
        pools = tuple(tuple(np.array([i for i, row in enumerate(rows)
                                     if row["role"] == role and row["pool"] == part])
                            for part in range(3)) for role in (0, 1))
        for code in (23,27,42,60,90,105,126,150,170,182,214,224):
            ids, cells, _, _ = sources_and_cells(720000 + block["index"]*10000 + code, pools, code)
            stack = vectors[start:end][ids]
            labels = 2*TABLES[code][cells]-1
            begin = time.perf_counter()
            concept = fit_concept(stack[:8], labels, hypothesis)
            enrollment = time.perf_counter()-begin
            begin = time.perf_counter()
            p = concept.probability(stack[8:])
            query = time.perf_counter()-begin
            np.testing.assert_allclose(p, query_probabilities(assignments(stack,8),hypothesis), atol=1e-10, rtol=0)
            encoded = concept.serialize()
            np.testing.assert_array_equal(p, Concept.restore(encoded).probability(stack[8:]))
            receipts.append([enrollment, query, len(encoded)])
        start = end
    tracemalloc.start()
    measured = fit_concept(stack[:8], labels, hypothesis)
    measured.probability(stack[8:])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    stats = dict(count=len(receipts), measurement=["enrollment", "batch_32_query", "serialized_state_bytes"],
                 hypothesis_pairs=len(hypothesis[-1]), static_catalog_bytes=int(sum(a.nbytes for a in hypothesis)),
                 cpu_traced_peak_bytes=peak,
                 quantile_median_p95=np.quantile(receipts, [.5,.95], axis=0).tolist())
    write_json(ROOT / "compiled_concept.json", stats)
    print(stats)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        timings()
