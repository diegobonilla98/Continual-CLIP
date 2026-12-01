import json

import numpy as np
from threadpoolctl import threadpool_limits

from research.partition_rules.boards import BITS, ROOT, digest, save_json
from research.partition_rules.evaluate import analyze


def main():
    blocks = json.loads((ROOT / "manifest.json").read_text())
    state = BITS[np.array([b["states"] for b in blocks])][:, :, 0]
    resamples = np.random.default_rng(81527).integers(len(blocks), size=(10000, len(blocks)))
    output = {"source": digest(ROOT / "pooled_diagnostic.py"),
              "extra_supervision": "252 category-orientation labels from other teaching blocks; border bits still read from pixels.",
              "models": {}}
    for tag in ("clip", "siglip"):
        with np.load(ROOT / f"features_{tag}.npz", allow_pickle=False) as cache:
            data = dict(cache)
        margins = {"centroids": [], "ridge": []}
        for i, current in enumerate(data["pooled"]):
            keep = np.arange(len(blocks)) != i
            x = data["pooled"][keep, :4].reshape(-1, current.shape[-1]).astype(float)
            y = state[keep].flatten()
            centers = np.stack([x[y == label].mean(axis=0) for label in (0, 1)])
            centers /= np.linalg.norm(centers, axis=1, keepdims=True)
            margins["centroids"].append(current @ (centers[1] - centers[0]))
            center = x.mean(axis=0)
            x -= center
            signed = 2 * y - 1
            alpha = np.linalg.solve(x @ x.T + np.eye(len(x)), signed - signed.mean())
            margins["ridge"].append((current - center) @ (x.T @ alpha) + signed.mean())
        cases = {}
        for key, values in margins.items():
            data["crop"] = np.stack(values)
            by_domain = {}
            for domain, start in (("objects", 4), ("birds", 12)):
                section = analyze(data, blocks, start, resamples)
                by_domain[domain] = {"balanced": section["primary"]["crop"]["balanced"],
                                     "primitives": section["primitive_accuracy"]["crop"]}
            cases[key] = by_domain
        output["models"][tag] = cases
    save_json(ROOT / "pooled_diagnostic_results.json", output)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
