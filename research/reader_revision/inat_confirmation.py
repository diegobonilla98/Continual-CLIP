import json

import numpy as np
from threadpoolctl import threadpool_limits

from research.reader_diagnosis.food_study import write_json
from research.reader_revision.datasets import ROOT, sha256
from research.reader_revision.geometry import ENDPOINTS, ENCODERS, inat_geometry
from research.reader_revision.inat_source import cache_features


RUN = "lock"
SEED = 783182
DRAWS = 20000
FILES = ("inat_sources.json", "inat_source.py", "geometry.py", "structure.json",
         "inat_geometry_development.json", "INAT_PROTOCOL.md", "inat_confirmation.py", "run_inat_confirmation.py")
METHODS = ("zero", "orthogonal", "scalar", "moments")
PRIMARY = "siglip"


def contrasts(blocks):
    values = np.asarray([[row[key] for key in ("observed", "ideal_same_schedule", "moment_prediction")]
                         for row in blocks])
    return {name: values[:, :, :, 0]-values[:, :, :, i]
            for name, i in zip(ENDPOINTS, (2, 1))}


def file_hashes():
    return {name: sha256(ROOT / name) for name in FILES}


def lock():
    source = json.loads((ROOT / "inat_sources.json").read_bytes())
    dev = json.loads((ROOT / "inat_geometry_development.json").read_bytes())
    assert len({block["index"] for block in source["blocks"] if block["phase"] == "reserve"}) == 36
    fitted = {}
    for encoder in ENCODERS:
        fitted[encoder] = {}
        for task, values in contrasts(dev["blocks"][encoder]).items():
            y, x, _ = values.transpose(1, 0, 2)
            fitted[encoder][task] = float(np.clip(np.sum(x*y)/np.sum(x**2), 0, 1))
    write_json(ROOT / "inat_lock.json", dict(inputs=file_hashes(), scalar=fitted,
                                            primary_encoder=PRIMARY, minimum_squared_gain=.005))
    print("Fixed development coefficients", fitted, flush=True)


def interval(values, tier):
    rng = np.random.default_rng(SEED)
    sampled = [rng.choice(np.flatnonzero(tier == label), size=(DRAWS, int(np.sum(tier == label))), replace=True)
               for label in sorted(set(tier))]
    results = values[np.concatenate(sampled, axis=1)].mean(axis=1)
    width = .05 / 8
    return dict(mean=float(values.mean()), adjusted_interval=np.quantile(results, [width, 1-width]).tolist(),
                nominal_interval=np.quantile(results, [.025, .975]).tolist(), blocks=values.tolist())


def score(reserve, frozen):
    report = {}
    for encoder, blocks in reserve["blocks"].items():
        tier = np.array([r["tier"] for r in blocks])
        report[encoder] = {}
        for effect, values in contrasts(blocks).items():
            observed, orthogonal, moments = values.transpose(1, 0, 2)
            predictors = dict(zip(METHODS, (np.zeros_like(orthogonal), orthogonal,
                                            frozen["scalar"][encoder][effect]*orthogonal, moments)))
            mse = {name: ((observed-vector)**2).mean(axis=1) for name, vector in predictors.items()}
            summary = {k: interval(v, tier) for k, v in mse.items()}
            benefits = {method: interval(mse[method]-mse["moments"], tier)
                        for method in ("orthogonal", "scalar", "zero")}
            report[encoder][effect] = dict(mse=summary, moment_gain=benefits,
                                           by_tier={label: {name: float(v[tier == label].mean())
                                                            for name, v in mse.items()} for label in sorted(set(tier))})
    return report


def confirm():
    frozen = json.loads((ROOT / "inat_lock.json").read_bytes())
    assert frozen["inputs"] == file_hashes()
    output = ROOT / "inat_confirmation.json"
    assert not output.exists()
    if not (ROOT / "inat_reserve_cache.json").is_file():
        cache_features("reserve")
    structure = json.loads((ROOT / "structure.json").read_bytes())
    reference = {key: np.asarray(structure["contrasts"][key]["predictions"]["full"]) for key in ENDPOINTS}
    reserve = inat_geometry(reference, "reserve")
    for encoder, blocks in reserve["blocks"].items():
        assert len(blocks) == 36 and all(len(row["observed"]) == 238 for row in blocks)
    scores = score(reserve, frozen)
    write_json(output, dict(freeze=frozen, episode_summary=reserve, comparisons=scores))
    for name in ENDPOINTS:
        print(PRIMARY, name, {m: (stats["mean"], stats["adjusted_interval"]) for m, stats in
                              scores[PRIMARY][name]["moment_gain"].items()}, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        assert RUN == "lock"
        lock()
