import json
import time
from hashlib import sha256
from itertools import combinations

import numpy as np
from PIL import Image
from scipy.special import expit
from threadpoolctl import threadpool_limits

from research.confirmation.banks import fit
from research.confirmation.encode import encode
from research.confirmation.tasks import CELLS
from research.reader_diagnosis.cube import ELIGIBLE, TABLES
from research.reader_diagnosis.food_study import accuracy, write_json
from research.reader_revision.datasets import FEATURE_CACHE, MPI_FACTORS, ROOT, mapped_mpi3d, sha256 as file_digest
from research.reader_revision.posterior_utility import build_priors
from research.reader_revision.soft_posterior import empirical_label_likelihood, possible_teaching_events, query_probabilities


SEED = 209226
DEVELOPMENT_TILES = 12
RESERVE_TILES = 12
FACTORS = (0, 1, 4)
WHOLE_ENCODERS = ("siglip", "dino")
PLAN = ROOT / "mpi_probe_sources.json"


def source_plan():
    rng = np.random.default_rng(SEED)
    tiles = rng.permutation(64)[:DEVELOPMENT_TILES + RESERVE_TILES]
    blocks = []
    for block, tile in enumerate(tiles):
        tile_coordinates = np.array(divmod(int(tile), 8))*5
        location = tile_coordinates + np.array(np.unravel_index(rng.choice(25, 12, replace=False), (5, 5))).T
        factor_values = [np.sort(rng.choice(MPI_FACTORS[axis], 2, replace=False)) for axis in FACTORS]
        all_cells = []
        for x, y in location:
            contexts = np.tile([0, 0, rng.integers(2), rng.integers(3), 0, x, y], (8, 1))
            for position, axis in enumerate(FACTORS):
                contexts[:, axis] = factor_values[position][CELLS[:, position]]
            all_cells.append(np.ravel_multi_index(contexts.T, MPI_FACTORS).tolist())
        blocks.append(dict(index=block, tile=int(tile), phase="development" if block < DEVELOPMENT_TILES else "reserve",
                           factor_levels=[v.tolist() for v in factor_values], rows=all_cells))
    assert len({i for b in blocks for s in b["rows"] for i in s}) == len(blocks)*12*8
    return blocks


def encode_phase(blocks, phase):
    rows = np.array([b["rows"] for b in blocks if b["phase"] == phase])
    pixel_array, member = mapped_mpi3d()
    photos = [Image.fromarray(pixel_array[i]) for i in rows.ravel()]
    digests = [sha256(p.tobytes()).hexdigest() for p in photos]
    support = np.array(digests).reshape(-1, 12, 8)
    assert all(not set(group[:8].ravel()).intersection(group[8:].ravel()) for group in support)
    if phase == "reserve":
        prior = json.loads(PLAN.read_bytes())
        assert set(digests).isdisjoint(prior["pixels_sha256"])
    vectors = encode(photos)
    FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
    path = FEATURE_CACHE / f"mpi_{phase}.npz"
    np.savez_compressed(path, **{k: np.asarray(v) for k,v in vectors.items()})
    output = PLAN if phase == "development" else ROOT / "mpi_reserve_sources.json"
    write_json(output, dict(blocks=blocks, archive_crc32=f"{member.CRC:08x}", phase=phase,
                            pixels_sha256=digests, features_sha256=file_digest(path)))
    return vectors


def memberships(probabilities):
    return np.where(CELLS[None, :, :], probabilities[:, None, :],
                    1-probabilities[:, None, :]).prod(axis=-1)


def soft_axes(projected):
    center = np.median(projected[:8], axis=0)
    scale = np.maximum(np.median(abs(projected[:8]-center), axis=0), 1e-5)
    return expit(3*np.clip((projected-center)/scale, -12, 12))


def supplied_axis_features(visual, cells):
    axis = np.zeros((visual.shape[1], 3))
    for i, groups in enumerate(CELLS[cells].T):
        if groups.any() and (~groups.astype(bool)).any():
            groups = groups.astype(bool)
            axis[:, i] = visual[:8][groups].mean(axis=0)-visual[:8][~groups].mean(axis=0)
    return soft_axes(visual @ axis)


def one_rule(features, index, code, events, prior):
    rng = np.random.default_rng(SEED+index*1000+int(code))
    allowed = [np.flatnonzero(TABLES[code] == s) for s in (0, 1)]
    omitted = np.array([rng.choice(cells) for cells in allowed])
    cells = np.concatenate([rng.choice(v[v != h], 4) for v, h in zip(allowed, omitted)])
    y = (2*TABLES[code]-1)
    observed = features[np.arange(8), cells]
    board = features[8:].reshape(-1, features.shape[-1])
    visual = np.ascontiguousarray(np.concatenate((observed, board)), dtype=np.float64)
    cosine = visual @ observed.T
    kernel = np.exp(5*(cosine-1))
    original = kernel[8:] @ fit(kernel[:8], y[cells], .15)
    interaction = .4*cosine + .35*cosine**2 + .25*cosine**3
    polynomial = interaction[8:] @ fit(interaction[:8], y[cells], .03)
    begin = time.perf_counter()
    centered = visual-observed.mean(axis=0)
    axes = np.linalg.svd(centered[:8], full_matrices=False)[-1][:5]
    probabilities = soft_axes(centered @ axes.T)
    programs = [query_probabilities(memberships(probabilities[:, choose]), events)
                for choose in combinations(range(5), 3)]
    elapsed = time.perf_counter() - begin
    known = query_probabilities(memberships(supplied_axis_features(visual, cells)), events)
    exact = query_probabilities(np.eye(8)[np.r_[cells, np.tile(np.arange(8), 4)]], events)
    label_only = empirical_label_likelihood(memberships(probabilities[:, :3]), prior)
    values = {"whole_rbf": original, "whole_poly": polynomial, "top_three_axes": 2*programs[0]-1,
              "unknown_axes_mixture": 2*np.mean(programs, axis=0)-1,
              "supplied_axis_labels": 2*known-1, "true_factors": 2*exact-1, "labels_only_top_axes": 2*label_only-1}
    return {name: float(accuracy(margins, y)[omitted].mean()) for name, margins in values.items()}, elapsed


def evaluate_phase(phase):
    blocks = source_plan()
    if phase == "reserve":
        assert blocks == json.loads(PLAN.read_bytes())["blocks"]
    vectors = encode_phase(blocks, phase)
    structure = json.loads((ROOT / "structure.json").read_bytes())
    priors = build_priors(np.asarray(structure["npn"]))
    prior = priors["uniform_orbits"]
    events = possible_teaching_events(prior)
    output = {name: [] for name in WHOLE_ENCODERS}
    for position, block in enumerate(b for b in blocks if b["phase"] == phase):
        index = block["index"]
        rows = slice(position*96, (position+1)*96)
        for encoder in WHOLE_ENCODERS:
            features = vectors[encoder][rows].reshape(12, 8, -1)
            scores = [one_rule(features, index, code, events, prior) for code in ELIGIBLE]
            output[encoder].append(dict(block=index, trial_accuracy=[s[0] for s in scores],
                                        seconds=[s[1] for s in scores]))
        print("MPI3D", phase, "block", index, flush=True)
    summaries = {}
    for encoder, results in output.items():
        names = tuple(results[0]["trial_accuracy"][0])
        scores = np.asarray([[[r[m] for m in names] for r in block["trial_accuracy"]] for block in results])
        summaries[encoder] = {node: dict(zip(names, (scores*prior[ELIGIBLE, None]).sum(axis=1).mean(axis=0).tolist()))
                              for node, prior in priors.items()}
        print(encoder, summaries[encoder], flush=True)
    return dict(status=phase, encoders=WHOLE_ENCODERS, tables=ELIGIBLE.tolist(), summaries=summaries, results=output)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        write_json(ROOT / "mpi_probe_development.json", evaluate_phase("development"))
