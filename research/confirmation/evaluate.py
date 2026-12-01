import json
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import rankdata
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from research.confirmation.banks import bank, fit, fitted
from research.confirmation.encode import CACHE, ROOT, digest
from research.confirmation.tasks import CELLS, NOVEL, SHOTS, episodes
from research.final_study.features import unit


FEATURES = ("siglip", "clip", "dino", "hand")
CLOUDS = ("sphere", "anisotropic")
SCORER = "siglip"
REGULARIZATION = (.03, .15, 1.)
SEED = 35518


def contrast_accuracy(vectors, mask, n, query):
    support = vectors[:n]
    label = mask[:n]
    axis = unit(support[label].mean(axis=0)) - unit(support[~label].mean(axis=0))
    sign = np.where(mask[n:], 1, -1)
    right = (1 + sign * np.sign(vectors[n:] @ axis))/2
    return float((right[query].mean()+right[~query].mean())/2)


def geometry(vectors, pair, categories, n):
    classes = categories[pair] == categories[pair].max()
    return contrast_accuracy(vectors[pair], classes, n, classes[n:])


def cloud_base(rows, shape):
    rng = np.random.default_rng(SEED)
    values = rng.standard_normal((rows, 32)).astype(np.float32)
    if shape == "anisotropic":
        values *= np.geomspace(2., .35, 32).astype(np.float32)
    return values


def cloud(vectors, mask, signal):
    scaled = vectors.copy()
    scaled[:, 0] += signal * np.where(mask, 1, -1)
    return unit(scaled)


def calibrate(vectors, categories, tasks):
    anchors = [task for task in tasks if task["shots"] == 4 and task["family"] == "majority"]
    samples = [(np.concatenate((t["support"].ravel(), np.unique(t["query"]))), t["support"].size)
               for t in anchors]
    target = float(np.mean([geometry(vectors, idx, categories, n) for idx,n in samples]))
    output = {"target": target}
    for shape in CLOUDS:
        noise = cloud_base(len(categories), shape)
        grid = []
        for signal in np.linspace(0, 5, 51):
            values = []
            for idx, n in samples:
                mask = categories[idx] == categories[idx].max()
                values.append(contrast_accuracy(cloud(noise[idx], mask, signal), mask, n, mask[n:]))
            grid.append((float(abs(np.mean(values)-target)), float(signal), float(np.mean(values))))
        distance, signal, accuracy = min(grid)
        output[shape] = dict(signal=signal, achieved=accuracy, gap=distance)
    return output


def rates(prediction, task):
    labels = np.where(task["rule"], 1, -1)
    return ((1 + np.sign(prediction.reshape(-1, 8))*labels)/2).mean(axis=0)


def metrics(prediction, task):
    cell = rates(prediction, task)
    rule = task["rule"]
    return dict(withheld=float(cell[task["omitted"]].mean()),
                balanced=float((cell[rule].mean()+cell[~rule].mean())/2), cells=cell.tolist())


def scores_for_task(task, vectors, categories, calibration, noises):
    support, query, y = task["support"], task["query"], task["signs"]
    pair = np.concatenate((support, query))
    truth = categories[pair] == task["group"][1]
    stacks = {name: v[pair] for name,v in vectors.items()}
    stacks["category_oracle"] = np.eye(2)[truth.astype(int)]
    for name in CLOUDS:
        stacks[name] = cloud(noises[name][pair].reshape(-1,32), truth.ravel(),
                             calibration[name]["signal"]).reshape(len(pair), 3, 32)
    weights = {}
    n = len(y)
    for name, stack in stacks.items():
        kernels, linear = bank(stack)
        weight, readers = fitted(kernels, y)
        weights[name] = weight
        if name == SCORER:
            siglip_bank, predictions, siglip_linear = kernels, readers, linear
    predictions_augmented = {name: w @ predictions for name,w in weights.items()}
    predictions_augmented.update(uniform=predictions.mean(axis=0), joint=predictions[0])
    sum_kernel = siglip_bank.mean(axis=0)
    interaction = .4*siglip_linear + .35*siglip_linear**2 + .25*siglip_linear**3
    for ridge in REGULARIZATION:
        for label, covariance in (("combined",sum_kernel),("interaction",interaction)):
            predictions_augmented[f"{label}_{ridge}"] = covariance[n:, :n] @ fit(covariance[:n,:n], y, ridge)
    svm = SVC(kernel="precomputed", C=1.).fit(siglip_linear[:n,:n], y)
    predictions_augmented["svm"] = svm.decision_function(siglip_linear[n:,:n])
    images = np.concatenate((support.ravel(), np.unique(query)))
    constituents = {name: geometry(v, images, categories, support.size) for name,v in vectors.items()}
    for name in CLOUDS:
        mask = categories[images] == categories[images].max()
        constituents[name] = contrast_accuracy(cloud(noises[name][images], mask, calibration[name]["signal"]),
                                                mask, support.size, mask[support.size:])
    oracle_rank = rankdata([metrics(p, task)["withheld"] for p in predictions])
    learned_rank = rankdata(weights[SCORER])
    rank = float(np.corrcoef(oracle_rank, learned_rank)[0,1]) if np.std(oracle_rank)*np.std(learned_rank)>0 else None
    return dict(weights=weights, predictions=predictions, kernel=siglip_bank, scores=predictions_augmented,
                constituents=constituents, rank=rank)


def build(tasks, vectors, categories, calibration):
    noises = {s: cloud_base(len(categories), s) for s in CLOUDS}
    records = {}
    for task in tasks:
        key = (task["block"],task["repeat"],task["family"],task["shots"])
        records[key] = scores_for_task(task, vectors, categories, calibration, noises)
    return records


def add_controls(tasks, models, reference, include_family):
    for task in tasks:
        key = (task["block"],task["repeat"],task["family"],task["shots"])
        block, _, family, shots = key
        model, predictions, n = models[key], models[key]["predictions"], len(task["signs"])
        pool = [v["weights"][SCORER] for (b, _, f, k),v in reference.items() if b!=block and f!="single" and k==shots]
        prior = np.mean(pool, axis=0)
        model["scores"]["fixed"] = prior @ predictions
        kernel = np.tensordot(prior, model["kernel"], axes=1)
        for ridge in REGULARIZATION:
            model["scores"][f"weighted_combined_{ridge}"] = kernel[n:,:n] @ fit(kernel[:n,:n], task["signs"], ridge)
        if include_family:
            family_prior = np.mean([v["weights"][SCORER] for (b, _, f, k),v in models.items()
                                    if b!=block and f==family and k==shots], axis=0)
            model["scores"]["family_oracle"] = family_prior @ predictions


def records(tasks, models):
    output = []
    for task in tasks:
        key = (task["block"],task["repeat"],task["family"],task["shots"])
        model = models[key]
        scores = {name: metrics(pred, task) for name,pred in model["scores"].items()}
        data = {k: v.tolist() if isinstance(v,np.ndarray) else v for k,v in task.items()}
        output.append(dict(**data, scores=scores, constituent=model["constituents"], rank=model["rank"],
                           weights={k:v.tolist() for k,v in model["weights"].items()}))
    return output


def compare(rows, method, baseline):
    by_block = {}
    for r in rows:
        scores = r["scores"]
        by_block.setdefault(r["block"], []).append(scores[method]["withheld"]-scores[baseline]["withheld"])
    blocks = np.array([np.mean(data) for data in by_block.values()])
    sampled = np.random.default_rng(SEED).integers(len(blocks), size=(10000,len(blocks)))
    leave_out = (blocks.sum()-blocks)/(len(blocks)-1)
    return dict(mean=float(blocks.mean()), interval=np.quantile(blocks[sampled].mean(axis=1), [.025,.975]).tolist(),
                blocks=blocks.tolist(), leave_one_out=[float(leave_out.min()),float(leave_out.max())])


def main():
    receipt = json.loads((ROOT / "flower_manifest.json").read_bytes())
    path = CACHE / "flowers_features.npz"
    assert digest(path) == receipt["descriptors"]
    with np.load(path) as arrays:
        categories = arrays["categories"]
        vectors = {key: arrays[key] for key in FEATURES}
    dev, test = list(episodes(categories, True)), list(episodes(categories, False))
    calibration = calibrate(vectors[SCORER], categories, dev)
    print("development geometry", calibration, flush=True)
    models_dev = build(dev, vectors, categories, calibration)
    add_controls(dev, models_dev, models_dev, False)
    dev_out = records(dev, models_dev)
    eligible = ["uniform","joint","fixed","svm", *[f"{a}_{b}" for a in
                ("combined","interaction","weighted_combined") for b in REGULARIZATION]]
    endpoint = lambda rows: [r for r in rows if r["family"]!="single" and r["shots"]==4]
    means = {k: float(np.mean([r["scores"][k]["withheld"] for r in endpoint(dev_out)])) for k in eligible}
    baseline = max(means, key=means.get)
    selection = dict(selected=baseline, means=means, geometry=calibration)
    (ROOT / "development_selection.json").write_text(json.dumps(selection,indent=2)+"\n",encoding="utf-8",newline="\n")
    print("Frozen development choice", selection, flush=True)
    models_test = build(test, vectors, categories, calibration)
    add_controls(test, models_test, models_dev, True)
    final = records(test, models_test)
    subsets = {"relational":endpoint(final),
               "unseen_families":[r for r in endpoint(final) if r["family"] in NOVEL]}
    subsets.update({family:[r for r in final if r["family"]==family and r["shots"]==4]
                    for family in {r["family"] for r in final}})
    outcome = {name: {method:compare(rows, method, baseline) for method in
                (*FEATURES,*CLOUDS,"category_oracle","family_oracle")} for name,rows in subsets.items()}
    geometry = {key: float(np.mean([r["constituent"][key] for r in endpoint(final)])) for key in (*FEATURES,*CLOUDS)}
    composition = {str(flag): {str(sign): int(sum(bool(r["identified"][sign])==flag for r in endpoint(final)))
                 for sign in (0,1)} for flag in (True,False)}
    report = dict(selection=selection, contrasts=outcome, test_geometry=geometry, identifiability=composition,
                  median_rank=median(r["rank"] for r in endpoint(final) if r["rank"] is not None))
    for name, result in (("flower_dev",dev_out),("flower_test",final),("results",report)):
        (ROOT / f"{name}.json").write_text(json.dumps(result,separators=(",",":"))+"\n",encoding="utf-8",newline="\n")
    print("Primary",outcome["relational"][SCORER],flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
