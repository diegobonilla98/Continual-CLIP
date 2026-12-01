import json
from itertools import combinations

import numpy as np
from threadpoolctl import threadpool_limits

from research.emerging_concepts.cache import PROMPTS, ROOT
from research.emerging_concepts.score import aggregate, folds, groups, outcomes, profile, rule
from research.partition_rules.boards import digest, save_json
from retrieval import unit


def oracle_diagnostic(case, abc, axes, rng):
    results = []
    selected_per_rival = {}
    for support, rival, gallery, labels, same, group in folds(case, abc):
        x = axes[gallery, 0]
        contrasts = x[labels, None] - x[None, ~labels]
        win = (.5 + .5 * np.where(np.abs(contrasts) <= 1.e-7, 0., np.sign(contrasts))).mean(axis=(0, 1))
        order, _, _ = rule(axes[:, 0], support, rival)
        if not order:
            continue
        compatible = (axes[support, 0] > axes[rival, 0] + 1.e-6).sum(axis=0) >= 3
        rank_method = {"winner_enrolled": float(win[order[0]]),
                       "any_direction_gallery_oracle": float(win.max()),
                       "support_consistent_gallery_oracle": float(win[compatible].max()),
                       "consistent_median": float(np.median(win[compatible]))}
        selected_per_rival.setdefault(group, set()).update(order)
        variants = axes[:, 1:]
        support_margin = variants[support] - variants[rival]
        stable = (support_margin[:, 0] > 1.e-6).sum(axis=0) >= 3
        strength = np.minimum(np.median(support_margin[:, 0], axis=0),
                              np.median(axes[support, 0] - axes[rival, 0], axis=0))
        stable &= compatible
        selected = np.flatnonzero(stable)
        case_scores = np.full(len(gallery), 0.0, dtype=np.float32)
        if len(selected):
            picks = selected[np.argsort(-strength[selected], kind="stable")[:3]]
            target_threshold = np.median(axes[support, 0][:, picks], axis=0)
            neg_threshold = axes[rival, 0, picks]
            margin = (x[:, picks] - neg_threshold) / np.maximum(target_threshold - neg_threshold, .015) - .5
            case_scores = np.clip(margin, -4, 4).min(axis=1)
        scores = {k: [value, None] for k, value in rank_method.items()}
        scores["gray_stable_conjunction"] = outcomes(case_scores, labels, same)
        scores["random_consistent_atom"] = [float(win[rng.choice(np.flatnonzero(compatible))]), None]
        results.append({"scores": scores})
    rivals = list(selected_per_rival.values())
    overlap = [len(a & b) / len(a | b) for a, b in combinations(rivals, 2)]
    return {"id": case["concept"]["id"], "wave": case["wave"], "folds": results,
            "rival_jaccard": float(np.mean(overlap)) if overlap else None}


def main():
    path = ROOT / "manifest.json"
    manifest = json.loads(path.read_bytes())
    index = {k: i for i, k in enumerate(manifest["assets"])}
    info = {"manifest": digest(path), "source": digest(ROOT / "selection_diagnostic.py"),
            "status": "exploratory follow-up, gallery oracle is diagnostic only", "models": {}}
    for model in ("clip", "siglip"):
        rng = np.random.default_rng(4451)
        with np.load(ROOT / f"{model}_features.npz", allow_pickle=False) as data:
            prompts = dict(zip(data["prompts"], data["text"]))
            text = np.array([prompts[p] for p in PROMPTS])
            axes = profile(data["pooled"] @ unit(text[::2] - text[1::2]).T)
        rows = [oracle_diagnostic(c, index, axes, rng) for c in manifest["cases"] if c["wave"] != "prospective_development"]
        report = aggregate(rows, groups(manifest["cases"]), 0, rng)
        overlap = [r["rival_jaccard"] for r in rows if r["rival_jaccard"] is not None]
        info["models"][model] = {"primary": report, "mean_cross_rival_jaccard": float(np.mean(overlap)),
                                 "rows": rows}
        print(model, {k: round(v["estimate"]["point"], 3) for k, v in report.items()},
              round(float(np.mean(overlap)), 3), flush=True)
    save_json(ROOT / "selection_results.json", info)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
