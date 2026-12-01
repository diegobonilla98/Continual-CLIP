import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, encode_texts, load_model_and_processor
from research.emerging_concepts.cache import ROOT as PRODUCT
from research.emerging_concepts.score import groups, outcomes
from research.partition_rules.boards import digest, save_json
from research.visual_hypotheses.compile import contextual, load_runs, summary
from research.visual_hypotheses.enroll import MODELS, ROOT, load, prompt_inputs, read_photo
from research.visual_hypotheses.lineage import CUTOFF


TAG = "qwen"


def question(positive, alternate):
    return (f"Look only at the main object in the image. Which visible description fits its shape or parts?\n"
            f"A: {positive}\nB: {alternate}\nC: Neither fits clearly or the part is hidden.\n"
            "Answer with one letter: A, B, or C.")


def read_pair(model, processor, picture, pair, token_ids):
    scores = []
    for i, order in enumerate((pair, pair[::-1])):
        inputs = prompt_inputs(processor, picture, question(*order))
        logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        votes = logits[token_ids].softmax(dim=-1).cpu().numpy()
        scores.append(((-1) ** i) * (votes[0] - votes[1]))
    return float(np.mean(scores))


def compiled_pairs(tasks):
    all_pairs = {p for item in tasks for p in (item["correct"], item["wrong"]) if p}
    phrases = sorted({contextual(p) for pair in all_pairs for p in pair})
    result = {}
    for model_name in CHECKPOINTS:
        tag = "clip" if model_name == CLIP else "siglip"
        model, processor, _ = load_model_and_processor(model_name, local_files_only=True)
        bank = dict(zip(phrases, encode_texts(model, processor, phrases).cpu().numpy()))
        with np.load(PRODUCT / f"{tag}_features.npz", allow_pickle=False) as archive:
            images = archive["pooled"][:, 0]
        result[tag] = {p: images @ (bank[contextual(p[0])] - bank[contextual(p[1])]) for p in all_pairs}
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return result


def main():
    plan_path = ROOT / "episodes.json"
    episodes = json.loads(plan_path.read_bytes())["episodes"]
    manifest = json.loads((PRODUCT / "manifest.json").read_bytes())
    bank = load_runs(episodes)[TAG]
    grouped = {}
    for episode in episodes:
        if episode["date"] > CUTOFF[TAG] and episode["wave"] != "prospective_development":
            grouped.setdefault(episode["concept"], []).append(episode)
    tasks = []
    for choices in grouped.values():
        item = max(choices, key=lambda x: (bool(bank[x["id"]]["taught"]) + bool(bank[x["id"]]["permuted"])))
        proposal = bank[item["id"]]
        tasks.append(dict(item, correct=next(iter(proposal["taught"]), None),
                          wrong=next(iter(proposal["permuted"]), None)))
    compile_scores = compiled_pairs(tasks)
    model, processor = load(TAG)
    assets = list(manifest["assets"].values())
    ids = [processor.tokenizer.encode(x, add_special_tokens=False) for x in ("A", "B", "C")]
    if any(len(x) != 1 for x in ids):
        raise ValueError(f"Single-letter token assumption failed: {ids}")
    token_ids = torch.tensor([x[0] for x in ids], device="cuda")
    rows = []
    forward_times = []
    for item in tasks:
        y, same = np.array(item["target"]), np.array(item["same_session"])
        gallery = np.array(item["gallery"])
        photos = [ImageOps.pad(read_photo(assets[i]), (336, 336), method=Image.Resampling.BICUBIC,
                               color=(127, 127, 127)) for i in gallery]
        report = {}
        for label in ("correct", "wrong"):
            hypothesis = item[label]
            measurements = np.zeros(len(photos))
            if hypothesis:
                for i, photo in enumerate(photos):
                    tick = time.perf_counter()
                    measurements[i] = read_pair(model, processor, photo, hypothesis, token_ids)
                    forward_times.append(time.perf_counter() - tick)
            report[f"verifier_{label}"] = {"pair": outcomes(measurements, y, same)[0]}
            for tag in compile_scores:
                values = compile_scores[tag][hypothesis][gallery] if hypothesis else np.zeros(len(photos))
                report[f"{tag}_{label}"] = {"pair": outcomes(values, y, same)[0]}
        rows.append(dict(item, scores=report))
        print(item["id"], report, flush=True)
    section = summary(rows, groups(manifest["cases"]), metrics=("pair",))
    augmented = []
    for row in rows:
        score = dict(row["scores"])
        score["wrong_teaching"] = score["verifier_wrong"]
        score["centroid5"] = score["clip_correct"]
        score["description_only"] = score["siglip_correct"]
        augmented.append(dict(row, scores=score))
    differences = summary(augmented, groups(manifest["cases"]), metrics=("pair",))["verifier_correct"]
    paired = {label: differences[key] for label, key in (("versus_wrong_description", "pair:wrong_teaching"),
              ("versus_compiled_clip", "pair:centroid5"), ("versus_compiled_siglip", "pair:description_only"))}
    result = {"source": digest(Path(__file__)), "plan": digest(plan_path), "model": MODELS[TAG]["revision"],
              "rows": rows, "metrics": section, "paired_verifier": paired, "two_forward_decision_count": len(forward_times),
              "seconds_per_decision_p50_p95": np.quantile(forward_times, [.5, .95]).tolist()}
    save_json(ROOT / "verifier_results.json", result)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
