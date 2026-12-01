import gc
import json
import re
import time
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, encode_texts, load_model_and_processor
from research.emerging_concepts.cache import PROMPTS, ROOT as PRODUCT
from research.emerging_concepts.score import groups, outcomes, profile, rule, apply_rule
from research.partition_rules.boards import digest, save_json
from research.visual_hypotheses.enroll import MODELS, ROOT
from research.visual_hypotheses.lineage import CUTOFF
from retrieval import unit


NAME = re.compile(r"\b(iPhone|iPad|Apple|Samsung|Galaxy|Nintendo|Switch|Joy.?Con|MacBook|BYD|BMW|Mercedes|Nissan|"
                  r"Suzuki|Kia|Hyundai|Skoda|Škoda|Raspberry Pi|Unitree|Meta Quest|DJI|NASA|Xiaomi|Zeekr|Ioniq|Elroq|"
                  r"LEAF|Pico|Trionda|Adidas|AirPods|PlayStation|Xbox|Tesla)\b", re.I)
LINE = re.compile(r"^\s*(?:[-*#]+\s*|\d+[.)]\s*)?(?:[AB]\s*:\s*)?", re.I)
LABEL = re.compile(r"^\s*([AB])\s*(\d*)\s*:\s*(.+)$", re.I)
SUBSTITUTION = re.compile(r"\breplace\s+(.+?)\s+with\s+(.+?)(?:[.!\n]|$)", re.I)
TILE_REFERENCE = re.compile(r"[AB]\s*[-:]?\s*\d+", re.I)
REFERENT = re.compile(r"\s+(?:of|on|in|for)\s+(?:(?:object|tile|group|image|photo|design)\s+)?[AB]\b", re.I)
INCIDENTAL = re.compile(r"\b(background|camera angle|resolution|lighting|watermark|logo|person holding|writing)\b", re.I)
MODALITIES = ("taught", "permuted", "positive_only")


def clean(text):
    phrase = LINE.sub("", text).strip(" .:-*'\"[]")
    phrase = re.sub(r"^\s*(?:[AB]\s*:\s*)", "", phrase).strip()
    phrase = REFERENT.sub("", phrase).strip()
    words = phrase.split()
    vague = {"different shape", "different color", "different design", "different layout",
             "different size", "different angle", "different style", "same shape"}
    return phrase if (2 <= len(words) <= 23 and not NAME.search(phrase) and
                      "unsure" not in phrase.lower() and phrase.casefold() not in vague and
                      TILE_REFERENCE.fullmatch(phrase) is None and not INCIDENTAL.search(phrase)) else ""


def parse(text, pairs=True):
    result = []
    for line in text.splitlines():
        if pairs:
            parts = line.split("|")
            if len(parts) != 2:
                continue
            a, b = map(clean, parts)
            if a and b and a.casefold() != b.casefold():
                result.append((a, b))
        else:
            phrase = clean(line)
            if phrase and "|" not in phrase:
                result.append((phrase, ""))
    if pairs:
        rows = [LABEL.match(line) for line in text.splitlines()]
        for a, b in zip(rows, rows[1:]):
            if a and b and a[1].upper() == "A" and b[1].upper() == "B" and a[2] == b[2]:
                target, rival = clean(a[3]), clean(b[3])
                if target and rival and target.casefold() != rival.casefold():
                    result.append((target, rival))
    return list(dict.fromkeys(result))[:3]


def parse_substitution(text):
    match = SUBSTITUTION.search(text)
    if match is None:
        return []
    rival, target = map(clean, match.groups())
    return [(target, rival)] if target and rival and target.casefold() != rival.casefold() else []


def contextual(phrase):
    return f"a photograph showing {phrase}"


def load_runs(episodes):
    result = {}
    for tag in MODELS:
        directory = ROOT / tag
        if not directory.exists():
            continue
        records = {}
        for item in episodes:
            path = directory / f"{item['id']}.json"
            if not path.exists():
                continue
            raw = json.loads(path.read_bytes())
            records[item["id"]] = {key: parse(raw[key]["text"], pairs=key != "positive_only") for key in MODALITIES}
            records[item["id"]]["time"] = [raw[key]["seconds"] for key in MODALITIES]
        result[tag] = records
        folder = ROOT / f"{tag}_substitutions"
        if folder.exists():
            substitutions = {}
            for item in episodes:
                path = folder / f"{item['id']}.json"
                if not path.exists():
                    continue
                raw = json.loads(path.read_bytes())
                substitutions[item["id"]] = {k: parse_substitution(raw[k]["text"]) for k in ("taught", "permuted")}
                substitutions[item["id"]]["positive_only"] = records[item["id"]]["positive_only"]
                substitutions[item["id"]]["time"] = [raw[k]["seconds"] for k in ("taught", "permuted")]
            if len(substitutions) == len(episodes):
                result[f"{tag}_substitution"] = substitutions
    return result


def predictors(parsed, vectors, support, fourth, rival):
    dimension = support.shape[-1]
    if not parsed:
        zero = np.zeros(dimension, dtype=np.float32)
        return zero, zero, zero, [], []
    positive = np.stack([vectors[contextual(a)] for a, _ in parsed])
    contrast = np.stack([positive[i] - vectors[contextual(b)] if b else positive[i]
                         for i, (_, b) in enumerate(parsed)])
    cosine = unit(contrast)
    heldout = (fourth - rival) @ cosine.T
    fit = np.mean(((support - rival) @ cosine.T) > 0, axis=0)
    penalties = np.maximum(0., cosine @ cosine.T - .80).sum(axis=1)
    accept = (heldout > 0.) & (fit >= .5)
    weight = np.where(accept, fit * np.minimum(heldout / .10, 1.) / penalties, 0)
    if weight.sum():
        weight /= weight.sum()
    return positive.mean(axis=0), contrast.mean(axis=0), weight @ contrast, weight.tolist(), heldout.tolist()


def rank_ap(scores, y):
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0) + 1, len(scores)]
    gains = 0.
    seen = 0
    labels = y[order]
    for first, last in zip(starts, starts[1:]):
        count = last - first
        positives = int(labels[first:last].sum())
        position = np.arange(count)
        expected = (seen + 1 + position * max(positives - 1, 0) / max(count - 1, 1)) / (first + position + 1)
        gains += positives / count * expected.sum()
        seen += positives
    return float(gains / seen)


def run_episode(item, bank, cache, texts, index, relevant, groups_by_asset, hashes, concepts):
    lesson = bank[item["id"]]
    support = np.array(item["support"])
    rival = item["rival"]
    gallery = np.array(item["gallery"])
    original = cache["pooled"][:, 0]
    rendered = original[gallery]
    counterpart = cache["pooled"][gallery, 1]
    target, same = np.array(item["target"]), np.array(item["same_session"])
    design = concepts[item["concept"]]
    full_support = [index[r["id"]] for r in design["support"]]
    teacher = original[support]
    old_pos = unit(teacher.mean(axis=0))
    counter = unit(old_pos - original[rival])
    broad = profile(original @ texts["old_axes"].T)
    mean, weakest = apply_rule(broad[gallery], rule(broad, support, rival))
    generated = {}
    weighting = {}
    for policy in MODALITIES:
        positive, paired, filtered, weights, validation = predictors(lesson[policy], texts, teacher[:3], teacher[3], original[rival])
        generated[policy] = {"target": positive, "paired": paired, "filtered": filtered}
        weighting[policy] = {"weights": weights, "heldout_margins": validation}
    nominee = [other for other in bank if other != item["id"] and not other.startswith(item["concept"] + "-")
               and design["concept"]["family"] == concepts[other.rsplit("-", 1)[0]]["concept"]["family"]]
    if not nominee:
        nominee = [other for other in bank if not other.startswith(item["concept"] + "-")]
    swap = bank[min(nominee)]["taught"] if nominee else []
    wrong = predictors(swap, texts, teacher[:3], teacher[3], original[rival])[1]
    directions = {"centroid5": unit(original[full_support].mean(axis=0)), "centroid4": old_pos, "signed_visual": counter,
                  "description_only": generated["positive_only"]["target"], "generated_target": generated["taught"]["target"],
                  "matched_explanation": generated["taught"]["paired"], "checked_explanation": generated["taught"]["filtered"],
                  "wrong_teaching": generated["permuted"]["paired"], "inverted": -generated["taught"]["paired"],
                  "wrong_identity": wrong, **{f"text_{key}": texts[prompt] for key, prompt in design["prompts"].items()}}
    block = {g for r in [*full_support, rival] for g in groups_by_asset[r]}
    owned = set(hash_ for r in [*full_support, rival] for hash_ in hashes[r])
    cross = np.array([i for i in relevant if not (groups_by_asset[i] & block or hashes[i] & owned)])
    positives = set(gallery[target])
    labels = np.array([i in positives for i in cross])
    response = {}
    for key, v in directions.items():
        result = outcomes(rendered @ v, target, same)
        gray = outcomes(counterpart @ v, target, same)
        response[key] = {"pair": result[0], "same": result[1], "gray": gray[0],
                         "ap": rank_ap(original[cross] @ v, labels) if labels.any() else None}
    response["old_property_mean"] = {"pair": outcomes(mean, target, same)[0]}
    response["old_property_weakest"] = {"pair": outcomes(weakest, target, same)[0]}
    return {"id": item["id"], "concept": item["concept"], "wave": item["wave"], "date": item["date"],
            "scores": response, "proposals": {m: lesson[m] for m in MODALITIES}, "verification_weights": weighting,
            "cross_catalog_size": len(cross), "seconds": lesson["time"]}


def summary(rows, cluster, metrics=("pair", "same", "gray", "ap")):
    rng = np.random.default_rng(59191)
    output = {}
    for kind in rows[0]["scores"]:
        sections = {}
        for metric in metrics:
            for other in (None, "centroid5", "wrong_teaching", "description_only"):
                if kind == other:
                    continue
                cells = defaultdict(list)
                for r in rows:
                    left = r["scores"][kind].get(metric)
                    right = r["scores"].get(other, {}).get(metric) if other else 0.
                    if left is not None and right is not None:
                        cells[(cluster[r["wave"]], r["concept"])].append(left - right)
                if not cells:
                    continue
                blocks = defaultdict(list)
                for (capture, _), v in cells.items():
                    blocks[capture].append(np.mean(v))
                counts = np.array([[sum(val), len(val)] for val in blocks.values()])
                samples = counts[rng.integers(len(counts), size=(10000, len(counts)))].sum(axis=1)
                ci = np.quantile(samples[:, 0] / samples[:, 1], [.025, .975]).tolist() if len(counts) > 1 else [None, None]
                sections[f"{metric}:{other or 'estimate'}"] = {"value": float(counts[:, 0].sum() / counts[:, 1].sum()),
                                                              "ci": ci, "identities": len(cells), "blocks": len(counts)}
        output[kind] = sections
    return output


def score_learner(name, all_runs, manifest, episodes, clusters):
    tag = "clip" if name == CLIP else "siglip"
    model, processor, _ = load_model_and_processor(name, local_files_only=True)
    with np.load(PRODUCT / f"{tag}_features.npz", allow_pickle=False) as archive:
        cache = dict(archive)
    texts = dict(zip(cache["prompts"], cache["text"]))
    vocab = np.stack([texts[p] for p in PROMPTS])
    texts["old_axes"] = unit(vocab[::2] - vocab[1::2])
    to_encode = sorted({contextual(p) for run in all_runs.values() for case in run.values()
                        for k in MODALITIES for pair in case[k] for p in pair if p} - set(texts))
    started = time.perf_counter()
    if to_encode:
        texts.update(zip(to_encode, encode_texts(model, processor, to_encode).cpu().numpy()))
    duration = time.perf_counter() - started
    index = {k: i for i, k in enumerate(manifest["assets"])}
    by_group = defaultdict(set)
    hashes = defaultdict(set)
    gallery = set()
    for c in manifest["cases"]:
        for r in c["support"] + c["gallery"]:
            by_group[index[r["id"]]].add(r["group"])
            hashes[index[r["id"]]].add(r["original_sha256"])
        gallery.update(index[r["id"]] for r in c["gallery"])
    cases = {c["concept"]["id"]: c for c in manifest["cases"]}
    report = {}
    for proposer, bank in all_runs.items():
        selected = [run_episode(e, bank, cache, texts, index, sorted(gallery), by_group, hashes, cases)
                    for e in episodes if e["id"] in bank]
        cutoff = CUTOFF[proposer.split("_")[0]]
        primary = [r for r in selected if r["date"] > cutoff and r["wave"] != "prospective_development"]
        report[proposer] = {"rows": selected, "primary": summary(primary, clusters),
                            "common": summary([r for r in primary if r["date"] > CUTOFF["smol"]], clusters),
                            "batch_text_encoding_seconds": duration, "total_compiled_prompts_both": len(to_encode)}
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return tag, report


def main():
    plan_path = ROOT / "episodes.json"
    manifest = json.loads((PRODUCT / "manifest.json").read_bytes())
    episodes = json.loads(plan_path.read_bytes())["episodes"]
    inputs = load_runs(episodes)
    if not all(len(run) == len(episodes) for run in inputs.values()) or not set(MODELS).issubset(inputs):
        raise ValueError(f"Incomplete generations: {[(k, len(v)) for k, v in inputs.items()]}")
    clusters = groups(manifest["cases"])
    result = {"plan": digest(plan_path), "source": digest(ROOT / "compile.py"),
              "models": dict(score_learner(name, inputs, manifest, episodes, clusters) for name in CHECKPOINTS)}
    for reader, models in result["models"].items():
        for proposer, row in models.items():
            print(reader, proposer, {k: round(v["pair:estimate"]["value"], 3) for k, v in row["primary"].items()}, flush=True)
    if len(inputs) > len(MODELS):
        save_json(ROOT / "compiled_with_substitutions.json", result)
    base = dict(result, models={reader: {tag: run for tag, run in reports.items() if tag in MODELS}
                                for reader, reports in result["models"].items()})
    save_json(ROOT / "compiled_results.json", base)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
