import json
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import SIGLIP, encode_images, load_model_and_processor
from research.confirmation.banks import fit
from research.reader_diagnosis.food_study import write_json
from research.reader_revision.datasets import CURI, ROOT, files_beneath


SEED = 470418
DEVELOPMENT_PREDICATES = 12
RESERVE_PREDICATES = 12
TEACHING_PAIRS = 4
QUERY_PAIRS = 12
FIELDS = ("color", "shape", "material", "size")
RELATIONS = ("material", "shape")


def scene_entry(content, path, filename):
    entry = json.loads(content)
    assert entry["image_filename"] == filename.rsplit("/", 1)[-1]
    objects = entry["objects"]
    signature = tuple(tuple(sorted(o[field] for o in objects)) for field in FIELDS)
    bound = frozenset((o["color"], field, o[field]) for o in objects for field in RELATIONS)
    return dict(id=entry["image_index"], file=filename, scene=path, digest=sha256(content).hexdigest(),
                signature=signature, bound=bound, objects=objects)


def load_scenes():
    assets = {name.rsplit("/", 1)[-1]: name for name in files_beneath(CURI / "images")}
    scenes = []
    for path in sorted(files_beneath(CURI / "scenes")):
        content = (CURI / "scenes" / path).read_bytes()
        filename = assets[path.rsplit("/", 1)[-1].removesuffix(".json") + ".png"]
        scenes.append(scene_entry(content, path, filename))
    assert len({scene["id"] for scene in scenes}) == len(scenes)
    return scenes


def matched_pairs(scenes):
    groups = defaultdict(list)
    for i, scene in enumerate(scenes):
        groups[scene["signature"]].append(i)
    pairs = defaultdict(list)
    for indices in groups.values():
        if len(indices) < 2:
            continue
        bound = set.union(*(set(scenes[i]["bound"]) for i in indices))
        for key in bound:
            yes = [i for i in indices if key in scenes[i]["bound"]]
            no = [i for i in indices if key not in scenes[i]["bound"]]
            if yes and no:
                pairs[key].append((yes, no))
    return pairs


def split(pairs, scenes):
    rng = np.random.default_rng(SEED)
    scope = sorted(key for key, counts in pairs.items() if len(counts) >= TEACHING_PAIRS+QUERY_PAIRS)
    order = rng.permutation(len(scope))
    used = set()
    blocks = []
    for i in order:
        key = scope[i]
        chosen = []
        seen = set()
        for position in rng.permutation(len(pairs[key])):
            pos, neg = pairs[key][position]
            allowed = [sorted(set(which)-used-seen) for which in (pos,neg)]
            if all(allowed):
                group = [int(rng.choice(which)) for which in allowed]
                chosen.append(group)
                seen.update(group)
            if len(chosen) == TEACHING_PAIRS+QUERY_PAIRS:
                support = chosen[:TEACHING_PAIRS]
                query = chosen[TEACHING_PAIRS:]
                assert all(key in scenes[a]["bound"] and key not in scenes[b]["bound"] for a,b in chosen)
                assert all(scenes[a]["signature"] == scenes[b]["signature"] for a,b in chosen)
                used.update(seen)
                stage = "development" if len(blocks) < DEVELOPMENT_PREDICATES else "reserve"
                blocks.append(dict(predicate=key, support=support, query=query, phase=stage))
                break
        if len(blocks) == DEVELOPMENT_PREDICATES+RESERVE_PREDICATES:
            break
    assert len(blocks) >= DEVELOPMENT_PREDICATES
    return blocks


def crops(image, objects):
    width, height = image.size
    views = []
    for left, top in ((0,0), (.3,0), (0,.3), (.3,.3)):
        views.append(image.crop((int(left*width), int(top*height),
                                 int((left+.7)*width), int((top+.7)*height))))
    known = []
    for obj in objects:
        x,y,_ = obj["pixel_coords"]
        radius = min(width, height)*(.14 if obj["size"] == "large" else .11)
        known.append(image.crop((int(x-radius),int(y-radius),int(x+radius),int(y+radius))))
    return views, known


def features(blocks, scenes):
    chosen = sorted({i for b in blocks for pair in b["support"]+b["query"] for i in pair})
    model, processor, device = load_model_and_processor(SIGLIP, local_files_only=True)
    if device.type == "cuda":
        model.half()
    photos, views, groups, hashes = [], [], [], set()
    for idx in chosen:
        row = scenes[idx]
        with Image.open(CURI / "images" / row["file"]) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
        digest = sha256(img.tobytes()).hexdigest()
        assert digest not in hashes
        hashes.add(digest)
        deterministic, known = crops(img, row["objects"])
        world = len(photos)
        v = (world, len(views), len(views)+len(deterministic), len(views)+len(deterministic)+len(known))
        groups.append((idx, v))
        photos.append(img)
        views += deterministic+known
        row["image_sha256"] = digest
    global_features = encode_images(model, processor, photos, batch_size=48).cpu().numpy()
    local_features = encode_images(model, processor, views, batch_size=48).cpu().numpy()
    return {i: (global_features[a:a+1], local_features[b:c], local_features[c:d])
            for i, (a,b,c,d) in groups}


def scene_graph_values(scenes, ids, vocabulary):
    outcomes = []
    for i in ids:
        row = scenes[i]
        out = []
        for color, field, atom in vocabulary:
            index = FIELDS.index(field)
            out.extend(((color, field, atom) in row["bound"],
                        color in row["signature"][0] and atom in row["signature"][index]))
        outcomes.append(out)
    return np.asarray(outcomes, dtype=bool)


def evaluate(block, scenes, matrix, vocabulary):
    ids = np.asarray(block["support"]+block["query"]).ravel()
    n = 2*TEACHING_PAIRS
    labels = np.tile([1,-1], len(ids)//2)
    good = {}
    for i, source in enumerate(("whole", "deterministic_crops", "oracle_object_crops")):
        groups = [matrix[index][i] for index in ids]
        covariance = np.array([[np.exp(5*(a @ b.T-1)).mean() for b in groups[:n]] for a in groups])
        margin = covariance[n:] @ fit(covariance[:n], labels[:n])
        good[source] = float((.5+.5*labels[n:]*np.sign(margin)).mean())
    graphs = scene_graph_values(scenes, ids, vocabulary)
    legal = (graphs[:n] == (labels[:n] > 0)[:, None]).all(axis=0)
    assert np.any(legal)
    scores = graphs[n:][:, legal].mean(axis=1)-.5
    good["scene_graph_posterior"] = float((.5+.5*labels[n:]*np.sign(scores)).mean())
    good["bag_of_attributes"] = .5
    return dict(predicates_after_support=int(legal.sum()), balanced_accuracy=good)


def main():
    scenes = load_scenes()
    pairs = matched_pairs(scenes)
    blocks = split(pairs, scenes)
    print("CURI source scenes", len(scenes), "candidate binding predicates", len(pairs),
          "development and reserve", Counter(b["phase"] for b in blocks), flush=True)
    development = [block for block in blocks if block["phase"] == "development"]
    matrix = features(development, scenes)
    vocabulary = sorted(pairs)
    trials = [dict(block, **evaluate(block, scenes, matrix, vocabulary)) for block in development]
    sources = {}
    for i in {i for b in blocks for pair in b["support"]+b["query"] for i in pair}:
        sources[i] = {k: v for k,v in scenes[i].items() if k in ("file","scene","digest","image_sha256","id")}
    averages = {m: float(np.mean([r["balanced_accuracy"][m] for r in trials]))
                for m in trials[0]["balanced_accuracy"]}
    write_json(ROOT / "curi_binding_pilot.json", dict(status="custom protocol on local training scenes",
                                                     inventory={str(k): len(v) for k,v in pairs.items()},
                                                     vocabulary=vocabulary, trials=trials, plan=blocks,
                                                     selected_sources=sources, accuracy=averages))
    print(averages, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
