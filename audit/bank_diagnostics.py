import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from audit.legacy import app_streamlit as app
from audit.legacy import concept_infer as infer
from audit.legacy import concept_injector as ingest


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SEEDS = range(12)


def rebuild(bank, rows):
    paths = [bank["paths"][i] for i in rows]
    v = bank["V"][rows]
    a = bank["V_aug"][np.isin(bank["aug_paths"], paths)]
    assert len(a) == 6 * len(v)
    w = ingest.compute_whitener(a)
    centers, assignment = ingest.spherical_kmeans(a, int(np.clip(np.sqrt(len(a)), 2, 12)), seed=123)
    aw, cw = ingest.whiten_apply(a, w), ingest.whiten_apply(centers, w)
    variance = [max(float(np.square(aw[assignment == i] - c).sum(1).mean()), 1e-5) if (assignment == i).any() else 1 for i, c in enumerate(cw)]
    alpha, text = ingest.compute_template_weights(bank["T_embeds"], v)
    basis = np.linalg.svd(v-v.mean(0), full_matrices=False)[2][:min(16,len(v)-1)].T
    cfg = dict(bank["meta"]["inference"], top_prototypes=min(6,len(centers)))
    return dict(bank, meta=dict(bank["meta"], inference=cfg), paths=paths, V=v, V_aug=a, whitener=w, C=centers, Cw=cw,
                var_w=np.array(variance), v_bar=infer._l2n(v.mean(0)), U_r=basis, T_alpha=alpha, t_alpha=text)


def score(q, bank):
    return infer._fuse(infer._compute_scores(q, bank, bank["meta"]["inference"]), bank["meta"]["weights"])


def main():
    app.concept_infer = infer
    folders = sorted((ROOT/"concepts").glob("*/concept.json"))
    banks = [infer._load_concept(str(p.parent)) for p in folders]
    names = [b["concept_name"] for b in banks]
    paths = sum([b["paths"] for b in banks], [])
    x = np.vstack([b["V"] for b in banks])
    labels = np.repeat(np.arange(len(banks)), [len(b["V"]) for b in banks])
    sim = x@x.T
    groups = connected_components(sim >= .95)[1]
    assert all(len(np.unique(labels[groups == g])) == 1 for g in set(groups))
    out = dict(names=names, path_count=len(paths), unique_paths=len(set(paths)), existing_paths=sum(Path(p).is_file() for p in paths),
               pairs_at_095=int(np.triu(sim>=.95,1).sum()), pairs_at_090=int(np.triu(sim>=.9,1).sum()), groups_at_095=len(set(groups)),
               max_cos_distinct=float(np.triu(sim,1).max()), platform=platform.platform(), bank_bytes=sum(p.stat().st_size for p in (ROOT/"concepts").rglob("*") if p.is_file()))
    out["manifest_sha256"] = {p.relative_to(ROOT).as_posix():hashlib.sha256((OUT/"legacy"/p.name if p.parent==ROOT and (OUT/"legacy"/p.name).is_file() else p).read_bytes()).hexdigest()
                              for p in [*sorted((ROOT/"concepts").rglob("*.json")), *sorted((ROOT/"concepts").rglob("*.npz")),
                                        ROOT/"screenshot.png", *(ROOT/f.name for f in (OUT/"legacy").glob("*.py")), ROOT/"README.md"]}
    out["integrity"] = []
    for b in banks:
        assert all(np.isfinite(a).all() for a in b.values() if isinstance(a,np.ndarray))
        assert all(np.isfinite(a).all() for a in b["whitener"].values())
        assert b["aug_paths"] == [p for p in b["paths"] for _ in range(6)]
        assert len(b["V"]) == b["meta"]["num_images"] == len(b["paths"]) and len(b["V_aug"]) == b["meta"]["num_augmented"]
        out["integrity"].append(dict(n=len(b["V"]), aug=len(b["V_aug"]), d=b["V"].shape[1],
                                     max_norm_error=float(abs(np.linalg.norm(b["V"],axis=1)-1).max()), centroid_error=float(abs(infer._l2n(b["V"].mean(0))-b["v_bar"]).max()),
                                     max_inv=float(b["whitener"]["inv_sqrt"].max())))
    out["centroid_cross_cosines"] = (np.stack([b["v_bar"] for b in banks])@np.stack([b["v_bar"] for b in banks]).T).tolist()
    rng = np.random.default_rng(811)
    random_q = infer._l2n(rng.standard_normal((64,512)).astype("f"))
    clip = np.load(OUT / "features_clip.npz")
    nullsets = {"random_unit":random_q, "cub_off_domain":clip["images"][::24]}
    for key, values in nullsets.items():
        channels = [infer._compute_scores(q,b,b["meta"]["inference"]) for q in values for b in banks]
        fused = np.array([infer._fuse(c,banks[0]["meta"]["weights"]) for c in channels])
        out[key] = dict(n=len(fused), quantiles=np.quantile(fused,[0,.5,1]).tolist(), pass025=float((fused>=.25).mean()),
                        pass080=float((fused>=.8).mean()), knn_tanh=np.quantile(np.tanh([s["knn_density"] for s in channels]),[0,.5,1]).tolist())
    costs = []
    for q in random_q[:32]:
        start = time.perf_counter()
        for b in banks:
            score(q,b)
        costs.append((time.perf_counter()-start)*1000)
    out["bank5_cpu_ms_p50_p95"] = np.quantile(costs,[.5,.95]).tolist()
    pack = [dict(name=b["concept_name"],data=b) for b in banks]
    queries = json.loads((OUT/"cub_manifest.json").read_text())["control_queries"]
    gate_rows = []
    for query, q in zip(queries, clip["control_text"]):
        acts = app.compute_concept_activations(q,query,"text",pack)
        gate_rows.append(dict(query=query, ordered_on=[a["name"] for a in acts if a["gate"]], scores={a["name"]:a["score"] for a in acts}))
    out["query_gates"] = gate_rows
    out["one_word_exact"] = infer._robust_text_gate("labubu",["labubu"],{})[0]
    out["image_gate_count"] = sum(a["gate"] for b in banks for a in app.compute_concept_activations(b["V"][0],"","image",pack))
    out["edge_cases"] = {}
    for key, fn in [("constant_kmeans",lambda:ingest.spherical_kmeans(np.eye(1,5,dtype="f").repeat(30,axis=0),5)),
                    ("five_views_k8",lambda:infer._compute_scores(x[0],dict(banks[0],V_aug=banks[0]["V_aug"][:5]),banks[0]["meta"]["inference"]))]:
        try:
            fn()
        except ValueError as exc:
            out["edge_cases"][key] = str(exc)
    episodes = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        candidates = [rng.permutation(np.unique(groups[labels==j])) for j in range(5)]
        for shots in (1,2,5,10):
            rows = []
            for j,g in enumerate(candidates):
                local = groups[labels==j]
                rows.append(np.array([np.where(local==k)[0][0] for k in g[:shots]]))
            test = ~np.isin(groups,np.concatenate([g[:shots] for g in candidates]))
            gal, y = x[test], labels[test]
            text = np.stack([b["T_embeds"][0] for b in banks])
            centroid = np.stack([infer._l2n(b["V"][r].mean(0)) for b,r in zip(banks,rows)])
            scores = dict(text=gal@text.T,centroid=gal@centroid.T,mix=gal@infer._l2n(text+centroid).T,
                          nearest=np.stack([(gal@b["V"][r].T).max(1) for b,r in zip(banks,rows)],axis=1))
            result = {}
            if shots>=5:
                fitted = [rebuild(b,r) for b,r in zip(banks,rows)]
                scores["gallery_fusion_oracle_route"] = np.array([[score(q,b) for b in fitted] for q in gal])
                if shots==5:
                    fusion = scores["gallery_fusion_oracle_route"]
                    own = fusion[np.arange(len(y)),y]
                    rival = np.where(np.arange(5)[None,:]==y[:,None],-np.inf,fusion).max(1)
                    result["optional_image_gate"] = dict(own_pass=float((own>=.8).mean()), unseen_any_pass=float((rival>=.8).mean()),
                                                         correct_top1=float((fusion.argmax(1)==y).mean()))
                    outside = clip["images"].reshape(48,32,-1)[12:,16:].reshape(-1,512)
                    for method,query in [("text",text),("centroid",centroid),("mix",infer._l2n(text+centroid))]:
                        ranked = np.concatenate([scores[method],outside@query.T])
                        result["plus_birds_"+method] = [average_precision_score(np.r_[y==j,np.zeros(len(outside),bool)],ranked[:,j]) for j in range(5)]
                    held_paths = np.asarray(paths)[test].tolist()
                    changed = injected = displaced = 0
                    for j,b in enumerate(fitted):
                        q = text[j]
                        base = app.rerank_with_concepts(q,gal,held_paths,[],dict(topk=10))
                        clean = app.rerank_with_concepts(q,gal,held_paths,[dict(concept=b)],dict(topk=10,cap_injected=0))
                        added = app.rerank_with_concepts(q,gal,held_paths,[dict(concept=b)],dict(topk=10,cap_injected=12))
                        changed += [a["path"] for a in base] != [a["path"] for a in clean]
                        injected += sum(a["injected"] for a in added)
                        displaced += sum(a["path"] not in {u["path"] for u in added} for a in base)
                    result.update(clean_changed=changed,injected_at10=injected,displaced_at10=displaced)
            for method,m in scores.items():
                result[method] = [average_precision_score(y==j,m[:,j]) for j in range(5)]
                fixed = ~np.isin(groups[test],np.concatenate([g[:10] for g in candidates]))
                result["fixed_"+method] = [average_precision_score(y[fixed]==j,m[fixed,j]) for j in range(5)]
            episodes.append(dict(seed=seed,shots=shots,results=result))
    out["episodes"] = episodes
    (OUT/"bank_results.json").write_text(json.dumps(out,indent=1,allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
