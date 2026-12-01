import encoder_utils
import os
import json
import unicodedata
import difflib
from typing import Dict, Tuple, List, Optional, Any
import numpy as np
import torch
from PIL import Image
import math
import matplotlib.pyplot as plt


def _l2n(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, eps, None)


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(axis=-1)


def _load_concept(concept_dir: str) -> Dict:
    A = np.load(os.path.join(concept_dir, "concept_assets.npz"))
    G = np.load(os.path.join(concept_dir, "gallery_embeddings.npz"))
    P = json.load(open(os.path.join(concept_dir, "gallery_paths.json"), "r", encoding="utf-8"))
    M = json.load(open(os.path.join(concept_dir, "concept.json"), "r", encoding="utf-8"))
    aliases = M.get("aliases", [M.get("concept_name", os.path.basename(concept_dir))])
    return {
        "meta": M,
        "v_bar": A["v_bar"],
        "U_r": A["U_r"],
        "T_embeds": A["T_embeds"],
        "T_alpha": A["T_alpha"],
        "t_alpha": A["t_alpha"],
        "t_bar": A["t_bar"],
        "C": A["C"],
        "Cw": A["Cw"],
        "var_w": A["var_w"],
        "whitener": {"mu": A["whitener_mu"], "Vr": A["whitener_Vr"], "inv_sqrt": A["whitener_inv_sqrt"]},
        "V": G["V"],
        "V_aug": G["V_aug"],
        "paths": P["paths"],
        "aug_paths": P["aug_paths"],
        "concept_name": M.get("concept_name", os.path.basename(concept_dir)),
        "aliases": aliases,
    }


def _whiten(x: np.ndarray, W: Dict[str, np.ndarray]) -> np.ndarray:
    mu, Vr, invs = W["mu"], W["Vr"], W["inv_sqrt"]
    x0 = x - mu
    proj = x0 @ Vr
    wproj = proj * invs
    recon = wproj @ Vr.T
    resid = x0 - proj @ Vr.T
    return _l2n(recon + resid)


def _encode_query(model, processor, device: Optional[str], text: Optional[str], image: Optional[str]) -> Tuple[np.ndarray, str, Optional[str]]:
    if (text is None) == (image is None):
        raise ValueError("Provide exactly one of --text or --image")
    if text is not None:
        q = encoder_utils.encode_texts(model, processor, text, device=device, normalize=True)[0].cpu().numpy()
        return q, "text", text
    else:
        img = Image.open(image).convert("RGB")
        q = encoder_utils.encode_images(model, processor, img, device=device, normalize=True)[0].cpu().numpy()
        return q, "image", None


def _project_sub(q: np.ndarray, U: np.ndarray) -> np.ndarray:
    return _l2n((U @ (U.T @ q))[None, :])[0]


def _attention_over_support(qw: np.ndarray, Vw_aug: np.ndarray, k: int = 8, temp: float = 0.07) -> np.ndarray:
    sims = Vw_aug @ qw
    idx = np.argpartition(sims, -k)[-k:] if 0 < k < len(sims) else np.arange(len(sims))
    z = (sims[idx] / max(temp, 1e-6)) - sims[idx].max()
    a = np.exp(z)
    a = a / (a.sum() + 1e-12)
    p = (a[:, None] * Vw_aug[idx]).sum(axis=0)
    return _l2n(p[None, :])[0]


def _ridge_bary(q: np.ndarray, P: np.ndarray, lmbda: float = 0.05, nonneg: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    Pt = P
    G = Pt @ Pt.T
    G.flat[:: G.shape[0] + 1] += lmbda
    b = Pt @ q
    a = np.linalg.solve(G, b)
    if nonneg:
        a = np.maximum(a, 0.0)
        s = a.sum()
        if s > 1e-8:
            a = a / s
    q_ref = (a[:, None] * Pt).sum(axis=0)
    return _l2n(q_ref[None, :])[0], a


def _compute_scores(q: np.ndarray, C: Dict, cfg: Dict) -> Dict[str, float]:
    U, T, alpha = C["U_r"], C["T_embeds"], C["T_alpha"]
    t_alpha = C["t_alpha"]
    v_bar = C["v_bar"]
    Cproto, Cw, var_w = C["C"], C["Cw"], C["var_w"]
    W = C["whitener"]
    V_aug = C["V_aug"]
    q = _l2n(q[None, :])[0]
    qw = _whiten(q[None, :], W)[0]
    s_global = float(_cos(q, v_bar))
    q_par = _project_sub(q, U)
    s_sub = float(_cos(q, q_par))
    sims_T = T @ q
    topT = int(cfg.get("top_templates", 8))
    idxT = np.argsort(sims_T)[::-1][: max(1, min(topT, T.shape[0]))]
    s_maxT = float(np.max(sims_T[idxT]))
    t_alpha_use = _l2n((alpha[:, None] * T).sum(axis=0, keepdims=True))[0] if alpha.size else t_alpha
    s_tens = float(_cos(q, t_alpha_use))
    sims_C = Cproto @ q
    topP = int(cfg.get("top_prototypes", min(6, Cproto.shape[0])))
    idxP = np.argsort(sims_C)[::-1][: max(1, min(topP, Cproto.shape[0]))]
    s_pcos = float(np.max(sims_C[idxP]))
    diffs = Cw[idxP] - qw[None, :]
    d2 = np.sum(diffs * diffs, axis=1) / np.maximum(var_w[idxP], 1e-6)
    s_maha = float(np.exp(-0.5 * np.min(d2)))
    sims_aug = _whiten(V_aug, W) @ qw
    k = int(cfg.get("knn_k", 8))
    temp = float(cfg.get("knn_temp", 0.07))
    idxK = np.argpartition(sims_aug, -k)[-k:]
    z = (sims_aug[idxK] / max(temp, 1e-6)) - sims_aug[idxK].max()
    s_knn = float(np.log(np.exp(z).sum() + 1e-12))
    return {
        "global_cos": s_global,
        "subspace_cos": s_sub,
        "max_template": s_maxT,
        "text_ensemble": s_tens,
        "proto_cos": s_pcos,
        "maha": s_maha,
        "knn_density": s_knn,
    }


def _fuse(scores: Dict[str, float], weights: Dict[str, float]) -> float:
    def nc(x):
        return 0.5 * (x + 1.0)
    s = {
        "global_cos": nc(scores["global_cos"]),
        "subspace_cos": nc(scores["subspace_cos"]),
        "max_template": nc(scores["max_template"]),
        "text_ensemble": nc(scores["text_ensemble"]),
        "proto_cos": nc(scores["proto_cos"]),
        "maha": scores["maha"],
        "knn_density": float(np.tanh(scores["knn_density"])),
    }
    w = weights
    return float(
        w["w_global_cos"] * s["global_cos"]
        + w["w_subspace_cos"] * s["subspace_cos"]
        + w["w_max_template"] * s["max_template"]
        + w["w_text_ensemble"] * s["text_ensemble"]
        + w["w_proto_cos"] * s["proto_cos"]
        + w["w_maha"] * s["maha"]
        + w["w_knn_density"] * s["knn_density"]
    )


def _instance_scores(q: np.ndarray, C: Dict, cfg: Dict, p_attn: Optional[np.ndarray] = None) -> np.ndarray:
    V = C["V"]
    v_bar = C["v_bar"]
    W = C["whitener"]
    qw = _whiten(q[None, :], W)[0]
    Vw = _whiten(V, W)
    a1, a2, a3, a4 = cfg.get("lambda_instance", [0.45, 0.25, 0.20, 0.10])
    s1 = V @ q
    s2 = Vw @ qw
    s3 = (V @ p_attn) if p_attn is not None else 0.0
    s4 = V @ v_bar
    return a1 * s1 + a2 * s2 + (a3 * s3 if isinstance(s3, np.ndarray) else 0.0) + a4 * s4


def _closest_square(n: int) -> int:
    if n <= 0:
        return 1
    r = int(round(math.sqrt(n)))
    return max(1, r)


def _save_grid(image_paths: List[str], title: str, save_path: str) -> None:
    N2 = len(image_paths)
    N = _closest_square(N2)
    total = N * N
    paths = image_paths[:total]
    if len(paths) < total:
        paths = paths + [paths[-1]] * (total - len(paths))
    fig, axes = plt.subplots(N, N, figsize=(N * 3, N * 3))
    axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]
    for ax, p in zip(axes, paths):
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), color=(0, 0, 0))
        ax.imshow(img)
        ax.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _normalize_query(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).lower()
    out = []
    prev_dash = False
    for ch in s:
        if unicodedata.combining(ch):
            continue
        if ch.isalnum():
            out.append(ch)
            prev_dash = False
        else:
            if not prev_dash:
                out.append(" ")
            prev_dash = True
    return " ".join("".join(out).split())


def _discover_concept_dirs(root_dir: str) -> List[str]:
    req = {"concept_assets.npz", "gallery_embeddings.npz", "concept.json", "gallery_paths.json"}
    if not os.path.isdir(root_dir):
        return []
    out: List[str] = []
    for name in os.listdir(root_dir):
        p = os.path.join(root_dir, name)
        if not os.path.isdir(p):
            continue
        files = set(os.listdir(p))
        if req.issubset(files):
            out.append(p)
    return sorted(out)


def _alias_buckets(aliases: List[str]) -> Dict[str, List[str]]:
    buckets: Dict[str, List[str]] = {"primary": [], "secondary": [], "fragments": []}
    for a in aliases:
        if len(a.split()) >= 2:
            buckets["primary"].append(a)
        elif len(a) >= 5:
            buckets["secondary"].append(a)
        else:
            buckets["fragments"].append(a)
    return buckets


def _best_fuzzy_match(query: str, aliases: List[str]) -> Tuple[str, float, str]:
    q_norm = _normalize_query(query)
    alias_norm = [(a, _normalize_query(a)) for a in aliases]
    best_alias = ""
    best_score = 0.0
    best_mode = ""
    set_q = set(q_norm.split())
    for alias, norm in alias_norm:
        if not norm:
            continue
        set_a = set(norm.split())
        inter = set_q & set_a
        coverage = len(inter) / max(len(set_a), 1)
        ratio = difflib.SequenceMatcher(None, q_norm, norm).ratio()
        partial = difflib.SequenceMatcher(None, q_norm[: len(norm)], norm).ratio()
        score = max(ratio, partial)
        if coverage >= 0.75:
            score = max(score, 0.85 + 0.10 * coverage)
            mode = "token_cover"
        elif coverage >= 0.4:
            score = max(score, 0.45 + 0.4 * coverage)
            mode = "token_partial"
        else:
            mode = "seq"
        if norm in q_norm:
            score = max(score, 0.92)
            mode = "substring"
        score = min(score, 0.99)
        if score > best_score:
            best_score = score
            best_alias = alias
            best_mode = mode
    return best_alias, best_score, best_mode


def _robust_text_gate(query: str, aliases: List[str], thresholds: Dict[str, float]) -> Tuple[bool, Dict[str, Any]]:
    buckets = _alias_buckets(aliases)
    best: Dict[str, Any] = {}
    for bucket_name, names in buckets.items():
        if len(names) == 0:
            continue
        alias, score, mode = _best_fuzzy_match(query, names)
        best[bucket_name] = {"alias": alias, "score": score, "mode": mode}
    primary = best.get("primary", {"score": 0.0})
    secondary = best.get("secondary", {"score": 0.0})
    fragments = best.get("fragments", {"score": 0.0})
    thr_primary = thresholds.get("primary", 0.78)
    thr_secondary = thresholds.get("secondary", 0.82)
    thr_frag = thresholds.get("fragments", 0.88)
    gate = False
    reason = "none"
    if primary["score"] >= thr_primary:
        gate = True
        reason = f"primary:{primary['score']:.2f}"
    elif secondary["score"] >= thr_secondary and primary["score"] >= (thr_primary - 0.05):
        gate = True
        reason = f"secondary:{secondary['score']:.2f}"
    elif fragments["score"] >= thr_frag and (primary["score"] >= (thr_primary - 0.10) or secondary["score"] >= (thr_secondary - 0.05)):
        gate = True
        reason = f"fragments:{fragments['score']:.2f}"
    debug = {
        "primary": primary,
        "secondary": secondary,
        "fragments": fragments,
        "thresholds": {
            "primary": thr_primary,
            "secondary": thr_secondary,
            "fragments": thr_frag,
        },
        "reason": reason,
    }
    return gate, debug


def _ensure_alias_cache(
    C: Dict,
    model,
    processor,
    device: Optional[str],
) -> Dict[str, np.ndarray]:
    cache_key = "_alias_cache"
    cache = C.get(cache_key)
    if cache is not None:
        return cache
    aliases = [a.strip() for a in (C.get("aliases") or []) if a and a.strip()]
    dim = int(C["v_bar"].shape[0])
    cache = {
        "aliases": aliases,
        "embeddings": np.zeros((0, dim), dtype=np.float32),
    }
    C[cache_key] = cache
    return cache


def run_strict_rerank_mux(
    concept_dirs: List[str],
    model_name: str,
    device: Optional[str],
    query_text: Optional[str],
    query_image: Optional[str],
    query_images_dir: str,
    topk: int = 20,
    base_topk: int = 200,
    cap_injected: int = 12,
    eta_boost: float = 0.25,
    allow_image_gate: bool = False,
    image_gate_threshold: float = 0.80,
    gate_thresholds: Optional[Dict[str, float]] = None,
) -> Tuple[List[str], List[str], str, Optional[str], int]:
    model, processor, _ = encoder_utils.load_model_and_processor(model_name, device=device)
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".JPEG")
    base_paths = [
        os.path.join(query_images_dir, p)
        for p in os.listdir(query_images_dir)
        if os.path.splitext(p)[1].lower() in exts and os.path.isfile(os.path.join(query_images_dir, p))
    ]
    base_paths = sorted(base_paths)
    imgs = [Image.open(p).convert("RGB") for p in base_paths]
    with torch.no_grad():
        X = encoder_utils.encode_images(model, processor, imgs, device=device, normalize=True).cpu().numpy()
    q, kind, txt = _encode_query(model, processor, device, query_text, query_image)
    q = _l2n(q[None, :])[0]
    s_base = X @ q
    baseK = min(base_topk, len(base_paths))
    base_idx = np.argsort(s_base)[::-1][:baseK]
    base_list = [(int(i), float(s_base[i])) for i in base_idx]
    baseline_top = [base_paths[i] for i, _ in base_list[:topk]]
    print(f"[MUX] query kind={kind} text={query_text if kind=='text' else None}")
    thr_cfg = gate_thresholds or {
        "primary": 0.78,
        "secondary": 0.82,
        "fragments": 0.88,
        "min_s": 0.30,
    }
    candidates: List[Tuple[float, Dict]] = []
    for cd in concept_dirs:
        try:
            C = _load_concept(cd)
        except Exception:
            continue
        weights = C["meta"]["weights"]
        cfg = C["meta"]["inference"]
        gate = False
        S = 0.0
        sc = _compute_scores(q, C, cfg)
        S = _fuse(sc, weights)
        if kind == "text" and txt is not None:
            aliases = [a.strip() for a in (C.get("aliases") or []) if a and a.strip()]
            gate, debug = _robust_text_gate(txt, aliases, thr_cfg)
            if S < thr_cfg.get("min_s", 0.0):
                gate = False
                debug["reason"] = f"low_s:{S:.3f}"
            debug["S"] = S
            debug["min_s"] = thr_cfg.get("min_s", 0.0)
            debug["concept"] = C.get("concept_name")
            print(f"[MUX] text gate detail: {debug}")
        elif kind == "image" and allow_image_gate:
            gate = (S >= float(image_gate_threshold))
            print(f"[MUX] concept='{C.get('concept_name')}' | S={S:.3f} thr_img={image_gate_threshold:.2f} | gate={gate}")
        else:
            print(f"[MUX] concept='{C.get('concept_name')}' | S={S:.3f} | gate={gate}")
        if gate:
            candidates.append((float(S), C))
    if not candidates:
        print("[MUX] No concept gated ON. Using baseline.")
        return baseline_top, baseline_top, kind, None, 0
    candidates.sort(key=lambda t: t[0], reverse=True)
    C = candidates[0][1]
    print(f"[MUX] selected concept='{C.get('concept_name')}'")
    weights = C["meta"]["weights"]
    cfg = C["meta"]["inference"]
    qw = _whiten(q[None, :], C["whitener"])[0]
    Vw_aug = _whiten(C["V_aug"], C["whitener"])
    p_attn_w = _attention_over_support(qw, Vw_aug, k=int(cfg.get("knn_k", 8)), temp=float(cfg.get("knn_temp", 0.07)))
    sims_aug = Vw_aug @ p_attn_w
    j = int(np.argmax(sims_aug))
    p_attn = _l2n(C["V_aug"][j][None, :])[0]
    q_ref, _ = _ridge_bary(q, C["C"], lmbda=float(cfg.get("refine_ridge_lambda", 0.05)), nonneg=True)
    s_concept = _instance_scores(q_ref, C, cfg, p_attn=p_attn)
    idx_concept = np.argsort(s_concept)[::-1]
    base_path_set = set(base_paths[i] for i, _ in base_list)
    concept_items = [(C["paths"][i], float(s_concept[i])) for i in idx_concept]
    cs = np.array([s for _, s in concept_items])
    cmin, cmax = float(cs.min()), float(cs.max())
    def bonus_val(s: float) -> float:
        if cmax <= cmin:
            return 0.0
        return (s - cmin) / (cmax - cmin)
    boosted = []
    for i, sb in base_list:
        p = base_paths[i]
        b = 0.0
        for pp, sc in concept_items[:256]:
            if pp == p:
                b = bonus_val(sc)
                break
        boosted.append((i, sb + float(eta_boost) * b))
    base_list = boosted
    injected_n = 0
    cap = int(cap_injected)
    if cap > 0:
        path_to_vec = {C["paths"][i]: C["V"][i] for i in range(len(C["paths"]))}
        extra: List[Tuple[str, float]] = []
        for p, sc in concept_items[: 5 * cap]:
            if p in base_path_set:
                continue
            v = path_to_vec[p]
            extra.append((p, float(_cos(v, q)) + 0.15 * bonus_val(sc)))
        extra_sorted = sorted(extra, key=lambda t: t[1], reverse=True)[:cap]
        injected_n = len(extra_sorted)
        combined = [(base_paths[i], s) for i, s in base_list]
        combined.extend(extra_sorted)
        combined_sorted = sorted(combined, key=lambda t: t[1], reverse=True)[:topk]
        reranked = [p for p, _ in combined_sorted]
    else:
        final_sorted = sorted(base_list, key=lambda t: t[1], reverse=True)[:topk]
        reranked = [base_paths[i] for i, _ in final_sorted]
    return baseline_top, reranked, kind, C.get("concept_name"), injected_n
def run_safe_rerank_dir(
    concept_dir: str,
    model_name: str,
    device: Optional[str],
    query_text: Optional[str],
    query_image: Optional[str],
    query_images_dir: str,
    topk: int = 20,
    base_topk: int = 200,
    cap_injected_no_mention: int = 4,
    cap_injected_with_mention: int = 20,
    eta_soft: float = 0.20,
    eta_hard: float = 0.50,
) -> Tuple[List[str], List[str], str, float, bool, int]:
    model, processor, _ = encoder_utils.load_model_and_processor(model_name, device=device)
    C = _load_concept(concept_dir)
    weights = C["meta"]["weights"]
    cfg = C["meta"]["inference"]
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".JPEG")
    base_paths = [
        os.path.join(query_images_dir, p)
        for p in os.listdir(query_images_dir)
        if os.path.splitext(p)[1].lower() in exts and os.path.isfile(os.path.join(query_images_dir, p))
    ]
    base_paths = sorted(base_paths)
    imgs = [Image.open(p).convert("RGB") for p in base_paths]
    with torch.no_grad():
        X = encoder_utils.encode_images(model, processor, imgs, device=device, normalize=True).cpu().numpy()
    q, kind, txt = _encode_query(model, processor, device, query_text, query_image)
    q = _l2n(q[None, :])[0]
    s_base = X @ q
    baseK = min(base_topk, len(base_paths))
    base_idx = np.argsort(s_base)[::-1][:baseK]
    base_list = [(int(i), float(s_base[i])) for i in base_idx]
    scores = _compute_scores(q, C, cfg)
    S = _fuse(scores, weights)
    concept_name = C["concept_name"].lower()
    mention = (kind == "text" and txt is not None and concept_name in txt.lower())
    thr_soft = float(cfg.get("gate_threshold", 0.27))
    thr_hard_text = float(cfg.get("gate_threshold_text", 0.55))
    thr_hard_image = float(cfg.get("gate_threshold_image", 0.60))
    hard = (mention and S >= thr_soft) or ((kind == "text") and (S >= thr_hard_text)) or ((kind == "image") and (S >= thr_hard_image))
    soft = (S >= thr_soft)
    baseline_top = [base_paths[i] for i, _ in base_list[:topk]]
    if not soft:
        return baseline_top, baseline_top, kind, float(S), bool(mention), 0
    qw = _whiten(q[None, :], C["whitener"])[0]
    Vw_aug = _whiten(C["V_aug"], C["whitener"])
    p_attn_w = _attention_over_support(qw, Vw_aug, k=int(cfg.get("knn_k", 8)), temp=float(cfg.get("knn_temp", 0.07)))
    sims_aug = Vw_aug @ p_attn_w
    j = int(np.argmax(sims_aug))
    p_attn = _l2n(C["V_aug"][j][None, :])[0]
    q_ref, _ = _ridge_bary(q, C["C"], lmbda=float(cfg.get("refine_ridge_lambda", 0.05)), nonneg=True)
    s_concept = _instance_scores(q_ref, C, cfg, p_attn=p_attn)
    idx_concept = np.argsort(s_concept)[::-1]
    base_path_set = set(base_paths[i] for i, _ in base_list)
    concept_items = [(C["paths"][i], float(s_concept[i])) for i in idx_concept]
    concept_in_base = {p for p, _ in concept_items} & base_path_set
    concept_not_in_base = [(p, s) for p, s in concept_items if p not in base_path_set]
    eta = float(eta_hard if hard else eta_soft)
    cap = int(cap_injected_with_mention if mention else cap_injected_no_mention)
    if concept_in_base:
        cs = np.array([s for _, s in concept_items])
        cmin, cmax = float(cs.min()), float(cs.max())
        def bonus_from_score(s: float) -> float:
            if cmax <= cmin:
                return 0.0
            return (s - cmin) / (cmax - cmin)
        bonus_map = {p: bonus_from_score(s) for p, s in concept_items}
        boosted = []
        for i, sb in base_list:
            p = base_paths[i]
            b = bonus_map.get(p, 0.0)
            boosted.append((i, sb + eta * b))
        base_list = boosted
    injected_n = 0
    if cap > 0 and len(concept_not_in_base) > 0:
        path_to_vec = {C["paths"][i]: C["V"][i] for i in range(len(C["paths"]))}
        cs = np.array([sc for _, sc in concept_items])
        cmin, cmax = float(cs.min()), float(cs.max())
        extra = []
        for p, s in concept_not_in_base[: 5 * cap]:
            v = path_to_vec[p]
            sb = float(_cos(v, q))
            b = 0.0 if cmax <= cmin else (s - cmin) / (cmax - cmin)
            extra.append((p, sb + eta * b))
        extra_sorted = sorted(extra, key=lambda t: t[1], reverse=True)[:cap]
        injected_n = len(extra_sorted)
        combined = [(base_paths[i], s) for i, s in base_list]
        combined.extend(extra_sorted)
        combined_sorted = sorted(combined, key=lambda t: t[1], reverse=True)[:topk]
        reranked = [p for p, _ in combined_sorted]
        return baseline_top, reranked, kind, float(S), bool(mention), int(injected_n)
    final_sorted = sorted(base_list, key=lambda t: t[1], reverse=True)[:topk]
    reranked = [base_paths[i] for i, _ in final_sorted]
    return baseline_top, reranked, kind, float(S), bool(mention), int(injected_n)


def main():
    concepts_root = os.path.join("concepts")
    concept_dirs = _discover_concept_dirs(concepts_root)
    model_name = "openai/clip-vit-base-patch32"
    device = None
    query_text = "a photo of a labubu doll with gray hair"
    query_image = None
    query_images_dir = r"F:\CLIPInfiniteConcepts\gallery"
    topk = 16
    base_topk = 200
    cap_injected = 12
    eta_boost = 0.25
    allow_image_gate = False
    image_gate_threshold = 0.80
    gate_thresholds = {
        "primary": 0.78,
        "secondary": 0.84,
        "fragments": 0.90,
        "min_s": 0.25,
    }
    out_dir_injected = os.path.join("outputs_labubu_doll", "injected")
    out_dir_baseline = os.path.join("outputs_labubu_doll", "baseline")
    os.makedirs(out_dir_injected, exist_ok=True)
    os.makedirs(out_dir_baseline, exist_ok=True)
    baseline, reranked, kind, concept_name, injected_n = run_strict_rerank_mux(
        concept_dirs=concept_dirs,
        model_name=model_name,
        device=device,
        query_text=query_text,
        query_image=query_image,
        query_images_dir=query_images_dir,
        topk=topk,
        base_topk=base_topk,
        cap_injected=cap_injected,
        eta_boost=eta_boost,
        allow_image_gate=allow_image_gate,
        image_gate_threshold=image_gate_threshold,
        gate_thresholds=gate_thresholds,
    )
    N = _closest_square(topk)
    t_base = f"BASE top-{N*N} | kind={kind}"
    mode = "STRICT gate ON" if concept_name else "gate OFF"
    cname = concept_name or "-"
    t_rerank = f"MUX RERANK top-{N*N} | kind={kind} | concept={cname} | {mode} | injected={injected_n}"
    _save_grid(baseline[: N * N], t_base, os.path.join(out_dir_baseline, f"text_top_{N*N}.png"))
    _save_grid(reranked[: N * N], t_rerank, os.path.join(out_dir_injected, f"text_top_{N*N}.png"))


if __name__ == "__main__":
    main()
