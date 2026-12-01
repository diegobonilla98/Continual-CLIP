import encoder_utils

import os
import json
import glob
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
from PIL import Image, ImageOps, ImageEnhance

# resampling const to avoid deprecation warnings across Pillow versions
_RESAMP = getattr(getattr(Image, "Resampling", Image), "BICUBIC", Image.BICUBIC)


# ----------------------------
# Utilities
# ----------------------------
def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, eps, None)


def _find_images_in_dir(folder: str, recursive: bool = False) -> List[str]:
    exts = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp")
    paths: List[str] = []
    if recursive:
        for ext in exts:
            paths.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
    else:
        for ext in exts:
            paths.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(list({p for p in paths if os.path.isfile(p)}))


def default_templates(name: str, category: Optional[str] = None) -> List[str]:
    cat = category or "object"
    T = [
        f"a photo of {name}",
        f"{name}, a {cat}",
        f"{name} with distinctive attributes",
        f"{name} product photo",
        f"close-up of {name}",
        f"front view of {name}",
        f"profile view of {name}",
        f"{name} on a plain background",
        f"{name} in natural lighting",
        f"{name} in a catalog photo",
        f"{name} in a lifestyle photo",
        f"a realistic high-quality photo of {name}",
        f"{name}, detailed photograph",
    ]
    # Dedup
    seen, out = set(), []
    for s in T:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ----------------------------
# Multi-view augmentations (deterministic per image path)
# ----------------------------
def _rng_from_key(key: str, salt: int) -> np.random.RandomState:
    # deterministic small RNG seeded from path + salt
    h = (hash(key) ^ (salt * 0x9E3779B97F4A7C15)) & 0xFFFFFFFF
    return np.random.RandomState(h)


def _rand_resize_crop(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    w, h = img.size
    for _ in range(5):
        scale = rng.uniform(0.6, 1.0)
        aspect = rng.uniform(3/4, 4/3)
        nh = int(h * scale)
        nw = int(min(w * scale, nh * aspect))
        if nh <= 0 or nw <= 0:
            continue
        top = rng.randint(0, max(1, h - nh + 1))
        left = rng.randint(0, max(1, w - nw + 1))
        crop = img.crop((left, top, left + nw, top + nh))
        return crop.resize((w, h), _RESAMP)
    return img  # fallback


def _color_jitter(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    if rng.rand() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.2))
    if rng.rand() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.2))
    if rng.rand() < 0.5:
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.8, 1.2))
    return img


def _augment_views(img: Image.Image, key: str, num_views: int = 6) -> List[Image.Image]:
    views = []
    for i in range(num_views):
        rng = _rng_from_key(key, salt=i + 13)
        v = img.copy()
        if rng.rand() < 0.5:
            v = ImageOps.mirror(v)
        v = _rand_resize_crop(v, rng)
        v = _color_jitter(v, rng)
        views.append(v)
    return views


# ----------------------------
# Whitening transform from small-N data
# ----------------------------
def compute_whitener(V: np.ndarray, reg_lambda: float = 1e-3) -> Dict[str, np.ndarray]:
    """
    V: (M, d) L2-normalized embeddings
    Returns whiten params: mean, Vr (d x r), inv_sqrt_eigs (r,), lambda
    """
    M, d = V.shape
    mu = V.mean(axis=0, keepdims=True)
    Xc = V - mu
    # economy SVD on centered data (rank r <= min(M-1, d))
    U_s, S, Vt = np.linalg.svd(Xc, full_matrices=False)  # Xc = U_s diag(S) Vt
    # Cov = (Xc^T Xc)/(M-1) = Vt^T diag(S^2/(M-1)) Vt
    eigvals = (S ** 2) / max(1, (M - 1))
    Vr = Vt.T  # (d x r)
    inv_sqrt = 1.0 / np.sqrt(eigvals + reg_lambda)
    return {"mu": mu.astype(np.float32), "Vr": Vr.astype(np.float32), "inv_sqrt": inv_sqrt.astype(np.float32), "lambda": float(reg_lambda)}


def whiten_apply(x: np.ndarray, whitener: Dict[str, np.ndarray]) -> np.ndarray:
    """
    x: (..., d)
    """
    mu = whitener["mu"]
    Vr = whitener["Vr"]
    inv_sqrt = whitener["inv_sqrt"]
    x0 = x - mu
    proj = x0 @ Vr  # (..., r)
    wproj = proj * inv_sqrt  # (..., r)
    recon = wproj @ Vr.T  # (..., d)
    # keep residual (orthogonal component) as-is
    resid = x0 - proj @ Vr.T
    xw = recon + resid
    return _l2_normalize(xw)


# ----------------------------
# Spherical k-means (cosine)
# ----------------------------
def _init_kmeans_plusplus(X: np.ndarray, K: int, rng: np.random.RandomState) -> np.ndarray:
    N, d = X.shape
    centers = np.zeros((K, d), dtype=np.float32)
    # pick first randomly
    i0 = rng.randint(0, N)
    centers[0] = X[i0]
    # next picks by D^2 sampling (1 - cosine)
    D = 1.0 - (X @ centers[0].T)
    D = np.clip(D, 0.0, None)
    for k in range(1, K):
        probs = D / (D.sum() + 1e-12)
        idx = rng.choice(N, p=probs)
        centers[k] = X[idx]
        # update min distance to any center
        D = np.minimum(D, 1.0 - (X @ centers[k].T))
        D = np.clip(D, 0.0, None)
    centers = _l2_normalize(centers)
    return centers


def spherical_kmeans(X: np.ndarray, K: int, iters: int = 50, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    X: (N, d) assumed L2-normalized
    Returns (centers: (K, d), assignments: (N,))
    """
    rng = np.random.RandomState(seed)
    N, d = X.shape
    K = max(2, min(K, N))
    C = _init_kmeans_plusplus(X, K, rng)
    for _ in range(iters):
        sims = X @ C.T  # (N, K)
        a = np.argmax(sims, axis=1)
        newC = np.zeros_like(C)
        for k in range(K):
            mask = (a == k)
            if not np.any(mask):
                # re-seed empty cluster
                newC[k] = X[rng.randint(0, N)]
            else:
                m = X[mask].mean(axis=0)
                newC[k] = m / (np.linalg.norm(m) + 1e-8)
        shift = np.linalg.norm(C - newC)
        C = newC
        if shift < 1e-4:
            break
    return C, a


# ----------------------------
# Weighted text on simplex (softmax ensemble)
# ----------------------------
def compute_template_weights(T_embeds: np.ndarray, V: np.ndarray, temp: float = 0.07) -> Tuple[np.ndarray, np.ndarray]:
    """
    Weigh templates by how well they align with the visual set.
    alpha_k ∝ exp( mean_i cos(t_k, v_i) / temp ), sum alpha = 1.
    Returns (alpha: (M,), t_alpha: (d,))
    """
    sims = T_embeds @ V.T  # (M, N)
    s = sims.mean(axis=1)  # (M,)
    z = (s / max(temp, 1e-6))
    z = z - z.max()
    e = np.exp(z)
    alpha = e / (e.sum() + 1e-12)
    t_alpha = _l2_normalize((alpha[:, None] * T_embeds).sum(axis=0, keepdims=True))[0]
    return alpha.astype(np.float32), t_alpha.astype(np.float32)


# ----------------------------
# Main ingest
# ----------------------------
def ingest_concept(
    dataset_dir: str,
    concept_name: Optional[str],
    model_name: str,
    out_root: str,
    category_hint: Optional[str] = None,
    device: Optional[str] = None,
    pca_rank: int = 16,
    num_views: int = 6,
    kmeans_k: Optional[int] = None,
    whiten_lambda: float = 1e-3,
    template_temp: float = 0.07,
    seed: int = 123,
) -> str:
    # concept name
    if not concept_name or concept_name.strip() == "":
        concept_name = os.path.basename(os.path.normpath(dataset_dir))
        if not concept_name:
            raise ValueError("--concept_name not provided and cannot infer from dataset_dir")

    os.makedirs(out_root, exist_ok=True)
    concept_dir = os.path.join(out_root, concept_name)
    os.makedirs(concept_dir, exist_ok=True)

    # load model
    model, processor, _ = encoder_utils.load_model_and_processor(model_name, device=device)

    # images-only folder
    img_paths = _find_images_in_dir(dataset_dir, recursive=False)
    if len(img_paths) < 5:
        # allow recursive search
        img_paths = _find_images_in_dir(dataset_dir, recursive=True)
    if len(img_paths) < 5:
        raise ValueError(f"Need at least 5 images under '{dataset_dir}'. Found {len(img_paths)}.")

    # encode originals
    imgs = [Image.open(p).convert("RGB") for p in img_paths]
    with torch.no_grad():
        V = encoder_utils.encode_images(model, processor, imgs, device=device, normalize=True).cpu().numpy()  # (N, d)

    # heavy multi-view augmented supports
    aug_paths = []
    aug_imgs = []
    for p, img in zip(img_paths, imgs):
        views = _augment_views(img, key=p, num_views=num_views)
        aug_imgs.extend(views)
        aug_paths.extend([p] * len(views))
    with torch.no_grad():
        V_aug = encoder_utils.encode_images(model, processor, aug_imgs, device=device, normalize=True).cpu().numpy()  # (N*num_views, d)

    # global stats
    v_bar = _l2_normalize(V.mean(axis=0, keepdims=True))[0]
    d = V.shape[1]
    # PCA subspace on originals
    r = int(min(pca_rank, d, max(1, min(V.shape[0] - 1, 64))))
    # Economy SVD for top-r subspace
    Xc = V - V.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    U_r = Vt[:r].T  # (d, r)
    U_r, _ = np.linalg.qr(U_r)

    # whitening (regularized) on augmented set for better geometry
    whitener = compute_whitener(V_aug, reg_lambda=whiten_lambda)

    # spherical k-means on augmented supports -> multi-prototypes
    M = V_aug.shape[0]
    if kmeans_k is None:
        k = int(np.clip(int(np.sqrt(M)), 2, min(12, M)))
    else:
        k = int(np.clip(kmeans_k, 2, min(32, M)))
    C, assign = spherical_kmeans(V_aug, K=k, iters=50, seed=seed)  # centers (k, d)

    # per-cluster isotropic variance in whitened space (for Mahalanobis-like distance)
    Vw = whiten_apply(V_aug, whitener)  # (M, d)
    Cw = whiten_apply(C, whitener)      # (k, d)
    var_w = np.zeros((k,), dtype=np.float32)
    for i in range(k):
        mask = (assign == i)
        if np.any(mask):
            diffs = Vw[mask] - Cw[i]
            var = float(np.mean(np.sum(diffs * diffs, axis=1)))  # mean squared radius
            var_w[i] = max(var, 1e-5)
        else:
            var_w[i] = 1.0

    # text prototypes: templates only (images-only dataset)
    T_prompts = default_templates(concept_name, category_hint)
    with torch.no_grad():
        T_embeds = encoder_utils.encode_texts(model, processor, T_prompts, device=device, normalize=True).cpu().numpy()  # (M_t, d)

    # weighted text ensemble on the simplex
    alpha, t_alpha = compute_template_weights(T_embeds, V, temp=template_temp)
    t_bar = _l2_normalize(np.mean(T_embeds, axis=0, keepdims=True))[0]

    # save all artifacts
    np.savez_compressed(
        os.path.join(concept_dir, "concept_assets.npz"),
        v_bar=v_bar.astype(np.float32),
        U_r=U_r.astype(np.float32),
        T_embeds=T_embeds.astype(np.float32),
        T_alpha=alpha.astype(np.float32),
        t_alpha=t_alpha.astype(np.float32),
        t_bar=t_bar.astype(np.float32),
        C=C.astype(np.float32),
        Cw=Cw.astype(np.float32),
        var_w=var_w.astype(np.float32),
        whitener_mu=whitener["mu"],
        whitener_Vr=whitener["Vr"],
        whitener_inv_sqrt=whitener["inv_sqrt"],
    )
    np.savez_compressed(
        os.path.join(concept_dir, "gallery_embeddings.npz"),
        V=V.astype(np.float32),
        V_aug=V_aug.astype(np.float32),
    )
    with open(os.path.join(concept_dir, "gallery_paths.json"), "w", encoding="utf-8") as f:
        json.dump({"paths": img_paths, "aug_paths": aug_paths}, f, ensure_ascii=False, indent=2)

    meta = {
        "concept_name": concept_name,
        "mode": "IMAGES_ONLY",
        "model_name": model_name,
        "embedding_dim": int(d),
        "pca_rank": int(r),
        "kmeans_k": int(k),
        "num_images": len(img_paths),
        "num_augmented": int(V_aug.shape[0]),
        "weights": {  # default fusion weights for inference
            "w_global_cos": 0.18,
            "w_subspace_cos": 0.12,
            "w_max_template": 0.12,
            "w_text_ensemble": 0.18,
            "w_proto_cos": 0.12,
            "w_maha": 0.14,
            "w_knn_density": 0.14
        },
        "inference": {
            "top_templates": 8,
            "top_prototypes": max(2, min(6, k)),
            "knn_k": 8,
            "knn_temp": 0.07,
            "lambda_instance": [0.45, 0.25, 0.20, 0.10],  # [cos(q,v), cos(qw,vw), cos(p_attn,v), cos(v_bar,v)]
            "refine_ridge_lambda": 0.05,
            "gate_threshold": 0.27,
            "gate_margin": 0.02
        },
        "whitening_lambda": float(whiten_lambda),
        "template_temp": float(template_temp),
    }
    with open(os.path.join(concept_dir, "concept.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # update registry
    reg_path = os.path.join(out_root, "registry.json")
    registry = {}
    if os.path.isfile(reg_path):
        try:
            registry = json.load(open(reg_path, "r", encoding="utf-8"))
        except Exception:
            registry = {}
    registry[concept_name] = {"path": concept_dir, "model_name": model_name, "version": 2}
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)

    print(f"[OK] Concept '{concept_name}' saved to: {concept_dir}")
    return concept_dir


def main():
    dataset_dir = r"F:\CLIPInfiniteConcepts\datasets\labubu doll"
    concept_name = "labubu doll"
    model_name = "openai/clip-vit-large-patch14"  # "openai/clip-vit-base-patch32"
    out_root = "concepts_diffusion"
    category_hint = None
    device = None
    pca_rank = 16
    num_views = 6
    kmeans_k = None
    whiten_lambda = 1e-3
    template_temp = 0.07
    seed = 123

    ingest_concept(
        dataset_dir=dataset_dir,
        concept_name=concept_name,
        model_name=model_name,
        out_root=out_root,
        category_hint=category_hint,
        device=device,
        pca_rank=pca_rank,
        num_views=num_views,
        kmeans_k=kmeans_k,
        whiten_lambda=whiten_lambda,
        template_temp=template_temp,
        seed=seed,
    )


if __name__ == "__main__":
    main()
