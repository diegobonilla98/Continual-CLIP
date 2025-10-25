import streamlit as st
import encoder_utils
import os
import json
import numpy as np
import torch
from PIL import Image
from typing import Dict, List, Tuple, Optional
import base64
from io import BytesIO
import concept_infer

st.set_page_config(
    page_title="CLIP Concept Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_model(model_name: str, device: Optional[str]):
    return encoder_utils.load_model_and_processor(model_name, device=device)

@st.cache_data
def load_gallery_cache(cache_dir: str):
    embeddings_path = os.path.join(cache_dir, "gallery_embeddings.npz")
    paths_path = os.path.join(cache_dir, "gallery_paths.json")
    
    if not os.path.exists(embeddings_path) or not os.path.exists(paths_path):
        return None, None, None
    
    data = np.load(embeddings_path)
    embeddings = data["embeddings"]
    
    with open(paths_path, "r", encoding="utf-8") as f:
        paths_data = json.load(f)
    
    return embeddings, paths_data["paths"], paths_data.get("model", "openai/clip-vit-base-patch32")

@st.cache_data
def load_all_concepts(concepts_root: str):
    concept_dirs = concept_infer._discover_concept_dirs(concepts_root)
    concepts = []
    for cd in concept_dirs:
        try:
            C = concept_infer._load_concept(cd)
            concepts.append({
                "dir": cd,
                "name": C.get("concept_name"),
                "aliases": C.get("aliases", []),
                "data": C
            })
        except Exception as e:
            st.warning(f"Failed to load concept from {cd}: {e}")
    return concepts

def encode_query(model, processor, device, query_text: str, query_image):
    if query_image is not None:
        img = Image.open(query_image).convert("RGB")
        q = encoder_utils.encode_images(model, processor, img, device=device, normalize=True)[0].cpu().numpy()
        return concept_infer._l2n(q[None, :])[0], "image"
    else:
        q = encoder_utils.encode_texts(model, processor, query_text, device=device, normalize=True)[0].cpu().numpy()
        return concept_infer._l2n(q[None, :])[0], "text"

def compute_concept_activations(query_vec, query_text, query_type, concepts):
    activations = []
    for concept in concepts:
        C = concept["data"]
        weights = C["meta"]["weights"]
        cfg = C["meta"]["inference"]
        
        scores = concept_infer._compute_scores(query_vec, C, cfg)
        S = concept_infer._fuse(scores, weights)
        
        gate = False
        gate_reason = "inactive"
        
        if query_type == "text" and query_text:
            thr_cfg = {
                "primary": 0.78,
                "secondary": 0.82,
                "fragments": 0.88,
                "min_s": 0.25,
            }
            aliases = [a.strip() for a in (C.get("aliases") or []) if a and a.strip()]
            gate, debug = concept_infer._robust_text_gate(query_text, aliases, thr_cfg)
            if S < thr_cfg.get("min_s", 0.0):
                gate = False
            gate_reason = debug.get("reason", "inactive")
        
        activations.append({
            "name": concept["name"],
            "score": float(S),
            "gate": gate,
            "gate_reason": gate_reason,
            "scores": scores,
            "concept": C
        })
    
    activations.sort(key=lambda x: x["score"], reverse=True)
    return activations

def rerank_with_concepts(query_vec, base_embeddings, base_paths, activated_concepts, cfg):
    s_base = base_embeddings @ query_vec
    base_topk = cfg.get("base_topk", 200)
    topk = cfg.get("topk", 20)
    
    baseK = min(base_topk, len(base_paths))
    base_idx = np.argsort(s_base)[::-1][:baseK]
    base_list = [(int(i), float(s_base[i])) for i in base_idx]
    
    if not activated_concepts:
        final_sorted = sorted(base_list, key=lambda t: t[1], reverse=True)[:topk]
        return [{"idx": i, "path": base_paths[i], "score": s, "injected": False} for i, s in final_sorted]
    
    C = activated_concepts[0]["concept"]
    concept_cfg = C["meta"]["inference"]
    
    qw = concept_infer._whiten(query_vec[None, :], C["whitener"])[0]
    Vw_aug = concept_infer._whiten(C["V_aug"], C["whitener"])
    p_attn_w = concept_infer._attention_over_support(
        qw, Vw_aug, 
        k=int(concept_cfg.get("knn_k", 8)), 
        temp=float(concept_cfg.get("knn_temp", 0.07))
    )
    sims_aug = Vw_aug @ p_attn_w
    j = int(np.argmax(sims_aug))
    p_attn = concept_infer._l2n(C["V_aug"][j][None, :])[0]
    
    q_ref, _ = concept_infer._ridge_bary(
        query_vec, C["C"], 
        lmbda=float(concept_cfg.get("refine_ridge_lambda", 0.05)), 
        nonneg=True
    )
    s_concept = concept_infer._instance_scores(q_ref, C, concept_cfg, p_attn=p_attn)
    idx_concept = np.argsort(s_concept)[::-1]
    
    base_path_set = set(base_paths[i] for i, _ in base_list)
    concept_items = [(C["paths"][i], float(s_concept[i])) for i in idx_concept]
    
    cs = np.array([s for _, s in concept_items])
    cmin, cmax = float(cs.min()), float(cs.max())
    
    def bonus_val(s: float) -> float:
        if cmax <= cmin:
            return 0.0
        return (s - cmin) / (cmax - cmin)
    
    eta_boost = cfg.get("eta_boost", 0.25)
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
    
    cap_injected = cfg.get("cap_injected", 12)
    injected_n = 0
    
    if cap_injected > 0:
        path_to_vec = {C["paths"][i]: C["V"][i] for i in range(len(C["paths"]))}
        extra = []
        for p, sc in concept_items[:5 * cap_injected]:
            if p in base_path_set:
                continue
            v = path_to_vec[p]
            extra.append((p, float(concept_infer._cos(v, query_vec)) + 0.15 * bonus_val(sc)))
        
        extra_sorted = sorted(extra, key=lambda t: t[1], reverse=True)[:cap_injected]
        injected_n = len(extra_sorted)
        
        combined = [(base_paths[i], s, False) for i, s in base_list]
        combined.extend([(p, s, True) for p, s in extra_sorted])
        combined_sorted = sorted(combined, key=lambda t: t[1], reverse=True)[:topk]
        
        return [{"idx": None, "path": p, "score": s, "injected": inj} for p, s, inj in combined_sorted]
    else:
        final_sorted = sorted(base_list, key=lambda t: t[1], reverse=True)[:topk]
        return [{"idx": i, "path": base_paths[i], "score": s, "injected": False} for i, s in final_sorted]

def image_to_base64(img_path, max_size=400):
    img = Image.open(img_path).convert("RGB")
    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buffered = BytesIO()
    img.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode()

def main():
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .concept-card {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        border-left: 4px solid;
        color: #1a1a1a;
    }
    .concept-active {
        border-color: #28a745;
        background-color: #d4edda;
        color: #155724;
    }
    .concept-inactive {
        border-color: #6c757d;
        background-color: #e9ecef;
        color: #495057;
    }
    .score-badge {
        display: inline-block;
        padding: 0.25rem 0.5rem;
        border-radius: 5px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    .image-container {
        position: relative;
        margin-bottom: 1rem;
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: transform 0.2s;
        background-color: #f5f5f5;
    }
    .image-container:hover {
        transform: scale(1.03);
        box-shadow: 0 8px 12px rgba(0,0,0,0.2);
    }
    .image-container img {
        display: block;
        width: 100%;
        height: auto;
    }
    .injected-badge {
        position: absolute;
        top: 10px;
        right: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.3rem 0.6rem;
        border-radius: 5px;
        font-size: 0.75rem;
        font-weight: 600;
        z-index: 10;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="main-header">🔍 CLIP Concept Search Engine</div>', unsafe_allow_html=True)
    
    cache_dir = r"F:\CLIPInfiniteConcepts\gallery_cache"
    concepts_root = "concepts"
    model_name = "openai/clip-vit-base-patch32"
    
    embeddings, paths, cached_model = load_gallery_cache(cache_dir)
    
    if embeddings is None:
        st.error("❌ Gallery cache not found! Please run `cache_gallery.py` first.")
        st.info("Run: `python cache_gallery.py` to cache gallery embeddings.")
        return
    
    st.success(f"✅ Loaded {len(paths)} images from cache")
    
    model, processor, _ = load_model(model_name, device=None)
    concepts = load_all_concepts(concepts_root)
    
    st.sidebar.markdown("### 🎯 Search Options")
    search_mode = st.sidebar.radio("Search Mode", ["Text Query", "Image Query"])
    
    query_text = None
    query_image = None
    
    if search_mode == "Text Query":
        query_text = st.text_input(
            "Enter your search query:",
            placeholder="e.g., a photo of a labubu doll with gray hair",
            key="query_text"
        )
    else:
        query_image = st.file_uploader("Upload an image to search:", type=["jpg", "jpeg", "png", "webp"])
    
    st.sidebar.markdown("### ⚙️ Parameters")
    topk = st.sidebar.slider("Top K Results", 4, 64, 16, 4)
    base_topk = st.sidebar.slider("Base Pool Size", 50, 500, 200, 50)
    cap_injected = st.sidebar.slider("Max Injected Images", 0, 30, 12, 2)
    eta_boost = st.sidebar.slider("Rerank Strength", 0.0, 1.0, 0.25, 0.05)
    
    cfg = {
        "topk": topk,
        "base_topk": base_topk,
        "cap_injected": cap_injected,
        "eta_boost": eta_boost
    }
    
    if (search_mode == "Text Query" and query_text) or (search_mode == "Image Query" and query_image):
        with st.spinner("🔄 Processing query..."):
            query_vec, query_type = encode_query(model, processor, None, query_text or "", query_image)
            
            activations = compute_concept_activations(
                query_vec, 
                query_text or "", 
                query_type, 
                concepts
            )
            
            activated = [a for a in activations if a["gate"]]
            
            results = rerank_with_concepts(
                query_vec,
                embeddings,
                paths,
                activated,
                cfg
            )
        
        col_main, col_sidebar = st.columns([3, 1])
        
        with col_sidebar:
            st.markdown("### 🎨 Concept Triggers")
            st.markdown(f"**Active:** {len(activated)} / {len(concepts)}")
            
            for act in activations[:10]:
                is_active = act["gate"]
                card_class = "concept-active" if is_active else "concept-inactive"
                
                status_emoji = "🟢" if is_active else "⚫"
                score_color = "#28a745" if is_active else "#6c757d"
                
                st.markdown(f"""
                <div class="concept-card {card_class}">
                    <strong>{status_emoji} {act['name']}</strong><br>
                    <span class="score-badge" style="background-color: {score_color}; color: white;">
                        Score: {act['score']:.3f}
                    </span><br>
                    <small style="color: #666;">{act['gate_reason']}</small>
                </div>
                """, unsafe_allow_html=True)
            
            if activated:
                st.markdown("### 🔍 Debug Info")
                top_concept = activated[0]
                scores = top_concept["scores"]
                
                st.json({
                    "active_concept": top_concept["name"],
                    "global_cos": f"{scores['global_cos']:.4f}",
                    "subspace_cos": f"{scores['subspace_cos']:.4f}",
                    "max_template": f"{scores['max_template']:.4f}",
                    "proto_cos": f"{scores['proto_cos']:.4f}",
                    "maha": f"{scores['maha']:.4f}",
                    "knn_density": f"{scores['knn_density']:.4f}",
                })
        
        with col_main:
            st.markdown(f"### 🖼️ Top {len(results)} Results")
            
            if activated:
                st.info(f"✨ **Active Concept:** {activated[0]['name']} (Score: {activated[0]['score']:.3f})")
            else:
                st.info("💡 No concepts triggered - showing baseline results")
            
            cols_per_row = 4
            for i in range(0, len(results), cols_per_row):
                cols = st.columns(cols_per_row)
                for j, col in enumerate(cols):
                    if i + j < len(results):
                        result = results[i + j]
                        with col:
                            try:
                                if result["injected"]:
                                    st.markdown('<div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 0.3rem; border-radius: 5px; text-align: center; font-size: 0.75rem; font-weight: 600; margin-bottom: 0.5rem;">💫 Injected</div>', unsafe_allow_html=True)
                                
                                img = Image.open(result["path"]).convert("RGB")
                                st.image(img, use_container_width=True)
                                
                                st.markdown(f"**Score:** `{result['score']:.4f}`")
                                st.markdown(f"{'🌟 **Concept**' if result['injected'] else '📊 **Base**'}")
                                
                                with st.expander("📄 Details"):
                                    st.text(os.path.basename(result["path"]))
                                    st.text(f"Similarity: {result['score']:.6f}")
                                    st.text(f"Injected: {result['injected']}")
                            except Exception as e:
                                st.error(f"Error: {str(e)[:50]}")
    else:
        st.info("👆 Enter a search query or upload an image to start searching!")
        
        st.markdown("### 📚 Available Concepts")
        concept_cols = st.columns(3)
        for idx, concept in enumerate(concepts):
            with concept_cols[idx % 3]:
                st.markdown(f"""
                <div class="concept-card concept-inactive">
                    <strong>{concept['name']}</strong><br>
                    <small>Aliases: {len(concept['aliases'])}</small>
                </div>
                """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

