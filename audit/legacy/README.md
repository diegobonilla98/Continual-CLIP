# 🧠 Continual-CLIP  
### Geometry-based continual learning and few-shot concept injection for frozen multimodal encoders

![Demo Screenshot](screenshot.png)

---

## 🌍 Overview

**Continual-CLIP** extends CLIP-like models into **continually learnable multimodal systems**.  
It allows new visual concepts to be added in seconds—directly in latent space—using only a handful of images, without touching the model’s weights.

> Continual-CLIP works with **any vision–language encoder** such as  
> **OpenAI CLIP**, **SigLIP**, **EVA-CLIP**, **BLIP2-CLIP**, etc.  
> Just plug in the encoder name; the pipeline is entirely model-agnostic.

---

## 🚀 Highlights

- 🧩 **Few-shot Concept Injection** – Teach new ideas from 5–20 images  
- 🔒 **Frozen Encoder** – No gradient steps, no catastrophic forgetting  
- ⚖️ **Non-destructive Retrieval** – Original CLIP accuracy preserved  
- 🌐 **Model-Agnostic** – Works with `openai/clip-vit-base-patch32`, `google/siglip-so400m`, and others  
- ⚙️ **Fully Analytic** – PCA, whitening, and k-means, nothing learned by SGD  
- 🧠 **Modular Concept Bank** – Store unlimited manifolds, composable at inference  
- 🖥️ **Interactive App** – Streamlit GUI for real-time visualization  

---

## 🧩 Core Idea

Instead of updating model parameters, Continual-CLIP adds **new manifolds** to the embedding space that act as *injective concept memories*.  
Each concept is defined by geometric primitives:

$$
\mathcal{C} = \{ \bar{v}, U_r, C, C^w, \Sigma^w, W, T, \alpha \}
$$

where:
- $ \bar{v} $ — mean visual embedding  
- $ U_r $ — low-rank subspace basis  
- $ C $ — prototype centers (spherical k-means)  
- $ C^w, \Sigma^w $ — whitened prototypes and local variances  
- $ W = (\mu, V_r, \Lambda^{-1/2}) $ — whitening transform  
- $ T, \alpha $ — text template embeddings and weights  

---

## 🧠 Mathematical Formulation

### 1️⃣ Concept Encoding

Given a set of normalized image embeddings $ v_i \in \mathbb{R}^d $:

$$
\bar{v} = \frac{1}{N} \sum_{i=1}^{N} v_i,
\qquad
U_r = \text{PCA}_r(V)
$$

The whitening transform is estimated on the augmented set $ V_{\text{aug}} $:

$$
W(x) = (x - \mu)V_r \Lambda^{-\frac{1}{2}} V_r^\top
$$

Prototypes are obtained via **spherical \(k\)-means** on $V_{\text{aug}}$:

$$
C = \text{sKMeans}(V_{\text{aug}}, K)
$$

and each cluster has isotropic variance in whitened space:

$$
\sigma_k^2 = 
\mathbb{E}_{v_i \in \mathcal{C}_k}
\left[
  \| W(v_i) - W(c_k) \|_2^2
\right]
$$

---

### 2️⃣ Textual Ensemble

Given text templates $ \{t_j\}_{j=1}^{M} $, we define softmax weights:

$$
\alpha_j =
\frac{
  \exp \left( \frac{1}{T} \, \overline{\cos}(t_j, V) \right)
}{
  \sum_{m=1}^{M}
  \exp \left( \frac{1}{T} \, \overline{\cos}(t_m, V) \right)
}
$$

and the weighted textual embedding:

$$
t_\alpha = 
\frac{
  \sum_j \alpha_j t_j
}{
  \| \sum_j \alpha_j t_j \|_2
}
$$

---

### 3️⃣ Concept Activation Score

For a query embedding \( q \), Continual-CLIP computes several similarity channels:

$$
s_{\text{global}} = \cos(q, \bar{v})
$$

$$
s_{\text{subspace}} = \cos(q, U_r U_r^\top q)
$$

$$
s_{\text{template}} = \cos(q, t_\alpha)
$$

$$
s_{\text{proto}} = \max_k \cos(q, c_k)
$$

$$
s_{\text{maha}} =
\exp\!\left(
  -\frac{1}{2}
  \min_k
  \frac{\| W(q) - W(c_k) \|_2^2}{\sigma_k^2}
\right)
$$

$$
s_{\text{knn}} =
\log
\!\left(
  \sum_{i \in \text{KNN}(q)}
  \exp\!
  \left(
    \frac{\cos(W(v_i), W(q))}{\tau}
  \right)
\right)
$$

The final activation score is a **weighted fusion**:

$$
S(\mathcal{C}, q)
=
\sum_j
w_j \, \phi_j(s_j),
\quad
\phi_j(x) = 0.5(x+1)
$$

A concept gate is opened when:

$$
S(\mathcal{C}, q) \geq \theta
\quad \text{and} \quad
\text{fuzzy\_match}(q, \text{aliases}) = \text{True}
$$

---

### 4️⃣ Retrieval Fusion

Base CLIP similarity:

$$
s_{\text{base}}(i) = q^\top v_i
$$

Concept-aware correction:

$$
s_{\text{final}}(i)
=
s_{\text{base}}(i)
+
\eta \, b_i,
\qquad
b_i =
\text{norm}\!
\left(
  \text{instance\_score}(v_i, \mathcal{C})
\right)
$$

Injected concept instances (not in the gallery) are added if their  
scores exceed the lowest baseline rank, ensuring **non-destructive continual retrieval**.

---


## 🧮 Retrieval Flow Diagram

```mermaid
graph TD
A[Text or Image Query] --> B[Encode Query Vector q]
B --> C[Compute CLIP Base Similarities]
B --> D[Compute Concept Activations S(C,q)]
D -->|Active Concepts| E[Rerank + Inject Results]
C --> E
E --> F[Display Top-K Results]
````

---

## 🧩 Concept Injection Pipeline

```mermaid
graph LR
A[Dataset (5–20 images)] --> B[Image Encoder]
B --> C[Augmentations + Encoding]
C --> D[PCA Subspace]
C --> E[Spherical K-Means]
C --> F[Whitening Estimation]
D --> G[Concept Manifold]
E --> G
F --> G
G --> H[Save concept_assets.npz + JSON]
```

---

## ⚙️ Installation

```bash
git clone https://github.com/yourusername/continual-clip.git
cd continual-clip
pip install -r requirements.txt
```

### Requirements

```
torch
transformers
numpy
pillow
matplotlib
streamlit
```

---

## 🔧 Usage

### 1️⃣ Cache a Gallery

```bash
python cache_gallery.py
```

Stores embeddings at
`F:\CLIPInfiniteConcepts\gallery_cache/`.

---

### 2️⃣ Inject a Concept

```bash
python concept_injector.py
```

or programmatically:

```python
from concept_injector import ingest_concept

ingest_concept(
    dataset_dir="datasets/labubu_doll",
    concept_name="labubu doll",
    model_name="google/siglip-so400m-patch14-384",  # Works too!
    out_root="concepts"
)
```

---

### 3️⃣ Run the App

```bash
streamlit run app_streamlit.py
```

Search using text or image queries and watch concept gates trigger dynamically.

---

## 📊 Example Comparison

| Query         | CLIP Baseline | Continual-CLIP         |
| :------------ | :------------ | :--------------------- |
| “labubu doll” | Random toys   | All Labubu variations  |
| “gray labubu” | Gray plushes  | All gray Labubu dolls  |
| “hot dog”     | Hot dogs      | (no concept triggered) |

---

## 🔬 Technical Highlights

* Deterministic multi-view augmentation
* Analytic whitening for few-shot geometry
* Prototype manifold clustering
* Softmax-weighted template ensembles
* Ridge barycenter refinement of query
* Gating with fuzzy alias matching
* Concept-aware reranking and optional injection

---

## 🧠 Research Motivation

Continual-CLIP shows that **geometry alone can simulate continual learning**:

> *A multimodal encoder can grow its vocabulary indefinitely if new visual experiences are represented as self-contained manifolds in embedding space.*

This paradigm is **gradient-free, modular, and compositional**—ideal for retrieval systems, robotics, and creative AI applications.

---

## 📚 Example `concept.json`

```json
{
  "concept_name": "labubu doll",
  "embedding_dim": 512,
  "model_name": "openai/clip-vit-base-patch32",
  "weights": {
    "w_global_cos": 0.18,
    "w_subspace_cos": 0.12,
    "w_max_template": 0.12,
    "w_text_ensemble": 0.18,
    "w_proto_cos": 0.12,
    "w_maha": 0.14,
    "w_knn_density": 0.14
  },
  "inference": {
    "knn_k": 8,
    "knn_temp": 0.07,
    "lambda_instance": [0.45,0.25,0.20,0.10],
    "refine_ridge_lambda": 0.05
  }
}
```

---

## 🧮 Conceptual Summary

> Continual-CLIP is a **non-parametric continual learning system**.
> New concepts are stored as orthogonal manifolds in embedding space,
> activated by fuzzy gates, and merged via analytic reranking —
> achieving *infinite visual memory* without retraining.

---

## 🧑‍💻 Author

**Diego Bonilla Salvador**
Independent Researcher · AI/ML Engineer
[IDAL – Universitat de València](https://www.uv.es/idal)
[LinkedIn](https://www.linkedin.com/in/diegobonillasalvador/) | [GitHub](https://github.com/diegobonilla)

---

## 🧾 License

MIT License © 2025 Diego Bonilla Salvador

---

## 🌟 Citation

```
@misc{bonilla2025continualclip,
  title  = {Continual-CLIP: Geometry-based Continual Learning for Frozen Multimodal Encoders},
  author = {Bonilla Salvador, Diego},
  year   = {2025},
  url    = {https://github.com/diegobonilla/continual-clip}
}
```

README done automatically with LLMs (manually reviewed by a human).
