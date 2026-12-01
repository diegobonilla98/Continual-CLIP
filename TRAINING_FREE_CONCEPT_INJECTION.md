# Training-free concept injection for image retrieval

## Product and scope

Frozen Concept Search adds an explicit reference memory to a frozen multimodal image catalog. A catalog operator names a subject, supplies a few independent reference photos and can provide aliases or a short coarse description. The search engine retrieves eligible catalog items from text or an uploaded photo. When a registered name appears in text, the scorer can use the concept's visual memory in addition to the contextual text embedding.

The experimentally supported capability is **reference-assisted retrieval of known instances on held-out gallery photos**. The registration operation creates a scoped external memory without changing model weights. Its usefulness depends on the referent, encoder, reference coverage and gallery. This is a working local pilot for commercial discussions. Automatic discovery of defining attributes, recognition of arbitrarily new object categories, dependable open-set activation, and production-scale service guarantees remain unproven.

## Mathematical formulation

Let the pinned vision and text encoders produce projected vectors, normalized to unit length. For a gallery image let its vector be (x), for the text query let it be (q), and for the (m) enrolled images let the normalized vectors be (v_1,ldots,v_m). The external memory can compute the normalized prototype (c=mathrm{unit}(sum_j v_j)).

| Policy | Image score |
|---|---|
| Zero-shot text | (x^	op q) using the original query |
| Prototype | (x^	op c) for the routed subject |
| Linear blend | (x^	op (q+w c)) |
| Reference kernel | (x^	op q + (w/m)sum_jexp(eta(x^	op v_j-1))) |
| Image query | (x^	op u) for normalized uploaded image vector (u) |

Blend defaults to (w=0.25) for the demo. This is an operating example, and benchmark policies can select weights on development data. The kernel defaults to (eta=5.5), consumes individual visual references and runs in bounded CPU blocks. A linear blend fuses the query before a single catalog scan. A vanishing aggregate mean falls back to text. With several distinct routed subjects, the implementation normalizes the average of their normalized centroids or averages their kernel evidence. This treats contextual text and multiple visual memories as additive evidence. Relations such as left/right, mutual exclusion and the precise binding of two objects require additional validation.

The raw scores are ranking quantities. A blend is generally not a cosine because its fused query is not renormalized, and score values are not calibrated probabilities. Tip-Adapter and compositional embedding work provide relevant precedent for reference caches and latent blending. [Tip-Adapter](https://arxiv.org/abs/2207.09519) · [Linear Spaces of Meanings](https://openaccess.thecvf.com/content/ICCV2023/papers/Trager_Linear_Spaces_of_Meanings_Compositional_Structures_in_Vision-Language_Models_ICCV_2023_paper.pdf)

## Architecture

| Component | Contract |
|---|---|
| `encoder_utils.py` | Loads pinned safetensors, disables remote code, freezes parameters, and encodes in inference mode. CLIP ViT-B/32 projects to 512 dimensions and SigLIP Base Patch16 224 to 768. Processor, weights and runtime versions form part of the compatibility signature. |
| `cache_gallery.py` | Recursively scans supported images, applies EXIF orientation, converts to RGB, embeds batches and atomically publishes an NPZ with one row per decoded-pixel image identity. |
| `concept_injector.py` | Encodes examples and appends them transactionally to the SQLite concept bank under their exact embedding-space signature. Duplicate aliases and conflicting provenance fail the transaction. Repeating enrollment with the same asset is idempotent. |
| `retrieval.py` | Resolves complete normalized alias tokens with longest match and bounded negation handling, applies eligibility and scores the snapshot. It uses exact partial selection with deterministic ties on CPU. |
| `device_index.py` | Holds the catalog as an FP32 accelerator tensor. It scores exactly and keeps deterministic tie handling. The engine requires the device index to refer to the current gallery snapshot. |
| `app_streamlit.py` and `concept_infer.py` | Serve local text and image search. Streamlit shows aliases used, the effective query, number of eligible assets and ranked previews. It checks decoded-image content before display. |

The supported model cards document the behavior and constraints of the upstream backbones. The actual pinned revisions are in the encoder module. An index or bank produced in a different embedding space must be rebuilt or re-enrolled. [CLIP model card](https://huggingface.co/openai/clip-vit-base-patch32) · [SigLIP model card](https://huggingface.co/google/siglip-base-patch16-224)

### Routing and retention

Names and aliases coordinate query intent with a registered memory. Longer exclusions can prevent a sibling name from activating a short alias. A configured description can replace the match inside the text passed to the frozen text encoder. Base mode uses the original query over the same eligible gallery. Image queries do not activate an external concept automatically.

The gallery excludes every enrolled asset and source group from discovery across all queries. The decoded RGB hash catches identical pixels regardless of filename or lossless re-encoding. Supply consistent capture-group identifiers when the same original is cropped, rephotographed or distributed in multiple versions. A distinct non-gallery support source avoids removing relevant gallery assets.

Frozen weights ensure that model parameters are unchanged. Exact aliases protect earlier rankings only when the old memory, route, encoder, eligible candidates and scorer stay fixed. New aliases, support updates, grouping errors and catalog arrivals can change rankings or availability. The bank is transactional. The application does not implement transactional publication of a new bank and gallery across serving processes.

## Experimental evidence

These are historic saved experiments, conditional on their data and policies. ILIAS evaluates public instances, not whether a foundation model has never seen the referent. The evidence files contain paired comparisons and experiment conditions.

| Evaluation | CLIP | SigLIP | Scope |
|---|---:|---:|---|
| ILIAS core text → text + one reference | 0.249 → 0.281 mAP | 0.400 → 0.489 mAP | 800 test identities, 4,715 gallery photos. Paired gains +0.032 [0.022, 0.042] and +0.089 [0.077, 0.102]. |
| ILIAS enriched one → five references | 0.257 → 0.436 | 0.463 → 0.622 | 256 test identities on a protected pool. These headline values use selected policies. At common blend weight 0.25, gains were 0.063 and 0.053. |
| ILIAS plus 100,000 real distractors | 0.082 → 0.115 | 0.240 → 0.314 | Full AP over 104,715 items with the core-selected blend. Distractors reduce quality even when references help. |
| ConCon-Chi invented-name text → routed five-shot | 0.074 → 0.159 | 0.094 → 0.295 | 901 cleaned queries. Exact support overlap was removed. Against privileged rich text the differences were −0.038/+0.006 mAP. |

[Core and enriched ILIAS](evidence/ilias_retrieval.json) · [Real distractors](evidence/ilias_real_scale.json) · [ConCon-Chi](evidence/personalized_shared_scoring.json)

- With 10, 100 and 1,000 explicit name registrations over ten orders, the fixed-pool alias replay preserved old nDCG@10. Its 1,000 final exact names resolved, and 999/1,000 contextual prompts resolved. This measures a controlled grammar. Calibrated automatic visual activation had low correct coverage and remains a research diagnostic. [Alias replay](evidence/ilias_alias_stream.json) · [Open-set evidence](evidence/ilias_open_set.json)
- When the 256-identity enriched replay moved additional catalog photos into support, only 45.8% of originally relevant photos remained eligible. Updating the prototype recovered some ranking quality and did not restore those photos. Use separate enrollment sources and report availability alongside AP. [Catalog replay](evidence/catalog_retention.json)
- With one hard wrong example in five, robust trimming had weaker and less consistent gains than with a random wrong example. Clean SigLIP performance fell by 0.025 mAP with trimming. Clean, diverse source examples and an ordinary centroid remain the recommended baseline. [Support corruption stress test](evidence/ilias_robust_support.json)

## Scale and cost

Dense FP32 storage is approximately (4Nd) bytes, before metadata and buffers. One million CLIP rows need 2.048 GB, or roughly 1.91 GiB. One million SigLIP Base rows need 3.072 GB, or 2.86 GiB. Five reference vectors need 10,240 or 15,360 bytes, respectively, before SQLite records and indexes. CPU and CUDA scan cost grows linearly with catalog size and embedding dimension. Batch inference and reference ingest are separate from steady-state query work.

| Saved workload | Measured result |
|---|---|
| 104,715 native images and 1,000 aliases, RTX 4050 Laptop GPU | Text encoder plus blend p95 15.6/15.2 ms across CLIP/SigLIP. Including local fetch and decode of eight hits, 25.5/30.4 ms. Five-shot encode and SQLite update p95 48.3/69.7 ms. |
| 1,000,000 released SigLIP Large 384 descriptors, dimension 1,024 | Text 0.397 → blend 0.473 mAP. Warm exact FP32 p95 25.7 ms, with 1.64 ms p95 incremental. FP16 top-400 and CPU FP32 rerank gave 15.9 ms p95. Both paths preserved all 48 checked ordered top-100 results. |
| 104,715-image half precision candidate experiment | Half precision GPU candidate generation with an FP32 top-200 rerank reproduced CPU top-100 order for all 1,536 held-out query/mask pairs per model in the test. The experimental HNSW result was less consistent for SigLIP. |

The million-item results use publisher-supplied descriptors and precomputed queries. Native full-stack million-image latency, network media access, cold service startup and concurrent customer traffic need load testing. The compact rerank and HNSW results are benchmark policies. The shipping demo uses exact search. Different precision and device kernels can cause score-order differences at numerical ties. [Native end-to-end](evidence/ilias_end_to_end.json) · [Million-item release](evidence/ilias_author_million.json) · [Candidate benchmark](evidence/ilias_ann.json)

## Reproduction and integration

1. Use Python 3.11 and the dependencies in `requirements.txt`. For CUDA, install the compatible PyTorch and torchvision build before the application. First execution downloads pinned checkpoints. Weights, data and caches are external to this repository.
2. Run `python demo.py` and then `python -m streamlit run app_streamlit.py`. The app selects the generated sample when the default own-data index is missing. Compare base and blend on **a photo of an Aster 42**. The sample uses deterministic renders and demonstrates mechanics. Measure relevance on your licensed photographs.
3. Run `python -m unittest discover -s tests -v` and `python -m tests.smoke`. The smoke checks registration, eligibility, text and image search, both pinned models, CUDA parity when available, and Streamlit rendering.
4. For ILIAS, install `requirements-benchmarks.txt`. Run `python -m research.cache_ilias` and then `python -m research.benchmark_ilias`. It obtains the pinned public benchmark from its publisher and regenerates the core manifest and features locally. The scale protocol specifies the distractor, compact rerank and released-descriptor experiments.
5. To integrate, maintain an inventory of immutable asset ID, source group, media location and encoder version. Build and promote gallery snapshots offline. Cache encoder and index resources for the lifetime of a worker. Load a consistent bank snapshot and route only approved aliases. Place API authentication, tenant isolation, operational telemetry and authorization around the application in the deploying service.

Organize catalog photos and the index as a portable tree. Same-volume asset paths are stored relative to the index. Existing absolute-path indexes remain compatible. The UI detects pixel changes when it reads previews. Rebuild stale indexes or use an immutable media publisher for production. The system reads approved local paths and assumes a trusted operator.

[Benchmark recipes](research/ILIAS_SCALE_PROTOCOL.md) · [ILIAS publisher dataset](https://huggingface.co/datasets/vrg-prague/ilias)

## Commercial pilot use cases

- **Product and editorial discovery.** Register a new device, product revision, garment release or distinctive event artifact and find photography across an agency's licensed media. Benchmark against predecessors, confusing variants and independent sources.
- **Visual catalog enrichment.** Surface possible matches for human indexing teams as new named references become available. Record the route and evidence version for review.
- **Brand and collection lookup.** Support name-based recall and query-by-image for specific articles of commerce, packaging or editorial subjects. Distinguish matching the physical appearance from inferring trademark status, release history or provenance.

The strongest pilot has verifiable target identities, protected gallery groups, a customer-owned test collection and documented asset-use rights. For invisible model differences, event membership or chronologically similar scenes, use trusted metadata where available. Hardware, generalization, multilingual routing, duplicate grouping, privacy, accessibility and model/media licensing require review in a real deployment.

The independent scientific line tracks the failed compositional alternatives and the unreviewed prospective cohort. [Scientific record on the research branch](https://github.com/diegobonilla98/Continual-CLIP/blob/research/latent-concept-acquisition/SCIENTIFIC_MEMORY.md)
