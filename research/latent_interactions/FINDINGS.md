# What the first latent interaction experiments establish

The research branch treats a hypothesis as a relationship between frozen vectors. It no longer requires finding a name for each constituent. The test asks whether four or five labels can identify a useful relationship that survives natural-photo holdout and controlled recombination. We tested signed bilinear interactions, a shared-axis restriction, ordered patch moments in new products, and a representation-stage comparison.

The Platonic Representation Hypothesis proposes convergence toward shared statistical structure. It leaves open whether the structures needed to define a particular new concept are observable or identifiable from a handful of labels. Bilinear pooling has a long history in fine-grained recognition. The experimental question here concerns closed-form enrollment and transfer under matched rearrangements of identical constituents. No backbone updates, adapters or gradient optimization are used. [Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) · [Bilinear CNNs](https://arxiv.org/abs/1504.07889)

## What makes the operator test different

Two fixed frozen crop embeddings contribute (s(a,b)=a^	op Wb). Four binary-labeled examples estimate (W) as a signed centered cross moment, using no property text. Its effective rank is at most four. The implementation scores directly with the products of the two channels' matches to the support factors, rather than forming a full (d\times d) matrix. The shared-axis variant estimates the leading signed eigenpair of the symmetric form in the span of eight observed support vectors.

On matched recombinations, an additive score (f(a)+g(b)) always gives zero for (s(a_0,b_0)+s(a_1,b_1)-s(a_0,b_1)-s(a_1,b_0)). For the bilinear score the same contrast equals ((a_0-a_1)^	op W(b_0-b_1)). A nonlinear scorer can pass by using an interaction between constituents. The contrast is computed on all four combinations of independently encoded regions. It excludes any generator, montage pixels or known text descriptions.

The task is deliberately scoped. Bird annotations supply two part locations and an informative four-cell sampling scheme. The target rule depends on matching crown and breast colors, and file labels are drawn from the existing CUB photo cohorts. This provides a natural-image control and a strong mechanism test. It is not a discovery test for emergent animal species or automatic part localization. [Frozen protocol](PROTOCOL.md)

## Natural photo and matched recombination tests

There are 64 four-example support draws, each from four species absent from the evaluation gallery. The fresh official-split reversal contains 866 photos of 112 species, with 53 species showing both binary outcomes. Exact photos are disjoint, and the previous use of both cohorts in related experiments limits the independence of design selection. Only 14 fresh photos belong to the rare white-crown and black-breast cell. Point AUROCs average across enrollment draws, and the within-species intervals bootstrap species with both outcomes.

| Readout | Equal-cell AUROC, CLIP | Equal-cell AUROC, SigLIP | Matched recombination, CLIP / SigLIP |
|---|---:|---:|---:|
| Whole-image signed centroid | 0.589 | 0.646 | — |
| Same-crop additive contrast | 0.547 | 0.565 | 50.0% / 50.0% |
| Projected-latent bilinear | 0.521 | 0.534 | 50.6% / 55.2% |
| Projected-latent shared axis | 0.510 | 0.528 | 51.0% / 53.7% |
| Shared axis, average of 16 orthogonal nulls | 0.515 | 0.525 | — |
| Bilinear with untrained low-resolution RGB pixels | 0.647 | 0.647 | 73.0% / 73.0% |
| Centered crop brightness product | **0.687** | **0.687** | **75.0% / 75.0%** |

The within-species AUROC of the projected operator was 0.500/0.507, compared with 0.613 [0.542, 0.680] for the brightness product. Brightness is an investigator-specified comparator informed by the known annotation task. It shows that the localized evidence supports a simple relation. The pooled pretrained features and four-example operator did not make that evidence easier to read. Strict four-way ordering was lower than the double-contrast result, including for brightness. The partial advantage of an orderless crop cosine on recombinations did not translate into a gain on natural pairs. [Bird results and grouped intervals](bird_results.json)

## Emerging designs and the independent bus reserve

For 25 staged products, closed-form enrollment contrasts centered spatial cross moments of neighboring tiles against one recorded sibling. No hand-labelled parts enter the method. Four target supports and one sibling are held apart from gallery sources. The resulting 530 repeated folds form 15 connected capture blocks. The score is a linear rule in interaction features, so it remains an exemplar-based memory in a nonlinear representation unless the counterfactual tests support the proposed interaction.

| Matched target–sibling accuracy | CLIP | SigLIP |
|---|---:|---:|
| Five-photo whole-image centroid | **70.6%** | **74.7%** |
| Whole-image four-positive minus sibling | 58.7% | 70.6% |
| Signed adjacent cross moments | 55.2% | 57.8% |
| Same cross moments after within-image tile reshuffling | 49.2% | 48.0% |
| Additive local contrast on identical 32-dimensional sketch | 54.6% | 62.9% |

Against the global prototype, signed cross moments lost 15.4 [−24.9, −4.4] and 16.9 [−29.5, −2.0] percentage points. Against the scrambled negative control, the differences were +5.9 [−3.1, +16.2] and +9.8 [−0.8, +24.7]. SigLIP's grayscale score was 60.1%, but with the center covered it still ranked 58.0% of pairs correctly. Center occlusion does not guarantee removal of the product. The result is consistent with the residual operator retaining contextual and layout information. It does not show which features define the identity.

On the six independent BYD BD11 reserve photos, the signed interaction scored 38.7% and 48.3% on full images. The five-photo pooled control gave 66.7% and 33.3%, respectively. On the grayscale vehicle crop the interaction scored 42.5% and 43.2%, against 44.4% on both pooled encoders. SigLIP's shuffled-layout score there was 52.7%. The one same-outing pair did not consistently favor the operator. Small, repeated-photo comparisons cannot establish population superiority. [Staged results](product_results.json) · [Independent bus reserve](reserve_results.json)

## Retention and compute

Each prototype relation has independent state. Across ten orders of 25 explicit registrations, all 3,000 older-query comparisons retained their exact rankings on the protected 131-item catalog. Uncalibrated visual competition displaced 73 of 1,151 previously correct CLIP decisions and 40 of 1,853 SigLIP decisions. These repeated decisions are conditional on the old registered concepts, shared photos and enrollment orders. An exact alias gate and mutually protected fixed eligibility explain the retention result. The replay does not establish open-set or live-catalog guarantees.

Two 32-by-32 ordered moments add 8,192 bytes per indexed item if stored explicitly. On a 100,000-row tiled CPU benchmark the medians were 46.9/49.6 ms for the operator and 16.0/22.8 ms for ordinary projected image vectors. This covers one dense dot-product scan, with one CPU thread and no image encoding. The alternative did not meet the accuracy or cost case for shipping. The commercial branch remains separate. [Cost and interference](product_results.json)

## Which frozen features carry the signal?

The same operator, photographs, labels and test quartets were applied to mean patch tokens at the vision input, middle transformer block and last block, and to the final projected crop vectors. Each of the following triples gives equal-cell natural AUROC, within-species natural AUROC, and matched double-contrast accuracy.

- CLIP input 0.557 / 0.529 / 56.9%, middle 0.542 / 0.518 / 52.3%, last 0.506 / 0.496 / 49.3%, projected 0.521 / 0.500 / 50.6%.
- SigLIP input 0.587 / 0.542 / 63.3%, middle 0.574 / 0.529 / 60.6%, last 0.543 / 0.522 / 58.3%, projected 0.534 / 0.507 / 55.2%.

The paired input-to-projected improvements in within-species AUROC were +0.029 [0.003, 0.055] and +0.035 [−0.003, 0.073]. These descriptive 95% intervals are grouped by species, without correction for the layer comparisons. Last-block mean pooling and final projection use different readouts. Stage comparisons therefore locate an accessibility loss for this scorer, without isolating which individual transformation caused it. Earlier frozen representations recovered some of the relation on both encoders. Both still trailed the raw-pixel and brightness checks on natural AUROC and matched recombination. [Layer check](LAYER_CHECK.md) · [Layer results](layer_results.json)

## What this rules out

The controlled assay verified that a closed-form latent relation can represent an XOR-style interaction and that the observed local photos contain usable evidence for it. Moving the readout earlier in the backbone helped on this assay. The same mechanism failed to identify defining interactions reliably, even with curated part locations in the bird study and a matched sibling at enrollment in the product study. Its performance and cost rule out the tested cross-moment family as a practical replacement for pooled retrieval on these cohorts.

There are two distinct requirements for a stronger hypothesis. The model must expose a feature whose effect survives changes in nuisance conditions, and the teaching set must discriminate that effect from alternatives. For example, with four labeled pairs the space of matrices that fit the observed indices can have many dimensions. Perturbing any candidate matrix by a direction orthogonal to the support outer products leaves every enrollment score identical. The closed form chooses a particular solution in their span, so excellent fitting by itself offers no evidence that the chosen relation will generalize. A prior or a contrast that supplies discriminating information can change the identification problem. These experiments place a bound on this readout and teaching regime. They leave the usefulness of other latent spaces, interaction priors and ways to obtain informative contrasts open. No experiment here establishes acquisition of a genuinely new natural concept.

## Reproduce the experiments

Use Python 3.11 from the repository root. Install `requirements.txt` and `sentencepiece==0.2.0`. Download the pinned public checkpoints using `encoder_utils.load_model_and_processor` with its ordinary online default once. The experimental entry points use the local cache. The encoder records the pinned space and the hashes of both bird manifests. On the CUDA host, three-view embedding of 2,118 bird photos took 52/59 seconds for CLIP/SigLIP, including image I/O. Encoding two-view hidden-state features took 39/62 seconds. These times exclude model loading and subsequent repeated-fold scoring. [CLIP encoding receipt](bird_clip_encoding.json) · [SigLIP encoding receipt](bird_siglip_encoding.json) · [Caltech CUB photographs](https://www.vision.caltech.edu/datasets/cub_200_2011/)

Set `FCS_DATA_ROOT` to the folder containing `CUB_200_2011/images`. Both CUB manifests bind each image to its source checksum. For the product studies, the exact original caches are identified by [CLIP's receipt](../emerging_concepts/clip_receipt.json) and [SigLIP's receipt](../emerging_concepts/siglip_receipt.json). Put `clip_features.npz` and `siglip_features.npz` under `.artifacts/product_features/`. To regenerate the caches from authorized staged media, use [the source protocol and acquisition manifest](../emerging_concepts/FINDINGS.md), and run `python -m research.emerging_concepts.cache` in a scratch copy. Move the regenerated NPZ files into the cache directory in that copy, using their newly generated matching receipts. Input order and content are specified in the published manifest. Byte equality across hardware and libraries is an additional check when required for exact archival replay. For the bus run, use the [six-source manifest](../emerging_concepts/bus_sources.json) and [acquisition script](../emerging_concepts/bus_sources.py), with access to the recorded byte versions. Keep machine-specific paths and regenerated results in the scratch copy. Staged media and descriptor archives are excluded from Git.

```text
python -m research.latent_interactions.encode
python -m research.latent_interactions.birds
python -m research.latent_interactions.products
python -m research.latent_interactions.reserve
python -m research.latent_interactions.layers
python -m research.latent_interactions.audit_run
```

The audit checks the exact additive null and bilinear solution on known XOR data, teaching/gallery separation for all 64 draws, and the encoded bird features against their receipts. It records SHA-256 digests for the four result files. Snapshot their tracked versions before rerunning, because the modules write fixed report names and timing fields vary. [Audit and result digests](audit_results.json)
