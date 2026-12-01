# Learning visual distinctions for newly released products

**Decision on 1 December 2026.** A frozen encoder can supply a transferable product distinction under some teaching conditions. On fresh photographs of the BYD BD11, a SigLIP rule inferred from five labels generalized across vehicles and survived grayscale, vehicle cropping and a matched-geometry control. The effect failed to generalize across 25 staged identities or to CLIP on the fresh reserve. The strongest broad result remains exemplar retrieval. The stronger hypothesis that a learner can reliably identify defining properties from a handful of labels remains unresolved.

The preceding experiments separated successful rule induction on constructed scenes from ambiguous anatomical interpretation on individual bird photographs. This round moved to products introduced after the frozen checkpoints, including phones, vehicles and consumer devices. It asked whether the labels can identify information that transfers across units, views and backgrounds. The checkpoints' dates make direct exposure to the finished products less likely. The actual pretraining corpus, prototype exposure and identity of every photographed physical unit remain unverified. [Prior experiments](../partition_rules/FINDINGS.md) · [Checkpoint chronology](../prospective_checkpoint_provenance.json)

## What was implemented

The primary comparison covered 25 staged test identities, three development identities, 324 photo files and 530 test enrollment folds in 15 connected capture blocks. Each fold used four positive support groups and one sibling contrast. The remaining target and matched sibling photographs were grouped by capture and filtered for exact source reuse. The five-positive centroid used the same five-label budget. We used the staged organizer identity labels, which are exploratory. Some images lack independently judged evidence of exact model. This evaluation used no ratings from the prospective reviewer study. [Protocol](PROTOCOL.md) · [Media and allocation](manifest.json)

- **Vocabulary induction.** Encode 60 generic pairs such as sloped versus straight profile or narrow versus wide silhouette. Discover three directions with positive evidence in at least three of four target photos relative to the sibling. Score the average and the weakest of the selected properties. Repeat on the same global image features under 16 Gram-matched rotations and test regional readout from a single frozen pass.
- **Visual part consensus.** Derive nine overlapping regional vectors from the frozen patch grid. Select three regions, each from a different target photo, by cross-photo recurrence relative to the sibling. Compare those features with a same-budget random region draw and all regions.
- **Measured invariance.** Estimate a three-dimensional nuisance span solely from photometric interventions on the enrollment images. Project support and gallery vectors orthogonally to the span. Compare random spans and simple averaging across augmentations. On separate exploratory development photos with existing manual masks, repeat the intervention for scene removal and score images showing only exterior pixels.

The vocabulary approach follows prior evidence that language directions can expose interpretable features. LaBo generates class-specific language candidates and learns a bottleneck classifier. PatchSAE learns a sparse dictionary of frozen image patches. In this experiment a common human-authored vocabulary and direct patch correspondences serve as two fixed priors, and all concept inference uses finite scoring and selection with no gradient updates. The natural reserve also tests the cost of making a classifier's hypothesized constituents explicit. [LaBo](https://openaccess.thecvf.com/content/CVPR2023/html/Yang_Language_in_a_Bottle_Language_Model_Guided_Concept_Bottlenecks_for_CVPR_2023_paper.html) · [PatchSAE](https://arxiv.org/abs/2412.05276) · [Enrollment code](score.py)

## The broad real-world comparison

The endpoint is identity-macro pairwise accuracy against the held-out documented siblings. Chance is 50%. The 95% intervals resample connected wave blocks. The folds within a concept share photographs and consequently do not supply 530 independent observations.

| Method | CLIP | SigLIP |
|---|---:|---:|
| Plain five-positive centroid | **70.6%** | **74.7%** |
| Four-positive centroid | 68.1% | 74.1% |
| Four-positive minus one sibling direction | 58.7% | 70.6% |
| Privileged detailed description | 62.6% | 65.0% |
| Three inferred properties, mean | 49.6% | 59.8% |
| Three inferred properties, weakest | 51.7% | 64.7% |
| Same weakest-property rule on rotated geometry | 55.4% | 60.0% |
| Automatically selected recurring visual parts | 56.3% | 65.8% |
| All visual parts | 56.3% | 66.9% |

Five-positive intervals were 60.5–80.1% and 65.9–83.3%. The SigLIP weakest-property rule underperformed signed pooling by 5.9 points [−12.5, −0.6]. Its matched rotation contrast was +4.7 points [−1.1, +9.5]. Recurring patches failed to improve on all patches. In nine identities with target and sibling images from the same session, five-positive centroids gave 88.9% and 100.0%. The weakest-property method gave 57.3% and 73.3%. The same-session observation is from eight blocks and uses organizer labels. It does not show that visible geometry was the only predictor. [Primary results](results.json) · [Identically scored null controls](matched_null_results.json)

**Selection was unstable.** Changing the single sibling used in teaching produced mean Jaccard overlap of only 0.086 for CLIP and 0.097 for SigLIP between the signed properties selected across positive subsets. Among the 120 signed directions, an oracle choosing with the answer key reached nearly 100% on both language directions and random rotations. That oracle mostly measures latitude to select a direction from a tiny gallery. Enrollment-consistent directions had medians near chance. Requiring that the evidence also survive grayscale gave 53.8% and 63.3%. These results rule out using the high oracle scores as evidence that the underlying concept had been discovered. [Selection diagnostic](selection_results.json) · [Oracle null](matched_null_results.json)

**An extra sibling did not rescue abstraction.** On 21 identities where the same gallery could be withheld under both teaching allocations, we traded a fourth positive photo for a second sibling while keeping the five-label budget. The weakest-property rule moved by +2.8 points [0.4, 6.1] for CLIP and −3.4 [−8.0, −0.1] for SigLIP. Both were substantially below the five-positive centroid on this subset. This isolates an enrollment trade-off and provides no cross-backbone improvement. [Paired contrast budget](contrast_budget_results.json)

**Removing nuisance directions had little effect on originals.** The photometric projection changed CLIP centroid accuracy from 68.1% to 69.0% and SigLIP from 74.1% to 74.2%. On grayscale galleries it changed 58.7% to 59.5% and 65.8% to 67.2%. The independent development intervention showed a specific shortcut. On the exploratory Hyundai Ioniq 9 photos, the CLIP centroid ranked 51.8% of original pairs, 22.0% with foreground only and 66.2% with the foreground replaced by gray. The background-estimated projection raised the foreground number to 56.3% and also raised background-only to 70.8%. An increase after masking is insufficient to identify what the new representation uses. [Intervention design](INTERVENTIONS.md) · [Per-product and staged results](intervention_results.json)

## Fresh photographs of the BYD BD11

We acquired six fresh photographs with separately identified vehicles and source dates, three of the production design announced in May 2024 and three similar double-deckers. One BYD and one Enviro400EV are from the same photographer's 11 October 2026 outing around Oxford Street. Each source and its license are recorded. The other views vary in background, livery, angle and operator. The evaluation uses all nine target–sibling pairs and all eligible teaching allocations from the previously staged bus wave. The reserve was screened and fixed before inference. It was added after the multi-product results and tests one product selected for photo availability. [BYD announcement](https://www.bydeurope.com/article/464) · [Reserve protocol](BUS_RESERVE.md) · [Vehicle and source receipt](bus_sources.json)

| Accuracy on the fresh bus pairs | CLIP, full | SigLIP, full | CLIP, grayscale crop | SigLIP, grayscale crop |
|---|---:|---:|---:|---:|
| Five-positive centroid | 66.7% | 33.3% | 44.4% | 44.4% |
| Detailed text | 100.0% | 66.7% | 44.4% | 55.6% |
| Four positives minus one sibling | 69.5% | 67.9% | 51.1% | 62.9% |
| Four positives and one sibling, weakest property | 26.7% | **72.4%** | 46.0% | **81.6%** |
| Rotated weakest-property rules, 95th percentile | 70.8% | 71.4% | 68.0% | 68.0% |

For SigLIP, the score fell to 38.7% when the rectangular vehicle region was neutralized. The most frequently selected text directions described a sloped profile and a horizontal stripe. On the same-outing pair the grayscale crop rule scored 85.7% across teaching allocations. The signed pooled contrast scored the same, and the two-sibling signed contrast scored 99.0%. The full-photo weakest-property rule scored only 40.0% on that pair. The crop helped the rule under this stress test. The results are consistent with reusable product-local information. Cropping also changes scale and can keep route text, livery, windows and other cues. The current controls do not establish that the specific named properties are causal. The nine pairs and repeated draws reuse six photos, so a population-level confidence interval would overstate what was learned. [Fresh reserve results](bus_reserve_results.json) · [Specificity and exterior controls](bus_specificity_results.json)

## Interference, forgetting and cost

The replay added 28 concepts across a release-ordered stream and nine random orders, using one fixed enrollment per concept. The first-available product date defines the order, rather than the date on which the last example became available. All 28 canonical names resolved. Using invented aliases, the protected catalog of 148 images had zero changes to older rankings across all ten orders on either backbone. In this design a resolved query keeps its own score vector and shares no changing candidate eligibility. Forty-eight legacy bird-species rankings remained numerically identical on 1,536 cached bird images with the legacy query path. Five ordinary routing probes produced zero accidental routes. These checks cover isolation under explicit routing and execution of a fixed old scoring path.

When enrollment retired all groups it used, including labeled sibling groups, the unprotected catalog lost seven of 64 originally relevant query–image judgments. The order-dependent replay observed three older-AP regression events across ten orders on each backbone. Competing raw cosine scores changed 97 and 30 older-image winners across 7,698 correlated decisions and displaced 51 and 18 previously correct winners. The uncalibrated three-property thresholds accepted all 1,536 bird images under at least one product rule. This is a failure of unscoped activation. Exact-alias isolation alone gives no account of automatic routing, eligibility or identity competition.

On a 100,000-row tiled catalog, exact three-direction scoring added median 24.4 ms for CLIP and 33.5 ms for SigLIP on one CPU thread relative to one dot product. The p95 paired cost was about 41 ms on both. This measures score calculation, including combining the properties, and excludes the index, query parsing and live traffic. The pooled method reuses existing image descriptors. Retaining nine FP32 regional vectors would cost 18 KiB or 27 KiB of extra storage per image on these backbones. The current results offer no evidence for adopting that cost fleet-wide. [Replay, open-set stress and timing](retention_results.json)

## Scientific consequence

The tested methods reveal a gap between **a relation available to a frozen representation under a chosen readout** and **a reliable way to discover the defining readout from a few labeled examples**. The first is supported by controlled rule induction and a product-local SigLIP result on a fresh six-photo gallery. The second failed the multi-product, cross-backbone controls. Which negatives are shown materially changes the inferred description. General concept learning will need evidence that distinguishes rival explanations at enrollment and transfers between capture settings. Tests of such a claim need observable opposite-property controls of the same model family and fresh physical units, with the predicted effects fixed before scoring.

## Reproduction

Use the requested python311 environment, local pinned Hugging Face weights and the source paths recorded in the manifests. Rebuild in a separate project copy with empty outputs to preserve the original timing and results. The scoring modules can reuse cached pooled and patch descriptors. A cached replay reproduced every field in the parsed primary report. JSON key order can vary between processes, which can trip the writer's raw-text overwrite guard. The foreground study depends on the earlier repository mask artifact. Bus acquisition uses pinned full-resolution or 1280-pixel Wikimedia URLs and validates bytes during replay. [Cached replay verification](replay_verification.json)

```powershell
$ProjectPython = 'C:\Users\diego\anaconda3\envs\python311\python.exe'
$env:HF_HOME = 'D:\hf'
& $ProjectPython -m research.emerging_concepts.cache
& $ProjectPython -m research.emerging_concepts.score
& $ProjectPython -m research.emerging_concepts.intervene
& $ProjectPython -m research.emerging_concepts.selection_diagnostic
& $ProjectPython -m research.emerging_concepts.contrast_budget
& $ProjectPython -m research.emerging_concepts.matched_null
& $ProjectPython -m research.emerging_concepts.retention
& $ProjectPython -m research.emerging_concepts.bus_sources
& $ProjectPython -m research.emerging_concepts.bus_reserve
& $ProjectPython -m research.emerging_concepts.bus_specificity
```

The existing 54 repository tests passed. The study is a research prototype. Production retention, audit of the backbone training sets and independent annotation of the staged product cohort remain open.
