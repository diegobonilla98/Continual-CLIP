# What three demonstrations can teach about a moving world

**A learner can infer which direction counts as the same movement in a new reference frame.** On natural arm rotations, two demonstrations from one arm left two meanings indistinguishable. One labeled movement with the other arm usually switched the learner to the intended meaning. Frozen CLIP then classified an entirely withheld arm–rotation combination on new people with 91.4% accuracy for a world-relative rule and 95.0% for a limb-relative rule. Raw event pixels supported both rules perfectly. The contribution is an identifiable teaching contrast and a composable memory of change. The evidence for a specifically pretrained advantage is substantially weaker. [Gesture results](gesture_results.json) · [Teaching intervention](audit_results.json)

## What is acquired

Consider an unfamiliar binary predicate of a path. Two interpretations may agree on every observed path yet give opposite answers when the same motion is reflected. With no example that distinguishes them, the worst-case error on that disagreement set is at least one half under an equal prior. A rich representation can make both meanings available. It cannot determine which meaning a teacher intends.

Our learner observes a trajectory of spatial activity. In each frame it measures displacement from a blank reference for event data, or from the video's per-token temporal median for ordinary RGB. The resulting activity map defines expectations of 14 spatial basis functions, including horizontal and vertical position. For coordinates i and j, the path sweeps signed area Aᵢⱼ, given by half the sum of (xᵢ−x₀ᵢ)Δxⱼ − (xⱼ−x₀ⱼ)Δxᵢ. Reversing time negates this statistic. Subdividing straight path segments preserves it. Displacements and signed areas encode different evidence. A closed rotation can have negligible displacement and substantial area.

For each labeled recording we compute the 91 areas in the observed view and a horizontally reflected view. Candidate readouts take either their sum or their difference, normalize, and multiply by the teaching sign. Enrollment chooses the parity whose signed directions agree most strongly across demonstrations and stores their normalized mean. Scoring a new observation then requires the selected parity and one dot product. The search has two candidates, no gradients and no iterative fit. It assumes a meaningful reflection and a time-directed phenomenon. It receives neither body-part names nor an orientation label. [Operator](readout.py) · [Original protocol](PROTOCOL.md)

A second mechanism integrates local observations as increments of an auxiliary path. Its first tensor level sums evidence. At level two, concatenating blocks a and b adds the cross term a₁⊗b₁ to their within-block second levels. The third level also propagates a₂⊗b₁ and a₁⊗b₂. Thus a few stored atomic programs can predict the readout for a new order without retaining the original sequence. The gesture experiment uses a path through spatial coordinates. The circuit experiment integrates local measurements as increments. Both constructions use ordered integrals, with different observation assumptions. [Composition algebra](algebra.py) · [Implementation of persistent memory](memory.py)

### When few examples suffice

Let Z be everything the reader can observe, including order. For balanced, equally plausible target rules that agree on all teaching Z but disagree on a query set of mass q, every enrollment algorithm has average error at least q/2 on the common query distribution. Richer encoders can remove an observational collision. They leave this teaching ambiguity intact unless the examples or prior change. Even for a fixed intended rule, the optimal classification error from Z is E[min(P(Y=1|Z), P(Y=−1|Z))]. An inaccessible cue limits any downstream algorithm that sees only Z.

There is a corresponding sufficient condition for the two-parity reader. If the intended parity yields higher signed agreement on the teaching set than its rival, enrollment selects it. If the resulting unit readout has signed margin at least m on the intended domain, any query feature perturbation smaller than m in Euclidean norm preserves its decision by Cauchy–Schwarz. This is a conditional statement: three observations alone give no distribution-free lower bound on m. The bridge intervention empirically measures identifiability, and variation across performers measures one way the margin can fail. The catalog collision experiment tests a different condition, whether the stored representation can distinguish two intended programs even with perfect teaching.

## Natural movements and the teaching intervention

The four training participants supplied 18 complete person–lighting sessions. Each episode took three examples from one session, omitted one of four arm–rotation cells, and tested on the six official test participants across 96 recordings. We crossed all four missing cells with both conventions. Each score below averages repeated episodes within participant, then weights the six people equally. The principal world-relative result ranged from 66.0% to 97.5% across people. The six-person bootstrap intervals are descriptive and conditional on the teaching set. [Source manifest](manifest.json) · [All episodes](gesture_episodes.json) · [IBM natural gesture recordings](https://research.ibm.com/publications/a-low-power-fully-event-based-gesture-recognition-system)

| Withheld physical combination | World-relative | Limb-relative |
|---|---:|---:|
| Time-averaged CLIP class centroid | 28.5% | 26.1% |
| CLIP spatial trajectory template, best cyclic alignment | 51.8% | 52.5% |
| CLIP endpoint displacement with learned reflection parity | 50.6% | 47.3% |
| CLIP signed areas, ordinary class centroids | 84.2% | 78.5% |
| **CLIP signed areas with learned parity** | **91.4%** | **95.0%** |
| Force the opposite of the selected parity | 13.4% | 12.5% |
| Pixel signed areas with learned parity | 100% | 100% |

The CLIP missing-cell intervals were 81.1–96.9% and 90.8–97.3%. The method chose odd reflection parity in 94.4% of world-relative episodes and even parity in 97.2% of limb-relative episodes. Holding the original two teaching signs fixed and changing only the bridge label flipped 92.5% of withheld predictions under the episode-weighted audit. Without the bridge, the equally weighted conflicting interpretations give exactly 50%. The stored example's score negated under reversal of the actual 96 held-out paths. A hand-coded winding direction solved one convention and scored zero on the other. Multiplying it by lateral position reversed this pattern. The sensor and the experimenter's choice of coordinate system account for much of the available structure. [Per-person scores](gesture_results.json) · [Algebra and intervention checks](audit_results.json)

Two example programs were saved and reloaded. Each has 728 weight bytes plus parity, or 1,245 bytes as an NPZ. From three binned 48-frame recordings already on local disk, two views per recording, warm registration through saving the program took 178 ms median and 184 ms p95 on an RTX 4050 Laptop GPU. This excludes converting the event archive to frames and loading CLIP. [Saved directions](enrolled.json) · [Timing scope](registration_results.json)

## Transfer on ordinary RGB videos

Across 448 independent file hashes from Something-Something V2, three videos per sign taught each within-action task. The within-family test had 58 clips. Cross-action transfer tested all 64 clips of the other action. Transfer has a useful asymmetry. Push demonstrations taught a direction that worked in pull videos, and the reverse direction of transfer also worked. Classical optical flow generalized even better. Opening, unfolding and uncovering exposed the weakness of spatial motion as a surrogate for object state. For uncovering, pooled semantic endpoint differences reached 74.1%. Performer identities are unavailable in this distribution. [Per-clip decisions](rgb_trials.json) · [All readouts](rgb_results.json) · [Optical-flow control](flow_results.json) · [Dataset paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Goyal_The_Something_Something_ICCV_2017_paper.pdf)

| Teach → test | Pooled CLIP | CLIP area and parity | Classical flow |
|---|---:|---:|---:|
| Push → push | 51.7% | 87.9% | 93.1% |
| Pull → pull | 51.7% | 70.7% | 89.7% |
| Pan → pan | 62.1% | 63.8% | 100% |
| Vertical → vertical | 55.2% | 82.8% | 84.5% |
| Open → open | 41.4% | 55.2% | 69.0% |
| Unfold → unfold | 51.7% | 53.4% | 53.4% |
| Uncover → uncover | 41.4% | 48.3% | 48.3% |
| Push → pull | 57.8% | 73.4% | 89.1% |
| Pull → push | 53.1% | 87.5% | 93.8% |

A further 192 untouched videos tested a different abstraction. Does the scene return toward its initial state after an excursion? We measured the upper quartile of the patchwise feature distance from the initial state, then compared the final distance with the peak interior distance. Three demonstrations per sign of lifting and releasing versus retaining set its polarity and threshold. The physical definition, statistic and teaching split were fixed before this follow-up. The supplied operator can detect recovery even when the intermediate timing varies. Shuffling interior frames while preserving the endpoints gave exactly the same primary measurement. [Return protocol](RETURN_PROTOCOL.md) · [Measurements, labels and scores](return_results.json)

| Test family | CLIP block 3 closure, balanced accuracy / AUROC | CLIP endpoint distance, balanced accuracy | Pixel closure, balanced accuracy / AUROC |
|---|---:|---:|---:|
| Lift and release vs retain | 70.7% / .728 | 60.3% | 60.3% / .715 |
| Tilt one end and release vs retain | 76.6% / .771 | 51.6% | 73.4% / .844 |
| Insert then withdraw a plug vs leave it inserted | 54.7% / .632 | 53.1% | 64.1% / .705 |

Returning toward the initial image measures everything visible, including the operator's hand. Generalization weakened on the action with the largest change of mechanism. The experiment supplies the recurrence hypothesis and tests its transfer. Autonomous discovery of object permanence would require evidence about which object actually returned and what changed behind occlusion.

## A physical design introduced after the frozen checkpoint

Las Vegas provides a dated test of a new physical referent. The exact CLIP tensor values used here matched a May 2021 release in the repository's earlier audit. Formula 1 revealed the Las Vegas layout in 2022 and first raced it in 2023. Miami supplies a second natural venue. A Miami layout proposal was already public in 2020. These chronology claims concern the new course and measured performances. Familiar roads, bends and racing imagery could have been seen during pretraining. [Checkpoint lineage](../prospective_checkpoint_provenance.json) · [Las Vegas layout announcement](https://www.formula1.com/en/latest/article/revealed-check-out-the-las-vegas-grand-prix-circuits-layout.1xBOUUuDJDtqX4ukNvnHcK.1xBOUUuDJDtqX4ukNvnHcK) · [Miami's earlier proposal](https://corp.formula1.com/formula-1-miami-grand-prix-announces-series-of-changes-to-track-configuration-and-race-schedule/)

One 2023 driver taught each of the three sector atoms per course. The six enrollment inputs contain only the assigned sectors. In 2024 four other drivers supplied three two-lap blocks each per track. Each query is an uninterrupted position stream from a single driver. We sampled at fixed traveled distance, centered and heading-aligned small trajectory windows, and rendered each bend as a line drawing for CLIP. The model saw local shape without absolute coordinates, clocks, speed or track maps. Published sector times supplied outer boundaries. Order specifications supplied the candidate programs. Real telemetry underlies each drawing. The comparison measures reproducibility of driven geometry across seasons and drivers. [Frozen circuit protocol](CIRCUIT_PROTOCOL.md) · [OpenF1 location and timing documentation](https://openf1.org/docs/) · [Selected laps and source hashes](circuit_manifest.json)

All 72 six-way individual sector trials were correct for both CLIP and raw geometry. For full circuits beginning at three different gates, both levels two and three distinguished ABC, BCA and CAB on every query. A first/last local cue also solved every query. A matched full template performed equally well. That shortcut motivated an additional test using the same drivers and blocks. [Initial scores](circuit_results.json) · [Prospective interior-order check](INTERIOR_PROTOCOL.md)

In the new comparison, both candidates start and finish with the very same sector. Both contain the same four constituent sectors with the same multiplicities. The measured vehicle drove ABCA. The question is whether its evidence favors that order over ACBA. Across 72 overlapping real windows from 24 driver–venue–lap blocks, CLIP's second- and third-level programs chose ABCA in all 72. Endpoint-only and order-blind readouts tied throughout. Raw-geometry signatures solved 33/36 Las Vegas windows and 36/36 Miami windows. Full ordered templates solved all 72. Thus interior order can transfer from separately taught constituents to continuous held-out observations. The reversed interior is a counterfactual alternative. The course tests have two physical layouts and four held-out drivers, and admit geometric template matching. They do not establish unsupervised discovery of useful segments or a general advantage over similarity. [Interior trial scores](interior_results.json) · [Capture queries](interior_sources.json)

## Which distinctions can accumulate

For two atoms A and B, ABBA and BAAB have the same counts and the same number of ordered A-before-B and B-before-A pairs. Their representations through degree two must therefore agree, even when the atoms have internal structure. Order-three terms can differ. In all 15 choices of two of our six natural atoms, the maximum degree-two coordinate discrepancy was at most 1.2 × 10⁻¹⁶. All 15 separated at degree three. This is a falsifiable capacity prediction from the algebra itself.

We enrolled all 1,296 four-atom programs. Tests spliced independently driven 2024 sectors, then fed each unmarked stream through the reader. These are constructed combinations of six natural constituents. The program compiler knows the requested composition. The query reader receives no symbol identities or internal boundary markers, although the splicing procedure can introduce artificial boundaries. Each of four driver banks reuses its six recordings, so thousands of words give combinatorial coverage with few independent sources. [Catalog protocol](CATALOG_PROTOCOL.md) · [Scores by driver and catalog size](catalog_results.json)

| Method | All 1,296 candidates | Same inventory | ABBA vs BAAB |
|---|---:|---:|---:|
| First level | 9.0% | 9.7% | 50.0% |
| Through level two | 95.1% | 98.5% | 50.0% |
| Through level three | 98.5% | 100% | 100% |
| Concatenated 48-sample template | 99.9% | 100% | 100% |

Compiling from three cached levels per atom permits nested composition without a recording archive. A degree-three 9-channel state has 819 float64 coordinates (6,552 bytes). The 48-sample ordered template used fewer bytes and had the best four-word accuracy. All 1,296 compiled programs were read back from SQLite and verified against their independent compositions. Median durable registration was 7.4 ms per four-atom program. Rerunning the store check against an existing library measures idempotent registration rather than first writes. [Database receipt](persistent_results.json)

We then added all 7,776 five-sector programs. All 9,072 program states survived a database reopen and matched the original or independently recomposed state. The file occupied 74,600,448 bytes, including the six atoms. In full competition the older 1,296 classes fell from 98.5% to 88.2% on the same observations. Across drivers, 10.5% of previously correct outputs lost their unique correct decision. On 256 prespecified new classes per driver the expanded catalog achieved 93.0%. The loss comes from additional responses competing for the same query. Fixed per-program state therefore gives no guarantee of fixed recognition under an expanding set of alternatives. [Growth design](GROWTH_PROTOCOL.md) · [Growth receipt](growth_results.json)

## Relationship to existing research

The Platonic Representation Hypothesis proposes convergence of representational geometry across systems. Identifiability of a teacher's target and accessibility to a cheap reader require additional assumptions. Bayesian concept learning and structure mapping explain why a prior over mechanisms and examples that distinguish them can matter more than the sheer number of demonstrations. Here the prior is explicit enough to invert experimentally by changing one teaching label. [Huh et al.](https://proceedings.mlr.press/v235/huh24a.html) · [Lake et al.](https://dspace.mit.edu/entities/publication/337c1f72-faeb-4e90-85ef-bec921982a7d) · [Gentner](https://groups.psych.northwestern.edu/gentner/papers/Gentner83.2b.pdf)

Path signatures, their concatenation product and transformation-invariant feature maps have established mathematical foundations. The contribution here is experimental: selecting between conflicting reflection laws from natural demonstrations, transferring predicted tensor products to a chronologically new course, and exposing a predicted collision under enrollment. Temporal alignment and alignment-free few-shot video methods make ordered similarity a serious alternative. Experiments on natural state transformations also motivate testing transfer across object and action families. These protocols do not provide a leaderboard comparison to models trained for video classification. [Signature primer](https://arxiv.org/abs/1603.03788) · [Group-invariant kernels](https://arxiv.org/abs/1506.02544) · [OTAM](https://openaccess.thecvf.com/content_CVPR_2020/papers/Cao_Few-Shot_Video_Classification_via_Temporal_Alignment_CVPR_2020_paper.pdf) · [Alignment-free few-shot video matching](https://openaccess.thecvf.com/content/CVPR2025/html/Lee_Temporal_Alignment-Free_Video_Matching_for_Few-shot_Action_Recognition_CVPR_2025_paper.html) · [Isola et al.](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Isola_Discovering_States_and_2015_CVPR_paper.html)

Associative memory and in-context nearest-neighbor models show how few observations can reinstate a familiar pattern. Class-incremental learning adds competition between new and old classes as a distinct endpoint. We retain direct similarity, open-catalog competition and immutable state checks for these reasons. This investigation changes neither the frozen backbone nor the retrieval product. [Modern Hopfield memory](https://arxiv.org/abs/2008.02217) · [In-context scene understanding](https://deepmind.google/research/publications/32698/) · [iCaRL](https://arxiv.org/abs/1611.07725)

## Scientific interpretation

The experimental distinction that generalized best was a relation between observations: rotation changes sign under reversal, and a single teaching contrast identifies whether reflection also changes its sign. The result requires a sensor that resolves the movement, a reader sensitive to order, and evidence separating competing coordinate conventions. For visual state recovery a usable statistic transferred between two forms of lifting, with weaker transfer to insertion. For new physical designs, order-sensitive programs can predict unobserved combinations of separately encountered parts while a stronger template can still explain the observations. General acquisition of new natural kinds without supplied transformations, landmarks, boundaries or a useful prior remains open. [Reproduction and verification](REPRODUCE.md)
