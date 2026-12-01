---
title: "What can a frozen model learn from a few examples?"
subtitle: "Identifiability, operator selection and interference in continual concept acquisition"
geometry: margin=0.84in
fontsize: 11pt
documentclass: article
papersize: letter
numbersections: true
colorlinks: true
linkcolor: teal
urlcolor: teal
header-includes:
  - \setlength{\parskip}{3.5pt plus 1pt minus 1pt}
  - \setlength{\textfloatsep}{12pt plus 4pt minus 3pt}
  - \setlength{\intextsep}{10pt plus 2pt minus 2pt}
---

# Abstract {.unnumbered}

Frozen foundation models may contain structures that can be reused to acquire new concepts. We separate whether observations expose a distinction, whether the teaching sample identifies it, and whether an inexpensive reader applies it in new contexts. A prospective factorial study crosses pretrained, random and handcrafted visual representations with common readers on source-disjoint object and texture episodes. Swapping the representation used to choose among readers while keeping their scoring features fixed isolates a contribution to mechanism selection. A separate intervention asks which additional label can resolve a known ambiguity. Earlier image and motion studies provide complementary controls for false attribution, similarity matching and continual interference. At four labeled pairs per sign, pretrained selection improved accuracy by 4.1 to 5.7 percentage points over a handcrafted selector with scoring features held fixed. The results support a conditional account in which frozen features make teaching evidence more accessible within a supplied family. Discovering that family autonomously and preserving recognition under open competition remain distinct problems.

# Introduction

A person can learn a distinction before knowing its name, transfer it to an unfamiliar object, and combine it with other distinctions they already use. A frozen model could approximate this behavior if observations expose reusable relations and a few teaching examples identify how to use them. The Platonic Representation Hypothesis proposes convergence toward shared statistical structure across models and modalities [1]. That premise motivates acquisition without changing the backbone. It leaves open which hypotheses are available to a reader and which interpretation a teacher intends.

Three common tests confound these issues. Assigning a fresh identifier to an exemplar can improve retrieval through resemblance alone. Recombining named attributes can pass because the experimenter supplied the right attributes. Retaining a stored program can coexist with declining accuracy when new alternatives compete for the same query. Our experiments distinguish these cases with held-out sources and subcategories, task-conditioned weighting, matched inventories, conventional signal-processing controls and persisted catalog competition.

The paper makes three contributions. First, it formalizes teaching ambiguity separately from feature accessibility and varies the information supplied at enrollment. Second, it measures the role of pretrained features in both scoring and selecting operators under a crossed experimental design. Third, it connects the results to prior experiments on separately captured product designs, natural motion and the stability of thousands of registered compositions.

# Identifiability and access

Let $X$ be an observation, $Z=\phi(X)$ the features available to enrollment, and $h$ the intended predicate. The program stores state $s=A((Z_i,y_i)_{i=1}^{n})$ and applies a query-time reader $f_s(Z)$. We distinguish access to a cue, identification of the intended hypothesis, generalization of the induced program, and retention under competition.

**Observational limit.** For a fixed binary task the best achievable error from $Z$ is

$$ R_Z^* = \mathbb{E}_{Z}\min\bigl\{\Pr(Y=1\mid Z),\Pr(Y=0\mid Z)\bigr\}. $$

Processing $Z$ cannot lower this error. A cached representation may preserve a relevant property yet expose it only to an expensive reader. Our empirical claim concerns access under an explicit reader family and budget.

**Teaching limit.** Suppose two equiprobable predicates produce identical labels on every teaching observation and give opposite labels on a query set of mass $q$ under a common query distribution. For any deterministic or randomized enrollment program, the average error is at least $q/2$. On each disagreement point the two conditional error probabilities sum to one. The bound also applies when all of the input is observable. A task-independent encoding can make the disagreement set easier to find. Identification still requires a distinction in the evidence or prior. With a noiseless response to a query from that set, the two-hypothesis posterior collapses. This gives a direct criterion for an informative example.

**A computable rule.** For reader $m$, let $K_m$ be its teaching Gram matrix and $G_m=(K_m+\lambda I)^{-1}$. With signed labels $y$, define

$$ \alpha_m=G_my,\qquad \widetilde{y}_{mi}=y_i-\alpha_{mi}/G_{m,ii}, \qquad
 w_m \propto \exp\left[-\sum_i \log(1+\exp(-4y_i\widetilde{y}_{mi}))\right]. $$

The score is $\sum_m w_m k_m(Z,S)^\top\alpha_m$. The coefficients are analytic per-concept memory, with no gradient steps or trained adapters. The weights compare predictions obtained by holding out one teaching pair at a time. They do not have a calibrated posterior interpretation. In the crossed experiment we replace $w_m$ with weights computed on another representation while keeping $\alpha_m$ and the scoring kernels fixed.

**Compositional capacity.** Ordered feature integration provides a second example. For a first-level displacement $a_1$ and second-level integral $a_2$, concatenating $a$ with $b$ adds the cross term $a_1\otimes b_1$. Through degree two, the words ABBA and BAAB agree because they have the same counts, internal contributions and ordered pair counts. A third-level cross term can separate them. The collision is independent of backbone capacity and survives noiseless demonstrations. A degree-$d$ dense tensor over $p$ coordinates has $p^d$ entries.

# Related work

Bayesian concept learning and structure mapping explain few-shot transfer through priors over extensions or causal programs, and through alignment of relations across domains [2–4]. Dvornik et al. select features from a pretrained multidomain bank [5]. We hold the scoring representation fixed while changing which representation selects among positional and relational operators. Meta-Dataset emphasizes heterogeneous base tasks [6]. Our episodes change the structure of the label rule while keeping a shared observation distribution across rules.

Frozen exemplar methods such as Tip-Adapter and nearest-neighbor in-context scene understanding show how pretrained similarity can support new labels efficiently [7, 8]. We retain exemplar voting and a regularized joint kernel as comparisons. Group-invariant kernels and path signatures supply tools for reflection and sequential composition [9, 10]. Temporal alignment and alignment-free few-shot video methods provide strong ordered matching alternatives [11, 12]. Incremental classification and modern associative memory distinguish storage from retrieval in the presence of competitors [13, 14].

# Prospective experiments

## Data and task construction

We use the official CIFAR-100 test set [15] and DTD's first train/test split [16]. CIFAR-100 has ten disjoint superclass pairs. Within each superclass, two fine classes provide teaching and three different fine classes provide query images. DTD has 23 disjoint pairs of texture labels and uses the release's train/test division. A byte audit found seven duplicate pairs within the DTD dotted category, including one cross-split duplicate. Before analyzing CIFAR-100 or the label-query follow-up, we retained one file per hash with test priority and reduced DTD test draws from 20 to 18 per cell. The final pixel audit also found two exact duplicate pairs in CIFAR-100, including one across the derived teaching/query split. The same query-priority deduplication was applied without changing the sample size or methods. Both original split passes remain available. The final archive contains 40 CIFAR and 92 DTD block repetitions across four repetitions per category pair.

An episode has two visual positions. Each can draw from either of two source categories. We test first-position membership, second-position membership, agreement and ordered presence. Ordered presence accepts just the cell with class one on the left and class zero on the right. We vary role orientation across repetitions and use nested teaching draws of 1, 2, 4 and 8 pairs per sign. The accuracy metric weights each sign equally, and each cell within a sign equally. The positions are provided. Class identities, names and the generating rule are hidden. The learned predicates are newly assigned over public data. Their constituent visual categories and photographs may be familiar to the frozen checkpoints.

## Representations, readers and comparisons

We use pinned CLIP ViT-B/32 [17] and SigLIP-B/16 [18] embeddings, a randomly initialized CLIP vision architecture with the same output dimension, and a handcrafted descriptor with normalized HSV histogram, low-frequency DCT, HOG and local binary patterns. Every reader receives the same positions and image pairs. Kernel entries start from normalized cosine or its exponentiated distance. The bank includes a joint RBF comparison, first only, second only, a symmetric product, an antisymmetric product and a kernel over within-pair cosine. The product kernels add or subtract the result from crossed matching. These forms encode symmetry hypotheses without labels from outside the episode.

We compare centroid difference, class-average RBF exemplar vote, nearest-exemplar vote, the ridge joint kernel, an unweighted bank, soft evidence weighting and maximum-evidence selection. All ridge models use $\lambda=.15$. An oracle chooses the best single kernel using query labels. A separate factorized reader finds a one-dimensional axis from unlabeled teaching constituents, maps each query constituent independently to a soft two-way assignment, and integrates predictions of the 14 nonconstant Boolean tables. It assumes two clusters and an explicit truth-table family.

For the label-query follow-up, two initial off-diagonal pairs leave second-position membership and negated first-position membership compatible. Their labels and slot order orient a two-centroid map. Select one additional labeled pair using predicted disagreement from each representation. We hold scoring fixed to SigLIP. Random candidate choice and an oracle that knows which pairs are diagonal provide controls. The pool excludes exact teaching instances, and the final diagnostic tests only independent diagonal pairs. The follow-up shares the source cohorts with the main experiment.

## Decision rules and uncertainty

Compute paired percentile bootstrap intervals over disjoint source-category blocks after averaging repeated draws and rule types within each block. This avoids treating thousands of coupled pairs as independent. The four-shot endpoint was written before extraction. A general advantage for support-only selection requires a gain of at least two percentage points over the fixed bank and a positive paired 95% interval in both cohorts. The same gate applies to frozen versus handcrafted selection with scoring features held fixed. The representation criterion requires both pretrained encoders to beat both controls when all use the same uniform bank, with positive intervals on both cohorts. The intervals describe variation across category blocks under these sampling conditions. They are pointwise intervals. Other shot counts, rule-specific analyses and the follow-up are diagnostic.

# Experimental results

## Pretraining improves scoring and support-only selection

At four labeled pairs per sign, both frozen models passed the representation criterion. Holding the bank unweighted, CLIP and SigLIP improved on the handcrafted descriptor by 22.5 and 22.7 percentage points on CIFAR-100, and by 20.1 and 24.0 on DTD. All four block intervals excluded zero. Gains over randomly initialized CLIP ranged from 25.4 to 29.3 points. The common-reader design holds the positional and relational priors fixed in this comparison.

Evidence weighting also passed the selection criterion in both cohorts. For CLIP the gains over uniform weighting were 3.3 points [2.2, 4.2] on CIFAR-100 and 2.6 [1.7, 3.4] on DTD. For SigLIP the gains were 4.6 [3.3, 5.7] and 3.5 [2.5, 4.4]. When scoring features and fitted readouts stayed fixed, using pretrained rather than handcrafted features for the selector improved accuracy by 4.4 [3.3, 5.7] and 4.1 [2.7, 5.5] for CLIP, and by 5.0 [3.5, 6.5] and 5.7 [3.8, 7.6] for SigLIP. Better sensory geometry thus helped infer which candidate readouts would transfer. The fixed uniform comparison matters because a weak selector can hurt an otherwise strong scoring bank.

![Paired gains at four labeled pairs per sign. The left panel holds the reader bank and weights fixed. The right changes the weights and holds the scoring representation fixed within each contrast. Bars are 95% block-bootstrap intervals.](figure_effects.pdf){width=98%}

## A factorized grammar reduces example requirements

At four pairs per sign, SigLIP exemplar voting reached 75.5% and 81.5% balanced accuracy on CIFAR-100 and DTD. The regularized joint kernel reached 78.5% and 84.3%. The support-weighted bank reached 82.8% and 86.3%. The factorized truth-table reader reached 89.0% and 93.7%. With two pairs per sign that reader reached 84.2% and 89.1%, slightly exceeding the joint kernel with eight pairs per sign on these draws. At one pair per sign its score was 65.5% and 68.2%, close to exemplar voting. These extra shot-count comparisons are descriptive.

The largest advantage of explicit factorization was on agreement. At four pairs per sign, SigLIP with truth tables reached 86.2% and 91.7%, versus 67.6% and 71.7% for the weighted bank. On first and second position membership, both methods were within 0.7 points in both cohorts. On ordered presence, truth tables reached 86.4% and 92.9%, compared with 81.5% and 82.9% from the weighted bank. This interaction matters because neither a single generic matching score nor a rule family by itself explains the results. The factorized reader succeeds when the pretrained features make a shared partition accessible and the supplied table family permits the target.

![Sample efficiency under the same SigLIP features. Each abscissa increment doubles the labeled pairs per sign. The horizontal dotted line marks chance under sign-balanced scoring.](figure_learning.pdf){width=98%}

## Selecting a disambiguating observation

Before a third label, the two supplied interpretations imply opposite diagonal predictions and agree completely on the teaching labels. SigLIP selected an informative diagonal case in every episode in both cohorts. Uniform pool choice did so 45.0% and 44.6% of the time. Holding the same SigLIP scorer fixed, the resulting diagonal accuracy was 85.9% and 94.0%, versus 65.8% and 69.7% for uniform choice. The gains over uniform choice were 20.2 [12.8, 27.4] and 24.3 [19.5, 28.9] percentage points in the paired block analysis. The true-cell oracle selected the first valid diagonal and scored 80.5% and 92.5%. A pool item's true cell certifies a difference between the two generating rules. The estimated scores can still be closer to each other on that item than on a more visually prototypical diagonal. The intervention therefore distinguishes choosing a mathematically informative cell from choosing a perceptually legible instance of that cell.

![Left, diagonal accuracy after one label with the same scoring features across selection methods. Right, the same old queries evaluated before and after new sequence programs enter the catalog. Thin lines denote the four held-out driver banks.](figure_intervention.pdf){width=98%}

# Evidence across earlier studies

Earlier experiments test what happens when the same conditions are weakened or the concept refers to a newly realized physical entity. They used distinct endpoints and sampling units. We report each on its original scale, with no pooled effect estimate.

| Task | Result | Attribution control |
|:---|:---|:---|
| New rule on photo boards | Held-out CIFAR categories, 88.3/91.7% with independent interior readout | Same inventory across labels. The study supplied axes, grammar and informative examples. |
| Natural bird color relation | Early-feature within-species AUROC .529/.542 | Brightness reached .613. An incorrect-anatomy prompt also matched or exceeded an apparent natural-photo assignment gain. |
| Staged exact-model products | Five-positive centroids gave 70.6/74.7% sibling discrimination across 25 designs | Sparse property and cross-moment readers underperformed. These are organizer-scored probes. |
| Open-ended visual induction | Generated descriptions gave 53.7/50.8% on 17 post-checkpoint exact-model designs | Same-cohort centroids gave 77.4/81.5%. A controller cue became usable when its position was supplied. |
| Natural arm rotation | Three labels yielded 91.4/95.0% for two conventions in six held-out people | Raw pixels gave 100% on both. Reversing the bridge label flipped 92.5% of withheld predictions. |
| Continuous racing telemetry | Compiled interior order won 72/72 endpoint-matched comparisons | Ordered templates also won 72/72. Boundaries and candidate sequences were supplied. |

: Mechanistic controls from earlier investigations. Paired values refer to CLIP and SigLIP except for the two gesture conventions.

The [scientific record](https://github.com/diegobonilla98/Continual-CLIP/blob/research/latent-concept-acquisition/SCIENTIFIC_MEMORY.md) links each original result and receipt.

Frozen visual support improved benchmark instance retrieval, including galleries with real distractors. Explicit disjoint routing preserved past rankings on a protected gallery. Automatic activation in larger open catalogs failed its proposed coverage gate. Chronologically new products created an additional challenge: framing, logos, background and finish could dominate judgments about physical identity. The independently judged 25-design prospective retrieval cohort remains unscored. The 25 organizer-scored experiments in Table 1 are a separate analysis.

Natural motion supplies a counterexample to a universal pretrained-feature advantage. An arm movement's signed area can survive drastic appearance variation even in raw event images [20]. The Las Vegas course was publicly revealed after the underlying CLIP checkpoint. The order tests used published timing and position streams [21, 22]. Optical flow outperformed the frozen area reader in horizontal push/pull transfer on Something-Something V2 [19]. A state-return statistic taught on lifting generalized to tilting at 76.6% balanced accuracy and reached 54.7% on plug insertion. Order-sensitive dynamics require distinguishing geometrical movement, object state and intended action.

# Continual acquisition and computational cost

Enrollment in the current experiment computes six small analytic systems. Timing isolates the support solve, weighting and cached-kernel scoring. The median was 165 to 178 microseconds for eight labeled pairs on the archived workstation. It excludes visual encoding, kernel construction and storage I/O. Four named states per cohort were serialized into about 4.75 kB and replayed with exactly equal query scores. Their stored indices are relative to the archived episode and require its descriptors for replay.

The earlier sequence experiment gives a distinct storage and competition test. Six sector atoms generated 9,072 persisted programs with disjoint-year telemetry supplying the test constituents. All old states survived reopening. When the catalog expanded from 1,296 to 9,072 candidates, accuracy on the original words fell from 98.5% to 88.2%, and 10.5% of previously correct outputs lost their unique correct decision on average across drivers. Degree-three signatures recovered the ABBA/BAAB distinction on all 15 atom pairs. Full ordered templates achieved 99.9% for the four-atom catalog against 98.5% for signatures and occupied less memory in that comparison. These compositions reuse six natural atoms. The study distinguishes immutable memory from stable recognition under competition.

# Limitations and conclusion

The factorial result is conditional on a representation family, a supplied operator vocabulary and experimental visibility of the positions. The design has no audit of public-image exposure during pretraining and cannot assign causality to a particular part of the pretraining objective. The random comparison holds one architecture fixed at one draw. The conventional descriptor models color, edge layout, texture and low frequencies and leaves many classical alternatives untested. DTD has exact-file filtering and published partitions, with no assurance of separate photographers or web sources. CIFAR fine-class transfer measures extrapolation within known superclass definitions at low resolution. The disambiguation experiment gives the learner two correct candidate forms, and the retrospective product and timeline evidence has narrower coverage than the factorial experiment.

The defensible conclusion is conditional. Few-shot acquisition is achievable when observations preserve the distinction, a cheap reader family captures it, and some labeled evidence separates plausible meanings. Pretrained features can supply access to visual structure and improve support-only selection within a family. Other mechanisms, particularly temporal geometry, can depend primarily on the sensor and mathematical operator. Open-ended autonomous discovery and stability under unrestricted catalog expansion remain unresolved.

# Reproducibility and declarations {.unnumbered}

The release includes pre-analysis protocols, the source integrity corrections, exact episode assignments, per-episode scores, descriptor receipts, audit scripts, and vector figures generated from numerical records. Source images, telemetry and pretrained weights are obtained from their respective providers under their terms. This study used existing datasets and no new participant collection. The distributed manuscript is an author-review preprint. Authorship, affiliations, funding and competing-interest statements require author confirmation before submission.

# References {.unnumbered}

1. M. Huh, B. Cheung, T. Wang, and P. Isola. [Position: The Platonic Representation Hypothesis](https://proceedings.mlr.press/v235/huh24a.html). ICML, 2024.
2. J. B. Tenenbaum. [Bayesian Modeling of Human Concept Learning](https://papers.neurips.cc/paper_files/paper/1998/hash/d010396ca8abf6ead8cacc2c2f2f26c7-Abstract.html). NeurIPS, 1998.
3. B. M. Lake, R. Salakhutdinov, and J. B. Tenenbaum. [Human-level concept learning through probabilistic program induction](https://doi.org/10.1126/science.aab3050). Science, 2015.
4. D. Gentner. [Structure-Mapping: A Theoretical Framework for Analogy](https://doi.org/10.1207/s15516709cog0702_3). Cognitive Science, 1983.
5. N. Dvornik, C. Schmid, and J. Mairal. [Selecting Relevant Features from a Multi-domain Representation for Few-shot Classification](https://arxiv.org/abs/2003.09338). ECCV, 2020.
6. E. Triantafillou et al. [Meta-Dataset: A Dataset of Datasets for Learning to Learn from Few Examples](https://arxiv.org/abs/1903.03096). ICLR, 2020.
7. R. Zhang et al. [Tip-Adapter: Training-free Adaption of CLIP for Few-shot Classification](https://arxiv.org/abs/2207.09519). ECCV, 2022.
8. I. Balažević et al. [Towards In-context Scene Understanding](https://deepmind.google/research/publications/32698/). NeurIPS, 2023.
9. Y. Mroueh, S. Voinea, and T. Poggio. [Learning with Group Invariant Features: A Kernel Perspective](https://arxiv.org/abs/1506.02544). NeurIPS, 2015.
10. I. Chevyrev and A. Kormilitzin. [A Primer on the Signature Method in Machine Learning](https://arxiv.org/abs/1603.03788). arXiv, 2016.
11. K. Cao et al. [Few-Shot Video Classification via Temporal Alignment](https://openaccess.thecvf.com/content_CVPR_2020/html/Cao_Few-Shot_Video_Classification_via_Temporal_Alignment_CVPR_2020_paper.html). CVPR, 2020.
12. S. Lee et al. [Temporal Alignment-Free Video Matching for Few-shot Action Recognition](https://openaccess.thecvf.com/content/CVPR2025/html/Lee_Temporal_Alignment-Free_Video_Matching_for_Few-shot_Action_Recognition_CVPR_2025_paper.html). CVPR, 2025.
13. S.-A. Rebuffi et al. [iCaRL: Incremental Classifier and Representation Learning](https://arxiv.org/abs/1611.07725). CVPR, 2017.
14. H. Ramsauer et al. [Hopfield Networks is All You Need](https://arxiv.org/abs/2008.02217). ICLR, 2021.
15. A. Krizhevsky. [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf). Technical report, 2009.
16. M. Cimpoi et al. [Describing Textures in the Wild](https://openaccess.thecvf.com/content_cvpr_2014/html/Cimpoi_Describing_Textures_in_2014_CVPR_paper.html). CVPR, 2014.
17. A. Radford et al. [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). ICML, 2021.
18. X. Zhai et al. [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343). ICCV, 2023.
19. R. Goyal et al. [The Something Something Video Database for Learning and Evaluating Visual Common Sense](https://openaccess.thecvf.com/content_ICCV_2017/html/Goyal_The_Something_Something_ICCV_2017_paper.html). ICCV, 2017.
20. A. Amir et al. [A Low Power, Fully Event-Based Gesture Recognition System](https://research.ibm.com/publications/a-low-power-fully-event-based-gesture-recognition-system). CVPR, 2017.
21. Formula 1. [Revealed: Check out the Las Vegas Grand Prix circuit's layout](https://www.formula1.com/en/latest/article/revealed-check-out-the-las-vegas-grand-prix-circuits-layout.1xBOUUuDJDtqX4ukNvnHcK.1xBOUUuDJDtqX4ukNvnHcK). 2022.
22. OpenF1. [Historical timing and car position documentation](https://openf1.org/docs/).
