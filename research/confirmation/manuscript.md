---
title: "When does a frozen representation help choose a learning rule?"
subtitle: "A crossed study of few-example visual predicate induction"
geometry: margin=0.86in
fontsize: 11pt
documentclass: article
papersize: letter
numbersections: true
colorlinks: true
linkcolor: teal
urlcolor: teal
---

# Abstract {.unnumbered}

Frozen visual features can improve few-example prediction, but this improvement can arise at different stages. We hold fitted query readers fixed and intervene on the representation used to weight them. In two controlled datasets, the effect survives both source-grouped validation and distinct teaching constituents. Weights transferred from another task within the same rule family perform similarly. In a separate prospectively specified study on Oxford Flowers, support-conditioned SigLIP weights achieve 46.0% balanced accuracy on withheld relational combinations versus 45.7% for a development-selected interaction model. The paired gain is 0.35 percentage points, with an interval of −1.16 to 1.85. Applying a supplied compositional grammar to the same visual features raises this exploratory measure to 73.4%. On two external Bongard datasets, support weighting yields no clear aggregate gain over a validated combined kernel. The studies separate access to constituent categories, identifiability from teaching examples, and extrapolation by a particular reader family. They support a conditional account of gradient-free concept enrollment with frozen representations.

# Introduction

A learner shown a few labeled examples of a visual predicate faces at least three decisions. It must extract relevant distinctions from the observations, infer which distinction the labels specify, and apply that distinction to unfamiliar observations. A highly capable visual encoder could improve all three through the organization of its features. A change in accuracy alone cannot establish which function improved.

We isolate one step. A frozen representation supplies support evidence used to weight a fixed bank of fitted readers. The scoring representation and fitted candidate readers are held constant in the crossed intervention. The comparison therefore measures how the selection features affect prediction through the weights. This leaves open whether the mechanism depends on perceptual discrimination, alignment with rule families, or additional geometry.

The analysis begins with source-controlled replications of earlier object and texture experiments. It then changes the test from recognizing the same logical cells in new images to inferring labels for unobserved combinations. A separate grammar analysis and two external transfer studies test where the original reader bank becomes inadequate. We use full labels only for evaluator diagnostics. The frozen backbone receives no gradient updates.

# What can be identified

For an observation $X$ and accessible representation $Z=\phi(X)$, let $R_Z^*$ be the Bayes risk conditional on the intended task. Restricting the reader to a family $\mathcal{F}$ and cost budget $B$ gives $R^*_{\mathcal{F},B}(Z)=\inf_{f\in\mathcal{F}:C(f)\leq B}R(f(Z))$. The difference $R_Z^*-R_X^*$ measures representation loss. The difference $R^*_{\mathcal{F},B}(Z)-R_Z^*$ measures restricted access. These quantities are conceptual distinctions. The experiments estimate finite-task predictive performance.

Teaching adds a separate ambiguity. Suppose that conditional on the complete teaching evidence two binary hypotheses have equal posterior probability. Their labels differ on a region with mass $q$ under a common query distribution. Every prediction then incurs expected error $q/2$ on that region, since its error probabilities under the two hypotheses sum to one there. This assumes posterior equality after conditioning on the way examples are selected. Teachers can communicate through their selection even when the observed labels agree [1]. An additional observation within the disagreement region resolves the two-hypothesis case with noiseless labels. In a larger grammar one label need not suffice.

# Reader bank and experiment

For normalized observations, the reader bank covers individual slots, concatenated observations, products of pairwise similarity kernels, and pairwise affinities. For pairs a swap-symmetric kernel corresponds to the inner product of tensor sums $\phi(x_1)\otimes\phi(x_2)+\phi(x_2)\otimes\phi(x_1)$, with the appropriate normalization. The antisymmetric reader uses the difference. Their interpretation concerns the output's response to a swap. Weight assigned to a reader does not establish that it is the intended symbolic rule.

A reader $m$ fits kernel ridge coefficients $\alpha_m=(K_m+\lambda I)^{-1}y$. If $G_m=(K_m+\lambda I)^{-1}$, the leave-one-example-out prediction is $y_i-\alpha_{mi}/G_{m,ii}$. We weight candidate output scores with normalized exponentials of their negative support logistic losses, using the fixed slope 4. In the crossed experiment a different representation changes only the weights for the same fitted readers. The method is a model-averaging heuristic with gradient-free enrollment. The combined-kernel comparison instead trains one model on a weighted sum of kernels. These are distinct operations [2, 3].

## Controlled replications of the two-position experiment

The earlier CIFAR-100 and Describable Textures studies used two slots and four predicate families. CIFAR test images came from withheld fine classes. DTD validation was exact-file disjoint. The originally reported endpoint was four labeled pairs per sign, with the sampler covering all four latent cells. This establishes transfer to new image constituents under the supplied rule families. 2,112 evaluations represent 528 rule and repetition combinations across four shot counts and 33 disjoint category blocks.

The review identified shared images between some fitting and validation pairs. At the primary endpoint the counts were 35 of 160 teaching sets in CIFAR and 240 of 368 in DTD. We reproduced the original values and changed only the selector folds. Each validation pair excludes any fitting pair sharing either image. We also resampled supports with 16 distinct images, once preserving the original cell counts and once allowing incomplete coverage. The query set stayed fixed. All these comparisons are retrospective controls on the original cohorts.

Under the fresh support designs, crossed gains over handcrafted selection ranged from 3.0 to 7.2 percentage points. Uniform comparison gains ranged from 2.2 to 4.9 points. A combined-kernel ridge reader reduced the measured advantages. Swapping weights between different rule families degraded prediction sharply, while swapping weights between blocks within the same family changed little. The latter is a privileged analysis because the evaluator knows the family. A selector given true constituent bits improved on the frozen selectors. These controls localize the observed success to perceptual access and rule-family differences. They leave episode-specific adaptation unproven.

## Independent confirmation with withheld combinations

Oxford Flowers provides 102 categories and 8,185 distinct image files after exact file and decoded-pixel deduplication [4]. Random class pairing produces 15 development blocks and 36 test blocks with disjoint categories. Within a block, source files are separately assigned to support and query pools. Photographer-level independence is unknown. A task presents three images in fixed positions. Each can come from either category. Counterfactual boards reuse matched images by replacing a slot image with the alternative category's independently selected image for that slot.

The learner receives balanced support signs, without the class names, cells, rule family or withheld combinations. We reserve one positive and one negative cell and sample within sign from the remaining cells. Every teaching image within an episode is distinct. At four labeled examples per sign, the scoring set includes 1,008 relational configurations across 36 test blocks plus 144 unary controls. The relational families are pair parity, triple parity, majority, directed pair presence, exactly one, gated parity and mixed conjunction/disjunction. The last two families are withheld from development. We enumerate possible rules in the fixed evaluator grammar to determine when the support determines each withheld answer within that family.

The prospectively specified comparator maximizes development accuracy over fixed weights, combined-kernel ridge, a joint reader, support-only SVM and interaction ridge. The selected model is interaction ridge with penalty .03 and powers one through three of the joint linear kernel. The primary metric averages accuracy on the two withheld cells, one per sign. The planned target is a point gain of at least two percentage points with a paired 95% block interval above zero. Secondary intervals are pointwise.

CLIP, SigLIP, DINOv2 and a handcrafted descriptor are compared as selector representations. We also use a category oracle and two synthetic clouds whose signal separation is calibrated to match constituent nearest-centroid performance on development blocks. The clouds have spherical and anisotropic variation. The oracle and synthetic clouds use benchmark category labels. They test what information is sufficient for the selector and serve as privileged controls.

# Results

## Support-dependent weighting transfers unevenly

The SigLIP selector scored 46.0% on withheld combinations, versus 45.7% for the fixed interaction comparator. The paired improvement was 0.35 points [−1.16, 1.85]. This rules out the planned two-point gain under this setup and interval procedure. On both seen and withheld cells it reached 72.5%, compared with 71.6% for the same fixed comparator. On the two families held out from development the difference on withheld combinations was −2.9 points [−6.4, 0.5].

The constituent nearest-centroid scores were near ceiling for the pretrained representations. SigLIP reached 99.99% and the matched spherical cloud 99.92%. DINOv2, the oracle selector and synthetic geometry all yielded similar aggregate contrasts with the fixed reader. The matched ceiling metric is one property of the representation. It cannot establish equality of geometries or attribute a model learning advantage to one feature of their manifold. In particular it provides no evidence of an advantage over the synthetic selector in this confirmation.

The average obscures distinct reader failures. Pair parity gained 54.6 points [49.3, 60.0], while triple parity lost 11.6 [−15.8, −7.5]. Gated parity improved, and directed-pair presence, majority, exactly one and mixed conjunction/disjunction degraded. The median within-task rank correlation between weights and withheld-cell reader accuracy was −.085. The block mean was −.082 [−.104, −.060]. The supporting examples can favor similarity patterns useful on a subset of cells while assigning little weight to the reader that extrapolates correctly.

![Prespecified four-pair-per-sign endpoint on withheld combinations. The first row is the primary contrast. Other rows describe task-family effects with pointwise block intervals.](figure_family_effects.pdf){width=95%}

## An explicit rule grammar changes extrapolation

An exploratory diagnostic replaced the kernel bank with a fixed grammar. A PCA direction estimated from teaching constituents supplies soft probabilities for a binary partition. Given candidate rule $g$, the reader marginalizes $g$ over the three uncertain assignments and weights rules by labeled support likelihood with a 5% label-error floor. The grammar includes the evaluator's rule families and both latent category orientations. It therefore includes the two families held out from developmental tuning.

The visual grammar scored 73.4% on withheld relational cells. The handcrafted counterpart scored 56.8%. With actual constituent bits, uniform averaging of consistent rules scored 82.2%. A variant integrating over the sampling distribution of withheld cells scored 84.2%. Of 2,016 withheld sign-specific outcomes, 1,058 were determined by the visible support within the evaluator grammar. These results identify a substantial gap between the fitted bank and an appropriate supplied bias. They show how the sampling convention and admissible rules affect the ceiling. The grammar experiment supplies concept structure and was added after the independent bank result.

![Withheld-cell and all-cell scores by rule family. The visual grammar estimates its own constituent partition. The category oracle receives the true bits and averages consistent rules.](figure_grammar.pdf){width=95%}



## Transfer to single images without supplied slots

Bongard-OpenWorld tasks supply positive and negative image examples and ask for an unfamiliar image's group [5]. We use the official validation and test metadata. Only 10 of 200 validation puzzles and nine of 200 test puzzles had all 14 original images recoverable. The recovery protocol requires both official query images and at least three remaining distinct supports per sign. It admitted 107 validation and 118 test puzzles after screening exact pixel matches within puzzles and across splits. Photographer overlap, crop derivatives, and differential availability by concept remain possible.

The bank uses whole-image features, four overlapping deterministic crops, pooled crop features and joint scores. No box or slot annotation is supplied. Validation selects fixed or combined comparators. On 118 recoverable test puzzles with all available supports, SigLIP weights reached 61.0%, versus 61.9% for validated combined-kernel ridge. The difference was −0.85 points [−2.54, 0.85]. Centroid scoring reached 52.5%. At a common three supports per sign, the selector scored 57.6% and the selected combined kernel scored 57.2%, with a paired interval of −1.27 to 2.12 points. The nine complete puzzles produced equal aggregate scores for both methods. This coverage prevents a direct comparison with published full-split scores.

On the same 118 recovered puzzles and support counts, a direct frozen Qwen2-VL-2B classifier reached 55.5%. It received one query and all available labeled images, and we averaged the signed logit margin over two label assignments. Images were padded to 224 pixels per side. The numerical method used its own crop views. The direct baseline uses a different checkpoint from published Vision-Language Programs configurations. We use published full-split results as literature context.

To obtain a complete external archive we also used all 60 Bongard-RWR puzzles [12], with seven query folds per puzzle. This corpus reproduces classic visual concepts with real-world images. Both the candidate bank and the comparison policy were frozen on OpenWorld validation. SigLIP weights reached 65.1%, versus 64.4% for the frozen combined-kernel comparator. The paired gain was 0.71 points [−0.71, 2.38]. The score averages the correlated folds within each puzzle before estimating uncertainty.

| External evaluation | Puzzles | SigLIP selector | Selected combined kernel | Frozen centroid | Direct Qwen2-VL |
|:---|---:|---:|---:|---:|---:|
| OpenWorld recovery | 118 | 61.0% | 61.9% | 52.5% | 55.5% |
| OpenWorld complete | 9 | 61.1% | 61.1% | 38.9% | — |
| RWR complete | 60 | 65.1% | 64.4% | 59.3% | — |

: Balanced query accuracy on external benchmarks. OpenWorld recovery admits both original query images and three to six supports per sign. RWR reports puzzle averages over the seven folds. The full-support OpenWorld row is a subset of the recovery row.

# Discussion

The crossed experiment establishes an effect of changing representation at the selection stage. The composition study establishes a boundary for the tested mechanism. Labels that distinguish observations within the support distribution can favor a kernel with the wrong response on an omitted combination. When eligible rules are narrow enough, the same feature representation can support substantially more reliable extrapolation. Strong perceptual access and a useful hypothesis class explain different parts of the result.

The geometry literature explains why compact, well-separated representations enable few-example classification [6]. Closely related work selects features from multiple pretrained domains [7] and studies multiple-kernel learning [2]. The intervention here holds the final features and fitted readers fixed, and the negative result shows where its advantage breaks. Nothing in the controlled design tests global representational convergence across modalities [8].

Vision-Language Programs builds executable programs from structured visual descriptions [9]. ESCHER develops concept libraries with vision-language critics [10]. DreamCoder learns reusable program components and a search policy from solved tasks [11]. These methods operate at a different stage from choosing among fixed numerical readers. A test of cumulative learning requires showing that access to previously learned programs improves later acquisition under matched earlier labels and search cost.

Earlier experiments in this project establish two relevant boundaries. An exact-model visual centroid outperformed sparse and generated descriptions in organizer-scored post-checkpoint product cases. The independently reviewed product cohort remains unscored. In a separate continuous telemetry study, ordered templates matched the successful composed signature model. When the synthetic composition catalog grew from 1,296 to 9,072 programs, old recognition fell from 98.5% to 88.2% even though every stored state was preserved. These studies concern exemplar recognition and competition among stored readouts, respectively. Their complete design and scores are in the [scientific record](https://github.com/diegobonilla98/Continual-CLIP/blob/research/latent-concept-acquisition/SCIENTIFIC_MEMORY.md).

The new experiments also bound the efficiency claim. In 28 recovery episodes, enrollment through disk persistence took 423 ms median and 663 ms p95 on the archived RTX 4050 Laptop system, starting from cached source files and a loaded SigLIP model. Ridge fitting alone had median .46 ms. A persisted program used a median of 124 kB including five views of every support, fitted coefficients and weights. Scores reproduced after restoring those arrays. These timings describe one concept at a time with five views. Direct Qwen2-VL prompting used a median of 2.40 seconds per test puzzle under its own deployment path. They do not measure throughput for concurrent enrollment or large catalogs.

## Sequential reuse under a supplied grammar

A separate sequential study tests whether previously solved predicates help learn a new composed predicate. Two ancestor tasks each enroll an unknown binary gate, a third task learns a gate over these ancestors, and a fourth combines that learned descendant with one earlier predicate. All stages draw from disjoint image pools. The grouping of slots is supplied and the learner infers the operators. A shared visual partition is estimated from earlier support features. The exact reusable library merges equivalent executable states while retaining enough information to evaluate all legal descendants.

At two new labeled examples per sign, prior concept evidence raised withheld-cell accuracy from 65.6% with child-only enrollment to 86.8%, with a paired gain of 21.2 points [14.6, 28.1]. Shuffling the weights attached to the programs gave 59.4%. Recomputing the full posterior from the same previous examples reproduced the 86.8% result, as required by the algebra. Coalescing identical states reduced the enumerated final candidates from 10,000 to 3,720. The result isolates the benefit of earlier supervision and shows how a reusable state reduces repeated work. Learning the composition language or inferring its grouping remains outside this diagnostic. The [sequential protocol](https://github.com/diegobonilla98/Continual-CLIP/blob/research/latent-concept-acquisition/research/confirmation/REUSE_DESIGN.md) and numerical receipt give the program definitions and matched controls.

# Limitations

The controlled families and ordered visual slots are experimenter-supplied. Unknown rule families outside the grammar could have different learnability. The confirmation tests recombination of familiar category types across independent files, with no evidence about the novelty of the constituent categories during pretraining. The synthetic clouds match near-ceiling constituent accuracy while leaving other geometry unconstrained. Block bootstrap intervals are conditional on the observed dataset, category pairs and support procedure. The OpenWorld recovery set has a missing-data problem rather than a random sampling mechanism. The chosen baselines reflect the model and compute budget studied. The paper does not make a claim about the strongest contemporary visual reasoning system.

# Conclusion

Frozen visual features improved support-dependent weighting of numerical readers in the initial positional and relational tasks. That improvement was sensitive to the rule family and did not meet the prespecified effect size on independent withheld compositions. Structured inference recovered a substantial part of the gap when the grammar supplied the relevant candidate forms. Evaluating where perception, teaching evidence and reader bias each fail gives a more precise account of few-example learning with frozen models.

# Reproducibility and declarations {.unnumbered}

The archive contains numerical manifests, duplicate receipts, scoring and verification programs, development decisions and the analysis plans. The grammar study is marked exploratory. The work uses published datasets and no new participant collection. The manuscript is prepared for author review. Authorship, affiliations, funding and competing-interest statements need author confirmation before submission.

# References {.unnumbered}

1. P. Shafto, N. D. Goodman, and T. L. Griffiths. [A rational account of pedagogical reasoning](https://web.stanford.edu/~ngoodman/papers/shaftogg14.pdf). Cognitive Psychology, 2014.
2. M. Gönen and E. Alpaydın. [Multiple Kernel Learning Algorithms](https://www.jmlr.org/papers/v12/gonen11a.html). JMLR, 2011.
3. G. C. Cawley and N. L. C. Talbot. [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html). JMLR, 2010.
4. M.-E. Nilsback and A. Zisserman. [Automated Flower Classification over a Large Number of Classes](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/). ICVGIP, 2008.
5. R. Wu et al. [Bongard-OpenWorld: Few-Shot Reasoning for Free-form Visual Concepts in the Real World](https://arxiv.org/abs/2310.10207). ICLR, 2024.
6. B. Sorscher, S. Ganguli, and H. Sompolinsky. [Neural representational geometry underlies few-shot concept learning](https://pubmed.ncbi.nlm.nih.gov/36251997/). PNAS, 2022.
7. N. Dvornik, C. Schmid, and J. Mairal. [Selecting Relevant Features from a Multi-domain Representation for Few-shot Classification](https://arxiv.org/abs/2003.09338). ECCV, 2020.
8. M. Huh, B. Cheung, T. Wang, and P. Isola. [Position: The Platonic Representation Hypothesis](https://proceedings.mlr.press/v235/huh24a.html). ICML, 2024.
9. A. Wüst et al. [Synthesizing Visual Concepts as Vision-Language Programs](https://arxiv.org/abs/2511.18964). CVPR, 2026.
10. P. Sehgal et al. [Self-Evolving Visual Concept Library using Vision-Language Critics](https://arxiv.org/abs/2504.00185). CVPR, 2025.
11. K. Ellis et al. [DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning](https://dspace.mit.edu/entities/publication/86d768ab-558f-4fb1-b92e-9288de643ccb). PLDI, 2021.
12. M. Małkiński, S. Pawlonka, and J. Mańdziuk. [Reasoning Limitations of Multimodal Large Language Models](https://proceedings.mlr.press/v267/malkinski25a.html). ICML, 2025.
13. A. Radford et al. [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). ICML, 2021.
14. X. Zhai et al. [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343). ICCV, 2023.
15. M. Oquab et al. [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193). TMLR, 2024.
