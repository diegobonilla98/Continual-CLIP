# iNaturalist geometry confirmation

2 December 2026. Recorded after the synthetic experiments and 18 iNaturalist development pairs. The 36 source-reserved pairs are independent of development at the taxonomic-family level. No frozen visual features or compositional outcomes from those pairs informed this protocol.

## Study question

Do class-dependent average Gram matrices predict what happens to reader performance when frozen photographic features replace ideal orthogonal bits? A geometric moment model can partly account for that shift, but it may be a worse predictor than shrinking ideal effects toward zero. The primary design tests both alternatives on the same held-out pairs.

The existing Food-101 transport claim concerns the effect of replacing interaction ridge with a weighted bank, which changes several mechanisms. The isolated aggregation contrast compares adaptive and equal weights applied to identical fitted readers. The study treats the two effects as separate endpoints.

## Sources and labels

The source is the iNaturalist 2021 Mini Training Split with 50 photographs per species. The frozen manifest spans 18 development pairs and 36 reserve pairs. The split uses seven separate taxonomic levels from the publisher metadata, with family disjointness between all pairs and three distance strata.

- Same genus within a single family.
- Different genera within a single family.
- Different orders within a single class.

Selection used taxonomy, file presence and availability of disjoint pools. It used no encoder outputs. Pair discovery seeks feasible groups with at least 24 support, 12 query and six geometry-calibration photographs from each of two species. Within a pair a named creator belongs to one pool only. Exact compressed and pixel hashes and near-duplicate perceptual hashes were screened across the selected candidates. Repeated creator groups across category pairs are recorded to assess dependence. Photographer identity is limited to the source metadata. The study split is separate from the benchmark's official species-classification split.

For each reserve pair generate 238 episodes, one per eligible rule, with an independently seeded teaching and query realization. Use a single block-level category pairing, distinct support and query groups and four independent query boards per episode. Fit the frozen bank on four labeled observations per sign. The hidden one-per-sign pairs and template constructions follow the exact cube design. The registry includes every selected photograph and each default seed can regenerate the schedule. The primary scoring encoder is SigLIP. CLIP, DINOv2 and the handcrafted representation probe transfer boundaries.

## Predictors

The target is the withheld accuracy difference of the adaptive bank versus either interaction ridge or uniform scoring of the same fitted bank. For every comparison, template forecasts and outcomes use the same realized logical support and query schedule. Three predictors use privileged category-role information and serve as evaluator diagnostics.

1. Zero predicts no difference.
2. The same-schedule orthogonal predictor computes the difference on noiseless orthogonal category vectors.
3. Development shrinkage multiplies the same-schedule prediction by one scalar from the 18 development pairs, fit separately per encoder and endpoint by least squares with coefficient constrained to [0,1].
4. The moment predictor estimates a two-by-two matrix of mean cross-photo cosines from the labeled geometry-calibration pool. Within-species terms are unbiased average cosines between distinct calibration photos. The feasible matrix is projected by clipping the cross term to the product of centroid norms. Independent orthogonal photo residuals ensure unit self-similarity and preserve reuse of the same photo within a board. Each predictor then uses the original kernel and reader definitions. Every query is forecast using the frozen calibration pools and without measured reserve rule outcomes.

All predictors are evaluator-side. They depend on the target rule for accuracy and, except for zero, the true cell schedule. The moment predictor has no access to the actual query embedding residuals. The primary question is explanatory prediction. Comparisons among learner-side mechanisms require a separate protocol.

## Endpoints and interpretation

For SigLIP form four paired contrasts on mean squared episode-level prediction error. For each of the two target effects compare the moment predictor with the orthogonal predictor and development shrinkage. Positive gain is the comparator's squared error minus the moment predictor's squared error. Predefine .005 squared accuracy as a worthwhile reduction. A point estimate at least .005 with positive adjusted lower bound supports a meaningful improvement. An adjusted upper bound below .005 excludes that target under this design. A substantially negative contrast against shrinkage favors the simple explanation even if the orthogonal contrast is positive.

Average across the fixed table inventory per category pair, give each pair equal weight, and use 20,000 pair bootstrap resamples stratified by the three taxonomy tiers. Report simultaneous 98.75% percentile intervals by Bonferroni, nominal 95% intervals, and score distributions conditional on these eligible pairs. The zero baseline, tier means, table-profile errors, creator overlap, and other encoders are secondary diagnostics. Because the prompts and categories are fixed conditional on this study, uncertainty is at the pair level and does not describe novel rule grammars.

The analysis locks the source manifest, scores used for scalar estimation, code, and structural reference before reserve evaluation. The held-out evaluator rejects existing output and checks the lock. Investigate later deviations retrospectively and use a separate visual or controlled factor setting to confirm changes.
