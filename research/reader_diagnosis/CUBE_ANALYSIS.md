# Exact analysis of withheld Boolean rules

The eight input cells form the three-dimensional Boolean cube. The study treats the two withheld cells as a set whose labels are unobserved, with one cell from each sign. Every other cell is available to the teacher. The finite reference experiment has 256 truth tables, of which 238 have at least two cells of each sign. The same 238 tables are evaluated on a grid of fresh visual episodes.

## What the available cells can identify

Let H be a uniform eligible truth table, U an unordered pair chosen uniformly among opposite-label pairs for H, and Q a query drawn uniformly from U. The teacher may access U as an unordered exclusion set and labels outside U. It may release a random teaching record S, including its order or chosen indices, as long as its distribution depends on H only through the labels outside U given U. Every policy used in the cube satisfies this condition. The learner may know the protocol. Even revealing U and all labels outside U leaves the label of Q at chance.

For any valid latent event (H,U,Q), flip both labels in U while preserving the other six labels. The resulting H′ preserves label counts and eligibility. The number of opposite-label pairs is the same under H and H′. By construction, U, Q and S have the same probabilities under the two events, while the query label changes. This involution pairs equal joint probability mass for both possible labels at every observable record. The optimal accuracy is exactly one half. An arbitrary prior with equal probabilities within these paired events also has this property. A structural prior can break the pairing. An annotation chosen using hidden label assignments can break the pairing through the sampling policy.

This is a statement about the specified rule prior and evaluation distribution. The oracle can know the task itself once the equivalence class of observationally compatible rules collapses. For a finite prior and sampling rule, the optimal one-query accuracy is the sum of the larger of the two joint masses over each observable teaching record and query. The code computes those masses, including random withheld-pair choice, support multiplicity and teacher behavior. The diagnostic evaluates a single query drawn from the reserved pair. An evaluator presented with both queries and required to produce one of each sign has the same chance limit under the uniform prior.

## Which inductive bias the readers implement

Represent each bit with a two-dimensional one-hot vector and write w_T(x) for the Walsh character that multiplies the ±1 encodings over positions in T. A translation-invariant product kernel on the cube has the form k(x,z) = ∏_i ρ_i raised to the indicator that x_i differs from z_i. Its eigenvalue on w_T is ∏_{i∉T}(1+ρ_i) ∏_{i∈T}(1−ρ_i). This follows by summing independently over the three coordinates. The joint RBF uses ρ_i = exp(−5/3). A product over a subset uses ρ_i = exp(−5) on its selected positions and one elsewhere. The omitted-position value of one gives zero eigenvalue for interactions that include it. For swap-symmetric and affinity kernels the archive reports the Walsh-basis matrix diagonal and off-diagonal Frobenius norm. The numerical test makes no translation-invariance assumption for those kernels.

With incomplete cells, kernel ridge computes the actual minimum penalized empirical fit, including the number of repeated labels at each cell. The spectral capacity of a Gram matrix on all eight inputs provides insufficient information about its extension from a subset. For instance, a slot-pair product ignores the third bit entirely. It transfers a pair-parity label from the opposite third-bit value whenever the projected pair was observed. The matching affinity reader can solve that family using equality of the two selected bits in the exact representation. Every Hamming distance-one neighbor of a triple-parity example has the opposite label. Local extrapolation has a strong reason to fail on a withheld endpoint in that family. The exhaustive design measures the actual reader mixture across all count vectors rather than assuming this simple neighbor argument correct in every case.

## Exact experiment

For each eligible table and each positive-negative reserved pair, enumerate the labeled multiset of eight teaching cells. Multinomial probabilities weight passive and balanced draws. Coverage visits all available cells once and samples two extra examples uniformly. Informative teaching uses a fixed mixture of the uniform and Flowers-family priors to choose four distinct available cells one at a time by maximizing uncertainty about the next label, using uniform ties. It then draws four extra cells uniformly from all six available cells. The learner receives the unordered teaching multiset. The enumeration sums over all compatible four-choice paths. Ridge fitting expands cell counts into eight training instances, exactly reproducing the deployed selector's instance deletion. Accuracy gives numerical ties half credit.

| Policy | Uniform eligible tables | Flowers-family prior |
|---|---:|---:|
| Balanced by sign | 50.00% | 89.47% |
| Passive | 50.00% | 89.50% |
| Coverage first | 50.00% | 94.29% |
| Informative first | 50.00% | 93.13% |

These are Bayes accuracies with true bits under each policy and its stated generator prior. The informative policy introduces a structured sampling bias without accessing the held-out labels. It chooses four informative cells. Coverage first supplies six distinct cells at the same total label budget. The policies differ both in coverage and in the allocation of additional labels. They do not form a controlled comparison of active-learning heuristics.

On balanced episodes, the weighted bank achieved 94.47% for pair parity and 0.49% for triple parity, even though hindsight single-reader selection yielded 100% and 63.19%, respectively. The signed difference between the adaptive bank and interaction ridge varied by family. Its pattern led to the prespecified external prediction over all eligible tables, which compares each exact effect to a predictor using only maximum Walsh order. The per-table finite distribution, all reader scores, full-supervision fits, 14 permutation/inversion/complement classes, and kernel spectra are in the numeric archive.

The code checks batched reader fits against the original reader implementation and reproduces the separate balanced posterior enumerator. No interval from random simulation is needed for the finite experiment. Visual episodes and their block resampling address transfer of these analytical results to actual images.
