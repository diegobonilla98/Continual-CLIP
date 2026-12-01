# Manuscript review and publication decision

The crossed experiment survives the repeated-constituent objection. A stronger control narrows what it establishes. Frozen representations help recover a suitable reader when the rule family is unknown, but we have no evidence here that the weights improve on those transferred from another task in the same family. A selector given true constituent identities also beats both frozen selectors. The paper should focus on what makes support-based reader selection work and where it stops helping.

## Findings from the follow-up

I replayed the published four-pairs-per-sign endpoint using both pinned feature caches, checked their SHA-256 receipts and held the exact query pairs fixed. Original scoring reproduced on all 528 tasks. As the reviewer reported, 35/160 CIFAR tasks and 240/368 DTD tasks reused at least one teaching constituent. Excluding all pairs sharing either constituent with the validation pair changed only the selector's validation folds. The full-support scoring readers were held fixed. Fresh draws then removed reuse entirely, first matching the original cell counts and then allowing incomplete coverage. Results are retrospective sensitivity analyses on the same cohorts. [Design](DESIGN.md) · [Code](audit.py) · [Trial records and block statistics](diagnostics.json)

The table gives gains in balanced accuracy, in percentage points, for the SigLIP selector and fixed SigLIP scoring readers. The handcrafted selector changes the selector representation. The other columns compare alternative uses of the same scoring readers.

| Teaching support | Cohort | vs. handcrafted selector | vs. uniform mixture | vs. combined-kernel ridge | vs. weights from a different task in the same rule family |
|---|---|---:|---:|---:|---:|
| Original pairs, source-grouped validation | CIFAR-100 | +4.79 | +4.43 | +2.61 | +0.10 |
| | DTD | +5.67 | +3.15 | +0.68 | −0.25 |
| Unique constituents, original cell counts | CIFAR-100 | +4.50 | +2.70 | +0.32 | −0.43 |
| | DTD | +7.15 | +4.05 | +1.68 | −0.00 |
| Unique constituents, random cells within sign | CIFAR-100 | +3.74 | +3.41 | +1.28 | −0.61 |
| | DTD | +5.73 | +4.86 | +2.82 | −0.36 |

The CLIP and SigLIP gains over the uniform mixture and handcrafted selector passed the original point-estimate and interval criteria under both fresh support designs. Under matched cell counts, gains over combined-kernel ridge were below two points throughout. The interval included zero in three of the four backbone-by-cohort comparisons. The same-family shuffle averages scores across every other source block. Its near-zero differences contrast with losses of 11.3–16.0 points when swapping across rule families under random-cell sampling. A privileged fixed prior obtained by averaging the same-family donor weights beat SigLIP by 3.25 and 3.44 points under that sampling. These controls use the true family to select donors. They diagnose the specificity of the weights rather than providing a deployable method. They also share donor pools across target blocks, so interpret their intervals as conditional on the observed donor pool.

Giving the selector binary constituent identities improved fixed-SigLIP scoring by 2.60 and 2.42 points over pretrained selector features under random-cell sampling. This is a privileged access comparison. It shows that the categories alone can support useful reader selection in this task. It cannot determine whether matching constituent discrimination would account for all of the observed gain.

Random sampling left at least one of the four cells unseen in 48/160 CIFAR and 119/368 DTD episodes. On those missing cells the selector's SigLIP readout averaged 47.1% and 46.2% on negative cells and 66.2% and 69.4% on positive cells. The missing-cell distribution depends on the rule and support draw. These are exploratory per-sign scores without a claim of logical identifiability. The selector still trailed the joint kernel on ordered presence, by 1.1 and 4.5 points. Agreement showed positive gains of 8.4 and 11.6 points under random cells. The easy positional families therefore cannot explain every gain, and improvement is far from uniform.

## What to revise in the paper

1. Lead with the crossed selector experiment and frame the contribution as **representation-assisted selection among supplied readers**. Use **gradient-free enrollment** when describing the analytic fit. Treat the Platonic hypothesis as motivation. Position the paper against learned geometry, few-shot feature selection, multiple kernel learning and visual program induction. [Sorscher et al.](https://pubmed.ncbi.nlm.nih.gov/36251997/) · [Dvornik et al.](https://arxiv.org/abs/2003.09338) · [Gönen and Alpaydın](https://www.jmlr.org/papers/v12/gonen11a.html) · [Wüst et al.](https://arxiv.org/abs/2511.18964)
2. Add the source-grouped and unique-constituent results, fixed and combined readers, the oracle geometry comparison, the same-family controls, and per-family estimates. Describe the original 2,112 evaluations as configurations over 33 source-category blocks. Say **exact-file disjoint** for DTD and **held-out fine classes** for CIFAR. Describe the original endpoint as transfer to new visual constituents with all four logical cells covered. Keep the unscored product cohort outside the evidence.
3. Condition the teaching bound on the posterior given the complete teaching sample, including the sampling process. If both hypotheses have posterior probability one half and disagree on query mass q under a common query distribution, the error contribution from that region is q/2. Agreement on observed labels alone fails to imply equal posteriors when the teacher chooses examples. Describe the active example result as a two-hypothesis demonstration. With all 14 nonconstant Boolean tables, the two initial off-diagonal labels leave four candidates. [Shafto, Goodman and Griffiths](https://web.stanford.edu/~ngoodman/papers/shaftogg14.pdf)
4. Retain the temporal catalog and ordered-template comparison as evidence about recognition interference. Put the historical math and additional case studies in the supplement with their original protocols. Keep timing claims tied to the measured scope until encoding and persistence are included.

## Submission decision

Do the controlled confirmation first, with genuinely held-out compositions and predefined geometry and stronger kernel controls. Continue to one external visual concept benchmark if the controlled study yields an interpretable effect. The decision should hinge on a gain over the strongest eligible fixed baseline and on how much the matched-geometry controls explain. A null result on episode-specific weighting can support a focused account of rule-family selection if independently replicated and measured precisely. [Confirmatory study proposal](NEXT_EXPERIMENT.md)

I would target Transactions on Machine Learning Research with the revised, focused manuscript after the independent check. Treat recursive acquisition as a follow-on study. The necessary test is whether access to previously learned executable concepts causally improves later learning under the same earlier examples and search budget. Success on recognition in an expanded catalog does not answer that question. [TMLR editorial criteria](https://jmlr.org/tmlr/editorial-policies.html) · [DreamCoder](https://dspace.mit.edu/entities/publication/86d768ab-558f-4fb1-b92e-9288de643ccb)

From the repository root, rerun with the original descriptor caches using `python -m research.review_followup.audit`.
