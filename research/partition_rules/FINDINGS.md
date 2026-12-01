# What four examples can teach a frozen vision-language encoder

**Research decision, 1 December 2026.** A frozen encoder supplied enough visual information to learn a new decision rule over familiar objects when the experiment specified the possible constituents, how to compare them and the family of rules. The rule transferred to unseen combinations, photographs and categories. On individual photographs, a gain over exemplar matching survived on SigLIP, but an equally successful wrong-anatomy control prevents attributing that gain to the intended concepts. The evidence supports conditional rule induction. Autonomous discovery of the constituents of a new natural concept remains open.

## What changed the research question

The existing application stores a normalized exemplar direction under an alias. Its ILIAS evidence supports transfer to independent photographs. The CUB sparse dictionary discarded much of the information in a dense prototype, and none of the six original-photo product/backbone conditions passed the matched semantic projection controls. On one product, even a background patch outperformed the original photo. Optimizing another identity-retrieval score would leave the original hypothesis unresolved. The new experiments therefore ask whether changing one constituent changes a prediction as the demonstrations imply. [Historical handover](../../SCIENTIFIC_MEMORY.md) · [Prior semantic evidence](../semantic_dictionary.json) · [Original-photo controls](../named_product_composition_controls.json)

Bongard-LOGO supplies a precedent for few-shot visual rule discovery. Barrett and colleagues motivate holding out combinations with a controlled generator. Lepori and colleagues distinguish perception from comparison in ViTs fine-tuned for same/different judgments. Koh and colleagues motivate intervening on individual concept predictions to distinguish perception errors from downstream rule errors. Here both encoders are frozen. The experimental contribution is the combination of matched pixel inventories, a deliberately identifiable teaching set, an incompatible-rule control and a natural photographic stress test. [Bongard-LOGO](https://papers.neurips.cc/paper_files/paper/2020/hash/bf15e9bbff22c7719020f9df4badc20a-Abstract.html) · [Measuring abstract reasoning](https://arxiv.org/abs/1807.04225) · [Beyond the Doors of Perception](https://papers.neurips.cc/paper_files/paper/2024/hash/ed99503856b2ba85092e5413add65d86-Abstract-Conference.html) · [Concept Bottleneck Models](https://proceedings.mlr.press/v119/koh20a.html)

## A controlled test with an identifiable answer

Each board has four photographs, two from each of two categories. Category, border hue and a small pattern independently group the squares by rows or columns. One possible new concept accepts a board when its category grouping and its pattern grouping run in different directions, irrespective of hue. Six primary target rules depend on category and at least one other cue, including each rule's opposite. The learner receives the same four positive/negative-labeled boards as the exemplar controls. It gets neither the target rule nor category labels. The designer supplies the three possible grouping cues and a family of 16 Boolean rules. Which rule is active varies across registrations.

Each teaching set covers a random three-bit state and its three one-bit neighbors in random order. The four remaining states test extrapolation. Each test quartet yields all eight boards by rearranging identical material. Independent pixel hashes verified that the inventories of photos, hues and pattern tiles match across all eight. There were 64 episodes, 1,536 unique source photos and no shared support/gallery files. CIFAR teaching and gallery categories were disjoint. The second gallery substituted photographs of 92 CUB bird species while retaining the CIFAR demonstrations. The source category “bird” occurs at a coarser level in CIFAR teaching. The pretrained models could have seen benchmark photos. [Protocol](protocol.md) · [Verified inventory](verification.json) · [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html) · [CUB](https://www.vision.caltech.edu/datasets/cub_200_2011/)

![Counterfactual boards and held-out accuracy](board_results.png)

| Balanced accuracy on four unseen states | CLIP, objects | SigLIP, objects | CLIP, bird boards | SigLIP, bird boards |
|---|---:|---:|---:|---:|
| Whole-board centroid | 50.2% | 49.8% | 49.9% | 49.1% |
| Nearest whole-board support | 50.1% | 49.9% | 50.2% | 50.2% |
| Same rule learner, 8 × 8 RGB photo descriptors | 43.5% | 43.5% | 46.6% | 46.6% |
| Same rule learner, single-pass quadrant features | 74.3% | 89.8% | 67.4% | 87.2% |
| Same rule learner, independently encoded interiors | **88.3%** | **91.7%** | **88.5%** | **90.1%** |
| Unrestricted table on the same crop percepts | 49.0% | 49.5% | 48.6% | 49.1% |

The crop reader compares the summed photo-to-photo cosines in the two row pairs against those in the two column pairs. The two artificial tags are read directly from pixels. The learner votes among the minimum-error rules on the four teaching boards. No gradient step or task-specific prompt optimization enters the primary test. The 95% episode-bootstrap intervals for the crop reader on CIFAR were 81.7–94.1% and 86.1–96.4%. Both passed the prespecified comparisons against RGB and both pooled exemplar controls. On the held-out category intervention, the crop learner judged **both** endpoints correctly in 81.3% and 85.9% of cases. Three random initializations of each matching architecture reached only 36.6–39.1% and 41.8–45.5% on the CIFAR rule task. These intervals condition on the chosen categories, six rules and generator. [Scores and paired intervals](results.json) · [Random encoders](encoder_control_results.json)

**Where the information enters matters.** Given the true rule, the crop features classified all CIFAR gallery boards correctly on both encoders. With four demonstrations, exact rule recovery under uniform tie breaking was 83.6% and 88.3%. For a separate, privileged diagnostic, two linear readouts received 252 extra category-orientation labels from other teaching blocks. From whole-board embeddings they recovered the CIFAR gallery's category orientation only 49.8–52.7% of the time across the four backbone/readout settings. Spatially resolved comparisons made the signal accessible. These probes cannot establish that pooling destroyed it or rule out another nonlinear reader. [Primitive and rule recovery](results.json) · [Pooled readout diagnostic](pooled_diagnostic_results.json)

**How examples are selected matters.** Evaluating on all eight CIFAR states, four deliberately informative labeled boards gave 91.8%/94.1%. Four passive labeled boards gave 76.8%/79.1%. Four positives alone gave 66.1%/67.9%. Excluding constant functions from the learner's prior raised the positive-only result to 84.4%/86.9%. The difference measures information supplied by the prior as well as by the examples. These values use a different endpoint from the table. [Teaching sensitivity](teaching_results.json)

**There is an exact limit.** For every target, construct a second rule that agrees on all four demonstrations and reverses every held-out label. Both worlds supply identical images and labels at enrollment. With equal probability on the two worlds, every learner has expected held-out accuracy of 50%, even with error-free visual primitives. In the alternate CIFAR worlds the crop learner scored 11.7%/8.3%. The positive result identifies the usefulness of the supplied rule family. It cannot establish that the intended extension follows uniquely from four examples alone. [Paired incompatible-world results](results.json)

## What transferred to an individual photograph

Each unedited CUB photograph depicts a bird with visible crown and breast. We selected images with exactly one of black/white marked present for each part, with certainty at least “probably” on all four annotation entries. Other colors may also be present. The concept asks whether the two annotated colors agree. Each teaching draw gives four labeled photographs from different species, one from each combination. The four actual color combinations are hidden from the learner. Test species are absent from teaching. The primary metric gives the four cells equal weight. Natural images do not provide physical counterfactuals of the same bird changing plumage.

In the first gallery of 794 photos from 114 species, the four-example centroid scored 55.3%/55.2%. Independently matching each image to one of four full color phrases and learning the label table scored 51.3%/54.8%. Giving the system the correct table raised those scores to 64.0%/80.0%. Supplying hand-annotated coordinates for local plumage prompts gave 51.0%/53.4% with four-example enrollment, versus 51.0% for median luminance at the same locations. Across all 14 nonconstant label tables, independent full-phrase induction averaged 60.6%/61.9% and the centroid 65.2%/66.0%. Those descriptive averages give cells equal weight even for tables having one positive cell. [Natural protocol](natural_protocol.md) · [Scores, intervals and interventions](natural_results.json)

Both encoders assigned all three teaching photos annotated white crown/black breast to other cells under independent phrase matching. Assigning the four teaching photos jointly to the four phrases can repair a collision because the teacher guarantees one of each. The procedure enumerates 24 assignments using four cosine scores per photograph. This uses privileged knowledge of the teaching design. We fixed the intervention before scoring a second, photo-disjoint cohort with new teaching photos, the same species roles and 866 gallery photos from 112 species. [Follow-up design](followup_protocol.md) · [Fresh manifest](assignment_manifest.json)

| Fresh gallery, four deliberately balanced supports | CLIP | SigLIP |
|---|---:|---:|
| Whole-image centroid | 55.7% | 57.0% |
| Independent phrase assignments | 53.6% | 60.5% |
| Joint one-to-one assignment | **55.2%** | **68.4%** |
| Correct table supplied, predicted gallery cell | 58.2% | 80.0% |
| Joint minus independent, paired 95% interval | +1.6 pp [−0.4, +3.6] | +7.9 pp [+4.8, +10.8] |
| Joint minus centroid, paired 95% interval | −0.4 pp [−6.7, +7.8] | +11.4 pp [+4.5, +15.8] |

The cross-backbone success criterion failed. SigLIP benefited on both photo sets. On the fresh set its advantage over independent assignment narrowed to 3.0 points when one teaching cell was missing and another repeated. The fresh rare cell contained four eligible support photos and fourteen gallery photos. Intervals resample whole gallery species and condition on the 64 teaching draws. Those draws reuse photos. For SigLIP the 10th to 90th percentile of the balanced-design improvement across draws was −14.3 to +24.8 points. [Paired results and teaching-draw sensitivity](assignment_results.json)

**The strongest natural control changes the interpretation.** Replacing crown/breast with beak/legs in the four prompts gave SigLIP 69.0%, versus 68.4% for the intended parts. The paired intended-minus-wrong-part interval was −5.3 to +6.1 points. Wing/tail gave 62.2%. Random rotations preserving phrase geometry and alignment with their mean direction reached 53.5% at the 95th percentile. A real language direction helped, but more than one anatomical description tapped predictive structure.

Across 53 species with both equality outcomes, SigLIP's within-species AUC was 0.538 [0.504, 0.573] on intended prompts and 0.498 [0.461, 0.534] on beak/legs. CLIP scored 0.498 [0.470, 0.525] on intended prompts. This AUC asks whether a matching photograph outranks a nonmatching photograph of the same species. It is a different estimand from the cell-balanced accuracy above. SigLIP retained a small image-level signal. A species-independent anatomical rule has not been demonstrated. Only two fresh species contained both reversed black/white configurations, and none contained all four cells. Globally renaming the latent phrase codes left all 55,424 fresh predictions per backbone exactly unchanged. Four-example transfer therefore cannot by itself identify the English meaning of an internal code. [Specificity audit](specificity.md) · [Wrong-part, within-species and rotation controls](specificity_results.json)

## Cost, retention and scope of novelty

The single-pass board reader reuses visual tokens. At batch 16 on the RTX 4050 Laptop GPU, the median per-board pooled/patch/four-interior times were 2.39/2.41/7.83 ms for CLIP and 8.02/9.04/31.19 ms for SigLIP. Paired p95 increments for patches were 0.54/1.75 ms and for four independent interiors 6.41/24.48 ms. These are warmed batched vision-readout timings. The natural joint-assignment method can reuse a normal pooled image embedding and four precomputed phrase vectors. No production query latency, concurrent enrollment, open routing or old-query retention was measured for the new rules. The production scorer was left in place. The earlier exact-alias retention evidence applies to its specific fixed-gallery setting. [Timing receipt](encoder_control_results.json) · [Earlier retention experiment](../catalog_retention.json)

The novelty established here is a **new behavior defined at enrollment** over known visual material. The evidence supports reusable frozen visual primitives and an inexpensive external rule under explicit structural assumptions. The membership relation resides in that external rule. The experiment supplies the grammar, board axes, or natural part vocabulary and support-selection policy. It does not show that the encoder discovered those primitives, acquired a new visual identity, represented the named anatomy causally, or preserved an entire deployed catalog. The remaining discriminating natural experiment would require repeated, independently verified changes in the intended parts with species, other visible parts and capture conditions controlled. The current evidence is sufficient to stop attributing the natural retrieval gain to compositional discovery.

## Reproduction and provenance

From the project root, use the requested python311 environment, the pinned encoders in the local Hugging Face cache and the source roots in [boards.py](boards.py). Module settings are variables. For a fresh end-to-end run, use a separate project copy whose partition_rules directory starts with just the Python sources and Markdown protocols. The modules create manifests, feature archives and receipts there. For a cached replay in the delivered directory, the evaluate and natural_evaluate modules need only their existing feature archives, manifests and receipts. Both cached replays reproduced their saved results exactly.

```powershell
$ProjectPython = 'C:\Users\diego\anaconda3\envs\python311\python.exe'
$env:HF_HOME = 'D:\hf'
& $ProjectPython -m research.partition_rules.encode
& $ProjectPython -m research.partition_rules.evaluate
& $ProjectPython -m research.partition_rules.natural_photos
& $ProjectPython -m research.partition_rules.natural_evaluate
& $ProjectPython -m research.partition_rules.assignment
& $ProjectPython -m research.partition_rules.teaching
& $ProjectPython -m research.partition_rules.encoder_controls
& $ProjectPython -m research.partition_rules.pooled_diagnostic
& $ProjectPython -m research.partition_rules.specificity
& $ProjectPython -m research.partition_rules.verify
& $ProjectPython -m research.partition_rules.figure
```

The first encoding attempt selected mixed-source files from local CINIC directories. That attempt was archived unscored under [mixed_source_unscored](mixed_source_unscored/). For the reported boards every CIFAR raster and class was compared to its original indexed CIFAR batch, every CUB selection was checked against official split and species records, and exact source digests were recorded. The three experiments used mutually disjoint source-file sets of 1,536, 1,252 and 1,279 photos. Physical-unit independence, perceptual near-duplicates and pretraining provenance were not established. The repository's 54 existing tests passed. These experiments used no judgments or scores from the staged named-design pilot. [Source receipt](provenance.json) · [Result hashes and invariant checks](verification.json)
