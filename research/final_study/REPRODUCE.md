# Reproduce the final study

The original main protocol was committed before feature extraction. The support-label intervention was specified after the first DTD pass and before that intervention was run. An exact cross-split duplicate was discovered in the original DTD pass. Two exact pixel duplicate pairs were also found in CIFAR-100, with one crossing the derived split. Both original split analyses are archived. The manuscript uses the corrected estimates. [Main protocol](PROTOCOL.md) · [Duplicate correction](INTEGRITY.md) · [Label-query protocol](BRIDGE_PROTOCOL.md)

## Read and verify without downloading images

Use Python 3.11 and NumPy 1.26.4. The archived trials include support and query image indices, nested signed support selections, each method's per-episode outcome and evidence weights. The DTD encoding receipt maps every image index to its source name and hash. CIFAR indices refer to the unmodified official test file in archive order. Numeric results for both original splits have the suffix original_split_trials. The no-download verifier recomputes paired block statistics from the archived trial summaries, checks the exact DTD teaching/query separation and verifies nested labels and the label-query outcomes.

```text
python -m research.final_study.verify
```

[Main results](results.json) · [CIFAR-100 trials](cifar100_trials.json) · [Corrected DTD trials](dtd_trials.json) · [Original DTD split trials](dtd_original_split_trials.json) · [Label-query results](bridge_results.json) · [Encoding receipt](encoding.json)

## Replay from public data

Work in a scratch Git checkout to preserve the published receipts. Install the root requirements, plus OpenCV headless 4.9.0.80 and Matplotlib 3.9.4 for figures. The archived visual run used CUDA with half-precision inference on an RTX 4050 Laptop GPU. CPU fallback uses full precision. Set FINAL_CONCEPT_DATA to a writable data/cache folder, default D:/hf/final_concept_study. Save the original CIFAR-100 Python archive as cifar100_official.tar.gz and the DTD release as dtd.tar.gz. The loader checks both publisher archives against pinned MD5 values before reading them. Allow approximately 1.2 GB for archives and derived descriptors. The root loader resolves exact CLIP and SigLIP snapshot revisions. Source archives and model weights are external. [CIFAR-100 release](https://www.cs.toronto.edu/~kriz/cifar.html) · [DTD release](https://www.robots.ox.ac.uk/~vgg/data/dtd/) · [Pinned encoder loader](../../encoder_utils.py)

```text
python -m research.final_study.features
python -m research.final_study.experiment
python -m research.final_study.summarize
python -m research.final_study.bridge
python -m research.final_study.verify
python -m research.final_study.figures
```

Each representation is encoded once per image. CIFAR uses the official test pixels and superclass hierarchy. DTD uses split 1 training and test files, with exact duplicate filtering before sampling. The random vision module uses seed 701. Every candidate support label and query sample follows the recorded seed. Replay creates new timings. GPU and library differences can change feature hashes or predictions near zero. The enrollment microbenchmarks start with cached Gram matrices. They include six closed-form solves and cached-kernel scoring, and exclude images, feature construction and storage.

Build the PDF from the manuscript source using Pandoc 3.x and XeLaTeX. Use the same input paths from the repository root.

```text
pandoc research/final_study/manuscript.md --resource-path=research/final_study --pdf-engine=xelatex -o research/final_study/manuscript.pdf
```

[Scientific memory and full prior evidence](../../SCIENTIFIC_MEMORY.md) · [Temporal experiments](../temporal_orbits/REPRODUCE.md) · [Earlier image and relation experiments](../README.md)
