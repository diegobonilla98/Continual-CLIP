# Reproduce the frozen-reader study

The paper uses three sets of evidence. The exact Boolean cube needs no image data. Food-101 is the primary visual confirmation. Earlier CIFAR-100, DTD, Flowers and Bongard experiments provide historical and scope controls. All salient comparisons can be audited from the supplied receipts.

## Numerical verification

From the package root in Python 3.11, with the supplied numeric files:

```text
python -m research.reader_diagnosis.verify_food
python -m research.confirmation.verify
```

The Food verifier checks the seven frozen input hashes, the winner of the development comparison, 25,250 source records, 12,000 group representatives, class and source partitions, support/query episode regeneration, and every main metric from the saved model margins. It reconstructs the fixed-grid trial schedule and the three primary block contrasts. The main margin archive contains signed decision scores prior to thresholding. Query order is board-major, followed by lexicographic cell index. The table-grid contrasts use per-episode withheld accuracy, and the episode seeds allow regeneration of constituent assignments. The historical verifier checks its own archive under the original scoring convention.

## Exact experiment

```text
python -m research.reader_diagnosis.teaching
python -m research.reader_diagnosis.cube
python -m research.reader_diagnosis.grouped_cube
```

The first entry point enumerates the balanced Bayes decision independently of the numerical readers. The second enumerates all four teaching policies, all eligible rules, and each eligible reserved pair. It fits the 14 readers on actual count-expanded support. The third uses a compressed repeated-cell system and independently checks the cell-deletion identity against explicit refits. Keep about 4 GB of free system RAM for the batched exhaustive run. [Exact analysis](CUBE_ANALYSIS.md)

## Rebuild or replay Food-101

The data come from the publisher's reviewed test photographs, in three validation-named Parquet shards at the pinned Food-101 revision. Place the original shards under the directory named by `READER_DIAGNOSIS_DATA`, or edit the module-level cache variable for local IDE use. The expected filenames and SHA-256 values are defined in the loader and manifest. Install the root dependencies and `numpy`, `scipy`, `scikit-learn`, `threadpoolctl`, `opencv-python`, `pyarrow`, and `matplotlib`. The two frozen Hugging Face model revisions and the processor revisions are in the manifest. The encoder reads the checkpoints from the normal Hugging Face cache. A compatible CUDA build of Torch uses half precision for inference. Normalized pooled vectors are float32. [Dataset source](https://huggingface.co/datasets/ethz/food101/tree/e06acf2a88084f04bce4d4a525165d68e0a36c38/data) · [Manifest](food_manifest.json)

```text
python -m research.reader_diagnosis.food_features
python -m research.reader_diagnosis.food_study
python -m research.reader_diagnosis.run_food_confirmation
```

Use an isolated working copy for a new analysis. The first command writes a full cache and a development-only cache. The second reads only the latter and writes the input hashes and development choices. The confirmation entry point checks those bytes and requires a fresh output location. The primary numerical estimates should agree to the precision allowed by the new runtime and hardware. Recomputed GPU features can differ in floating point, so preserve the original manifest and numeric receipts alongside any new run. The original FP16 run used an RTX 4050 Laptop GPU. The corresponding archives contain neither image bytes nor weights.

With the original cache, the following commands replay every fit, evaluate perfect-bit and policy-aware grammar diagnostics, and create the vector figures:

```text
python -m research.reader_diagnosis.replay_food
python -m research.reader_diagnosis.food_mechanism
python -m research.reader_diagnosis.paper_results
```

The replay writes no test artifacts and checks that all 10,640 held-out visual episode scores and stored family margins agree with the archived run.

## Historical controls and paper build

Use the historical image feature caches described in the confirmation and final-study protocols for the Flowers replay and CIFAR-100/DTD sensitivity analyses:

```text
python -m research.reader_diagnosis.flowers
python -m research.reader_diagnosis.source_audit_curves
```

The latter checks every original score, verifies grouped versus ordinary deletion on the same full Gram matrix for unique support, and reproduces the four-shot archival contrasts exactly before reporting all four shot budgets. Its results describe pair-level support duplication and image-independent scoring under each of four protocols. Empty and one-sign deletion folds are recorded in the curves. Weight fitting uses summed logistic loss and remains defined in an empty fold through a zero held-out score.

To compile the submission-style manuscript from its `paper` directory, run `pdflatex manuscript`, `bibtex manuscript`, and `pdflatex manuscript` twice. The included official TMLR style files are pinned to revision 7bf90efe3a0debbba703c05c43f3ff7e4d4a2992 and retain their accompanying license. The separate A4 duplex summary builds with `pdflatex two_sided`. These layouts use the same two vector figures, generated from the numerical record.
