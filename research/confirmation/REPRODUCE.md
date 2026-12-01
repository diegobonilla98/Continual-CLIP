# Reproduce the confirmation studies

The protocols identify which decisions were made before scoring and which diagnostics reuse existing outcomes. The earlier review follow-up is separate. All large media, model weights and feature arrays stay in the local data cache. The repository holds manifests and numerical evidence.

## Flower study

Use Python 3.11, the existing repository dependencies, SciPy and threadpoolctl. The default cache is D:/hf/confirmatory_concepts. Set CONFIRMATION_DATA for a different location. Save the original Oxford 102 Flowers image archive and image labels as flowers.tgz and flowers_labels.mat. The encoder checks publisher archive digests and archives per-image compressed and decoded-pixel SHA-256 values. The test scripts use frozen CLIP, SigLIP and DINOv2-small. For CPU the loader uses full precision. [Publisher data](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) · [DINOv2](https://arxiv.org/abs/2304.07193)

```text
python -m research.confirmation.encode
python -m research.confirmation.evaluate
python -m research.confirmation.grammar
python -m research.confirmation.geometry
python -m research.confirmation.reuse
```

The pinned [design](DESIGN.md) defined the primary estimand and dispersion criterion before scoring. The development file identifies the actual baseline selection. The separate [grammar diagnostic](GRAMMAR_DIAGNOSTIC.md) uses the already observed Flower tasks and supplies a stronger prior. Numerical task files contain image indices into the ordered manifest, support labels and the exact cell used by each reader. Independent reruns may vary slightly by model inference format or kernels.

## Bongard transfer

Run the source audit to download the publisher's validation and test JSONL metadata and the reachable public original-image URLs. Original files are cached by source URL hash. Connection failure and rights-dependent unavailability can change over time. Do not equate any incomplete subset with the official benchmark. The local image cache must match the published availability receipt to repeat the historical estimate. Models and downloaded images are provided by their owners. [Bongard-OpenWorld](https://github.com/rujiewu/Bongard-OpenWorld) · [Evaluation design](BONGARD_DESIGN.md)

```text
python -m research.confirmation.bongard_sources
python -m research.confirmation.bongard
python -m research.confirmation.bongard_cost
python -m research.confirmation.bongard_vlm
```

Download the pinned Bongard-RWR commit ZIP as bongard_rwr.zip into the cache. Use the same frozen comparison learned on OpenWorld validation. [Bongard-RWR archive](https://codeload.github.com/pavonism/Bongard-RWR/zip/0856fa07a193d7dae6bc3b4edda79c36d8efb000) · [Independent protocol](RWR_DESIGN.md)

```text
python -m research.confirmation.bongard_rwr
python -m research.confirmation.verify
```

The sequential study stores parent-program weights in memory within each episode and verifies exact equality against a direct recomputation from earlier examples. Its comparison uses disjoint image pools and a supplied grammar. [Sequential reuse protocol](REUSE_DESIGN.md)

The verifier reconstructs the Flower manifests from numerical provenance and checks the published estimates directly from archived trials. It verifies the Bongard source-identity audit, support/query identity separation and split score differences without re-downloading images.
