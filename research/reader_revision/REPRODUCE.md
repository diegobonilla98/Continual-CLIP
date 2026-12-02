# Reproducing the revision

The starting published archive and the revision are separate. Use Python 3.11 with the repository requirements plus NumPy, SciPy, PyArrow, scikit-learn, OpenCV, Matplotlib, and threadpoolctl. The frozen checkpoints come from the original encoder loader and DINOv2-Small is pinned in the confirmation encoder. The research used the RTX 4050 Laptop GPU and no gradient-based enrollment. File paths and experiment settings are module variables. The dataset roots are read-only to the scripts.

## Verify numerical evidence

```text
python -m research.reader_diagnosis.verify_food
python -m research.reader_revision.verify
```

The revision verifier reconstructs exact and perceptual duplicate components, checks taxonomic and within-pair creator group separation, independently aggregates the primary results from saved per-episode outcomes, and checks five reserve-analysis locks. With the original iNaturalist metadata it also verifies creator separation across the new and previous studies. The historical verifier uses saved query margins. The release includes the full development leaderboards in the original freeze and each development receipt.

| Study | Development outputs | Confirmation and analysis |
|---|---|---|
| Historical Food-101 | [Numerical and grammar scores](../reader_diagnosis/food_development.json) | [Original frozen contrast](../reader_diagnosis/food_test.json) · [Retrospective structural controls](structure.json) |
| iNaturalist geometry | [Four encoders, both effects](inat_geometry_development.json) | [Locked shrinkage and feature geometry](inat_lock.json) · [Reserve results](inat_confirmation.json) |
| iNaturalist posterior | [All prior and likelihood scores](soft_posterior_development.json) | [Posterior lock](posterior_lock.json) · [Reserve results](soft_posterior_confirmation.json) |
| MPI3D | [All representation and inference arms](mpi_probe_development.json) | [MPI3D lock](mpi_lock.json) · [Reserve results](mpi_confirmation.json) |

## Source and simulation

```text
python -m research.reader_revision.datasets
python -m research.reader_revision.food_readers
python -m research.reader_revision.structure
python -m research.reader_revision.prior_ablation
python -m research.reader_revision.posterior_utility
```

The inventory verifies the complete MPI3D ZIP CRC, file coverage in iNaturalist, and image/scene correspondence in the local CURI subset. Full iNaturalist re-encoding is unnecessary for the numeric checks. The reader replay needs the original hashed Food-101 feature cache. The exact Boolean analysis only needs the release arrays and preserves the earlier Food-101 files.

## Independent study execution

```text
python -m research.reader_revision.inat_source
python -m research.reader_revision.geometry
python -m research.reader_revision.inat_confirmation
python -m research.reader_revision.run_inat_confirmation
python -m research.reader_revision.soft_posterior
python -m research.reader_revision.confirm_posterior
python -m research.reader_revision.run_posterior_confirmation
python -m research.reader_revision.mpi_probe
python -m research.reader_revision.confirm_mpi
python -m research.reader_revision.run_mpi_confirmation
python -m research.reader_revision.creator_confirmation
python -m research.reader_revision.run_creator_confirmation
```

Use an isolated copy for freshly generated outputs. Preserve the published lock and receipts. The historical environment's cache digests are byte-specific. Fresh feature extraction can vary across hardware and libraries, so use a separate comparison record if hashes change. The iNaturalist source stage prepares the manifest and encodes development only. Each confirmation entry point validates its freeze before scoring. The posterior reserve uses the separately hashed geometry reserve feature cache with its own independently seeded rule and visual episodes. For MPI3D the reserve renderings are available in the original stored NPZ without creating an extracted copy.

The [CURI scene experiment](curi_binding.py) selects the local source pairs and scores development. Run `python -m research.reader_revision.curi_reserve` to recreate the freeze, then `python -m research.reader_revision.run_curi_reserve` to score just the selected reserve images. The [exact serialization check](compiled_concept.py) and [creator-overlap sensitivity](creator_sensitivity.py) are supplementary. Software versions from the verified environment are in [the runtime receipt](runtime_environment.json).

```text
python -m research.reader_revision.figures
```

The paper directory includes the official TMLR style at revision 7bf90efe3a0debbba703c05c43f3ff7e4d4a2992 and its license. Compile the revised manuscript with `pdflatex manuscript`, `bibtex manuscript`, and `pdflatex manuscript` twice. The illustration uses one development MPI3D context. License attribution accompanies the figure. The supplement shares manifests and numerical outputs and omits iNaturalist and CURI image bytes, cached representations, and model weights.
