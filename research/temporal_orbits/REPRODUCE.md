# Reproduce the temporal concept experiments

Run from the root of the research branch in Python 3.11. The archived runs used the pinned repository requirements, PyAV 12.3.0, PyArrow 24.0.0, OpenCV runtime 4.9.0, NumPy 1.26.4 and a CUDA-enabled PyTorch 2.11.0. The Python distribution providing OpenCV 4.9.0 is opencv-python-headless 4.9.0.80. Programs expose paths and study parameters as module variables. The default local cache is D:/hf/temporal_concepts. Set TEMPORAL_CONCEPT_DATA to another writable location as needed. The CLIP snapshot uses the repository's existing Hugging Face loader and cache. Video results on this host use fp16 inference, and CPU execution uses fp32. Numerical results and benchmarks can vary with hardware, software or subsequently revised telemetry.

## Inspect without original media

The design decisions, hashes, numeric scores, serialized weights of two gesture programs, support assignments and inference code are versioned. The following command verifies the result-file digests and independently recomputes headline scores from stored decisions and episodes. It requires NumPy and reads published files without changing them.

```text
python -m research.temporal_orbits.verify
```

## Recompute from sources

Use a scratch checkout to retain the published snapshot. Most experiment modules write their numeric result files alongside the code, including hardware-dependent timings. Downloads, raw data, feature arrays and SQLite stores go to the configured external cache. Allow about 10 GB of free storage. The event archives alone total about 3.1 GB. The data module verifies the Tonic archive MD5 values and the pinned parquet SHA-256 before processing. The OpenF1 modules cache canonical JSON replies and record request parameters and hashes. Compare the new source receipts to the published ones if the service has revised historical data. [Tonic source and archive checksums](https://github.com/neuromorphs/tonic/blob/develop/tonic/datasets/dvsgesture.py) · [Pinned RGB release](https://huggingface.co/datasets/mteb/SomethingSomethingV2/tree/13bbc49a06df3ffe41f3823cf429e2d8d685689f) · [OpenF1](https://openf1.org/docs/)

```text
python -m research.temporal_orbits.data
python -m research.temporal_orbits.features
python -m research.temporal_orbits.gestures
python -m research.temporal_orbits.actions
python -m research.temporal_orbits.flow
python -m research.temporal_orbits.return_state
python -m research.temporal_orbits.registration
python -m research.temporal_orbits.circuit_data
python -m research.temporal_orbits.circuit_features
python -m research.temporal_orbits.circuits
python -m research.temporal_orbits.interior
python -m research.temporal_orbits.store_run
python -m research.temporal_orbits.growth
python -m research.temporal_orbits.audit
python -m research.temporal_orbits.verify
```

The feature cache binds each gesture or RGB descriptor to its source SHA-256 filename. The RGB reader uses 16 evenly spaced video frames, resized to 128 × 128. Event data uses 48 equal-duration bins at the native sensor resolution, merges both polarities and log-compresses event counts. Frozen CLIP processing includes both views separately for the parity study. The circuit renderer samples every 250 horizontal telemetry-coordinate units across a heading-aligned nine-sample window. It discards the outer four stations on either side. Each rendered observation is compared in projected CLIP space with a straight trace, projected to eight fixed random coordinates and augmented with a constant channel. Telemetry windows span entire continuous natural drives for circuit tests and use known sector cuts only when synthesizing the separate catalog.

Registration stores immutable named signatures in SQLite. SequenceMemory.register enrolls an atomic signature, SequenceMemory.concatenate compiles an ordered list of previously registered names, and SequenceMemory.read restores it. A repeated registration with the same bytes is idempotent. A different state under an existing name raises an error. The catalog growth experiment copies the original library before adding longer programs. Reusing an existing store reproduces state checks and measures a different write-time workload. To repeat first-write measurements use a fresh cache or move the two stores aside. [Library](memory.py) · [Persistence experiment](store_run.py) · [Catalog growth](growth.py)

The original gesture and RGB protocols preceded scoring. The circuit protocol followed the first video results. The endpoint-matched test, state-return task and catalog growth were later prospective follow-ups. The latter two telemetry studies reuse the earlier circuits and drivers. The original named-design reviewer cohort plays no part in any of these results.
