# Frozen Concept Search

Register a named object with a handful of reference images and retrieve additional catalog images using frozen CLIP or SigLIP. An exact alias activates its visual memory. Text and uploaded-image search also work before any concepts are enrolled.

## Run the demo

From the repository root with Python 3.11:

```powershell
python -m pip install -r requirements.txt
python demo.py
python -m streamlit run app_streamlit.py
```

The first run downloads pinned model weights. The demo builds 18 synthetic gallery renders and three separate renders for the invented **Aster 42** camera. Open the Streamlit URL printed in your terminal, search for **a photo of an Aster 42**, and compare **blend** with **base**. You can also search by an uploaded image. The demo exercises the complete workflow with generated assets.

## Run on your catalog

1. Put catalog images under `gallery/`. Run `python cache_gallery.py`.
2. Put one to five approved references under `support/example/`. Edit the name, aliases and optional description at the top of `concept_injector.py`. Run it to register the concept in `data/concepts.sqlite`.
3. Use Streamlit or set the query variables in `concept_infer.py`. Keep the encoder identical across indexing, enrollment and search.

JPEG, PNG, WebP and BMP are supported. A source-group mapping can keep crops, re-encodes and other captures of the same acquisition out of the discovery pool. Put the index and images on the same filesystem and move their directory tree together to retain relative paths.

## Validate and reproduce

```powershell
python -m unittest discover -s tests -v
python -m tests.smoke
```

The smoke uses generated images and both pinned encoders. CUDA scoring is optional. For an NVIDIA build, install the matching PyTorch and torchvision wheels for your driver. The production baseline is exact FP32 search. The benchmark scripts and receipts distinguish native encoding from separate large-scale experiments on released descriptors.

[Methodology, evidence, integration and limitations](TRAINING_FREE_CONCEPT_INJECTION.md) · [Benchmark protocol](research/ILIAS_SCALE_PROTOCOL.md)
