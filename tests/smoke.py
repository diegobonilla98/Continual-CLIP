import tempfile
from pathlib import Path

import numpy as np
import torch
from streamlit.testing.v1 import AppTest

from demo import DESCRIPTION, NAME, write_sample
from device_index import DeviceIndex
from encoder_utils import CHECKPOINTS, CLIP, embedding_space, load_model_and_processor
from retrieval import ConceptStore, SearchEngine, index_images, load_gallery, open_image, save_gallery


ROOT = Path(__file__).resolve().parents[1]


def main():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        catalog, references = write_sample(root)
        catalog.append(references[0])
        store = root / "memory.sqlite"
        for name in CHECKPOINTS:
            model, processor, device = load_model_and_processor(name)
            path = root / ("clip.npz" if name == CLIP else "siglip.npz")
            space = embedding_space(name)
            assets, vectors = index_images(catalog, model, processor)
            save_gallery(path, space, assets, vectors, relative_paths=True)
            support, embeddings = index_images(references, model, processor)
            ConceptStore(store, space).register(NAME, (), DESCRIPTION, support, embeddings)
            concepts = ConceptStore(store, space).load()
            gallery = load_gallery(path, space)
            engine = SearchEngine(gallery, concepts)
            text = f"a photo of an {NAME}"
            result = engine.search(model, processor, text=text, top_k=18)
            image = engine.search(model, processor, image=open_image(references[0]), top_k=18)
            assert result.routed == (NAME,) and len(result.hits) == len(image.hits) == 18
            assert result.eligible_count == 18 and all(a.id != support[0].id for a, _ in result.hits)
            assert not any(parameter.requires_grad for parameter in model.parameters())
            if device.type == "cuda":
                accelerated = engine.search(model, processor, text=text, top_k=18, index=DeviceIndex(gallery, device))
                assert [a.id for a, _ in result.hits] == [a.id for a, _ in accelerated.hits]
                np.testing.assert_allclose([s for _, s in result.hits], [s for _, s in accelerated.hits], atol=1e-5)
            print(f"{name}: text, image, duplicate exclusion and {device.type} passed")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        app = AppTest.from_file(str(ROOT / "app_streamlit.py"), default_timeout=60).run()
        app.sidebar.text_input[0].set_value(str(root / "clip.npz"))
        app.sidebar.text_input[1].set_value(str(store))
        app.run()
        app.text_input(key="search_text").set_value(f"a photo of an {NAME}")
        app.button[0].click().run()
        assert not app.exception and not app.error and len(app.get("imgs")) == 16
        print("Streamlit rendered 16 eligible results")


if __name__ == "__main__":
    main()
