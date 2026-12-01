from pathlib import Path

from device_index import DeviceIndex
from encoder_utils import CLIP, embedding_space, load_model_and_processor
from retrieval import ConceptStore, SearchEngine, load_gallery, open_image


CACHE_PATH = Path("data/gallery.npz")
STORE_PATH = Path("data/concepts.sqlite")
MODEL_NAME = CLIP
QUERY_TEXT = "a photo of an example object"
QUERY_IMAGE = None
METHOD = "blend"
WEIGHT = 0.25
TOP_K = 20
SEARCH_DEVICE = "cpu"


def main():
    space = embedding_space(MODEL_NAME)
    gallery = load_gallery(CACHE_PATH, space)
    concepts = ConceptStore(STORE_PATH, space).load()
    model, processor, _ = load_model_and_processor(MODEL_NAME)
    image = open_image(QUERY_IMAGE) if QUERY_IMAGE else None
    text = None if image is not None else QUERY_TEXT
    method = "base" if image is not None else METHOD
    index = DeviceIndex(gallery, SEARCH_DEVICE) if SEARCH_DEVICE != "cpu" and method != "kernel" else None
    engine = SearchEngine(gallery, concepts)
    result = engine.search(model, processor, text=text, image=image, top_k=TOP_K, method=method, weight=WEIGHT, index=index)
    print(f"Eligible images: {result.eligible_count} | Memory: {', '.join(result.routed) or 'none'}")
    for rank, (asset, score) in enumerate(result.hits, 1):
        print(f"{rank:>3} {score:.5f} {asset.path}")


if __name__ == "__main__":
    main()
