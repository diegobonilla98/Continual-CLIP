import json
from pathlib import Path

from encoder_utils import CLIP, embedding_space, load_model_and_processor
from retrieval import IMAGE_EXTENSIONS, ConceptStore, index_images


DATASET_DIR = Path("support/example")
STORE_PATH = Path("data/concepts.sqlite")
CONCEPT_NAME = "example object"
ALIASES = ()
EXCLUDED_ALIASES = ()
DESCRIPTION = ""
MODEL_NAME = CLIP
GROUPS_PATH = None


def ingest_concept(dataset_dir, concept_name, model_name=CLIP, store_path=STORE_PATH, aliases=(),
                   description="", device=None, groups=None, *, excluded_aliases=()):
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Support folder does not exist: {root}")
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"No supported images in {root}")
    model, processor, _ = load_model_and_processor(model_name, device)
    assets, vectors = index_images(paths, model, processor, groups)
    store = ConceptStore(store_path, embedding_space(model_name))
    return store.register(concept_name or root.name, aliases, description, assets, vectors, excluded_aliases=excluded_aliases)


def main():
    groups = json.loads(Path(GROUPS_PATH).read_text(encoding="utf-8")) if GROUPS_PATH else None
    key = ingest_concept(DATASET_DIR, CONCEPT_NAME, MODEL_NAME, STORE_PATH, ALIASES, DESCRIPTION,
                         groups=groups, excluded_aliases=EXCLUDED_ALIASES)
    print(f"Registered {key!r} in {STORE_PATH}")


if __name__ == "__main__":
    main()
