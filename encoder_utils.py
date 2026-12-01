from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from PIL import Image
from transformers import AutoConfig, AutoModel, AutoProcessor


CLIP = "openai/clip-vit-base-patch32"
SIGLIP = "google/siglip-base-patch16-224"
CHECKPOINTS = {
    CLIP: ("3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", "c237dc49a33fc61debc9276459120b7eac67e7ef", 512),
    SIGLIP: ("7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed", 768),
}


def embedding_space(model_name):
    if model_name not in CHECKPOINTS:
        raise ValueError(f"Unknown checkpoint {model_name!r}. Supported checkpoints: {', '.join(CHECKPOINTS)}")
    processor_revision, weights_revision, dimension = CHECKPOINTS[model_name]
    return {
        "model": model_name,
        "weights_revision": weights_revision,
        "processor_revision": processor_revision,
        "dimension": dimension,
        "representation": "projected-pooled-fp32-unit-v1",
        "transformers": version("transformers"),
        "torch": version("torch").split("+")[0],
        "torchvision": version("torchvision").split("+")[0],
        "tokenizers": version("tokenizers"),
        "pillow": version("Pillow"),
    }


def _checkpoint_file(model_name, filename, revision, local_files_only):
    cached = try_to_load_from_cache(model_name, filename, revision=revision)
    if isinstance(cached, str):
        return Path(cached)
    return Path(hf_hub_download(model_name, filename, revision=revision, local_files_only=local_files_only))


def load_model_and_processor(model_name, device=None, local_files_only=False):
    space = embedding_space(model_name)
    processor_files = ["config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json"]
    processor_files.extend(["merges.txt", "vocab.json"] if model_name == CLIP else ["spiece.model"])
    revision = space["processor_revision"]
    config_path = _checkpoint_file(model_name, processor_files[0], revision, local_files_only)
    for filename in processor_files[1:]:
        _checkpoint_file(model_name, filename, revision, local_files_only)
    source = config_path.parent
    weights = _checkpoint_file(model_name, "model.safetensors", space["weights_revision"], local_files_only).parent
    config = AutoConfig.from_pretrained(source, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(source, trust_remote_code=False)
    model = AutoModel.from_pretrained(weights, config=config, trust_remote_code=False, use_safetensors=True)
    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.requires_grad_(False).to(target).eval()
    model.retrieval_space = space
    return model, processor, target


def _encode(model, processor, values, modality, device, normalize, batch_size):
    target = next(model.parameters()).device if device is None else torch.device(device)
    if not values:
        raise ValueError(f"Provide at least one {modality} input")
    if batch_size is None:
        batch_size = len(values)
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    features = []
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            batch = values[start:start+batch_size]
            if modality == "text":
                padding = "max_length" if model.config.model_type == "siglip" else True
                inputs = processor(text=batch, padding=padding, truncation=True, return_tensors="pt").to(target)
                output = model.get_text_features(**inputs)
            else:
                inputs = processor(images=batch, return_tensors="pt").to(target)
                output = model.get_image_features(**inputs)
            tensor = output if isinstance(output, torch.Tensor) else output.pooler_output
            features.append(torch.nn.functional.normalize(tensor.float(), dim=-1) if normalize else tensor.float())
    return torch.cat(features)


def encode_texts(model, processor, texts, device=None, normalize=True, batch_size=32):
    values = [texts] if isinstance(texts, str) else list(texts)
    return _encode(model, processor, values, "text", device, normalize, batch_size)


def encode_images(model, processor, images, device=None, normalize=True, batch_size=16):
    values = [images] if isinstance(images, Image.Image) else list(images)
    return _encode(model, processor, values, "image", device, normalize, batch_size)
