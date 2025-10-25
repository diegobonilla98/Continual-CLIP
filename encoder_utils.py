from typing import List, Optional, Sequence, Tuple, Union

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def _ensure_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def prepare_model(model: CLIPModel, device: Optional[Union[str, torch.device]] = None) -> CLIPModel:
    target_device = _ensure_device(device)
    model.to(target_device)
    model.eval()
    return model


def encode_texts(
    model: CLIPModel,
    processor: CLIPProcessor,
    texts: Union[str, Sequence[str]],
    device: Optional[Union[str, torch.device]] = None,
    normalize: bool = True,
    batch_size: Optional[int] = 32,
) -> torch.Tensor:
    target_device = _ensure_device(device)
    single_input = isinstance(texts, str)
    text_list: List[str] = [texts] if single_input else list(texts)
    if batch_size is None or batch_size <= 0:
        batch_size = len(text_list) if len(text_list) > 0 else 1
    features: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(text_list), batch_size):
            end = start + batch_size
            batch = text_list[start:end]
            inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(target_device) for k, v in inputs.items()}
            batch_features = model.get_text_features(**inputs)
            if normalize:
                batch_features = torch.nn.functional.normalize(batch_features, p=2, dim=-1)
            features.append(batch_features)
    if len(features) == 0:
        return torch.empty((0, 0), device=target_device)
    output = torch.cat(features, dim=0)
    if single_input:
        return output[:1]
    return output


def encode_images(
    model: CLIPModel,
    processor: CLIPProcessor,
    images: Union[Image.Image, Sequence[Image.Image]],
    device: Optional[Union[str, torch.device]] = None,
    normalize: bool = True,
    batch_size: Optional[int] = 16,
) -> torch.Tensor:
    target_device = _ensure_device(device)
    single_input = isinstance(images, Image.Image)
    image_list: List[Image.Image] = [images] if single_input else list(images)
    if batch_size is None or batch_size <= 0:
        batch_size = len(image_list) if len(image_list) > 0 else 1
    features: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(image_list), batch_size):
            end = start + batch_size
            batch = image_list[start:end]
            inputs = processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(target_device) for k, v in inputs.items()}
            batch_features = model.get_image_features(**inputs)
            if normalize:
                batch_features = torch.nn.functional.normalize(batch_features, p=2, dim=-1)
            features.append(batch_features)
    if len(features) == 0:
        return torch.empty((0, 0), device=target_device)
    output = torch.cat(features, dim=0)
    if single_input:
        return output[:1]
    return output


def load_model_and_processor(model_name: str, device: Optional[Union[str, torch.device]] = None) -> Tuple[CLIPModel, CLIPProcessor, torch.device]:
    model: CLIPModel = CLIPModel.from_pretrained(model_name, trust_remote_code=True, use_safetensors=True)
    processor: CLIPProcessor = CLIPProcessor.from_pretrained(model_name, trust_remote_code=True, use_safetensors=True)
    target_device = _ensure_device(device)
    model.to(target_device)
    model.eval()
    return model, processor, target_device
