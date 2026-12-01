import gc
import json

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, encode_images, encode_texts, load_model_and_processor
from research.partition_rules.boards import digest, save_json
from research.visual_hypotheses.controller import MASKS
from research.visual_hypotheses.enroll import ROOT, load, read_photo
from research.visual_hypotheses.verify_visual import read_pair


PAIR = ("a small separate square physical push button inset into the plastic",
        "a continuous smooth plastic panel with no separate push button")
OUTER = (89, 106, 129, 128)
LOGO = (97, 47, 137, 69)
MATCH = {"kyu": (121, 92), "retail_front": (109, 117), "evan_front": (116, 94), "taurus": (108, 94)}
FOCAL_SHAM = (90, 107, 102, 119)


def crop(panel, box):
    part = panel.crop(tuple(3 * x for x in box))
    return ImageOps.pad(part, (288, 288), method=Image.Resampling.BICUBIC, color=(127, 127, 127))


def images(source):
    photos = {key: ImageOps.pad(read_photo((r["path"], r["sha256"])), (660, 498),
                                method=Image.Resampling.BICUBIC, color=(127, 127, 127)) for key, r in source.items()}
    front = photos["retail_front"]
    output = {"retail_local": crop(front, OUTER), "logo_local": crop(front, LOGO)}
    for key, bounds in dict(MASKS, sham=FOCAL_SHAM).items():
        canvas = front.copy()
        coords = tuple(3 * x for x in bounds)
        fill = tuple(np.median(np.asarray(canvas.crop(coords)), axis=(0, 1)).astype(int))
        ImageDraw.Draw(canvas).rectangle(coords, fill=fill)
        output[f"retail_local_{key}"] = crop(canvas, OUTER)
    for key, (x, y) in MATCH.items():
        output[f"{key}_manual_zoom"] = crop(photos[key], (x - 13, y - 10, x + 13, y + 10))
    return output


def main():
    path = ROOT / "controller_manifest.json"
    manifest = json.loads(path.read_bytes())
    frames = images(manifest["source"])
    result = {"source": digest(ROOT / "foveation.py"), "source_manifest": digest(path), "pair": PAIR,
              "public_scope": "manually localized cue, one occlusion quartet, two known target and two sibling crops",
              "models": {}}
    proposer, proc = load("qwen")
    answer_ids = torch.tensor([proc.tokenizer.encode(x, add_special_tokens=False)[0] for x in ("A", "B", "C")],
                              device="cuda")
    result["models"]["qwen"] = {key: read_pair(proposer, proc, frame, PAIR, answer_ids) for key, frame in frames.items()}
    del proposer
    gc.collect()
    torch.cuda.empty_cache()
    for name in CHECKPOINTS:
        tag = "clip" if name == CLIP else "siglip"
        model, processor, _ = load_model_and_processor(name, local_files_only=True)
        emb = encode_texts(model, processor, list(PAIR)).cpu().numpy()
        vectors = encode_images(model, processor, list(frames.values())).cpu().numpy()
        result["models"][tag] = dict(zip(frames, (vectors @ (emb[0] - emb[1])).astype(float).tolist()))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print(result["models"], flush=True)
    save_json(ROOT / "foveation_results.json", result)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
