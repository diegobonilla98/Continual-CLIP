import gc
import json
import time

import torch
from threadpoolctl import threadpool_limits

from research.emerging_concepts.cache import ROOT as PRODUCT
from research.partition_rules.boards import digest, save_json
from research.visual_hypotheses.enroll import MODELS, ROOT, load, mosaic, prompt_inputs, read_photo


QUESTION = """The objects marked A are views of one design; the object marked B is a different design.
Name one concrete physical change to make object B visibly resemble object A.
Answer in one line in this format: Replace [visible feature of B] with [visible feature of A].
Use shape, count, or layout. Avoid writing, names, color, background and camera angle. If unclear, say UNSURE."""


def main():
    plan = ROOT / "episodes.json"
    episodes = json.loads(plan.read_bytes())["episodes"]
    product = json.loads((PRODUCT / "manifest.json").read_bytes())
    assets = list(product["assets"].values())
    for tag in MODELS:
        model, processor = load(tag)
        bank = ROOT / f"{tag}_substitutions"
        bank.mkdir(exist_ok=True)
        save_json(bank / "source.json", {"protocol": digest(ROOT / "SUBSTITUTIONS.md"),
                                        "episodes": digest(plan), "source": digest(ROOT / "substitute.py")})
        for i, item in enumerate(episodes):
            output = bank / f"{item['id']}.json"
            if output.exists():
                continue
            views = [read_photo(assets[j]) for j in item["shown"]]
            row = {}
            for kind, rival in (("taught", item["which_b"]), ("permuted", item["swapped_b"])):
                tick = time.perf_counter()
                inputs = prompt_inputs(processor, mosaic(views, rival), QUESTION)
                result = model.generate(**inputs, max_new_tokens=48, do_sample=False)
                decoded = result[0, inputs["input_ids"].shape[-1]:]
                row[kind] = {"text": processor.decode(decoded, skip_special_tokens=True).strip(),
                             "seconds": time.perf_counter() - tick, "tokens": len(decoded)}
            save_json(output, row)
            if i < 2 or (i + 1) % 10 == 0:
                print(tag, item["id"], row["taught"]["text"], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
