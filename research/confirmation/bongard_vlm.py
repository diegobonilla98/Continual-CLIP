import io
import json
import time

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from research.confirmation.bongard import IMAGES, report, score
from research.confirmation.encode import ROOT


MODEL = "Qwen/Qwen2-VL-2B-Instruct"
REVISION = "1860c46f12b7449d0f5b426a7474ab715342bc65"
SIZE = 224


def read(key):
    with Image.open(io.BytesIO((IMAGES / key).read_bytes())) as file:
        rgb = ImageOps.exif_transpose(file).convert("RGB")
    return ImageOps.pad(rgb,(SIZE,SIZE),method=Image.Resampling.LANCZOS,color=(127,127,127))


def prompt(positive,negative,query,reversed_labels):
    class_names = ("B","A") if reversed_labels else ("A","B")
    content = [{"type":"text","text":"Each labeled example belongs to one of two groups. Infer the distinction from the examples."}]
    images = []
    for pos,neg in zip(positive,negative):
        for label,image in zip(class_names,(pos,neg)):
            content += [{"type":"text","text":f"Example in group {label}."},{"type":"image"}]
            images.append(image)
    content += [{"type":"text","text":"Unlabeled query."},{"type":"image"},
                {"type":"text","text":"Which group does this query belong to? Answer with A or B only."}]
    images.append(query)
    return [{"role":"user","content":content}],images


@torch.inference_mode()
def classify(model,processor,positive,negative,query,token_ids):
    decisions = []
    for i in (0,1):
        message,images = prompt(positive,negative,query,i==1)
        text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        batch = processor(text=[text],images=images,return_tensors="pt").to(model.device)
        value = model(**batch,use_cache=False,logits_to_keep=1).logits[0,-1].float()
        decisions.append(float((value[token_ids[0]]-value[token_ids[1]]).cpu()))
    return (decisions[0]-decisions[1])/2


def main():
    receipt = json.loads((ROOT / "bongard_results.json").read_bytes())
    tasks = receipt["tasks"]
    processor = AutoProcessor.from_pretrained(MODEL,revision=REVISION,local_files_only=True,
                                              min_pixels=SIZE**2,max_pixels=SIZE**2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device=="cuda" else torch.float32
    model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL,revision=REVISION,local_files_only=True,
                                                             dtype=dtype).requires_grad_(False).eval().to(device)
    ids = [processor.tokenizer.encode(x,add_special_tokens=False) for x in ("A","B")]
    assert all(len(id)==1 for id in ids)
    token_ids = [id[0] for id in ids]
    output = {"revision":REVISION,"view_size":SIZE,"device":device,"results":{}}
    for split,samples in tasks.items():
        rows = []
        for i,task in enumerate(samples):
            start = time.perf_counter()
            pos, neg = [list(map(read,task[side])) for side in ("positive","negative")]
            decisions = [classify(model,processor,pos,neg,read(key),token_ids) for key in task["query"]]
            rows.append(dict(id=task["id"],count=task["count"],scores={"siglip":score(np.array(decisions))},
                             logits=decisions,seconds=time.perf_counter()-start))
            if (i+1)%25==0:
                print(split,i+1,"of",len(samples),flush=True)
        result = report(rows,"siglip")
        output["results"][split] = dict(rows=rows,accuracy=result["means"]["siglip"],puzzles=len(rows),
                                              median_p95_seconds=np.quantile([r["seconds"] for r in rows],[.5,.95]).tolist())
        (ROOT / "bongard_vlm.json").write_text(json.dumps(output,separators=(",",":"))+"\n",encoding="utf-8",newline="\n")
        print(split,len(rows),result["means"]["siglip"],flush=True)


if __name__ == "__main__":
    main()
