import json
import shutil
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from transformers import AutoConfig, AutoModel, AutoProcessor

from audit.encode_benchmark import CUB, HUB, MODELS, OUTPUT, features
from audit.legacy import concept_infer as infer
from audit.legacy import concept_injector as ingest
from audit.legacy import encoder_utils


def encode_image(model, processor, images, device=None, normalize=True):
    return torch.from_numpy(features(images,"image",model,processor,device,model.config.model_type=="siglip"))


def encode_text(model, processor, texts, device=None, normalize=True):
    values = [texts] if isinstance(texts,str) else texts
    return torch.from_numpy(features(values,"text",model,processor,device,model.config.model_type=="siglip"))


def main():
    infer.encoder_utils = encoder_utils
    ingest.encoder_utils = encoder_utils
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = json.loads((OUTPUT/"cub_manifest.json").read_text())["records"]
    result = {}
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        gallery = root/"gallery"
        gallery.mkdir()
        for r in manifest[16:32]+manifest[48:64]:
            shutil.copyfile(CUB/"images"/r["path"],gallery/f"{r['id']}.jpg")
        for tag,(identifier,rev,weight) in MODELS.items():
            cache = HUB/("models--"+identifier.replace("/","--"))/"snapshots"
            model = AutoModel.from_pretrained(cache/weight,config=AutoConfig.from_pretrained(cache/rev)).eval().to(device)
            processor = AutoProcessor.from_pretrained(cache/rev)
            base = root/tag
            base.mkdir()
            source = base/"originals"
            source.mkdir()
            result[tag] = {}
            with patch.object(encoder_utils,"load_model_and_processor",return_value=(model,processor,device)), patch.object(encoder_utils,"encode_images",encode_image), patch.object(encoder_utils,"encode_texts",encode_text):
                for n in (5,16):
                    for r in manifest[:n]:
                        shutil.copyfile(CUB/"images"/r["path"],source/f"{r['id']}.jpg")
                    seconds = []
                    for _ in range(4):
                        start = time.perf_counter()
                        folder = ingest.ingest_concept(str(source),"vexal bird",identifier,str(base/"banks"),device=device)
                        seconds.append(time.perf_counter()-start)
                    result[tag][n] = dict(warm_seconds=seconds[1:],first_seconds=seconds[0],bank_bytes=sum(p.stat().st_size for p in Path(folder).iterdir()))
                baseline,clean,_,chosen,_ = infer.run_strict_rerank_mux([folder],identifier,device,"a photo of a vexal bird",None,str(gallery),topk=10,cap_injected=0)
                result[tag]["strict_clean"] = dict(chosen=chosen,identical=baseline==clean,returned=len(clean))
            del model
    (OUTPUT/"integration_results.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
