import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from streamlit.testing.v1 import AppTest

from audit.encode_benchmark import CUB, OUTPUT
from cache_gallery import cache_gallery_embeddings
from concept_injector import ingest_concept
from device_index import DeviceIndex
from encoder_utils import CHECKPOINTS, SIGLIP, embedding_space, encode_images, encode_texts, load_model_and_processor
from retrieval import ConceptStore, SearchEngine, load_gallery, open_image


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "research" / "entrypoint_verification.json"


def main():
    records = json.loads((OUTPUT/"cub_manifest.json").read_text())["records"]
    result = {}
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        gallery_folder, supports = root/"gallery", root/"support"
        gallery_folder.mkdir()
        supports.mkdir()
        for record in records[:5]:
            path = CUB/"images"/record["path"]
            shutil.copyfile(path, supports/f"{record['id']}.jpg")
        for record in records[16:24]+records[48:56]:
            shutil.copyfile(CUB/"images"/record["path"], gallery_folder/f"{record['id']}.jpg")
        shutil.copyfile(next(supports.iterdir()), gallery_folder/"enrolled-copy.jpg")
        store_path = root/"concepts.sqlite"
        for idx, name in enumerate(CHECKPOINTS):
            path = root/f"gallery-{idx}.npz"
            start = time.perf_counter()
            cache_gallery_embeddings(gallery_folder, path, name)
            indexed_seconds = time.perf_counter()-start
            start = time.perf_counter()
            ingest_concept(supports, "vexal", name, store_path, ("vexal bird",), "bird")
            register_seconds = time.perf_counter()-start
            space = embedding_space(name)
            bank = ConceptStore(store_path, space).load()
            model, processor, device = load_model_and_processor(name)
            gallery = load_gallery(path, space)
            engine = SearchEngine(gallery, bank)
            text = engine.search(model, processor, text="a photo of a vexal bird", top_k=16)
            sample = open_image(next(supports.iterdir()))
            image = engine.search(model, processor, image=sample, top_k=16)
            assert text.effective_query == "a photo of a bird" and text.routed == ("vexal",)
            assert len(text.hits) == len(image.hits) == 16 and len(gallery.assets)==17
            assert all(asset.id not in bank[0].support_ids for asset,_ in text.hits+image.hits)
            assert all(not param.requires_grad for param in model.parameters())
            prompt = "a photo of a bird"
            inputs = processor(text=[prompt], images=[sample], padding="max_length" if name==SIGLIP else True, return_tensors="pt").to(device)
            with torch.inference_mode():
                expected = model(**inputs).logits_per_image.item()
            actual = (encode_images(model, processor, sample) @ encode_texts(model, processor, prompt).T).item()
            scale = model.logit_scale.exp().item()
            bias = model.logit_bias.item() if name==SIGLIP else 0.
            deviation = abs(actual - (expected-bias)/scale)
            assert deviation < 1e-4
            base = engine.search(model, processor, text="ordinary photo", method="base")
            abstained = engine.search(model, processor, text="ordinary photo")
            assert base.hits == abstained.hits
            if device.type=="cuda":
                index = DeviceIndex(gallery,device)
                accelerated = engine.search(model, processor, text="a photo of a vexal bird", top_k=16,index=index)
                assert [asset.id for asset,_ in accelerated.hits]==[asset.id for asset,_ in text.hits]
                max_device_error = max(abs(a-b) for (_,a),(_,b) in zip(accelerated.hits,text.hits))
                assert max_device_error<1e-5
            else:
                max_device_error = None
            result[name] = {"embedding_space":space, "native_cosine_error":deviation, "eligible":text.eligible_count,
                            "support_count":len(bank[0].support), "text_routed":text.routed, "image_result_count":len(image.hits),
                            "index_seconds_with_load":indexed_seconds, "register_seconds_with_load":register_seconds,
                            "database_bytes":store_path.stat().st_size,"catalog_device_score_error":max_device_error}
            del model
            print(name, result[name], flush=True)
        app = AppTest.from_file(str(ROOT/"app_streamlit.py"), default_timeout=60).run()
        app.sidebar.text_input[0].set_value(str(root/"gallery-0.npz"))
        app.sidebar.text_input[1].set_value(str(store_path))
        app.run()
        app.text_input(key="search_text").set_value("a photo of a vexal bird")
        app.button[0].click().run()
        assert not app.exception and not app.error
        result["streamlit"] = {"caption":app.caption[0].value, "images":len(app.get("imgs"))}
        assert result["streamlit"]["images"] == 16
        clip_space = embedding_space(next(iter(CHECKPOINTS)))
        clip_gallery = load_gallery(root/"gallery-0.npz",clip_space)
        enrollment = ConceptStore(store_path,clip_space)
        enrolled = enrollment.load()[0]
        new_row = next(i for i,a in enumerate(clip_gallery.assets) if a.id not in enrolled.support_ids)
        enrollment.register("another bird",(),"bird",(clip_gallery.assets[new_row],),clip_gallery.vectors[new_row:new_row+1])
        app.button[0].click().run()
        assert not app.exception and not app.error and len(app.get("imgs")) == 15
        result["streamlit"]["images_after_new_enrollment"] = len(app.get("imgs"))
        if torch.cuda.is_available():
            app.sidebar.selectbox[1].set_value("cuda").run()
            app.text_input(key="search_text").set_value("a photo of a vexal bird")
            app.button[0].click().run()
            assert not app.exception and not app.error and len(app.get("imgs")) == 15
            result["streamlit"]["cuda_images"] = len(app.get("imgs"))
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(result,indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
