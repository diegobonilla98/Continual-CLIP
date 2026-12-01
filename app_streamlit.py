import sqlite3
from pathlib import Path

import streamlit as st
import torch
from PIL import ImageOps

from device_index import DeviceIndex
from encoder_utils import CHECKPOINTS, embedding_space, load_model_and_processor
from retrieval import ConceptStore, SearchEngine, load_gallery, open_image, open_indexed_image


@st.cache_resource
def model_for(model_name):
    return load_model_and_processor(model_name)


@st.cache_resource(max_entries=2)
def gallery_for(path, model_name, cache_stamp):
    return load_gallery(path, embedding_space(model_name))


@st.cache_resource(max_entries=6)
def engine_for(path, model_name, cache_stamp, store_path, store_stamp):
    gallery = gallery_for(path, model_name, cache_stamp)
    return SearchEngine(gallery, ConceptStore(store_path, gallery.space).load())


@st.cache_resource(max_entries=1)
def device_index_for(path, model_name, cache_stamp, device, gallery_identity, _gallery):
    return DeviceIndex(_gallery,device)


def main():
    st.set_page_config(page_title="Frozen Concept Search", layout="wide")
    st.title("Frozen Concept Search")
    model_name = st.sidebar.selectbox("Encoder", list(CHECKPOINTS))
    demo_index = Path(".artifacts/demo/gallery.npz")
    index_default = demo_index if demo_index.is_file() and not Path("data/gallery.npz").is_file() else Path("data/gallery.npz")
    store_default = ".artifacts/demo/concepts.sqlite" if index_default == demo_index else "data/concepts.sqlite"
    path = Path(st.sidebar.text_input("Gallery index", index_default.as_posix()))
    store_path = Path(st.sidebar.text_input("Concept database", store_default)).resolve()
    search_device = st.sidebar.selectbox("Catalog scoring device", ("cpu","cuda") if torch.cuda.is_available() else ("cpu",))
    if not path.is_file():
        st.info("Run python demo.py for a sample catalog, or index your own photos with cache_gallery.py.")
        return
    try:
        stat = path.stat()
        store_stamp = store_path.stat().st_mtime_ns if store_path.exists() else None
        resolved = str(path.resolve())
        stamp = (stat.st_mtime_ns, stat.st_size)
        engine = engine_for(resolved, model_name, stamp, str(store_path), store_stamp)
    except (ValueError, KeyError, OSError, RuntimeError, sqlite3.Error) as error:
        st.error(str(error))
        return
    if engine.concepts:
        st.sidebar.write("Registered concepts")
        st.sidebar.write(", ".join(concept.name for concept in engine.concepts))
    else:
        st.sidebar.caption("No concepts registered for this encoder.")
    mode = st.sidebar.radio("Query by", ("Text", "Image"))
    with st.form("search"):
        text = st.text_input("Search images", key="search_text") if mode == "Text" else None
        upload = st.file_uploader("Search with an image", type=["png", "jpg", "jpeg", "webp", "bmp"]) if mode == "Image" else None
        method = st.selectbox("Scoring", ("blend", "base", "centroid", "kernel"), disabled=mode == "Image")
        if search_device=="cuda" and method=="kernel" and mode=="Text":
            st.caption("Kernel scoring uses the CPU.")
        weight = st.slider("Memory weight", 0.0, 2.0, 0.25, 0.05, disabled=mode == "Image")
        top_k = st.number_input("Results", min_value=1, max_value=64, value=16)
        submitted = st.form_submit_button("Search")
    if not submitted:
        return
    try:
        with st.spinner("Searching the catalog"):
            model, processor, _ = model_for(model_name)
            image = open_image(upload) if upload else None
            use_cuda = search_device=="cuda" and (mode=="Image" or method!="kernel")
            index = device_index_for(resolved,model_name,stamp,search_device,id(engine.gallery),engine.gallery) if use_cuda else None
            selected_method = "base" if mode=="Image" else method
            result = engine.search(model, processor, text=text, image=image, top_k=int(top_k), method=selected_method, weight=weight, index=index)
    except (ValueError, OSError, RuntimeError) as error:
        st.error(str(error))
        return
    st.caption(f"{result.eligible_count:,} eligible images · Memory: {', '.join(result.routed) or 'none'}")
    if result.effective_query and result.effective_query != text:
        st.caption(f"Encoded query: {result.effective_query}")
    for start in range(0, len(result.hits), 4):
        for column, (asset, score) in zip(st.columns(4), result.hits[start:start+4]):
            try:
                preview = ImageOps.contain(open_indexed_image(asset), (640, 640))
                column.image(preview, caption=f"{Path(asset.path).name} · {score:.3f}", width="stretch")
            except (OSError, ValueError):
                column.warning(f"Image missing or changed since indexing: {Path(asset.path).name}")


if __name__ == "__main__":
    main()
