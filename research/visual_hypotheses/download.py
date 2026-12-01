from huggingface_hub import snapshot_download

from research.visual_hypotheses.enroll import HUB, MODELS


FILES = ("*.safetensors", "*.json", "*.txt", "*.jinja")


def main():
    for tag, model in MODELS.items():
        options = {"local_dir": model["path"]} if tag == "smol" else {"cache_dir": HUB}
        folder = snapshot_download(model["id"], revision=model["revision"], allow_patterns=FILES, **options)
        print(tag, folder, flush=True)


if __name__ == "__main__":
    main()
