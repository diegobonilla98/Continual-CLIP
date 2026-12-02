import json

from threadpoolctl import threadpool_limits

from research.reader_diagnosis.food_study import ROOT, confirm


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        confirm(json.loads((ROOT / "food_manifest.json").read_bytes()))
