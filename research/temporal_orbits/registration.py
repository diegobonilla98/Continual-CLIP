import json
import time

import numpy as np
import torch

from encoder_utils import CLIP, load_model_and_processor
from research.temporal_orbits.data import CACHE, ROOT
from research.temporal_orbits.features import hidden, spatial_path
from research.temporal_orbits.readout import area, enroll


def measure():
    registered = json.loads((ROOT / "enrolled.json").read_bytes())["False"]
    rows = {r["sha256"]: r for r in json.loads((ROOT / "manifest.json").read_bytes())}
    keys = registered["support"]
    labels = np.array([1 if rows[k]["label"] in (3, 5) else -1 for k in keys])
    model, processor, device = load_model_and_processor(CLIP)
    if device.type == "cuda":
        model.half()
    mean = torch.tensor(processor.image_processor.image_mean, device=device)[None, :, None, None]
    std = torch.tensor(processor.image_processor.image_std, device=device)[None, :, None, None]
    neutral, _ = hidden(model, np.zeros((1, 128, 128, 3), np.uint8), mean, std)
    elapsed = []
    for repeat in range(12):
        start = time.perf_counter()
        views = []
        for k in keys:
            f = np.load(CACHE / "frames" / (k + ".npy"), allow_pickle=False)
            pairs = []
            for view in (f, f[:, :, ::-1]):
                tokens = torch.cat([hidden(model, view[i:i+24], mean, std)[0] for i in range(0, len(view), 24)])
                weights = (tokens-neutral).norm(dim=-1).reshape(len(f), 7, 7).cpu().numpy()
                pairs.append(area(spatial_path(weights)))
            views.append(pairs)
        program = enroll(np.array(views), labels)
        program.save(CACHE / "warm_registration.npz")
        elapsed.append(time.perf_counter()-start)
    assert program.parity == registered["parity"] and np.allclose(program.direction, registered["weights"])
    result = dict(recordings=3, frames_per_clip=48, views_per_clip=2, first_seconds=elapsed[0],
                  warm_seconds_median_p95=np.quantile(elapsed[1:], [.5, .95]).tolist(),
                  warmed_runs=len(elapsed)-1, scope="binned frames from local cache through saved program")
    (ROOT / "registration_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(result)


if __name__ == "__main__":
    with torch.inference_mode():
        measure()
