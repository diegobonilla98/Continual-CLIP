import json
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from research.temporal_orbits.data import CACHE, ROOT
from research.temporal_orbits.readout import Program, area, centroid, correct, enroll, unit


def load_features():
    rows = [r for r in json.loads((ROOT / "manifest.json").read_bytes()) if r["domain"] == "dvs"]
    fields = defaultdict(list)
    for r in rows:
        with np.load(CACHE / "features" / (r["sha256"] + ".npz")) as f:
            fields["pooled"].append(f["pooled"][0].mean(axis=0))
            for source in ("clip", "pixel"):
                path = f[source]
                fields[source + "_area"].append(area(path))
                fields[source + "_end"].append(path[:, -1] - path[:, 0])
                fields[source + "_mean"].append(path.mean(axis=1))
                if source == "clip":
                    trace = path[0] - path[0].mean(axis=0)
                    fields["trace"].append(unit(trace.flatten()).reshape(trace.shape))
                else:
                    winding = area(path[0, :, :2]).item()
                    fields["winding"].append([winding, winding * np.sign(path[0, :, 0].mean())])
    return rows, {k: np.stack(v) for k, v in fields.items()}


def truth(cells, relative):
    direction = np.where(np.isin(cells, [3, 5]), 1, -1)
    return direction * np.where((cells >= 5) & relative, -1, 1)


def experiment():
    rows, f = load_features()
    cells = np.array([r["label"] for r in rows])
    users = np.array([r["user"] for r in rows])
    test = np.array([i for i, r in enumerate(rows) if r["split"] == "test"])
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r["split"] == "train":
            groups[(r["user"], r["light"])].append(i)
    assert not set(users[test]) & {k[0] for k in groups}
    trace = f["trace"]
    template = np.max(np.stack([trace[test].reshape(len(test), -1) @ np.roll(trace, t, axis=1).reshape(len(trace), -1).T
                                for t in range(trace.shape[1])]), axis=0)
    records, programs = [], {}
    for group, indices in sorted(groups.items()):
        if sorted(cells[indices]) != [3, 4, 5, 6]:
            raise ValueError(f"Incomplete or ambiguous training session {group}")
        for missing in range(3, 7):
            train = [i for i in indices if cells[i] != missing]
            for relative in (False, True):
                labels = truth(cells[train], relative)
                y = truth(cells[test], relative)
                scores = {"pooled": centroid(f["pooled"][train], labels, f["pooled"][test]),
                          "phase_template": template[:, train][:, labels == 1].mean(axis=1) -
                                            template[:, train][:, labels == -1].mean(axis=1)}
                parities = {}
                for source in ("clip", "pixel"):
                    for mode in ("area", "end", "mean"):
                        name = source + "_" + mode
                        view = f[name]
                        prog = enroll(view[train], labels)
                        scores[name] = prog.score(view[test])
                        parities[name] = prog.parity
                        if mode == "area":
                            scores[name + "_ordinary"] = centroid(view[train, 0], labels, view[test, 0])
                            other = enroll(view[train], labels, -prog.parity)
                            scores[name + "_opposite"] = other.score(view[test])
                            if not programs.get(str(relative)) and source == "clip":
                                path = CACHE / f"program_{relative}.npz"
                                prog.save(path)
                                restored = Program.load(path)
                                assert np.array_equal(restored.score(view[test]), scores[name])
                                programs[str(relative)] = dict(parity=prog.parity, support=[rows[j]["sha256"] for j in train],
                                                               weight_bytes=prog.direction.nbytes, file_bytes=path.stat().st_size,
                                                               weights=prog.direction.tolist())
                for j, name in enumerate(("coordinate_winding", "coordinate_body_winding")):
                    s = np.sign(f["winding"][:, j])
                    scores[name] = s[test] * np.sign(np.sum(s[train] * labels))
                for user in sorted(set(users[test])):
                    mask = users[test] == user
                    per_cell = {}
                    for name, value in scores.items():
                        accuracy = correct(value, y)
                        per_cell[name] = [float(accuracy[mask & (cells[test] == c)].mean()) for c in range(3, 7)]
                    records.append(dict(teacher=group, missing=missing, relative=relative, user=int(user),
                                        selected=parities, accuracy=per_cell))
    summary = {}
    for relative in (False, True):
        group = [r for r in records if r["relative"] == relative]
        result = {}
        for name in group[0]["accuracy"]:
            people = []
            for user in sorted(set(users[test])):
                person = [r for r in group if r["user"] == user]
                withheld = [r["accuracy"][name][r["missing"] - 3] for r in person]
                macro = [np.mean(r["accuracy"][name]) for r in person]
                people.append([float(np.mean(withheld)), float(np.mean(macro))])
            values = np.asarray(people)
            rng = np.random.default_rng(20261201)
            draws = values[rng.integers(len(values), size=(10000, len(values)))].mean(axis=1)
            result[name] = dict(withheld=float(values[:, 0].mean()), macro=float(values[:, 1].mean()),
                                by_test_user=people, withheld_interval=np.quantile(draws[:, 0], [.025, .975]).tolist())
        result["clip_reflection_even_fraction"] = np.mean([r["selected"]["clip_area"] == 1 for r in group])
        summary["limb_relative" if relative else "world"] = result
    for name, obj in (("gesture_results", summary), ("gesture_episodes", records), ("enrolled", programs)):
        (ROOT / f"{name}.json").write_text(json.dumps(obj, indent=2 if name != "gesture_episodes" else None) + "\n", encoding="utf-8", newline="\n")
    print({k: {m: round(v["withheld"], 3) for m, v in scores.items() if isinstance(v, dict)}
           for k, scores in summary.items()})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        experiment()
