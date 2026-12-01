import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, embedding_space
from research.benchmark_ilias import make_partitions, ranked_metrics
from research.cache_ilias import MANIFEST, feature_path


OUTPUT = Path(__file__).resolve().parent/"ilias_visual_stream.json"
SEED = 49771
STAGES = (10,100,300)
ORDERS = 10
UNKNOWN_CALIBRATION_SIZE = 350
UNKNOWN_TEST_SIZE = 350
NOMINAL_FPR = .01
WEIGHT = .25


def bound(events,total):
    return float(beta.ppf(.95,events+1,total-events)) if events<total else 1.


def confidence(affinity, method):
    best = affinity.argmax(axis=1)
    peak = affinity[np.arange(len(affinity)),best]
    if method=="peak":
        return best,peak
    second = np.partition(affinity,-2,axis=1)[:,-2]
    return best,peak-second


def calibration(scores, alpha):
    count = len(scores)
    rank = int(np.ceil((count+1)*(1-alpha)))
    return float(np.sort(scores)[min(rank,count)-1])


def replay(data, gallery_label, canonical, query_rows, known, cal_ids, test_ids, seed):
    order = np.random.default_rng(seed).permutation(known)
    images = data["gallery"][query_rows]
    gallery = data["gallery"]
    image_scores = images@gallery.T
    image_scores[np.arange(len(query_rows)),query_rows] = -np.inf
    relevance = gallery_label[None,:]==np.arange(len(query_rows))[:,None]
    relevance[np.arange(len(query_rows)),query_rows] = False
    prototypes = data["support"][canonical]
    appearance = images@prototypes.T
    memory_scores = prototypes@gallery.T
    records = []
    for method in ("peak","margin"):
        first_stage_threshold = None
        old_state = {}
        for size in STAGES:
            active = order[:size]
            pick,strength = confidence(appearance[:,active],method)
            predicted = active[pick]
            threshold = calibration(strength[cal_ids],NOMINAL_FPR)
            first_stage_threshold = threshold if first_stage_threshold is None else first_stage_threshold
            for policy, cutoff in (("size_calibrated",threshold),("frozen",first_stage_threshold)):
                accepted = strength>cutoff
                events = int(accepted[test_ids].sum())
                success = accepted[active] & (predicted[active]==active)
                base_scores = image_scores[active]
                ranked = base_scores+WEIGHT*memory_scores[predicted[active]]*accepted[active,None]
                candidates = relevance[active]
                valid = candidates.any(axis=1)
                ndcg = np.full(size,np.nan)
                ndcg[valid] = ranked_metrics(ranked[valid],candidates[valid])[:,2]
                base = ranked_metrics(base_scores[valid],candidates[valid])[:,2]
                old = ndcg[:STAGES[0]]
                if size==STAGES[0]:
                    old_state[policy] = old.copy()
                old_delta = old-old_state[policy]
                records.append({
                    "bank_size":size,"confidence":method,"policy":policy,"threshold":cutoff,
                    "unknown_queries":len(test_ids),"false_activations":events,
                    "false_accept_rate":events/len(test_ids),"upper_95_for_false_accept_rate":bound(events,len(test_ids)),
                    "known_correctly_routed":float(success.mean()),"known_accepted":float(accepted[active].mean()),
                    "known_baseline_ndcg10":float(base.mean()),"known_routed_ndcg10":float(np.nanmean(ndcg)),
                    "old_cohort_size_for_ndcg10":int(np.isfinite(old_delta).sum()),
                    "old_ndcg10_difference_vs_first_stage":float(np.nanmean(old_delta)),
                })
    return records


def main():
    document = MANIFEST.read_bytes()
    manifest = json.loads(document)
    digest = hashlib.sha256(document).hexdigest()
    canonical,available,_,_,_ = make_partitions(manifest)
    assert len(manifest["concepts"])==1000 and all(available)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(available))
    cal = order[:UNKNOWN_CALIBRATION_SIZE]
    test = order[UNKNOWN_CALIBRATION_SIZE:UNKNOWN_CALIBRATION_SIZE+UNKNOWN_TEST_SIZE]
    known = order[UNKNOWN_CALIBRATION_SIZE+UNKNOWN_TEST_SIZE:]
    assert len(known)==STAGES[-1]
    query_rows = np.array([rng.choice(rows) for rows in available])
    indices = {c:i for i,c in enumerate(manifest["concepts"])}
    label = np.array([indices[r["concept"]] for r in manifest["gallery"]])
    result = {"manifest_sha256":digest,"seed":SEED,"stage_sizes":STAGES,"enrollment_orders":ORDERS,
              "nominal_false_accept_rate":NOMINAL_FPR,"weight":WEIGHT,"unknown_calibration_entities":cal.tolist(),
              "unknown_test_entities":test.tolist(),"query_ids":[manifest["gallery"][i]["id"] for i in query_rows],
              "models":{}}
    for name in CHECKPOINTS:
        with np.load(feature_path(name,digest),allow_pickle=False) as stored:
            data = dict(stored)
        rows = [replay(data,label,canonical,query_rows,known,cal,test,seed) for seed in range(ORDERS)]
        result["models"][name] = {"space":embedding_space(name),"orders":rows}
        print(name,{(r["confidence"],r["policy"]):(r["false_accept_rate"],r["known_correctly_routed"]) for r in rows[0] if r["bank_size"]==STAGES[-1]},flush=True)
        OUTPUT.write_text(json.dumps(result,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
