import json
import time
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.encode import CACHE, ROOT
from research.confirmation.tasks import SEED, splits
from research.final_study.experiment import softmax


BITS = {n: np.array(list(product((0, 1), repeat=n))) for n in (2,3,4)}
TABLES = np.array([t for t in product((0,1), repeat=4)
                   if (t[0]!=t[1] or t[2]!=t[3]) and (t[0]!=t[2] or t[1]!=t[3])], dtype=np.uint8)
N = len(TABLES)
STATES = np.array(list(product(range(N), repeat=3)))
EXPRESSIONS = np.stack([TABLES[g, 2*TABLES[p,BITS[3][:,:2] @ [2,1]] +
                             TABLES[q,BITS[3][:,1:] @ [2,1]]] for p,q,g in STATES])
POLICIES = np.column_stack((STATES[:,1], EXPRESSIONS))
UNIQUE, ASSIGNMENT = np.unique(POLICIES, axis=0, return_inverse=True)


def extend(intermediate, q):
    lookup = BITS[4][:,:3] @ [4,2,1]
    sub = BITS[4][:,2:] @ [2,1]
    idx = 2*intermediate[:,lookup] + TABLES[q][:,sub]
    return np.moveaxis(TABLES[:,idx],0,1).reshape(-1,16).T


def distribution(images, vectors, center, axis, spread):
    data = vectors[images]
    logit = np.clip(3*((data-center) @ axis)/spread,-40,40)
    p = 1/(1+np.exp(-logit))
    return np.where(BITS[images.shape[1]][None],p[:,None],1-p[:,None]).prod(axis=2,dtype=np.float64)


def partition(vectors, parent_images):
    embeddings = vectors[parent_images]
    center = embeddings.mean(axis=0)
    centered = embeddings-center
    leading = np.linalg.eigh(centered @ centered.T)[1][:,-1]
    axis = centered.T @ leading
    axis /= max(np.linalg.norm(axis),1e-8)
    return center, axis, max(np.median(abs(centered @ axis)),1e-6)


def support(pool, cells, rule, rng, omitted=()):
    for _ in range(500):
        cell = np.concatenate([rng.choice(np.flatnonzero((rule==sign)&~np.isin(np.arange(len(rule)),omitted)),2)
                               for sign in (0,1)])
        demand = np.bincount(cells[cell].ravel(),minlength=2)
        if all(n<=len(ids) for n,ids in zip(demand,pool)):
            break
    else:
        raise ValueError("No feasible distinct support")
    draws = [iter(rng.permutation(ids)) for ids in pool]
    return np.array([[next(draws[bit]) for bit in row] for row in cells[cell]]), cell


def likelihood(probabilities, tables, signs):
    predictions = probabilities @ tables
    correct = np.where(signs[:,None],predictions,1-predictions)
    return np.log(.05+.9*correct).sum(axis=0)


def ancestral_log(first, second, relation, signs):
    left, right, child = signs
    return (likelihood(first,TABLES.T,left)[STATES[:,0]] +
            likelihood(second,TABLES.T,right)[STATES[:,1]] +
            likelihood(relation,EXPRESSIONS.T,child))


def enroll(prior, library, train, signs, query):
    logs = likelihood(train,library,signs)
    weights = softmax(np.log(np.maximum(prior,1e-300))+logs)
    return 2*(query @ library @ weights)-1


def episode(rng, classes, vectors):
    p,q = rng.integers(N,size=2)
    for _ in range(100):
        g,h = rng.integers(N,size=2)
        upstream = EXPRESSIONS[(p*N+q)*N+g]
        final = extend(upstream[None],np.array([q]))[:,h]
        if 2 <= upstream.sum() <= 6 and 2 <= final.sum() <= 14:
            break
    else:
        raise ValueError("Could not draw a nondegenerate program")
    original, mid, newer, gallery = list(zip(*[np.split(rng.permutation(ids),[12,21,len(ids)-6]) for ids in classes]))
    previous = [list(ids) for ids in original]
    first, a = support(previous,BITS[2],TABLES[p],rng)
    for cls in (0,1):
        previous[cls] = np.setdiff1d(previous[cls],first)
    second,b = support(previous,BITS[2],TABLES[q],rng)
    relation,c = support(mid,BITS[3],upstream,rng)
    omitted = [int(rng.choice(np.flatnonzero(final==sign))) for sign in (0,1)]
    new,d = support(newer,BITS[4],final,rng,omitted)
    observed = np.concatenate((first.ravel(),second.ravel(),relation.ravel(),new.ravel()))
    assert np.unique(observed).size==len(observed)
    galleries = np.stack([rng.choice(ids,4,replace=False) for ids in gallery])
    query = galleries[BITS[4], np.arange(4)]
    assert not np.intersect1d(observed,query).size
    start = time.perf_counter_ns()
    estimated = partition(vectors, np.r_[first.ravel(),second.ravel()])
    prob = [distribution(data,vectors,*estimated) for data in (first,second,relation,new,query)]
    letters = TABLES[p,a], TABLES[q,b], upstream[c]
    priors = softmax(ancestral_log(*prob[:3],letters))
    compact = np.bincount(ASSIGNMENT,weights=priors)
    thinking = (time.perf_counter_ns()-start)/1e6
    support_prob, query_prob = prob[-2:]
    true = final.astype(bool)
    all_rules = extend(EXPRESSIONS,STATES[:,1])
    library = extend(UNIQUE[:,1:],UNIQUE[:,0])
    assert np.array_equal(all_rules.T.reshape(len(EXPRESSIONS),N,16),library.T.reshape(len(UNIQUE),N,16)[ASSIGNMENT])
    shuffled = rng.permutation(compact)
    truth_rules = extend(upstream[None],np.array([q]))
    outputs = {}
    for shots in (1,2):
        select = np.r_[np.arange(shots),2+np.arange(shots)]
        teach = support_prob[select]
        signs = true[d[select]]
        time_ns = time.perf_counter_ns()
        reused = enroll(np.repeat(compact/N,N),library,teach,signs,query_prob)
        compressed_ms = (time.perf_counter_ns()-time_ns)/1e6
        time_ns = time.perf_counter_ns()
        exact = softmax(ancestral_log(*prob[:3],letters))
        direct = enroll(np.repeat(exact/N,N),all_rules,teach,signs,query_prob)
        flat_ms = (time.perf_counter_ns()-time_ns)/1e6
        assert np.allclose(reused,direct,atol=1e-10)
        values = {"library":reused, "flat_exact":direct,
                  "child_only":enroll(np.ones(all_rules.shape[1])/all_rules.shape[1],all_rules,teach,signs,query_prob),
                  "shuffled":enroll(np.repeat(shuffled/N,N),library,teach,signs,query_prob),
                  "oracle":enroll(np.ones(N)/N,truth_rules,np.eye(16)[d[select]],signs,np.eye(16))}
        outputs[shots] = dict(scores={name:float(((1+np.sign(v[omitted])*(2*true[omitted]-1))/2).mean())
                                      for name,v in values.items()}, compact_ms=compressed_ms,flat_ms=flat_ms)
    return dict(program=[int(v) for v in (p,q,g,h)], shots=outputs, omitted=omitted,
                previous=[data.tolist() for data in (first,second,relation)], new=new.tolist(),
                query=query.tolist(), cells=[data.tolist() for data in (a,b,c,d)], preparing_ms=thinking)


def main():
    with np.load(CACHE / "flowers_features.npz") as arrays:
        vectors, categories = arrays["siglip"], arrays["categories"]
    groups, _ = splits(categories)
    rows = []
    rng = np.random.default_rng(SEED+2001)
    for i,group in enumerate(groups[15:],start=15):
        for repeat in range(4):
            rows.append(dict(block=i,repeat=repeat,group=group.tolist(),
                        **episode(rng,[np.flatnonzero(categories==c) for c in group],vectors)))
    stats = {}
    for shot in (1,2):
        values = {name:[r["shots"][shot]["scores"][name] for r in rows] for name in rows[0]["shots"][shot]["scores"]}
        rng = np.random.default_rng(SEED)
        sample = rng.integers(36,size=(10000,36))
        intervals = {}
        for name in ("child_only","shuffled"):
            block = (np.array(values["library"])-values[name]).reshape(36,4).mean(axis=1)
            intervals[name] = np.quantile(block[sample].mean(axis=1),[.025,.975]).tolist()
        stats[shot] = dict(mean={k:float(np.mean(v)) for k,v in values.items()},pair_interval=intervals,
                           times_ms={key:float(np.median([r["shots"][shot][key] for r in rows]))
                                     for key in ("compact_ms","flat_ms")})
    output = dict(scores=stats, compact_candidate_count=len(UNIQUE)*N,
                  original_candidate_count=len(EXPRESSIONS)*N, trials=rows)
    (ROOT / "reuse_results.json").write_text(json.dumps(output,separators=(",",":"))+"\n",encoding="utf-8",newline="\n")
    print({k:v for k,v in output.items() if k!="trials"},flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
