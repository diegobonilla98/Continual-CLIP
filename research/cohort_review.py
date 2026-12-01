import hashlib
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

from research.validate_cohort import require, validate


ROOT = Path(__file__).resolve().parent
DESIGN = Path("data/prospective_design.json")
MEDIA_ROOT = Path("data/prospective_media")
WORKSPACE = Path("data/prospective_review")
LOCKED = Path("data/prospective_manifest.json")
CREDITS = Path("data/prospective_review_admin/credits.json")
MODE = "prepare"
REVIEWERS = ("reviewer-1.json","reviewer-2.json")
ADJUDICATION = Path("adjudication.json")
TEMPLATE = ROOT/"cohort_rater.html"
VALID_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}")


def canonical_json(data):
    return json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode("utf-8")


def digest(data):
    return hashlib.sha256(canonical_json(data)).hexdigest()


def file_sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def safe_media_path(root, relative):
    location = (root/relative).resolve()
    require(location.is_relative_to(root.resolve()) and location.is_file(),f"Missing or out-of-root asset {relative!r}")
    return location


def query_pairs(design):
    pools = defaultdict(set)
    for asset in design["gallery"]:
        pools[asset["partition"]].add(asset["id"])
    pairs = {}
    for query in design["queries"]:
        key = query["id"]
        pool = pools[query["partition"]]
        selected = query.get("candidates",sorted(pool))
        require(key not in pairs and bool(VALID_ID.fullmatch(key)),f"Duplicate or invalid query ID {key}")
        require(bool(selected) and len(set(selected))==len(selected) and set(selected)<=pool,f"Invalid candidates for query {key}")
        pairs[key] = sorted(selected)
    require(bool(pairs),"No review queries in the design")
    return pairs


def prepare(design, media_root, output, credits_path=None):
    require(design["schema"]==2,"The review design needs schema 2")
    pairs = query_pairs(design)
    required = {asset for selected in pairs.values() for asset in selected}
    gallery = {asset["id"]:asset for asset in design["gallery"]}
    require(len(gallery)==len(design["gallery"]),"Gallery contains repeated asset IDs")
    target = output/"images"
    target.mkdir(parents=True,exist_ok=True)
    paths = {}
    credits = {}
    for identifier in sorted(required):
        require(bool(VALID_ID.fullmatch(identifier)),f"Invalid asset ID {identifier}")
        record = gallery[identifier]
        source = safe_media_path(media_root,record["path"])
        sha = file_sha256(source)
        require(sha==record["sha256"],f"Review image does not match recorded SHA-256: {identifier}")
        name = f"photo-{sha[:24]}"+source.suffix.lower()
        require(source.suffix.lower() in {".jpg",".jpeg",".png",".webp"},f"Unsupported review asset extension: {identifier}")
        local = target/name
        if not local.is_file() or file_sha256(local)!=sha:
            shutil.copyfile(source,local)
        paths[identifier] = "images/"+name
        credits[name] = {key:record.get(key,"") for key in ("source_url","credit","license","license_url")}
    views = [{"id":q["id"],"text":q["text"],"assets":pairs[q["id"]]} for q in design["queries"]]
    payload = dict(schema=1,design_sha256=digest(design),queries=views,images=paths,mode="relevance")
    write_packet(payload,output)
    credits_path = credits_path if credits_path is not None else output/"credits.json"
    credits_path.parent.mkdir(parents=True,exist_ok=True)
    credits_path.write_bytes(canonical_json(credits))
    return {"queries":len(views),"assets":len(required),"judgments_per_reviewer":sum(map(len,pairs.values())),
            "design_sha256":payload["design_sha256"]}


def write_packet(payload, output):
    output.mkdir(parents=True,exist_ok=True)
    disconnected = canonical_json(payload).decode("utf-8").replace("<","\\u003c")
    page = TEMPLATE.read_text(encoding="utf-8").replace("PACKET_DATA",disconnected)
    (output/"index.html").write_text(page,encoding="utf-8")


def read_votes(votes, expected, design_sha):
    require(votes["schema"]==1 and votes["design_sha256"]==design_sha,f"Review does not match the frozen design ({votes.get('reviewer','')})")
    reviewer = votes["reviewer"].strip()
    require(bool(reviewer),"A reviewer ID is required")
    judgments = votes["judgments"]
    require(set(judgments)==set(expected),f"{reviewer} has unanswered or additional queries")
    for key, assets in expected.items():
        grades = judgments[key]
        require(set(grades)==set(assets),f"{reviewer} has unanswered or additional items for {key}")
        require(all(type(value) is int and 0<=value<=3 for value in grades.values()),f"{reviewer} has an invalid grade for {key}")
    return reviewer,judgments


def merge(design, first, second, adjudication=None):
    pairs = query_pairs(design)
    design_sha = digest(design)
    reviewer_one,first_grades = read_votes(first,pairs,design_sha)
    reviewer_two,second_grades = read_votes(second,pairs,design_sha)
    require(reviewer_one.casefold()!=reviewer_two.casefold(),"Use two distinct independent reviewer IDs")
    conflicts = {key:[asset for asset in ids if first_grades[key][asset]!=second_grades[key][asset]] for key,ids in pairs.items()}
    conflicts = {key:ids for key,ids in conflicts.items() if ids}
    if conflicts and adjudication is None:
        return None,conflicts
    final = {}
    adjudicator = None
    if conflicts:
        adjudicator,final = read_votes(adjudication,conflicts,design_sha)
        require(adjudicator.casefold() not in {reviewer_one.casefold(),reviewer_two.casefold()},"Adjudication requires a third reviewer ID")
    queries = []
    for row in design["queries"]:
        key = row["id"]
        second_look = final.get(key,{})
        q = {**row,"candidates":pairs[key],"judges":[reviewer_one,reviewer_two],
             "votes":{i:[first_grades[key][i],second_grades[key][i]] for i in pairs[key]},
             "adjudication":second_look,"adjudicator":adjudicator if second_look else None,
             "relevance":{i:second_look.get(i,first_grades[key][i]) for i in pairs[key]}}
        queries.append(q)
    locked = {**design,"queries":queries,"review_receipt":{"design_sha256":design_sha,
              "review_sha256":[digest(first),digest(second)],"adjudication_sha256":digest(adjudication) if conflicts else None}}
    validate(locked)
    return locked,conflicts


def finish_packet(design, workspace, credits_path, locked_path):
    pairs = query_pairs(design)
    needed = {identifier for assets in pairs.values() for identifier in assets}
    names = {r["id"]:f"photo-{r['sha256'][:24]}{Path(r['path']).suffix.lower()}" for r in design["gallery"] if r["id"] in needed}
    for row in design["gallery"]:
        if row["id"] in needed:
            photo = safe_media_path(workspace, "images/"+names[row["id"]])
            require(file_sha256(photo)==row["sha256"], f"Review packet bytes changed: {row['id']}")
    attempts = [json.loads((workspace/name).read_text(encoding="utf-8")) for name in REVIEWERS]
    decision_path = workspace/ADJUDICATION
    decision = json.loads(decision_path.read_text(encoding="utf-8")) if decision_path.is_file() else None
    locked,conflicts = merge(design,*attempts,adjudication=decision)
    if locked is None:
        full = json.loads(credits_path.read_text(encoding="utf-8"))
        disputed = {identifier for ids in conflicts.values() for identifier in ids}
        names = {identifier:names[identifier] for identifier in sorted(disputed)}
        urls = {identifier:"images/"+name for identifier,name in names.items()}
        by_query = {row["id"]:row["text"] for row in design["queries"]}
        views = [{"id":key,"text":by_query[key],"assets":ids} for key,ids in conflicts.items()]
        output = workspace/"adjudication"
        (output/"images").mkdir(parents=True,exist_ok=True)
        for name in names.values():
            shutil.copyfile(workspace/"images"/name,output/"images"/name)
        write_packet(dict(schema=1,design_sha256=digest(design),queries=views,images=urls,mode="adjudication"),output)
        (credits_path.parent/"adjudication_credits.json").write_bytes(canonical_json({name:full[name] for name in names.values()}))
        (credits_path.parent/"disagreements.json").write_bytes(canonical_json(conflicts))
        print(f"{sum(map(len,conflicts.values()))} disagreements awaiting independent adjudication")
        return
    require(not locked_path.exists() or locked_path.read_bytes()==canonical_json(locked),"Locked manifest already exists with different contents")
    locked_path.parent.mkdir(parents=True,exist_ok=True)
    locked_path.write_bytes(canonical_json(locked))
    print(digest(locked))


def main():
    design = json.loads(DESIGN.read_text(encoding="utf-8"))
    if MODE=="prepare":
        print(json.dumps(prepare(design,MEDIA_ROOT,WORKSPACE,CREDITS),indent=2))
        return
    require(MODE=="merge","Choose prepare or merge")
    finish_packet(design,WORKSPACE,CREDITS,LOCKED)


if __name__=="__main__":
    main()
