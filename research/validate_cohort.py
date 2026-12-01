import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path

from retrieval import tokens


MANIFEST_PATH = Path("data/prospective_manifest.json")
SPLIT_FIELDS = ("support", "gallery")
INSTANCE_FIELDS = ("physical_instance", "physical_instances")
PRIMARY_QUERY_KIND = "known_name"
QUERY_ARITY = {"known_name": 1, "invented_name": 1, "hidden_modifier": 1, "two_entity": 2, "ordinary": 0, "unknown": 0}
QUERY_TYPES = {*QUERY_ARITY, "no_result"}
TEXT_VIEWS = {"requested","coarse","detailed"}
MIN_MATCHED_CONTROL_GROUPS = 2
MIN_TEST_IDENTITIES = 30
REVIEW_STAGE_PARTITIONS = {"development_review": "development", "heldout_review": "test", "confirmation_review": "confirmation"}
REVIEW_ROWS = ("concepts", *SPLIT_FIELDS, "queries")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def canonical_digest(value):
    content = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def grade(value):
    return type(value) is int and 0<=value<=3


def capture_start(record):
    has_date = "captured" in record
    has_window = "capture_window" in record
    require(has_date != has_window, "Provide one exact capture date or one sourced capture window")
    if has_date:
        return date.fromisoformat(record["captured"])
    window = record["capture_window"]
    require(isinstance(window, dict) and set(window) == {"earliest", "latest", "earliest_source", "latest_source"},
            "A capture window needs both dates and their evidence URLs")
    require(all(isinstance(window[field], str) and window[field].startswith("https://")
                for field in ("earliest_source", "latest_source")), "Capture window evidence must use HTTPS URLs")
    earliest, latest = date.fromisoformat(window["earliest"]), date.fromisoformat(window["latest"])
    require(earliest <= latest, "Capture window dates are reversed")
    return earliest


def validate_instance_groups(items):
    groups = {}
    for item in items:
        single, multiple = (field in item for field in INSTANCE_FIELDS)
        if not single and not multiple:
            continue
        require(not (single and multiple), f"Use one physical instance field for {item['id']}")
        instances = [item["physical_instance"]] if single else item["physical_instances"]
        require(isinstance(instances, list) and instances and all(isinstance(value, str) and value.strip() for value in instances),
                f"Invalid physical instance for {item['id']}")
        keys = {value.strip().casefold() for value in instances}
        require(len(keys) == len(instances), f"Repeated physical instance in {item['id']}")
        for key in sorted(keys):
            group = item["group"]
            require(groups.setdefault(key, group) == group, f"Physical instance appears in several capture groups: {key}")


def validate_independent_votes(query):
    key = query["id"]
    fields = query["model_text"]
    require(query["kind"] in QUERY_TYPES and set(fields)==TEXT_VIEWS and all(isinstance(t,str) and t.strip() for t in fields.values()),
            f"Invalid query type or frozen text variants for {key}")
    judged = query["relevance"]
    votes = query["votes"]
    reviewers = {x.strip().casefold() for x in query["judges"]}
    require(len(query["judges"])==len(reviewers)==2 and "" not in reviewers,f"Query {key} needs two distinct reviewer IDs")
    require(set(judged)==set(query["candidates"])==set(votes),f"Query {key} is not fully graded on its frozen pool")
    require(all(len(r)==2 and all(grade(v) for v in r) for r in votes.values()),f"Invalid individual scores for {key}")
    conflicts = {i for i,v in votes.items() if v[0]!=v[1]}
    resolutions = query["adjudication"]
    require(set(resolutions)==conflicts and all(grade(v) for v in resolutions.values()),f"Unresolved reviewer disagreement for {key}")
    if conflicts:
        adjudicator = str(query["adjudicator"] or "").strip().casefold()
        require(adjudicator and adjudicator not in reviewers,f"Query {key} needs distinct adjudication")
    require(judged=={i:resolutions.get(i,v[0]) for i,v in votes.items()},f"Query {key} does not match review decisions")
    if query["kind"]=="no_result":
        require(not any(v>=2 for v in judged.values()),f"No-result query {key} has a relevant item")


def validate_receipt(document, stage):
    receipt = document["review_receipt"]
    if "waves" not in receipt:
        ballot_hashes = receipt["review_sha256"]
        require(sha256(receipt["design_sha256"]) and len(ballot_hashes)==2 and len(set(ballot_hashes))==2 and all(map(sha256,ballot_hashes)),
                "Missing frozen design and independent judgment receipts")
        has_adjudication = any(q["adjudication"] for q in document["queries"])
        if has_adjudication:
            require(sha256(receipt["adjudication_sha256"]),"Missing adjudication receipt")
        if "handoff" in receipt:
            handoff = receipt["handoff"]
            exports = handoff["review_exports_sha256"]
            require(sha256(handoff["design_sha256"]) and len(exports) == 2 and len(set(exports)) == 2 and all(map(sha256, exports)),
                    "Missing independent handoff export hashes")
            require(sha256(handoff.get("adjudication_export_sha256")) if has_adjudication else "adjudication_export_sha256" not in handoff,
                    "Invalid handoff adjudication export hash")
        return
    require(stage=="prospective" and bool(receipt["waves"]), "Only the assembled study can hold component receipts")
    entries = {key: {row["id"]:row for row in document[key]} for key in REVIEW_ROWS}
    covered = {key: [] for key in REVIEW_ROWS}
    used = set()
    for component in receipt["waves"]:
        header = component["header"]
        checksum = component["locked_sha256"]
        require(header.get("study_stage") in REVIEW_STAGE_PARTITIONS and set(header).isdisjoint(REVIEW_ROWS)
                and header.get("schema")==2 and "waves" not in header["review_receipt"], "Invalid review wave header")
        require(checksum not in used and header["checkpoint_cutoff"]==document["checkpoint_cutoff"], "Repeated wave or incompatible cutoff")
        used.add(checksum)
        wave = dict(header)
        for key in REVIEW_ROWS:
            identifiers = component["ids"][key]
            require(set(identifiers) <= entries[key].keys(), f"Unknown {key} entry in review wave")
            covered[key].extend(identifiers)
            wave[key] = [entries[key][identifier] for identifier in identifiers]
        require(canonical_digest(wave)==checksum, "A frozen review wave changed during assembly")
        validate(wave)
    require(all(sorted(covered[key])==sorted(entries[key]) for key in REVIEW_ROWS), "Review waves must account for each entry exactly once")


def validate(document):
    require(document["schema"] in {1,2}, "Unknown prospective manifest schema")
    reviewed = document["schema"]==2
    stage = document.get("study_stage", "prospective")
    require(stage=="prospective" or (reviewed and stage in REVIEW_STAGE_PARTITIONS), "Unknown study stage")
    if reviewed:
        validate_receipt(document, stage)
    cutoff = date.fromisoformat(document["checkpoint_cutoff"])
    concepts = {row["id"]:row for row in document["concepts"]}
    require(len(concepts) == len(document["concepts"]), "Concept IDs must be unique")
    availability = {key:date.fromisoformat(c["first_available"]) for key,c in concepts.items()}
    require(all(first > cutoff for first in availability.values()),
            "Every emerging referent needs a first-availability date after checkpoint cutoff")
    require(all(c["family"] and c["evidence_url"].startswith("https://") for c in concepts.values()),
            "Every concept needs a family and primary date evidence")
    for key, concept in concepts.items():
        require(key not in concept.get("matched_control_ids", ()), f"Concept {key} cannot be its own matched control")
        if "excluded_aliases" in concept:
            exclusions = concept["excluded_aliases"]
            require(isinstance(exclusions, list) and all(isinstance(alias, str) and tokens(alias) for alias in exclusions),
                    f"Invalid excluded aliases for {key}")
            registered = {tokens(alias) for alias in (concept["name"], *concept.get("aliases", ()))}
            require(registered.isdisjoint(tokens(alias) for alias in exclusions), f"Registered and excluded aliases overlap for {key}")
        if "public_disclosure" in concept:
            disclosure = date.fromisoformat(concept["public_disclosure"])
            require(cutoff < disclosure <= availability[key],
                    f"Public design disclosure must follow the checkpoint cutoff and precede or match acquisition: {key}")
            require(str(concept.get("disclosure_url", "")).startswith("https://"),
                    f"Public design disclosure requires a source: {key}")
    statuses = {"development","test","confirmation"}
    partitions = {c["partition"] for c in concepts.values()}
    require(partitions <= statuses, "Invalid concept partition")
    if stage in REVIEW_STAGE_PARTITIONS:
        require(partitions=={REVIEW_STAGE_PARTITIONS[stage]}, f"Review stage {stage} has unexpected partitions")
    else:
        require({"development","test"} <= partitions, "Distinct development and test concepts are required")
    validate_instance_groups(item for role in SPLIT_FIELDS for item in document[role])
    ids = {}
    group_partition = {}
    hash_partition = {}
    original_hashes = set()
    captured_dates = {}
    for split in SPLIT_FIELDS:
        for item in document[split]:
            key = item["id"]
            digest = item["sha256"]
            scope = (item["partition"],split)
            require(key not in ids, f"Duplicate image ID {key}")
            require(item["partition"] in partitions, f"Invalid partition for {key}")
            require(sha256(digest), f"Invalid SHA-256 for {key}")
            if reviewed:
                require(digest not in hash_partition,f"Repeated image content in reviewed manifest: {key}")
                original = item.get("original_sha256",digest)
                require(sha256(original) and original not in original_hashes,f"Repeated or invalid original image digest: {key}")
                original_hashes.add(original)
            require(item["group"] and item["source_url"].startswith("https://") and item["license"], f"Missing source metadata for {key}")
            captured = capture_start(item)
            labels = item["concepts"]
            control = item.get("control_id")
            require(not control or (split=="gallery" and not labels),
                    f"Invalid hard-control role for {key}")
            if control in concepts:
                require(concepts[control]["partition"] == item["partition"], f"Hard control {key} crosses evaluation partitions")
                require(captured >= availability[control], f"Hard control {key} predates its known referent")
            require(split=="gallery" or item.get("support_eligible", True), f"Gallery-only photo {key} cannot appear in enrollment")
            if not reviewed or split=="support" or labels:
                require(captured > cutoff, f"Item {key} predates the prospective cutoff")
            for index,group in ((group_partition,item["group"]),(hash_partition,digest)):
                require(index.setdefault(group,scope)==scope, f"Source group or content crosses enrollment, gallery or evaluation partitions: {group}")
            require(all(c in concepts for c in labels), f"Unknown concept label for {key}")
            require(all(concepts[c]["partition"]==item["partition"] for c in labels),f"Item {key} leaks a concept across partitions")
            require(all(captured >= availability[c] for c in labels), f"Item {key} predates its referent")
            require(split=="gallery" or len(labels)==1, f"Support {key} needs a single target label")
            ids[key] = split,item
            captured_dates[key] = captured
    support_groups = {concept:set() for concept in concepts}
    for item in document["support"]:
        support_groups[item["concepts"][0]].add(item["group"])
    for concept,groups in support_groups.items():
        require(len(groups)>=5, f"Concept {concept} requires five independent enrollment groups")
    seen = set()
    counts = Counter()
    for query in document["queries"]:
        key = query["id"]
        require(key not in seen and query["text"].strip(), f"Duplicate or blank query {key}")
        seen.add(key)
        partition = query["partition"]
        concept_ids = query["concepts"]
        require(partition in partitions and all(c in concepts and concepts[c]["partition"]==partition for c in concept_ids),
                f"Query {key} references an invalid partition or concept")
        relevant = query["relevance"]
        require(all(p in ids and ids[p][0]=="gallery" and ids[p][1]["partition"]==partition for p in relevant),
                f"Query {key} has an out-of-pool judgment")
        require(len(query["judges"])==len(set(query["judges"])) and len(query["judges"])>=2,
                f"Query {key} requires independent judgments")
        require(all(map(grade,relevant.values())),f"Invalid relevance grade for {key}")
        if reviewed:
            validate_independent_votes(query)
            require(len(set(concept_ids))==len(concept_ids)==QUERY_ARITY.get(query["kind"],len(concept_ids)),
                    f"Query {key} has an invalid number of distinct targets")
            if query["kind"]==PRIMARY_QUERY_KIND:
                name = tokens(concepts[concept_ids[0]]["name"])
                requested = tokens(query["model_text"]["requested"])
                require(bool(name) and any(requested[start:start+len(name)]==name for start in range(len(requested)-len(name)+1)),
                        f"Primary query {key} must use the declared real model name")
                controls = set(concepts[concept_ids[0]].get("matched_control_ids", []))
                if controls:
                    matched = {ids[p][1]["group"] for p,value in relevant.items()
                               if value==0 and ids[p][1].get("control_id") in controls}
                    require(len(matched)>=MIN_MATCHED_CONTROL_GROUPS,
                            f"Query {key} needs two independent judged matched control groups")
        counts[(partition,"queries")] += 1
        if concept_ids:
            if not reviewed or query["kind"]!="no_result":
                threshold = 2 if reviewed else 1
                positive_items = [p for p,value in relevant.items() if value>=threshold]
                groups = {ids[p][1]["group"] for p in positive_items}
                require(len(groups)>=2,f"Query {key} requires relevant images from two independent groups")
                if reviewed:
                    require(any(value==0 for value in relevant.values()),f"Query {key} needs a judged irrelevant item")
                    boundary = max(availability[c] for c in concept_ids)
                    require(all(captured_dates[p]>=boundary for p in positive_items), f"A relevant image predates a target in query {key}")
                if not reviewed or query["kind"]==PRIMARY_QUERY_KIND:
                    for concept in concept_ids:
                        counts[(concept,"discovery_queries")] += 1
    discovery = "real-name discovery judgments for the primary endpoint" if reviewed else "discovery judgments"
    for concept in concepts:
        require(counts[concept,"discovery_queries"]>0,f"Concept {concept} has no {discovery}")
    return {"concepts":dict(Counter(c["partition"] for c in concepts.values())),
            "images":{split:len(document[split]) for split in SPLIT_FIELDS},
            "queries":{partition:counts[partition,"queries"] for partition in sorted(statuses)}}


def main():
    content = MANIFEST_PATH.read_bytes()
    summary = validate(json.loads(content))
    print(json.dumps(dict(summary,manifest_sha256=hashlib.sha256(content).hexdigest()),indent=2))


if __name__ == "__main__":
    main()
