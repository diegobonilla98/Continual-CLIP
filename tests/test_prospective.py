import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from research.assemble_prospective_study import assemble, stage_media
from research.benchmark_club_world_cup import evaluate as evaluate_club_world_cup
from research.benchmark_paris_cauldron import evaluate as evaluate_event_states
from research.benchmark_pico_2_print_control import IDENTITY as PICO_2, score_views as score_print_views
from research.benchmark_prospective import FIXED_NAME_BLEND, GRID, audit_development_selection, evaluate_partitions, identity_capture_blocks, identity_means, matched_capture_pairs, paired_interval, primary_capture_blocks, reference_license_sensitivity, sample_efficiency, score_cases, support_bank, verify_checkpoint_provenance
from research.build_named_product_review import stage_photo
from research.build_club_world_cup_study import FIXTURES as CLUB_WORLD_CUP_FIXTURES, NAME as CLUB_WORLD_CUP_NAME
from research.build_club_world_cup_study import SELECTION as CLUB_WORLD_CUP_SELECTION, validate_selection as validate_club_world_cup
from research.bundle_prospective_review import ADJUDICATION, BALLOTS, archive, changed_grades, finish, make_packet, recover_ballots, reviewed_handoff, save_handoff
from research.cohort_review import canonical_json, finish_packet, digest, file_sha256, merge, prepare
from research.prepare_pico_2_print_control import make_views as make_print_views
from research.validate_cohort import validate
from retrieval import Concept, unit


def fixture(directory):
    design = dict(schema=2,checkpoint_cutoff="2023-12-31",concepts=[],support=[],gallery=[],queries=[])
    vectors = {}
    language = {}
    for split in ("development","test"):
        gallery = []
        for subject in ("a","b"):
            identity = split+"-"+subject
            design["concepts"].append(dict(id=identity,name=identity,partition=split,first_available="2024-05-01",
                                           family="device",evidence_url="https://example.test/release"))
            vector = unit([1.,0.]) if subject=="a" else unit([0.,1.])
            for role,count in (("support",5),("gallery",2)):
                for variant in range(count):
                    key = f"{identity}-{role}-{variant}"
                    path = directory/(key+".png")
                    color = tuple(hashlib.sha256(key.encode()).digest()[:3])
                    Image.new("RGB",(32,32),color=color).save(path)
                    record = dict(id=key,path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  group=key,partition=split,concepts=[identity],captured="2025-01-03",
                                  source_url="https://example.test/photo",license="CC0")
                    design[role].append(record)
                    vectors[key] = vector
                    if role=="gallery":
                        gallery.append(key)
            language[identity+" displayed"] = unit(vector[::-1]+0.1)
        for subject in ("a","b"):
            identity = split+"-"+subject
            prompt = identity+" displayed"
            query = dict(id=identity,concepts=[identity],partition=split,kind="known_name",text=prompt,
                         model_text=dict(requested=prompt,coarse=prompt,detailed=prompt),candidates=gallery[:])
            design["queries"].append(query)
    answers = {q["id"]:{p:3 if p.startswith(q["id"]+"-") else 0 for p in q["candidates"]} for q in design["queries"]}
    votes = [{"schema":1,"design_sha256":digest(design),"reviewer":id,"judgments":copy.deepcopy(answers)} for id in ("first","second")]
    return design,votes,vectors,language


class ProspectiveTests(unittest.TestCase):
    def test_club_world_cup_schedule_uses_local_fixture_dates_and_ignores_labels(self):
        fixtures = json.loads(CLUB_WORLD_CUP_FIXTURES.read_bytes())
        selection = json.loads(CLUB_WORLD_CUP_SELECTION.read_bytes())
        validate_club_world_cup(selection, fixtures)
        incorrect = copy.deepcopy(selection)
        next(row for row in incorrect if row.get("match_number") == 19)["captured"] = "2025-06-20"
        with self.assertRaisesRegex(ValueError, "Official match does not match the capture metadata"):
            validate_club_world_cup(incorrect, fixtures)
        repeated = {**selection[0], "id": "second-venue-view", "group": "other-view"}
        with self.assertRaisesRegex(ValueError, "one photograph per official tournament fixture"):
            validate_club_world_cup([*selection, repeated], fixtures)

        identity = "cup-2025"
        roles = {role: [{**row, "sha256": row["source_sha256"], "concepts": [] if "control_id" in row else [identity]}
                        for row in selection if row["role"] == role] for role in ("support", "gallery")}
        prompts = {"requested": CLUB_WORLD_CUP_NAME, "coarse": "soccer", "detailed": "professional soccer tournament"}
        design = {**roles, "concepts": [{"id": identity, "name": CLUB_WORLD_CUP_NAME}], "queries": [{"model_text": prompts}]}
        unit_feature = np.array([1., 0.])
        features = {row["id"]: unit_feature for row in selection}
        language = {text: unit_feature for text in prompts.values()}
        result = evaluate_club_world_cup(design, selection, fixtures, features, language)
        policies = result["policies"]
        self.assertEqual(policies["calendar_only"]["same_window_match_pair_accuracy"], .5)
        self.assertEqual(policies["date_and_venue_fixture_join"]["average_precision"], 1.)
        self.assertEqual([result["fixed_blend_shot_curve"][str(n)]["subsets"] for n in (1, 2, 3, 5)], [5, 10, 10, 1])
        matched = copy.deepcopy(selection)
        competing = next(row for row in matched if row["id"] == "gold-cup-austin")
        competing["venue"] = "Lumen Field"
        counterfactual = evaluate_club_world_cup(design, matched, fixtures, features, language)
        self.assertEqual(counterfactual["policies"]["date_and_venue_fixture_join"]["scores"][competing["id"]], 1.)
        self.assertLess(counterfactual["policies"]["date_and_venue_fixture_join"]["average_precision"], 1.)

    def test_prospective_checkpoints_match_verified_bytes_and_cutoff(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.safetensors"
            path.write_bytes(b"test artifact")
            record = {"pinned_weights_revision": "frozen", "earlier_release_date": "2023-12-19",
                      "pinned_weights_sha256": file_sha256(path)}
            with patch("research.benchmark_prospective.try_to_load_from_cache", return_value=str(path)):
                verify_checkpoint_provenance("model", "frozen", "2023-12-19", record)
                with self.assertRaisesRegex(ValueError, "follows the study cutoff"):
                    verify_checkpoint_provenance("model", "frozen", "2023-12-18", record)
                with self.assertRaisesRegex(ValueError, "lineage does not cover"):
                    verify_checkpoint_provenance("model", "changed", "2023-12-19", record)
                path.write_bytes(b"modified artifact")
                with self.assertRaisesRegex(ValueError, "local weight bytes differ"):
                    verify_checkpoint_provenance("model", "frozen", "2023-12-19", record)

    def test_pico_2_print_control_preserves_other_pixels_and_holds_gallery_fixed(self):
        photo = Image.new("RGB", (20, 20))
        photo.paste((50, 80, 90), (0, 0, 20, 20))
        photo.putpixel((3, 5), (255, 255, 255))
        photo.putpixel((13, 5), (40, 50, 60))
        region = {"generation_polygon": [[2, 4], [4, 4], [4, 6], [2, 6]], "sham_offset": [10, 0]}
        views, area = make_print_views(photo, region)
        self.assertEqual(area, 9)
        for variant, changed in (("generation_print_masked", (5, 3)), ("sham_masked", (5, 13))):
            differences = np.argwhere(np.any(np.asarray(views[variant]) != np.asarray(photo), axis=2))
            self.assertEqual(differences.tolist(), [list(changed)])
        with self.assertRaisesRegex(ValueError, "covers the generation mark"):
            make_print_views(photo, {**region, "sham_offset": [1, 0]})

        support = [{"id": f"ref-{i}", "sha256": str(i), "group": f"group-{i}", "concepts": [PICO_2]} for i in range(5)]
        gallery = [{"id": key, "group": key, "partition": "test"} for key in ("positive", "control")]
        prompt = "a photo of Raspberry Pi Pico 2"
        concept = {"id": PICO_2, "name": "Raspberry Pi Pico 2", "partition": "test", "family": "board"}
        query = {"id": PICO_2, "partition": "test", "kind": "known_name", "concepts": [PICO_2],
                 "model_text": {"requested": prompt}, "relevance": {"positive": 3, "control": 0}}
        subset = {"support": support, "gallery": gallery, "concepts": [concept], "queries": [query]}
        target, rival = np.array([1., 0.]), np.array([0., 1.])
        clean = {**{row["id"]: target for row in support}, "positive": target, "control": rival}
        masked = {**{row["id"]: rival for row in support}, "positive": rival, "control": target}
        results = score_print_views(subset, {"original": clean, "sham_masked": clean, "generation_print_masked": masked},
                                    {prompt: target}, FIXED_NAME_BLEND)
        self.assertEqual(results["mark_minus_sham_ap"]["support"]["zero_shot"], 0.)
        self.assertEqual(results["mark_minus_sham_ap"]["support"]["centroid"], -.5)
        self.assertEqual(results["mark_minus_sham_ap"]["gallery"]["zero_shot"], -.5)

    def test_event_state_contrast_cancels_fixed_memory_and_uses_judged_pairs(self):
        identity = "test-device"
        support = [{"id": f"ref-{index}", "sha256": str(index), "group": f"ref-{index}", "concepts": [identity]}
                   for index in range(5)]
        gallery = [{"id": f"{group}-{state}", "group": group, "visual_state": state, "concepts": [identity]}
                   for group in ("accepted", "ambiguous") for state in ("airborne", "grounded")]
        queries = []
        language = {}
        for state, direction in (("unqualified", [1., 0.]), ("airborne", [0., 1.]), ("grounded", [0., -1.])):
            prompt = f"{identity} {state}"
            grades = {row["id"]: 3 if state in ("unqualified", row["visual_state"]) else 0 for row in gallery}
            if state == "grounded":
                grades["ambiguous-grounded"] = 1
            queries.append({"visual_state": state, "relevance": grades,
                            "model_text": {view: prompt for view in ("requested", "coarse", "detailed")}})
            language[prompt] = np.array(direction)
        images = {row["id"]: unit([2., 1.] if row["visual_state"] == "airborne" else [1., -2.]) for row in gallery}
        images.update({row["id"]: np.array([1., 0.]) for row in support})
        manifest = {"concepts": [{"id": identity, "name": identity}], "support": support, "gallery": gallery,
                    "matched_state_groups": ["accepted", "ambiguous"], "queries": queries}
        results = evaluate_event_states(manifest, images, language)
        self.assertEqual(results["usable_outings"], ["accepted"])
        self.assertEqual(results["excluded_outings"], ["ambiguous"])
        self.assertAlmostEqual(results["additive_contrast_error"]["accepted"], 0.)
        rates = results["policies"]
        self.assertTrue(rates["real_name_and_support"]["pairs"]["accepted"]["orders_both_states_correctly"])
        self.assertFalse(rates["support_centroid"]["pairs"]["accepted"]["orders_both_states_correctly"])

    def test_matched_capture_comparison_uses_only_judged_siblings_from_same_session(self):
        candidates = ["positive", "sibling", "ambiguous", "ordinary", "separate"]
        grades = np.array([2, 0, 1, 0, 0])
        gallery = {
            "positive": {"group": "session"},
            "sibling": {"group": "session", "control_id": "older"},
            "ambiguous": {"group": "session", "control_id": "older"},
            "ordinary": {"group": "session"},
            "separate": {"group": "elsewhere", "control_id": "older"},
        }
        pairs = matched_capture_pairs(candidates, grades, gallery, {"older"})
        self.assertEqual(pairs, ((0, 1),))
        row = dict(id="query", grades=grades, vectors=np.array([[0., 1.], [0., -1.], [1., 0.], [1., 0.], [1., 0.]]),
                   texts={"requested": np.array([1., 0.]), "detailed": np.array([0., 1.])},
                   support=(), residuals=(), matched_capture_pairs=pairs)
        tied = score_cases([row], ("requested", "base", 0., 5.5))["query"]
        ranked = score_cases([row], ("detailed", "base", 0., 5.5))["query"]
        self.assertEqual((tied["matched_capture_accuracy"], ranked["matched_capture_accuracy"]), (.5, 1.))

    def test_late_release_does_not_override_a_pre_cutoff_public_design(self):
        with tempfile.TemporaryDirectory() as temp:
            design, votes, _, _ = fixture(Path(temp))
            concept = next(row for row in design["concepts"] if row["partition"] == "test")
            concept["public_disclosure"] = "2023-11-15"
            concept["disclosure_url"] = "https://example.test/early-design"
            for vote in votes:
                vote["design_sha256"] = digest(design)
            with self.assertRaisesRegex(ValueError, "Public design disclosure must follow the checkpoint cutoff"):
                merge(design, *votes)
            concept["public_disclosure"] = "2024-03-01"
            for vote in votes:
                vote["design_sha256"] = digest(design)
            locked, _ = merge(design, *votes)
            self.assertEqual(validate(locked)["concepts"], {"development": 2, "test": 2})

    def test_review_lock_rejects_same_numbered_device_on_both_sides(self):
        with tempfile.TemporaryDirectory() as temp:
            design, votes, _, _ = fixture(Path(temp))
            design["support"][0]["physical_instance"] = "demo-unit-9"
            design["gallery"][0]["physical_instance"] = "demo-unit-9"
            for vote in votes:
                vote["design_sha256"] = digest(design)
            with self.assertRaisesRegex(ValueError, "Physical instance appears in several capture groups"):
                merge(design, *votes)

    def test_multiunit_photo_keeps_instance_metadata_during_staging(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            design, votes, _, _ = fixture(root)
            pair = design["gallery"][0]
            pair["physical_instances"] = ["demo-unit-9", "demo-unit-10"]
            original_id = pair["id"]
            pair.update(credit="Test photographer", license_url="https://example.test/license", capture_evidence="Two labeled units")
            staged = stage_photo(pair, root, root / "staged")
            self.assertEqual(staged["physical_instances"], pair["physical_instances"])
            design["gallery"][0] = staged
            for query in design["queries"]:
                if original_id in query["candidates"]:
                    query["candidates"][query["candidates"].index(original_id)] = staged["id"]
                    answer = votes[0]["judgments"][query["id"]]
                    answer[staged["id"]] = answer.pop(original_id)
            votes[1]["judgments"] = copy.deepcopy(votes[0]["judgments"])
            design["support"][0]["physical_instance"] = "demo-unit-10"
            for vote in votes:
                vote["design_sha256"] = digest(design)
            with self.assertRaisesRegex(ValueError, "several capture groups: demo-unit-10"):
                merge(design, *votes)

    def test_capture_window_requires_proof_of_earliest_eligible_date(self):
        with tempfile.TemporaryDirectory() as temp:
            design, votes, _, _ = fixture(Path(temp))
            asset = design["support"][0]
            del asset["captured"]
            asset["capture_window"] = {"earliest": "2024-05-01", "latest": "2025-01-03",
                                       "earliest_source": "https://example.test/release",
                                       "latest_source": "https://example.test/article"}
            for vote in votes:
                vote["design_sha256"] = digest(design)
            merged, _ = merge(design, *votes)
            self.assertEqual(merged["support"][0]["capture_window"], asset["capture_window"])
            for earliest, expected in (("2024-04-30", "predates its referent"), ("2025-01-04", "dates are reversed")):
                asset["capture_window"]["earliest"] = earliest
                for vote in votes:
                    vote["design_sha256"] = digest(design)
                with self.assertRaisesRegex(ValueError, expected):
                    merge(design, *votes)

    def test_review_wave_assembly_preserves_ballots_and_blocks_cross_wave_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            design,votes,_,_ = fixture(root)
            waves = []
            for split,stage in (("development","development_review"), ("test","heldout_review")):
                scoped = dict(design,study_stage=stage)
                for key in ("concepts","support","gallery","queries"):
                    scoped[key] = [row for row in design[key] if row["partition"]==split]
                exported = [dict(vote,design_sha256=digest(scoped),judgments={row["id"]:vote["judgments"][row["id"]]
                                                                             for row in scoped["queries"]}) for vote in votes]
                locked,_ = merge(scoped,*exported)
                waves.append(locked)
            publication = assemble(waves)
            self.assertEqual(validate(publication)["concepts"],{"development":2,"test":2})
            stage_media([(wave,root) for wave in waves],root/"published")
            self.assertEqual(len(list((root/"published").glob("*.png"))),28)
            tampered = copy.deepcopy(publication)
            tampered["queries"][0]["text"] = "Changed after review"
            with self.assertRaisesRegex(ValueError,"frozen review wave changed"):
                validate(tampered)
            shared = copy.deepcopy(waves)
            shared[1]["gallery"][0]["group"] = shared[0]["support"][0]["group"]
            self.assertEqual(validate(shared[1])["concepts"],{"test":2})
            with self.assertRaisesRegex(ValueError,"crosses enrollment"):
                assemble(shared)
            secondary = copy.deepcopy(waves)
            secondary[1]["analysis_track"] = "completed_structure_photographic_generalization"
            self.assertEqual(validate(secondary[1])["concepts"], {"test": 2})
            with self.assertRaisesRegex(ValueError, "excludes separate photographic generalization tracks"):
                assemble(secondary)

    def test_known_sibling_can_be_a_matched_control_within_its_partition(self):
        with tempfile.TemporaryDirectory() as temp:
            design, votes, _, _ = fixture(Path(temp))
            waves = {}
            for label, partition in (("development", "development"), ("test-a", "test"), ("test-b", "test")):
                keys = {label} if partition == "test" else {"development-a", "development-b"}
                rows = {kind: [row for row in design[kind] if set(row["concepts"]) <= keys]
                        for kind in ("support", "gallery", "queries")}
                own_gallery = {row["id"] for row in rows["gallery"]}
                if partition == "test":
                    neutral = f"{label}-unrelated"
                    rows["gallery"].append({**rows["gallery"][0], "id": neutral, "group": neutral, "concepts": [],
                                            "sha256": hashlib.sha256(neutral.encode()).hexdigest()})
                    rows["queries"] = [{**row, "candidates": [*row["candidates"], neutral]} for row in rows["queries"]]
                    own_gallery.add(neutral)
                rows["queries"] = [{**row, "candidates": sorted(set(row["candidates"]) & own_gallery)} for row in rows["queries"]]
                scope = {**design, **rows, "concepts": [row for row in design["concepts"] if row["id"] in keys],
                         "study_stage": "development_review" if partition == "development" else "heldout_review"}
                waves[label] = scope

            def lock(scope):
                judgments = {row["id"]: {key: votes[0]["judgments"][row["id"]].get(key, 0)
                                         for key in row["candidates"]} for row in scope["queries"]}
                ballots = [{**vote, "design_sha256": digest(scope), "judgments": judgments} for vote in votes]
                return merge(scope, *ballots)[0]

            for peer in ("test-b", "development-a"):
                scoped = copy.deepcopy(waves["test-a"])
                scoped["concepts"][0]["matched_control_ids"] = [peer]
                peer_photos = [row for row in waves["test-b"]["gallery"] if row["concepts"]]
                for index, peer_photo in enumerate(peer_photos):
                    key = f"sibling-control-{index}"
                    photo = {**peer_photo, "id": key, "concepts": [], "control_id": peer,
                             "sha256": hashlib.sha256(key.encode()).hexdigest()}
                    scoped["gallery"].append(photo)
                    scoped["queries"][0]["candidates"].append(key)
                reviewed = [lock(waves["development"]), lock(scoped), lock(waves["test-b"])]
                if peer == "test-b":
                    assembled = assemble(reviewed)
                    self.assertEqual(primary_capture_blocks(assembled, "test"), [["test-a", "test-b"]])
                else:
                    with self.assertRaisesRegex(ValueError, "Hard control .* crosses evaluation partitions"):
                        assemble(reviewed)

    def test_blind_handoff_preserves_original_votes_and_adjudication(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            design, votes, _, _ = fixture(folder)
            waves = []
            for partition, stage in (("development", "development_review"), ("test", "heldout_review")):
                scoped = {**design, "study_stage": stage}
                for key in ("concepts", "support", "gallery", "queries"):
                    scoped[key] = [row for row in design[key] if row["partition"] == partition]
                waves.append((folder / partition / "locked.json", folder, scoped))
                scope_path = folder / partition / "design.json"
                scope_path.parent.mkdir()
                scope_path.write_bytes(canonical_json(scoped))
            packet, routes, images, credits = make_packet(waves)
            self.assertEqual(len(images), 8)
            save_handoff(waves, packet, images, credits, folder)
            bundle = archive(packet, images, credits, folder)
            with ZipFile(bundle) as zip_file:
                self.assertIsNone(zip_file.testzip())
                self.assertEqual(set(zip_file.namelist()), {"index.html", "START-HERE.txt", *packet["images"].values()})
                self.assertNotIn(b"example.test", zip_file.read("index.html"))
                self.assertNotIn(b"development-a-gallery-0", zip_file.read("index.html"))
                self.assertEqual({hashlib.sha256(zip_file.read(name)).hexdigest() for name in packet["images"].values()},
                                 {row["sha256"] for row in design["gallery"]})
            self.assertEqual(file_sha256(archive(packet, images, credits, folder)), file_sha256(bundle))
            answers = {alias: {asset_alias: votes[0]["judgments"][query][asset] for asset_alias, asset in assets.items()}
                       for alias, (_, _, query, assets) in routes.items()}
            first = {"schema": 1, "design_sha256": packet["design_sha256"], "reviewer": "first", "judgments": answers}
            second = {**first, "reviewer": "second", "judgments": copy.deepcopy(answers)}
            disagreement, (_, _, _, assets) = next(iter(routes.items()))
            evaluated = next(alias for alias in assets if answers[disagreement][alias] == 3)
            second["judgments"][disagreement][evaluated] = 2
            for name, ballot in zip(BALLOTS, (first, second)):
                (folder / name).write_bytes(canonical_json(ballot))
            registered = [(path, media) for path, media, _ in waves]
            with patch("research.bundle_prospective_review.WAVES", (*registered, (folder / "later-wave" / "locked.json", folder))):
                selected, rebuilt, recovered_routes = reviewed_handoff(folder)
                self.assertEqual([entry[0] for entry in selected], [entry[0] for entry in waves])
                self.assertEqual(rebuilt, packet)
                self.assertEqual(recovered_routes, routes)
            finish(waves, packet, routes, folder)
            self.assertTrue(list(folder.glob("adjudication-*.zip")))
            self.assertFalse(any(path.exists() for path, _, _ in waves))
            recovered = [recover_ballots(ballot, packet, routes) for ballot in (first, second)]
            appeal, _, _, _ = make_packet(waves, changed_grades(*recovered), [digest(first), digest(second)])
            self.assertEqual(appeal["queries"][0]["assets"], [evaluated])
            arbiter = {"schema": 1, "design_sha256": appeal["design_sha256"], "reviewer": "third",
                       "judgments": {disagreement: {evaluated: 3}}}
            (folder / ADJUDICATION).write_bytes(canonical_json(arbiter))
            finish(waves, packet, routes, folder)
            reviewed = [json.loads(path.read_bytes()) for path, _, _ in waves]
            self.assertEqual(validate(assemble(reviewed))["concepts"], {"development": 2, "test": 2})
            adjudicated_query = next(query for query in reviewed[0]["queries"] if query["adjudication"])
            self.assertEqual(adjudicated_query["votes"][assets[evaluated]], [3, 2])
            self.assertEqual(reviewed[0]["review_receipt"]["handoff"]["adjudication_export_sha256"], file_sha256(folder / ADJUDICATION))
            self.assertNotIn("adjudication_export_sha256", reviewed[1]["review_receipt"]["handoff"])
            invalid = copy.deepcopy(waves)
            invalid[0][2]["gallery"][0]["original_sha256"] = invalid[1][2]["support"][0]["sha256"]
            with self.assertRaisesRegex(ValueError, "also appears in enrollment"):
                make_packet(invalid)

    def test_capture_blocks_merge_transitive_event_overlap(self):
        blocks = identity_capture_blocks({"a": {"event-1"}, "b": {"event-1", "event-2"}, "c": {"event-2"}, "d": {"new"}})
        self.assertEqual(blocks, [["a", "b", "c"], ["d"]])
        first = {"a": 1., "b": 1., "c": 1., "d": 0.}
        second = {key: 0. for key in first}
        self.assertEqual(paired_interval(first,second,blocks=blocks), [0.75,0.,1.])
        self.assertEqual(paired_interval(first,second,blocks=[list(first)]), [0.75,None,None])

    def test_selection_audit_leaves_the_entire_capture_block_out_of_tuning(self):
        scores = {policy: dict.fromkeys(("a", "b", "c"), .1) for policy in GRID}
        alternate = ("detailed", "kernel", 1., 15.)
        scores[FIXED_NAME_BLEND] = {"a": .9, "b": .9, "c": 0.}
        scores[alternate] = {"a": .25, "b": .25, "c": .8}
        audit = audit_development_selection(scores, [["a", "b"], ["c"]])
        first, second = audit["folds"]
        self.assertEqual(first["tuning_identities"], ["c"])
        self.assertEqual(first["selected"]["full_memory_grid"], alternate)
        self.assertEqual(second["selected"]["full_memory_grid"], FIXED_NAME_BLEND)
        summary = audit["selectors"]["full_memory_grid"]
        self.assertEqual(summary["all_development_choice"], FIXED_NAME_BLEND)
        self.assertAlmostEqual(summary["withheld_macro_ap"], 1 / 6)
        self.assertAlmostEqual(summary["fitted_minus_withheld_ap"], .6 - 1 / 6)
        unidentifiable = audit_development_selection(scores, [["a", "b", "c"]])
        self.assertEqual(unidentifiable["folds"], [])
        self.assertIsNone(unidentifiable["selectors"]["full_memory_grid"]["withheld_macro_ap"])

    def test_sample_efficiency_enumerates_subsets_and_preserves_routing_failures(self):
        vectors = np.array([[-1., 0.], [1., 0.]])
        query = dict(id="known", kind="known_name", expected=["device"], vectors=vectors, grades=np.array([0, 3]),
                     support=(vectors[[1, 1, 0, 0, 0]],), texts={"requested": np.array([0., 1.])}, residuals=())
        missed = {**query, "id": "missed", "expected": ["unrouted"], "support": ()}
        rows = [query, missed]
        memory = ("requested", "blend", 1., 5.5)
        baseline = ("requested", "base", 0., 5.5)
        text = score_cases(rows, baseline)
        measures = {"memory": score_cases(rows, memory), "requested_text": text, "strongest_text": text}
        blocks = [["device"], ["unrouted"]]
        one, curve = sample_efficiency(rows, memory, measures, blocks)
        self.assertAlmostEqual(one["known"]["ap"], .7)
        self.assertEqual(one["missed"], measures["requested_text"]["missed"])
        for shot, expected in (("0", .5), ("1", .6), ("2", .525), ("3", .575), ("5", .5)):
            self.assertAlmostEqual(curve["by_shot"][shot]["macro_ap"], expected)
        subsets = curve["subsets_by_primary_query"]["known"]
        self.assertEqual([subsets[n]["reference_subsets"] for n in ("1", "2", "3")], [5, 10, 10])
        self.assertEqual((subsets["1"]["ap_min"], subsets["1"]["ap_max"]), (.5, 1.))
        self.assertEqual(curve["subsets_by_primary_query"]["missed"]["1"]["reference_subsets"], 0)
        query["support"] = (query["support"][0][::-1],)
        self.assertEqual(sample_efficiency(rows, memory, measures, blocks), (one, curve))

    def test_license_sensitivity_preserves_gallery_policy_and_reference_count(self):
        image_ids = tuple(f"ref-{index}" for index in range(5))
        vectors = np.array([[-1., 0.], [1., 0.]])
        references = vectors[[1, 1, 0, 0, 1]]
        bank = {"device": Concept("device", ("Device",), "", references, frozenset(image_ids), frozenset(image_ids))}
        assets = [{"id": name, "license": "CC BY 4.0"} for name in image_ids]
        assets[-1]["license"] = "CC BY-NC-SA 2.0"
        query = dict(id="routed", kind="known_name", expected=["device"], actual=("device",), vectors=vectors,
                     grades=np.array([0, 3]), support=(references,), texts={"requested": np.array([0., 1.])}, residuals=())
        missed = {**query, "id": "missed", "actual": (), "support": ()}
        rows = [query, missed]
        images = dict(zip(image_ids, references))
        sensitivity = reference_license_sensitivity({"support": assets}, rows, bank, images, FIXED_NAME_BLEND,
                                                    score_cases(rows, FIXED_NAME_BLEND))
        routed = sensitivity["routed"]
        self.assertTrue(routed["routed"])
        self.assertEqual(routed["excluded_support_ids"], [image_ids[-1]])
        self.assertEqual(routed["retained_support_ids"], list(image_ids[:-1]))
        self.assertEqual((routed["shots"], routed["same_shot_subset_count"]), (4, 5))
        self.assertEqual((routed["full_reference_ap"], routed["filtered_reference_ap"]), (1., .5))
        self.assertAlmostEqual(routed["same_shot_mean_ap"], .7)
        self.assertFalse(sensitivity["missed"]["routed"])
        self.assertEqual(sensitivity["missed"]["filtered_reference_ap"], .5)

    def test_changed_blind_photo_is_rejected_before_review_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            design, _, _, _ = fixture(root)
            packet = root/"review"
            private_credits = root/"organizer"/"credits.json"
            prepare(design, root, packet, private_credits)
            self.assertTrue(private_credits.is_file())
            self.assertFalse((packet/"credits.json").exists())
            next((packet/"images").iterdir()).write_bytes(b"changed photo")
            with self.assertRaisesRegex(ValueError, "Review packet bytes changed"):
                finish_packet(design, packet, private_credits, root/"locked.json")

    def test_development_review_requires_judged_matched_controls(self):
        with tempfile.TemporaryDirectory() as temp:
            design,votes,_,_ = fixture(Path(temp))
            for key in ("concepts", "queries", "gallery", "support"):
                design[key] = [row for row in design[key] if row["partition"]=="development"]
            design["study_stage"] = "development_review"
            for identity in design["concepts"]:
                identity["matched_control_ids"] = ["historical-sibling"]
            cases = [dict(id=f"matched-{i}", group=f"matched-group-{i}", concepts=[], partition="development",
                          path=f"matched-{i}.png", sha256=hashlib.sha256(f"control-{i}".encode()).hexdigest(),
                          captured="2022-01-01", license="CC0", source_url="https://example.test/control",
                          control_id="historical-sibling") for i in range(2)]
            design["gallery"].extend(cases)
            for query in design["queries"]:
                query["candidates"].extend(row["id"] for row in cases)
            for ballot in votes:
                ballot["design_sha256"] = digest(design)
                ballot["judgments"] = {query["id"]: {p:ballot["judgments"][query["id"]].get(p,0) for p in query["candidates"]}
                                       for query in design["queries"]}
            reviewed,_ = merge(design,*votes)
            self.assertEqual(validate(reviewed)["concepts"], {"development":2})
            for ballot in votes:
                ballot["judgments"][design["queries"][0]["id"]]["matched-0"] = 1
            with self.assertRaisesRegex(ValueError, "two independent judged matched control groups"):
                merge(design,*votes)

    def test_review_lock_and_scoring(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            design,votes,vectors,language = fixture(path)
            report = prepare(design,path,path/"review")
            self.assertEqual(report["judgments_per_reviewer"],16)
            self.assertTrue((path/"review"/"index.html").is_file())
            self.assertEqual(len(list((path/"review"/"images").iterdir())),8)
            locked,conflicts = merge(design,*votes)
            self.assertFalse(conflicts)
            self.assertEqual(validate(locked)["concepts"],{"development":2,"test":2})
            bank = support_bank(locked,vectors)
            evidence = evaluate_partitions(locked,bank,vectors,language,False)
            self.assertEqual(evidence["development_selection_audit"]["identities"], 2)
            self.assertEqual(evidence["selected"]["memory"][:2], ("requested", "blend"))
            self.assertIn("full_grid_memory", evidence["selected"])
            results = evidence["evaluation"]["test"]
            self.assertEqual(results["macro_ap"]["memory"],1.0)
            self.assertAlmostEqual(results["macro_ap"]["requested_text"],5/12)
            self.assertGreater(results["macro_ap"]["memory"],results["macro_ap"]["wrong_memory"])
            self.assertEqual(results["by_query_type"]["known_name"]["exact_route_matches"],2)
            self.assertEqual(results["by_family"]["device"]["metrics"]["memory"]["ndcg10"],1.0)
            retention = results["enrollment_retention"]
            self.assertEqual(retention["steps"][1]["added"], ["test-a", "test-b"])
            self.assertIsNone(retention["policies"]["fixed_blend"]["final_minus_enrollment_ndcg10"])
            self.assertNotIn("confirmation",evidence["evaluation"])

    def test_retention_replay_catches_alias_collision_and_does_not_enroll_uncertain_captures_early(self):
        with tempfile.TemporaryDirectory() as temp:
            design, votes, vectors, language = fixture(Path(temp))
            later = next(row for row in design["concepts"] if row["id"] == "test-b")
            later["aliases"] = ["test-a", "circuit board"]
            unknown = dict(design["queries"][-1], id="unknown-board", kind="unknown", concepts=[], text="a circuit board",
                           model_text={view: "a circuit board" for view in ("requested", "coarse", "detailed")})
            design["queries"].append(unknown)
            language["a circuit board"] = unit([1., 0.])
            last = next(row for row in design["support"] if row["id"] == "test-b-support-4")
            del last["captured"]
            last["capture_window"] = {"earliest": "2025-01-03", "latest": "2025-05-29",
                                      "earliest_source": "https://example.test/release", "latest_source": "https://example.test/paper"}
            for vote in votes:
                vote["design_sha256"] = digest(design)
                vote["judgments"][unknown["id"]] = {key: 0 for key in unknown["candidates"]}
            locked, conflicts = merge(design, *votes)
            self.assertFalse(conflicts)
            result = evaluate_partitions(locked, support_bank(locked, vectors), vectors, language, False)["evaluation"]["test"]
            stream = result["enrollment_retention"]
            self.assertEqual([step["day"] for step in stream["steps"]], [None, "2025-01-03", "2025-05-29"])
            self.assertEqual([step["bank_size"] for step in stream["steps"]], [0, 1, 2])
            selected = stream["policies"]["selected_blend"]
            first = selected["per_query"]["test-a"]
            self.assertEqual([state["route"] for state in first["history"]], [(), ("test-a",), ()])
            self.assertTrue(first["correct_at_ready"])
            self.assertTrue(first["lost_correct_route_after_ready"])
            self.assertTrue(first["top10_changed_after_ready"])
            self.assertEqual(first["deltas"]["ndcg10"]["at_enrollment"], 1.)
            self.assertEqual(first["deltas"]["ndcg10"]["final"], result["per_query"][0]["scores"]["memory"]["ndcg10"])
            self.assertLess(selected["final_minus_enrollment_ndcg10"][0], 0.)
            self.assertEqual(selected["final_minus_enrollment_ndcg10"][1:], [None, None])
            self.assertEqual(selected["primary_identities_with_later_enrollment"], 1)
            self.assertEqual(selected["no_target_ever_activated"], 1)
            self.assertIsNone(selected["per_query"]["unknown-board"]["history"][-1]["metrics"])

    def test_independent_decisions_and_adjudication(self):
        with tempfile.TemporaryDirectory() as temp:
            design,votes,_,_ = fixture(Path(temp))
            scenario = design["queries"][-1]["id"]
            identifier = design["queries"][-1]["candidates"][-1]
            votes[1]["judgments"][scenario][identifier] = 1
            locked,conflicts = merge(design,*votes)
            self.assertIsNone(locked)
            self.assertEqual(conflicts,{scenario:[identifier]})
            third = {"schema":1,"design_sha256":digest(design),"reviewer":"SECOND","judgments":{scenario:{identifier:3}}}
            with self.assertRaisesRegex(ValueError,"third reviewer"):
                merge(design,*votes,adjudication=third)
            third["reviewer"] = "adjudicator"
            locked,_ = merge(design,*votes,adjudication=third)
            self.assertEqual(locked["queries"][-1]["relevance"][identifier],3)
            locked["queries"][-1]["relevance"][identifier] = 1
            with self.assertRaisesRegex(ValueError,"does not match review decisions"):
                validate(locked)

    def test_rejects_incomplete_or_conflicting_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            design,votes,_,_ = fixture(Path(temp))
            damaged = copy.deepcopy(votes[0])
            damaged["judgments"].pop(design["queries"][0]["id"])
            with self.assertRaisesRegex(ValueError,"unanswered"):
                merge(design,damaged,votes[1])
            locked,_ = merge(design,*votes)
            locked["gallery"][0]["group"] = locked["support"][0]["group"]
            with self.assertRaisesRegex(ValueError,"crosses enrollment"):
                validate(locked)

    def test_historical_sibling_is_eligible_but_cannot_be_a_novel_positive(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            design,votes,_,_ = fixture(path)
            image = path/"historical-sibling.png"
            Image.new("RGB",(32,32),(127,48,255)).save(image)
            identifier = "historical-sibling"
            design["gallery"].append(dict(id=identifier,path=image.name,sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                                          group=identifier,partition="test",concepts=[],captured="2022-03-30",
                                          source_url="https://example.test/sibling",license="CC0"))
            test_query = design["queries"][-1]
            test_query["candidates"].append(identifier)
            for ballot in votes:
                ballot["design_sha256"] = digest(design)
                ballot["judgments"][test_query["id"]][identifier] = 0
            locked,_ = merge(design,*votes)
            self.assertEqual(locked["queries"][-1]["relevance"][identifier],0)
            for ballot in votes:
                ballot["judgments"][test_query["id"]][identifier] = 3
            with self.assertRaisesRegex(ValueError,"relevant image predates a target"):
                merge(design,*votes)

    def test_multi_entity_judgments_do_not_replace_primary_identity_queries(self):
        with tempfile.TemporaryDirectory() as temp:
            design,votes,_,_ = fixture(Path(temp))
            query = design["queries"][-1]
            query["kind"] = "two_entity"
            query["concepts"] = ["test-a","test-b"]
            for ballot in votes:
                ballot["design_sha256"] = digest(design)
            with self.assertRaisesRegex(ValueError,"test-b has no real-name discovery judgments"):
                merge(design,*votes)

    def test_invented_names_do_not_count_toward_the_primary_endpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            design,votes,_,_ = fixture(Path(temp))
            design["queries"][-1]["kind"] = "invented_name"
            for ballot in votes:
                ballot["design_sha256"] = digest(design)
            with self.assertRaisesRegex(ValueError,"test-b has no real-name discovery judgments"):
                merge(design,*votes)
        rows = [{"id":"named","kind":"known_name","expected":["object"]},
                {"id":"alias","kind":"invented_name","expected":["object"]}]
        self.assertEqual(identity_means(rows,{"named":{"ap":.2},"alias":{"ap":1.}},"ap"),{"object":.2})

    def test_primary_query_checks_the_real_name_in_the_model_input(self):
        with tempfile.TemporaryDirectory() as temp:
            design,votes,_,_ = fixture(Path(temp))
            design["queries"][-1]["model_text"]["requested"] = "vexal18 displayed"
            for ballot in votes:
                ballot["design_sha256"] = digest(design)
            with self.assertRaisesRegex(ValueError,"must use the declared real model name"):
                merge(design,*votes)


if __name__=="__main__":
    unittest.main()
