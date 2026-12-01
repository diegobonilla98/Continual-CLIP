import unittest
from datetime import date

from research.cohort_sources import allocate_groups
from research.prepare_product_inbox import capture_candidates, diverse_capture_order
from research.scan_product_candidates import parse_capture
from research.scan_temporal_candidates import category_scope


def sources(concept, partition, groups):
    return [{"id": f"{concept}-{group}", "sha256": f"{concept}-{group}", "group": group,
             "concepts": [concept], "partition": partition} for group in groups]


class CaptureAllocationTests(unittest.TestCase):
    def test_same_numbered_unit_cannot_count_as_two_capture_groups(self):
        selected = {"new": "test"}
        rows = sources("new", "test", [f"capture-{i}" for i in range(7)])
        rows[0]["physical_instance"] = "Fleet:Unit-100"
        rows[1]["physical_instance"] = "fleet:unit-100"
        with self.assertRaisesRegex(ValueError, "Physical instance appears in several capture groups"):
            allocate_groups(rows, selected)
        rows[1]["group"] = rows[0]["group"]
        plan = allocate_groups(rows, selected)
        self.assertEqual(plan["eligible_groups_by_identity"], {"new": 6})
        self.assertEqual(sum(plan["shortfall"]["new"].values()), 1)

    def test_coupled_trainsets_share_one_group_with_individual_views(self):
        selected = {"new": "test"}
        rows = sources("new", "test", [f"capture-{i}" for i in range(8)])
        rows[0]["physical_instances"] = ["cr400af-s-2380", "cr400af-s-2451"]
        rows[1]["physical_instance"] = "CR400AF-S-2380"
        rows[2]["physical_instance"] = "CR400AF-S-2451"
        with self.assertRaisesRegex(ValueError, "several capture groups: cr400af-s-2380"):
            allocate_groups(rows, selected)
        rows[1]["group"] = rows[0]["group"]
        with self.assertRaisesRegex(ValueError, "several capture groups: cr400af-s-2451"):
            allocate_groups(rows, selected)
        rows[2]["group"] = rows[0]["group"]
        plan = allocate_groups(rows, selected)
        self.assertEqual(plan["eligible_groups_by_identity"], {"new": 6})
        rows[0]["physical_instances"].append(" CR400AF-S-2451 ")
        with self.assertRaisesRegex(ValueError, "Repeated physical instance"):
            allocate_groups(rows, selected)

    def test_photo_showing_both_generations_is_only_assigned_to_gallery(self):
        selected = {"new": "test"}
        rows = sources("new", "test", [f"capture-{i}" for i in range(7)])
        rows[0]["support_eligible"] = False
        plan = allocate_groups(rows, selected)
        self.assertFalse(plan["shortfall"])
        self.assertIn(rows[0]["id"], {item["id"] for item in plan["gallery"]})
        self.assertNotIn(rows[0]["id"], {item["id"] for item in plan["support"]})

    def test_frozen_development_capture_is_unavailable_to_test_assignment(self):
        selected = {"a": "test"}
        positives = sources("a", "test", [f"a{i}" for i in range(7)])
        controls = [{"id": f"sibling-{group}", "sha256": f"negative-{group}", "group": group,
                     "concepts": [], "control_id": "sibling"} for group in ("shared-show", "new-capture")]
        plan = allocate_groups(positives + controls, selected, {"a": ("sibling",)},
                               {"shared-show": ("development", "gallery"), "a0": ("development", "support")})
        self.assertEqual(plan["eligible_groups_by_identity"], {"a": 6})
        self.assertEqual(sum(plan["shortfall"]["a"].values()), 1)
        self.assertEqual(plan["matched_control_shortfall"], {"a": 1})
        self.assertTrue({"a0", "shared-show"}.isdisjoint(
            row["group"] for role in ("support", "gallery") for row in plan[role]))

    def test_shared_control_groups_are_reserved_for_the_gallery(self):
        selected = {"a": "development"}
        positives = sources("a", "development", [f"g{i}" for i in range(7)])
        controls = [{"id": f"control-{group}", "sha256": f"negative-{group}", "group": group,
                     "concepts": [], "control_id": "sibling"} for group in ("g0", "g1")]
        plan = allocate_groups(positives + controls, selected, {"a": ("sibling",)})
        self.assertFalse(plan["shortfall"])
        self.assertFalse(plan["matched_control_shortfall"])
        self.assertEqual(plan["matched_control_groups_by_identity"], {"a": 2})
        self.assertTrue({"g0", "g1"}.isdisjoint(x["group"] for x in plan["support"]))

    def test_shared_controls_cannot_enter_both_evaluation_partitions(self):
        selected = {"a": "development", "b": "test"}
        positives = [*sources("a", "development", [f"a{i}" for i in range(7)]),
                     *sources("b", "test", [f"b{i}" for i in range(7)])]
        controls = [{"id": f"control-{i}", "sha256": f"negative-{i}", "group": f"c{i}",
                     "concepts": [], "control_id": "sibling"} for i in range(3)]
        plan = allocate_groups(positives + controls, selected, {"a": ("sibling",), "b": ("sibling",)})
        self.assertFalse(plan["shortfall"])
        self.assertEqual(sum(plan["matched_control_shortfall"].values()), 1)

    def test_declared_day_formats_do_not_substitute_publication_dates(self):
        accepted = ("2026-03-14T19:37:45Z", "14 March 2026, 19:37:45", "Taken on 14 March 2026",
                    "Mar 14, 2026", "14 March 2026 (according to Exif data)")
        for value in accepted:
            self.assertEqual(parse_capture(value), date(2026, 3, 14))
        for value in ("Published on 14 March 2026", "March 2026", "2026-02-30", "2026-03-14 to 2026-03-18"):
            self.assertIsNone(parse_capture(value))

    def test_cached_scanner_flag_does_not_override_scope_date_and_license(self):
        row = {"declared_capture": "14 March 2026, 19:37:45", "metadata_candidate": False,
               "license": "CC BY-SA 4.0", "artist": "Author", "title": "Laptop.jpg", "commons_sha1": "id"}
        self.assertEqual(capture_candidates([row], date(2026, 3, 14)), {"author": [row]})
        self.assertFalse(capture_candidates([row], date(2026, 3, 15)))

    def test_shared_capture_never_crosses_partition_or_role(self):
        selected = {"a": "development", "b": "test"}
        assets = sources("a", "development", ["shared", *[f"a{i}" for i in range(7)]])
        assets += sources("b", "test", ["shared", *[f"b{i}" for i in range(7)]])
        plan = allocate_groups(assets, selected)
        self.assertFalse(plan["shortfall"])
        occupied = {}
        for role in ("support", "gallery"):
            for row in plan[role]:
                position = row["partition"], role
                self.assertEqual(occupied.setdefault(row["group"], position), position)
        self.assertEqual(len(plan["support"]), 10)

    def test_locally_sufficient_groups_can_be_jointly_infeasible(self):
        selected = {"a": "development", "b": "test"}
        shared = [f"g{i}" for i in range(7)]
        plan = allocate_groups(sources("a", "development", shared) + sources("b", "test", shared), selected)
        self.assertEqual(plan["eligible_groups_by_identity"], {"a": 7, "b": 7})
        self.assertEqual(sum(sum(roles.values()) for roles in plan["shortfall"].values()), 7)

    def test_photo_candidates_prefer_distinct_dates_across_credits(self):
        first, second, third = [{"declared_capture": f"2025-01-0{i}"} for i in range(1, 4)]
        groups = {"a": [first, second], "b": [first], "c": [third]}
        order = diverse_capture_order(groups, [])
        self.assertEqual({credit: choices[0] for credit, choices in order}, {"a": second, "b": first, "c": third})

    def test_subject_category_scope_excludes_device_output_and_sibling_variants(self):
        self.assertEqual(category_scope("Google Pixel 9 Pro", ["Taken with Google Pixel 9 Pro", "Google Pixel 9 Pro XL"]),
                         ("Google Pixel 9 Pro",))
        self.assertEqual(category_scope("Queen Anne (ship, 2024)", ["Interior of Queen Anne (ship, 2024)", "Queen Anne (ship, 2024) in Kiel"]),
                         ("Queen Anne (ship, 2024)", "Queen Anne (ship, 2024) in Kiel"))

    def test_race_weekend_counts_as_one_candidate_occasion(self):
        days = ["2025-04-04","2025-04-06","2025-04-13"]
        first, second, third = [{"declared_capture": day} for day in days]
        windows = [(date.fromisoformat(days[0]),date.fromisoformat(days[1]),"Japanese GP")]
        choices = diverse_capture_order({"a":[first,third],"b":[second]},[],windows)
        self.assertEqual({credit:options[0] for credit,options in choices},{"a":third,"b":second})


if __name__ == "__main__":
    unittest.main()
