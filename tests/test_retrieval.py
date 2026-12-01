import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from device_index import DeviceIndex
from retrieval import Asset, Concept, ConceptStore, Gallery, SearchEngine, load_gallery, route_query, save_gallery, top_indices, unit


SPACE = {"dimension": 3, "model": "fixture", "weights_revision": "abc"}
QUERY = torch.tensor([[1.0, 0.0, 0.0]])
SUPPORT = unit([[0., 1., 0.]])
OTHER_SUPPORT = unit([[1., 0., 0.]])


def concept(name="vexal", description="camera", support=SUPPORT):
    return Concept(name, (name, "pocket viewer"), description, support, frozenset({"support"}), frozenset({"capture"}))


class RetrievalTests(unittest.TestCase):
    def test_routes_spans_in_context(self):
        first = concept()
        second = concept("orb", "lens")
        third = Concept("static orb", ("static orb",), "mount", SUPPORT, frozenset(), frozenset())
        routed, rewritten = route_query("VEXAL beside a static orb", [first, second, third])
        self.assertEqual([c.name for c in routed], ["vexal", "static orb"])
        self.assertEqual(rewritten, "camera beside a mount")
        for query in ("vexalicious", "photos without vexal", "a pocket viewer"):
            self.assertEqual(route_query(query, [first, second])[0], ())
        self.assertEqual(route_query("orb", [first, second])[0], (second,))
        self.assertEqual(route_query('vexal with label "ART HOP no.1"', [first, second])[0], (first,))
        self.assertEqual(route_query('vexal beside a sign reading “not for sale”', [first, second])[0], (first,))
        self.assertEqual(route_query('a picture without "vexal"', [first, second])[0], ())
        self.assertEqual(route_query('"do not show vexal"', [first, second])[0], ())
        self.assertEqual(route_query('vexal with text "not for sale', [first, second])[0], ())

    def test_promotes_unseen_images_on_same_pool(self):
        assets = (Asset("a", "a", "unseen-positive"), Asset("b", "b", "unseen-negative"),
                  Asset("support", "other", "copied-file"), Asset("cropped", "capture", "related-file"))
        vectors = unit([[.7, .7, 0], [1., 0, 0], [0., 1, 0], [.2, 1, 0]])
        gallery = Gallery(SPACE, assets, vectors)
        model = SimpleNamespace(retrieval_space=SPACE)
        with patch("retrieval.encode_texts", return_value=QUERY):
            search = SearchEngine(gallery, [concept()])
            base = search.search(model, None, text="vexal on a table", method="base")
            corrected = search.search(model, None, text="vexal on a table", weight=.75)
            wrong = SearchEngine(gallery, [concept(support=OTHER_SUPPORT)]).search(model, None, text="vexal on a table", weight=.75)
            abstain = search.search(model, None, text="without vexal", weight=.75)
            self.assertEqual([a.id for a, _ in base.hits], ["b", "a"])
            self.assertEqual([a.id for a, _ in corrected.hits], ["a", "b"])
            self.assertEqual(corrected.effective_query, "camera on a table")
            self.assertEqual(wrong.hits[0][0].id, "b")
            self.assertEqual(base.hits, abstain.hits)
            self.assertEqual({base.eligible_count, corrected.eligible_count, wrong.eligible_count}, {2})
            with self.assertRaisesRegex(ValueError, "embedding space"):
                search.search(SimpleNamespace(retrieval_space=dict(SPACE, weights_revision="def")), None, text="vexal")

    def test_explicit_exclusions_keep_affirmative_mentions_and_preserve_their_text(self):
        names = (concept("Nintendo Switch 2", "handheld console"), concept("Meta Quest 3S", "VR headset"))
        for query, expected, effective in (
            ("Nintendo Switch 2, not Meta Quest 3S", (names[0],), "handheld console, not Meta Quest 3S"),
            ("Nintendo Switch 2 rather than Meta Quest 3S", (names[0],), "handheld console rather than Meta Quest 3S"),
            ("Without Meta Quest 3S and Nintendo Switch 2", (), "Without Meta Quest 3S and Nintendo Switch 2"),
            ("Exclude 'Meta Quest 3S'; show Nintendo Switch 2", (names[0],), "Exclude 'Meta Quest 3S'; show handheld console"),
            ("Not only Nintendo Switch 2 but also Meta Quest 3S", names, "Not only handheld console but also VR headset"),
            ("Meta Quest 3S is not wanted", (), "Meta Quest 3S is not wanted"),
        ):
            with self.subTest(query=query):
                self.assertEqual(route_query(query, names), (expected, effective))
        self.assertEqual(route_query("Nintendo Switch 2 rather than Meta Quest 3S", names[:1])[0], names[:1])

    def test_excluded_variant_persists_and_a_later_exact_registration_can_claim_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ConceptStore(Path(tmp) / "bank.sqlite", SPACE)
            asset = (Asset("standard", "standard", "standard"),)
            store.register("Adidas Trionda", ("Trionda",), "standard ball", asset, SUPPORT)
            with closing(sqlite3.connect(store.path)) as connection, connection:
                connection.execute("ALTER TABLE concepts DROP COLUMN excluded_aliases")
            legacy, = store.load()
            self.assertEqual(legacy.excluded_aliases, ())
            store.register("Adidas Trionda", (), "", asset, SUPPORT, excluded_aliases=("Trionda Final", "Adidas Trionda Final"))
            standard, = store.load()
            self.assertEqual(len(standard.support), 1)
            self.assertEqual(standard.excluded_aliases, ("Trionda Final", "Adidas Trionda Final"))
            self.assertEqual(route_query("Find Trionda Final", (standard,)), ((), "Find Trionda Final"))
            self.assertEqual(route_query("Adidas Trionda and Adidas Trionda Final", (standard,)),
                             ((standard,), "standard ball and Adidas Trionda Final"))
            with self.assertRaisesRegex(ValueError, "cannot both register and exclude"):
                store.register("Adidas Trionda", ("TRIONDA FINAL",), "", asset, SUPPORT)
            store.register("Adidas Trionda Final", (), "final ball", (Asset("final", "final", "final"),), SUPPORT)
            bank = store.load()
            self.assertEqual(route_query("Adidas Trionda Final alongside Adidas Trionda", bank),
                             ((bank[1], bank[0]), "final ball alongside standard ball"))

    def test_concurrent_appends_and_failed_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ConceptStore(Path(tmp)/"concepts.sqlite", SPACE)

            def insert(n):
                asset = Asset(str(n), str(n), str(n))
                store.register("vexal", (), "camera", (asset,), SUPPORT)
                store.register("vexal", (), "", (asset,), SUPPORT)

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(insert, range(12)))
            stored, = store.load()
            self.assertEqual(len(stored.support), 12)
            self.assertEqual(stored.description, "camera")
            with self.assertRaisesRegex(ValueError, "source group"):
                store.register("vexal", ("extra",), "drone", (Asset("fresh", "fresh", ""), Asset("duplicate", "0", "")),
                               np.vstack([SUPPORT, SUPPORT]))
            stored, = store.load()
            self.assertEqual(len(stored.support), 12)
            self.assertEqual(stored.description, "camera")
            self.assertEqual(stored.aliases, ("vexal",))
            with self.assertRaisesRegex(ValueError, "alias is already registered"):
                store.register("second", ("VEXAL",), "", (Asset("new", "new", ""),), SUPPORT)
            self.assertEqual([c.name for c in store.load()], ["vexal"])
            with self.assertRaisesRegex(ValueError, "another revision"):
                ConceptStore(store.path, dict(SPACE, weights_revision="xyz")).load()

    def test_new_registration_can_withdraw_an_old_hit_without_changing_its_route(self):
        gallery = Gallery(SPACE,(Asset("old-hit","shared-capture","old-hit"),Asset("background","other","background")),
                          unit([[1.,0.,0.],[0.,0.,1.]]))
        model = SimpleNamespace(retrieval_space=SPACE)
        with tempfile.TemporaryDirectory() as tmp, patch("retrieval.encode_texts",return_value=QUERY):
            store = ConceptStore(Path(tmp)/"bank.sqlite",SPACE)
            store.register("vexal",(),"",(Asset("original","separate","original"),),SUPPORT)
            before = SearchEngine(gallery,store.load()).search(model,None,text="vexal")
            store.register("orb",(),"",(Asset("new-support","shared-capture","new-support"),),SUPPORT)
            after = SearchEngine(gallery,store.load()).search(model,None,text="vexal")
        self.assertEqual(before.routed,after.routed)
        self.assertEqual(before.hits[0][0].id,"old-hit")
        self.assertEqual(after.hits,before.hits[1:])

    def test_gallery_validation_and_ties(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"gallery.npz"
            save_gallery(path, SPACE, (Asset("a", "a", "old"),), SUPPORT)
            self.assertEqual(load_gallery(path, SPACE).assets[0].id, "a")
            with self.assertRaisesRegex(ValueError, "embedding space"):
                load_gallery(path, dict(SPACE, weights_revision="other"))
            with self.assertRaises(ValueError):
                save_gallery(path, SPACE, (), np.empty((0, 3)))
            self.assertEqual(load_gallery(path, SPACE).assets[0].id, "a")
            np.testing.assert_array_equal(top_indices(np.array([.5, .8, .8, .8, .9]), 3), [4, 1, 2])

    def test_exact_device_index_filters_and_resolves_boundary_ties(self):
        scores = np.array([[1.,0.,0.],[.6,0.,0.],[.6,0.,0.],[.6,0.,0.],[.2,0.,0.]],dtype=np.float32)
        gallery = Gallery(SPACE,(),scores)
        index = DeviceIndex(gallery,"cpu")
        found, values = index.search(QUERY[0].numpy(),np.array([0,2]),2)
        np.testing.assert_array_equal(found,[1,3])
        np.testing.assert_allclose(values,[.6,.6])
        first = index.search(QUERY[0].numpy(),np.array([0,2]),1)
        np.testing.assert_array_equal(first[0],[1])
        empty = index.search(QUERY[0].numpy(),np.arange(5),10)
        self.assertEqual(len(empty[0]),0)


if __name__ == "__main__":
    unittest.main()
