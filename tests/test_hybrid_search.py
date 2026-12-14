from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from photo_inventory.creator_alternatives import rank_alternatives


class HybridSearchTests(unittest.TestCase):
    def rank(self, candidates, query="camel", *, bursts=None, exclude_ids=None,
             max_per_burst=3, media_type="all", text_margin=0.045, query_embedding=True):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        ids = ["000000000001", *candidates]
        by_id = {photo_id: {"photo_id": photo_id, "relative_path": f"photos/{photo_id}.jpg"} for photo_id in ids}
        notes = []
        embeddings = {}
        for photo_id, spec in candidates.items():
            if spec.get("media_type"):
                by_id[photo_id]["media_type"] = spec["media_type"]
            if spec.get("note"):
                notes.append({"photo_id": photo_id, "vision_notes": spec["note"]})
            if spec.get("score") is not None:
                score = float(spec["score"])
                embeddings[photo_id] = [score, math.sqrt(max(0.0, 1 - score * score))]
        if notes:
            (folder / "vision_notes.json").write_text(json.dumps({"photos": notes}), encoding="utf-8")
        if not query:
            embeddings[ids[0]] = [1.0, 0.0]
        moments = {"episodes": []}
        if bursts:
            moments["episodes"].append({
                "moment_id": "moment",
                "bursts": [
                    {"burst_id": f"burst-{index}", "photo_ids": list(group)}
                    for index, group in enumerate(bursts)
                ],
            })
        config = {
            "text_min_similarity": 0.088,
            "text_top_margin": text_margin,
            "category_mismatch_penalty": 0.99,
        }
        return rank_alternatives(
            "test", ids[0], folder, by_id, moments, query,
            embeddings=embeddings,
            query_embedding=[1.0, 0.0] if query_embedding else None,
            vision_config=config,
            exclude_ids=set(exclude_ids or ()),
            result_limit=24,
            media_type=media_type,
            max_per_burst=max_per_burst,
        )

    def test_margin_and_hybrid_order_keep_raw_cosine_similarity(self):
        candidates = {
            "000000000011": {"score": 0.149},
            "000000000012": {"score": 0.115},
            "000000000013": {"score": 0.103},
            "000000000014": {"score": 0.149, "note": "Wielbłąd na pustyni."},
        }
        cards = self.rank(candidates)["similar"]
        self.assertEqual([c["photo_id"] for c in cards], ["000000000014", "000000000011", "000000000012"])
        self.assertNotIn("000000000013", [c["photo_id"] for c in cards])
        self.assertEqual(cards[0]["match_source"], "hybrid")
        self.assertEqual(cards[0]["similarity"], 0.149)
        self.assertEqual(cards[1]["match_source"], "onnx")
        self.assertEqual(cards[1]["similarity"], 0.149)
        self.assertEqual(cards[2]["similarity"], 0.115)

    def test_lexical_can_survive_low_cosine_and_outscore_threshold_only_onnx(self):
        candidates = {
            "000000000021": {"score": 0.088},
            "000000000022": {"score": 0.070, "note": "Filiżanka kawy."},
        }
        cards = self.rank(candidates, query="kawa")["similar"]
        self.assertEqual([c["photo_id"] for c in cards], ["000000000022", "000000000021"])
        self.assertEqual(cards[0]["match_source"], "lexical")
        self.assertEqual(cards[0]["similarity"], 0.070)
        self.assertEqual(cards[1]["match_source"], "onnx")
        self.assertEqual(cards[1]["similarity"], 0.088)

    def test_strong_onnx_outscores_weak_inherited_partial_lexical_match(self):
        candidates = {
            "000000000031": {"score": 0.135},
            "000000000032": {"score": 0.070, "note": "Stado wielbłądów idących przez pustynię."},
            "000000000033": {"score": 0.070},
        }
        cards = self.rank(
            candidates,
            query="herd of camels in the desert",
            bursts=[["000000000032", "000000000033"]],
            exclude_ids={"000000000032"},
        )["similar"]
        self.assertEqual([c["photo_id"] for c in cards], ["000000000031", "000000000033"])
        self.assertEqual(cards[0]["match_source"], "onnx")
        self.assertEqual(cards[0]["similarity"], 0.135)
        self.assertEqual(cards[1]["match_source"], "lexical")
        self.assertEqual(cards[1]["similarity"], 0.070)

    def test_burst_caps_apply_after_combined_ranking_and_unassigned_ids_are_individual(self):
        candidates = {
            "000000000041": {"note": "Wielbłąd."},
            "000000000042": {"note": "Wielbłądy."},
            "000000000043": {"note": "Camels."},
            "000000000044": {"note": "Camel."},
        }
        bursts = [["000000000041", "000000000042", "000000000043"]]
        gallery = self.rank(candidates, bursts=bursts, max_per_burst=3, query_embedding=False)["similar"]
        alternatives = self.rank(candidates, bursts=bursts, max_per_burst=2, query_embedding=False)["similar"]
        self.assertEqual(len(gallery), 4)
        self.assertEqual(len([c for c in gallery if c["photo_id"] != "000000000044"]), 3)
        self.assertEqual(len(alternatives), 3)
        self.assertEqual(len([c for c in alternatives if c["photo_id"] != "000000000044"]), 2)
        self.assertEqual({c["match_source"] for c in gallery}, {"lexical"})

    def test_photo_filter_precedes_cosine_cutoff_and_burst_limit(self):
        candidates = {
            "000000000051": {"score": 0.100, "media_type": "photo"},
            "000000000052": {"score": 0.130, "media_type": "video"},
        }
        cards = self.rank(
            candidates, bursts=[["000000000051", "000000000052"]],
            max_per_burst=1, media_type="photo",
        )["similar"]
        self.assertEqual([c["photo_id"] for c in cards], ["000000000051"])
        with self.assertRaises(ValueError):
            self.rank(candidates, media_type="audio")

    def test_image_to_image_still_uses_one_best_card_per_burst(self):
        candidates = {
            "000000000061": {"score": 0.90},
            "000000000062": {"score": 0.95},
        }
        result = self.rank(
            candidates, query="", bursts=[["000000000061", "000000000062"]],
            max_per_burst=3,
        )["similar"]
        self.assertEqual([c["photo_id"] for c in result], ["000000000062"])


if __name__ == "__main__":
    unittest.main()
