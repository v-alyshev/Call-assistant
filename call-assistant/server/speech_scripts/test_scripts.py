"""Проверки каталога речевых скриптов и его совместимости с MAB."""
import json
import tempfile
import unittest
from pathlib import Path

from mab_module.mab_core import CallCenterBandit, ScriptCatalog

SCRIPTS = Path(__file__).resolve().with_name("scripts.json")
INTENTS = {"cancel", "price", "other"}
TONES = {"neutral", "empathic", "formal", "consultative", "concise"}


class ScriptTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(SCRIPTS.read_text(encoding="utf-8"))

    def test_intents(self):
        self.assertEqual(set(self.data), INTENTS)

    def test_schema_ids_and_tones(self):
        seen = set()
        for intent, items in self.data.items():
            with self.subTest(intent=intent):
                self.assertIsInstance(items, list)
                self.assertLessEqual(3, len(items))
                self.assertLessEqual(len(items), 5)
                self.assertEqual(len({item["text"] for item in items}), len(items))
                tones = set()
                for item in items:
                    self.assertEqual(set(item), {"script_id", "tone", "text"})
                    for value in item.values():
                        self.assertIsInstance(value, str)
                        self.assertTrue(value.strip())
                    sid = item["script_id"]
                    self.assertTrue(sid.startswith(intent + "_"))
                    self.assertNotIn(sid, seen)
                    seen.add(sid)
                    self.assertIn(item["tone"], TONES)
                    self.assertNotIn(item["tone"], tones)
                    tones.add(item["tone"])

    def test_catalog(self):
        catalog = ScriptCatalog(SCRIPTS)
        self.assertEqual(catalog.reload(), {k: len(v) for k, v in self.data.items()})
        for intent, items in self.data.items():
            self.assertEqual(set(catalog.get_ids(intent)), {i["script_id"] for i in items})
            for item in items:
                self.assertEqual(catalog.get_meta(intent, item["script_id"]), item)
        self.assertEqual(catalog.get_ids("unknown_intent"), [])

    def test_mab_recommendations(self):
        with tempfile.TemporaryDirectory() as tmp:
            bandit = CallCenterBandit(
                scripts_path=SCRIPTS,
                storage_path=Path(tmp) / "weights.json",
                log_path=Path(tmp) / "history.jsonl",
            )
            for intent, items in self.data.items():
                expected = {i["script_id"]: i for i in items}
                for pad in ((-0.8, 0.8, 0.6), (0.0, 0.0, 0.0), (0.6, -0.3, 0.1)):
                    with self.subTest(intent=intent, pad=pad):
                        result = bandit.recommend(intent, pad, confidence=0.9, top_k=3)
                        self.assertEqual(result["intent"], intent)
                        recs = result["recommendations"]
                        self.assertEqual(len(recs), 3)
                        self.assertEqual(len({r["script_id"] for r in recs}), 3)
                        for rec in recs:
                            item = expected[rec["script_id"]]
                            self.assertEqual(rec["text"], item["text"])
                            self.assertEqual(rec["tone"], item["tone"])
            with self.assertRaises(ValueError):
                bandit.recommend("unknown_intent", (0, 0, 0))

    def test_mab_feedback_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = dict(scripts_path=SCRIPTS,
                         storage_path=Path(tmp) / "weights.json",
                         log_path=Path(tmp) / "history.jsonl")
            bandit = CallCenterBandit(**paths)
            for intent in sorted(INTENTS):
                result = bandit.recommend(intent, (-0.6, 0.7, 0.4), confidence=0.9)
                sid = result["recommendations"][0]["script_id"]
                feedback = bandit.feedback(result["decision_id"], sid,
                                           (0.2, 0.1, 0.0), after_confidence=0.9,
                                           outcome="resolved")
                self.assertTrue(feedback["updated"])
                self.assertEqual(feedback["chosen_script"], sid)
                self.assertEqual(feedback["pulls"], 1)
            restored = CallCenterBandit(**paths)
            for intent in INTENTS:
                self.assertEqual(sum(r["pulls"] for r in restored.get_all_stats()[intent]), 1)
            self.assertTrue(paths["log_path"].is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
