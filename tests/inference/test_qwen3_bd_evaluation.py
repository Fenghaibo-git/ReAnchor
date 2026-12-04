import json
import tempfile
import unittest
from pathlib import Path

from dinfer.qwen3_bd.evaluation import load_json_objects, load_records, score_ruler


class EvaluationTests(unittest.TestCase):
    def test_qa_uses_any_reference_and_other_tasks_use_recall(self):
        inputs = [{"id": "a", "prompt": "find", "gold": ["BLUE", "red"]}]
        pred = [{"id": "a", "prompt": "find", "prediction": "blue"}]
        self.assertEqual(score_ruler(inputs, pred, "qa_1")["oc_score"], 100)
        self.assertEqual(score_ruler(inputs, pred, "niah_multivalue")["oc_score"], 50)

    def test_duplicate_missing_extra_and_wrong_prompt_are_rejected(self):
        inputs = [{"id": 7, "prompt": "question", "gold": ["blue"]}]
        good = {"id": 7, "prompt": "question", "prediction": "blue"}
        for pred in ([], [good, good], [dict(good, id=9)], [dict(good, prompt="other")]):
            with self.assertRaises(ValueError):
                score_ruler(inputs, pred, "cwe")

    def test_concat_json_parser_preserves_braces_inside_strings(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records.jsonl"
            records = [{"id": 7, "prompt": 'literal } { and "quotes"'}, {"id": 20, "prompt": "second"}]
            path.write_text("".join(json.dumps(row, indent=2) for row in records))
            self.assertEqual(load_json_objects(path), records)
            path.write_text(json.dumps({"details": records}))
            self.assertEqual([row["id"] for row in load_records(path)], [7, 20])


if __name__ == "__main__":
    unittest.main()
