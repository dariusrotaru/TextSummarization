from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import json
from xml.etree import ElementTree
from src import compare, figure, evaluate


class ComparisonTests(TestCase):
    def test_matched_articles_and_review_protection(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            rows = [{"article": "A story.", "highlights": "Story.", "id": "a"}]
            (root/"validation.jsonl").write_text(json.dumps(rows[0]))
            with patch.multiple(compare, RESULTS=root, DATA=root, read=lambda split: rows), \
                    patch.multiple(evaluate, RESULTS=root, DATA=root), \
                    patch.object(figure, "RESULTS", root):
                cfg = dict(revision="x", max_input=256, max_output=48, beams=1, repeat_ngram=3)
                for name in ("lead3", "t5-base-weights", "t5-lora-8"):
                    evaluate.evaluate(name, rows, evaluate.lead3, "validation", cfg)
                compare.compare("validation", 1, 8)
                figure.chart("validation", 1, 8)
                ElementTree.parse(root/"scores-validation-1-8steps.svg")
                review = root/"review-validation-1-8steps.csv"
                review.write_text("annotation")
                compare.compare("validation", 1, 8)
                self.assertEqual(review.read_text(), "annotation")
                rows[0]["id"] = "changed"
                with self.assertRaises(ValueError):
                    compare.compare("validation", 1, 8)
