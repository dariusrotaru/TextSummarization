from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from src import data
from src.evaluate import lead3, rouge, flags


class SummaryTests(TestCase):
    def test_lead(self):
        self.assertEqual(lead3("Dr. Lee ran. Two? Three! Four."), "Dr. Lee ran. Two? Three!")
        self.assertEqual(lead3("Only one."), "Only one.")

    def test_exact(self):
        self.assertEqual(list(rouge("Hello there!", "hello THERE").values()), [1, 1, 1])

    def test_order(self):
        scores = rouge("one two three", "three two one")
        self.assertEqual(scores["rouge1"], 1)
        self.assertEqual(scores["rouge2"], 0)
        self.assertAlmostEqual(scores["rougeL"], 1/3)

    def test_repeated(self):
        self.assertAlmostEqual(rouge("cat cat cat", "cat")["rouge1"], .5)
        self.assertFalse(any(rouge("", "cat").values()))

    def test_review(self):
        self.assertEqual(flags("John Smith ran 12 miles.", "Jane Smith ran 13 miles."),
                         {"names": ["Jane Smith"], "numbers": ["13"]})

    def test_split_safety(self):
        def row(index):
            return {"article": f"Text {index}", "id": str(index), "highlights": "News"}
        def mock_fetch(split, offset, length):
            choices = dict(train=[1], validation=[1, 2], test=[3])[split]
            return [row(i) for i in choices[offset:offset+length]]
        with TemporaryDirectory() as tmp, patch.object(data, "DATA", Path(tmp)), \
                patch.object(data, "fetch", mock_fetch):
            data.prepare([1, 1, 1])
            self.assertEqual(data.read("validation")[0]["id"], "2")
            (Path(tmp)/"test.jsonl").write_text("corrupted")
            with self.assertRaises(ValueError):
                data.read("test")
