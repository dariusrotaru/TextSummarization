from unittest import TestCase
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from src.notebook import ROOT, build


class NotebookTests(TestCase):
    def test_cells_and_embedded_source(self):
        book = json.loads(build().read_text())
        self.assertEqual(book["nbformat"], 4)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"src").mkdir()
            scope = {"project": root}
            for cell in book["cells"]:
                if cell["cell_type"] != "code":
                    continue
                source = "".join(cell["source"])
                code = compile(source, cell["id"], "exec")
                if source.startswith("(project / 'src/"):
                    exec(code, scope)
            for name in ("__init__", "data", "evaluate", "model", "compare", "figure"):
                path = Path("src") / f"{name}.py"
                self.assertEqual((root/path).read_text(), (ROOT/path).read_text())
