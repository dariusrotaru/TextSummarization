"""Cross-check separately generated adapter weights and all score records."""
from pathlib import Path
import csv, json, hashlib, sys
from evaluate_final import choose

def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def verify(root):
    steps=choose()
    assert digest(root/"data/manifest.json")==digest(Path("data/manifest.json"))
    for n in (32,128):
        m=Path(f"models/t5-lora-{n}")
        assert digest(root/m/"adapter_model.safetensors")==digest(m/"adapter_model.safetensors")
        original, replay = [json.loads((d/"run.json").read_text()) for d in [m,root/m]]
        assert original["losses"]==replay["losses"]
        print("Exact loss and adapter match",n)
    for split,size in [("validation",24),("test",32)]:
        models = ["lead3", "t5-base-weights"]
        models += ["t5-lora-32","t5-lora-128"] if split=="validation" else [f"t5-lora-{steps}"]
        for model in models:
            path=Path(f"results/{model}-{split}-{size}.json")
            original, replay=[json.loads(p.read_text()) for p in (path,root/path)]
            assert original["data_sha256"]==replay["data_sha256"]
            assert original["records"]==replay["records"]
            assert original["means"]==replay["means"]
            print(model,split,len(replay["records"]),"matched predictions and scores")
    book=json.loads(Path("results/executed.ipynb").read_text())
    code=[c for c in book["cells"] if c["cell_type"]=="code"]
    assert all(c["execution_count"] is not None for c in code)
    assert not any(out["output_type"]=="error" for c in code for out in c["outputs"])
    print("Successful code cells",len(code))

if __name__=="__main__":
    verify(Path(sys.argv[1]))

