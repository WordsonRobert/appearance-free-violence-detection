# headless public test of colab/reviewer.ipynb: fetch the notebook from the public repo at tag v1.0.0 and run every code
# cell in order in one namespace (as a notebook kernel). Nothing local is uploaded: the cells clone the public GitHub repo
# and download both bundles from Zenodo record 25705660.
import json, time, traceback, urllib.request
URL = "https://raw.githubusercontent.com/WordsonRobert/appearance-free-violence-detection/v1.0.0/colab/reviewer.ipynb"
nb = json.load(urllib.request.urlopen(URL))
print("notebook:", URL, flush=True)
G = {}
for i, c in enumerate(x for x in nb["cells"] if x["cell_type"] == "code"):
    src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
    t = time.time(); print(f"===== CELL {i}: {src.splitlines()[0][:70]}", flush=True)
    try:
        exec(src, G)
        print(f"===== CELL {i} OK {time.time() - t:.0f}s", flush=True)
    except Exception:
        traceback.print_exc(); print(f"===== CELL {i} FAILED {time.time() - t:.0f}s", flush=True); break
print("REVIEWER_TEST_END", flush=True)
