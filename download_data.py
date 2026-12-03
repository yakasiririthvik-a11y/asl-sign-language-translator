"""Download the ASLNow! fingerspelling dataset (MIT license) from Hugging Face.

https://huggingface.co/datasets/sid220/asl-now-fingerspelling
Each sample is a JSON list of 21 hand landmarks, stored in a folder named
after its letter. Files go to data/aslnow/<LETTER>/<id>.json.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import requests

REPO = "sid220/asl-now-fingerspelling"
TREE_URL = f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=true"
FILE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "aslnow")


def list_files():
    paths, url = [], TREE_URL
    while url:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        paths += [f["path"] for f in r.json() if f["type"] == "file" and f["path"].endswith(".json")]
        url = r.links.get("next", {}).get("url")  # the API pages its results
    return paths


def fetch(path):
    dest = os.path.join(OUT_DIR, path)
    if os.path.exists(dest):
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(8):
        r = requests.get(FILE_URL + path, timeout=30)
        if r.status_code != 429:  # 429 = rate limited; wait and retry
            break
        time.sleep(int(r.headers.get("Retry-After", 0)) or 2 ** attempt)
    r.raise_for_status()
    with open(dest, "wb") as f:
        f.write(r.content)


if __name__ == "__main__":
    paths = list_files()
    print(f"Downloading {len(paths)} samples...")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, paths))
    print(f"Done. Saved to {OUT_DIR}")
