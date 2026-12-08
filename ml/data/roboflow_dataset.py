"""Inspect or download a Roboflow Universe dataset via the Roboflow REST API.

The API key is read from the ROBOFLOW_API_KEY environment variable or from the
repo-root `.env` file (git-ignored). It is never printed or logged.

Step 1 — inspect (licence, classes, versions, split sizes). Record the licence
in docs/data_sources.md BEFORE downloading (brief §5):
    ml/.venv/Scripts/python ml/data/roboflow_dataset.py info <workspace>/<project>

Step 2 — download one version in YOLO format into ml/datasets/<name>/:
    ml/.venv/Scripts/python ml/data/roboflow_dataset.py download <workspace>/<project> --version N --name <name>
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
API = "https://api.roboflow.com"


def api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY")
    env = REPO / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("ROBOFLOW_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("ROBOFLOW_API_KEY not set. Put it in the repo-root .env file (see .env.example).")
    return key


def get_json(path: str, key: str) -> dict:
    url = f"{API}/{path}?{urllib.parse.urlencode({'api_key': key})}"
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-tool"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:300]
        raise SystemExit(f"Roboflow API error {e.code} for {path}: {body}") from None


def info(slug: str) -> None:
    key = api_key()
    data = get_json(slug, key)
    p = data.get("project", {})
    print(f"Project: {p.get('name')} ({slug})")
    print(f"Type: {p.get('type')}")
    for k in ("license", "licence"):
        if k in p:
            print(f"Licence: {p[k]}")
    if "license" not in p and "licence" not in p:
        print("Licence: NOT reported by the API - check the dataset page manually before downloading")
    print(f"Images: {p.get('images')}  Splits: {p.get('splits')}")
    classes = p.get("classes") or {}
    print(f"Classes ({len(classes)}): " + ", ".join(f"{k}={v}" for k, v in sorted(classes.items(), key=lambda kv: -kv[1])))
    for v in data.get("versions", []):
        vid = str(v.get("id", "")).split("/")[-1]
        print(
            f"  version {vid}: images={v.get('images')} splits={v.get('splits')} "
            f"preprocessing={json.dumps(v.get('preprocessing'))} augmentation={'yes' if v.get('augmentation') else 'no'}"
        )
    extra = {k: v for k, v in p.items() if k not in {"classes"}}
    print("\nRaw project fields:", ", ".join(sorted(extra)))


def download(slug: str, version: int, name: str, fmt: str = "yolov8") -> None:
    key = api_key()
    out = REPO / "ml" / "datasets" / name
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already exists and is not empty")
    link = None
    for _ in range(30):  # Roboflow may need time to generate the export
        data = get_json(f"{slug}/{version}/{fmt}", key)
        link = (data.get("export") or {}).get("link")
        if link:
            break
        time.sleep(5)
    if not link:
        raise SystemExit("Export link not ready after waiting; try again later.")
    print(f"Downloading {slug} v{version} ({fmt}) ...")
    with urllib.request.urlopen(urllib.request.Request(link, headers={"User-Agent": "dataset-tool"}), timeout=600) as r:
        blob = r.read()
    print(f"  {len(blob) / 1e6:.1f} MB")
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for m in z.infolist():
            target = (out / m.filename).resolve()
            if not str(target).startswith(str(out.resolve())):
                raise SystemExit(f"Unsafe path in zip: {m.filename}")
        z.extractall(out)
    (out / "SOURCE.json").write_text(
        json.dumps({"roboflow": slug, "version": version, "format": fmt, "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2),
        encoding="utf-8",
    )
    print(f"Extracted to {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("info")
    a.add_argument("slug", help="workspace/project")
    b = sub.add_parser("download")
    b.add_argument("slug")
    b.add_argument("--version", type=int, required=True)
    b.add_argument("--name", required=True)
    b.add_argument("--format", default="yolov8")
    args = ap.parse_args()
    if args.cmd == "info":
        info(args.slug)
    else:
        download(args.slug, args.version, args.name, args.format)
    return 0


if __name__ == "__main__":
    sys.exit(main())
