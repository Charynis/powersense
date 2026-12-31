"""
PowerSense Pro -- push locally trained model artifacts to a running
instance (e.g. Render) via POST /models/upload.

Companion to train_powersense_pytorch.py: run that first to populate
models/trained/, then run this to get the result live on the deployed app
without a redeploy (main.py's /models/upload hot-reloads every registered
device's models as soon as a file lands).

Usage:
    python upload_models.py --url https://your-app.onrender.com
    python upload_models.py --url https://your-app.onrender.com --device fan01

Needs ADMIN_API_KEY in .env, with the same value as on the server. Only .pt
files are sent. Files trained before the scaler moved inside the .pt must be
retrained first, or the server will ignore them.
"""

import argparse
import os
import sys

import httpx
from dotenv import load_dotenv

load_dotenv()

MODEL_DIR = os.environ.get(
    "MODEL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "trained")
)
ADMIN_API_KEY = os.environ.get("ADMIN_API_KEY", "")


def _device_id_for(filename: str) -> str:
    """anomaly_fan01.pt -> fan01"""
    return os.path.splitext(filename)[0].partition("_")[2]


def upload_file(base_url: str, path: str) -> None:
    filename = os.path.basename(path)
    with open(path, "rb") as fh:
        resp = httpx.post(
            f"{base_url.rstrip('/')}/models/upload",
            files={"file": (filename, fh)},
            headers={"X-API-Key": ADMIN_API_KEY},
            timeout=60.0,
        )
    resp.raise_for_status()
    print(f"Uploaded {filename} -> {resp.json()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload trained models to a running PowerSense Pro instance")
    parser.add_argument("--url", required=True, help="Base URL of the deployed app, e.g. https://your-app.onrender.com")
    parser.add_argument(
        "--device", action="append", dest="devices",
        help="Only upload files for this device_id (repeatable). Default: every .pt in models/trained/.",
    )
    args = parser.parse_args()

    if not ADMIN_API_KEY:
        print("ADMIN_API_KEY is not set in .env -- the server would refuse the upload.")
        sys.exit(1)

    if not os.path.isdir(MODEL_DIR):
        print(f"No model directory at {MODEL_DIR} -- run train_powersense_pytorch.py first.")
        sys.exit(1)

    files = sorted(f for f in os.listdir(MODEL_DIR) if f.endswith(".pt"))
    if args.devices:
        files = [f for f in files if _device_id_for(f) in args.devices]

    if not files:
        print(f"No matching .pt files found in {MODEL_DIR}.")
        sys.exit(1)

    for filename in files:
        upload_file(args.url, os.path.join(MODEL_DIR, filename))

    print(f"Done -- uploaded {len(files)} file(s) to {args.url}.")


if __name__ == "__main__":
    main()
