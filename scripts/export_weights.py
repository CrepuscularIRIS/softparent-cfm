"""Export the exact paper endpoint without optimizer state or pickle metadata."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    catalog = Path(__file__).resolve().parents[1] / "src/softparent_cfm/checkpoints.json"
    spec = json.loads(catalog.read_text())["softparent-cfm_seed1127.pt"]
    with args.source.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != spec["sha256"]:
            parser.error("source does not match the published seed 1127 checkpoint")
    if args.output.exists():
        parser.error("output already exists")
    ck = torch.load(args.source, weights_only=True, map_location="cpu")
    weights = ck["model"]
    save_file(
        {k: v.contiguous() for k, v in weights.items()},
        args.output,
        metadata={"source_sha256": spec["sha256"]},
    )
    result = load_file(args.output)
    if weights.keys() != result.keys():
        raise ValueError("state keys changed during export")
    for name, tensor in weights.items():
        torch.testing.assert_close(result[name], tensor, atol=0, rtol=0)
    print(f"Verified {len(weights)} tensors from step {ck['step']}")


if __name__ == "__main__":
    main()
