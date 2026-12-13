"""Selectively download, verify and install the official model artifacts."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REPO = "https://github.com/CrepuscularIRIS/softparent-cfm"
PRIMARY = "softparent-cfm_seed1127.pt"
SAFE = "softparent-cfm_seed1127.safetensors"
CATALOG = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "softparent-cfm"


def verify(path, name):
    """Check both length and SHA-256 before loading or reusing a file."""
    path = Path(path)
    spec = CATALOG[name]
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"{path}: wrong size for {name}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"{path}: SHA-256 mismatch for {name}")
    return path


def install(name, dest, source=None):
    """Publish only a complete verified file. Never replace existing work."""
    spec = CATALOG[name]
    dest = Path(dest)
    if dest.exists():
        return verify(dest, name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{REPO}/releases/download/{spec.get('release', 'v0.1.0')}/{name}"
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with (
            urlopen(url, timeout=90) if source is None else Path(source).open("rb") as src,
            temp.open("wb") as out,
        ):
            while block := src.read(1024 * 1024):
                if out.tell() + len(block) > spec["bytes"]:
                    raise ValueError(f"{name}: excess data")
                out.write(block)
        verify(temp, name)
        try:
            os.link(temp, dest)
        except FileExistsError:
            verify(dest, name)
        return dest
    finally:
        temp.unlink(missing_ok=True)


def fetch(name=PRIMARY, directory=CACHE):
    if name not in CATALOG:
        raise ValueError("unknown checkpoint")
    return install(name, Path(directory) / name)


def place(directory, root):
    """Preflight every source and existing destination before copying."""
    pairs = []
    for name, spec in CATALOG.items():
        if not name.endswith(".pt"):
            continue
        dst = Path(root) / spec["path"]
        src = verify(Path(directory) / name, name)
        if dst.exists():
            verify(dst, name)
        pairs.append((name, src, dst))
    for name, src, dst in pairs:
        print(install(name, dst, src))


if __name__ == "__main__":
    import sys

    place(sys.argv[1], Path.cwd())
