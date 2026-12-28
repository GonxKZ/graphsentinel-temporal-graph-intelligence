"""Fails when the history of Git holds data, trained models or a file that is too large to be code.

The licence of Elliptic does not allow anyone to share its rows, and what a later commit removes can
still be downloaded. It looks at every commit that leads to HEAD.
"""

import subprocess
import sys
from collections.abc import Iterator
from pathlib import PurePosixPath

LIMIT = 1024 * 1024
DATA = "arrow avro csv db duckdb feather h5 hdf5 mat npy npz orc parquet sqlite sqlite3 tsv xls xlsx"
MODELS = "bin ckpt gguf joblib model onnx pb pickle pkl pt pth safetensors tflite ubj"
ARCHIVES = "7z bz2 gz rar tar tgz xz zip zst"
REJECTED = {f".{ending}" for ending in f"{DATA} {MODELS} {ARCHIVES}".split()}


def git(*arguments: str, given: str | None = None) -> str:
    return subprocess.run(["git", *arguments], input=given, capture_output=True, text=True, check=True).stdout


def rejected() -> Iterator[str]:
    names = set(git("log", "--format=", "--name-only", "--no-renames", "-m", "-z", "HEAD").split("\0"))
    for name in sorted(names - {""}):
        if PurePosixPath(name).suffix.lower() in REJECTED:
            yield f"{name} looks like data, a trained model or an archive"
    objects = git("rev-list", "--objects", "HEAD")
    for line in git(
        "cat-file", "--batch-check=%(objecttype) %(objectsize) %(rest)", given=objects
    ).splitlines():
        kind, size, name = line.split(" ", 2)
        if kind == "blob" and int(size) > LIMIT:
            yield f"{name} has {int(size):,} bytes, and the limit is {LIMIT:,}"


def main() -> int:
    if git("rev-parse", "--is-shallow-repository").strip() == "true":
        print("This clone lacks part of the history, so nothing can be said: `git fetch --unshallow`")
        return 1
    found = list(rejected())
    print("\n".join(found) or "Neither data nor models in the history")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
