"""Copy a model with safetensors shards whose data is aligned to 16 KiB.

MLX writes a JSON header of arbitrary length: the data starts at an odd
offset and `SARAGOSSA_RUST_MMAP_WEIGHTS=1` cannot wrap it without a copy.
The header is padded with spaces (allowed by the format) so that the data
starts on a page boundary; the relative offsets, already aligned to
16 bytes by MLX, stay unchanged. The other files, except hidden files, are
symbolic links to the source.

Usage: python3 -I tools/quant/safetensors_align.py SOURCE DESTINATION
"""
import json
import shutil
import struct
import sys
from pathlib import Path

PAGE = 16384


def align(source: Path, destination: Path) -> None:
    with source.open("rb") as src:
        (length,) = struct.unpack("<Q", src.read(8))
        header = src.read(length)
        json.loads(header)
        padded = header.rstrip(b" ")
        padded += b" " * (-(8 + len(padded)) % PAGE)
        with destination.open("xb") as dst:
            dst.write(struct.pack("<Q", len(padded)))
            dst.write(padded)
            shutil.copyfileobj(src, dst, 64 << 20)


def main() -> None:
    source, destination = (Path(arg).resolve() for arg in sys.argv[1:3])
    if destination.is_relative_to(source):
        sys.exit(f"destination {destination} is under the source {source}")
    destination.mkdir(parents=True)
    for path in sorted(source.iterdir()):
        target = destination / path.name
        if path.name.startswith("."):
            # Caches and git metadata stay specific to the source.
            continue
        if path.suffix == ".safetensors":
            align(path, target)
        else:
            target.symlink_to(path.resolve())


if __name__ == "__main__":
    main()
