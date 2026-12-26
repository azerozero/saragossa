"""Bound local performance imports and publish complete output files."""

from contextlib import contextmanager, ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile


class LimitExceeded(Exception):
    """Abort the whole import, including when a parser skips malformed records."""


class InputBudget:
    def __init__(self, mib):
        self.remaining = mib * 1024 * 1024

    def charge(self, size):
        self.remaining -= size
        if self.remaining < 0:
            raise LimitExceeded("input byte limit exceeded")

    def read(self, path):
        with path.open("rb") as stream:
            data = stream.read(self.remaining + 1)
        self.charge(len(data))
        return data

    def lines(self, path, errors="strict"):
        with path.open("rb") as stream:
            while line := stream.readline(self.remaining + 1):
                self.charge(len(line))
                yield line.decode("utf-8", errors=errors)


def check_outputs(inputs, *outputs):
    """Reject equivalent names, symlinks and existing hard links."""
    names, files = set(), set()
    for path in outputs:
        if path.resolve() in names or (path.exists() and not path.is_file()):
            raise ValueError("outputs must be distinct files")
        names.add(path.resolve())
        if path.exists():
            stat = path.stat()
            key = stat.st_dev, stat.st_ino
            if key in files:
                raise ValueError("outputs must be distinct files")
            files.add(key)
    for path in inputs:
        if path.resolve() in names:
            raise ValueError(f"output would overwrite input {path}")
        if files and path.exists():
            stat = path.stat()
            if (stat.st_dev, stat.st_ino) in files:
                raise ValueError(f"output would overwrite input {path}")


@contextmanager
def atomic_outputs(*paths):
    """Finish and close all temporary files before replacing any destination."""
    with ExitStack() as cleanup, ExitStack() as opened:
        streams = []
        for path in paths:
            stream = opened.enter_context(NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False))
            cleanup.callback(Path(stream.name).unlink, missing_ok=True)
            streams.append(stream)
        yield streams
        opened.close()
        for stream, path in zip(streams, paths):
            Path(stream.name).replace(path)
