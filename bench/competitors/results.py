"""Shared reader for the results journal, recoverable after an interruption."""

import json
import os
import pathlib
import tempfile
import warnings


def read_results(path, *, repair_tail=False, allow_truncated=True):
    """Ignore a single invalid final line without a line ending, with a warning.

    Any invalid line that is terminated or followed by another line stays fatal.
    Resume archives the fragment before truncating. Imports require intact rows.
    A valid last line without LF gets an LF before resume.
    """
    path = pathlib.Path(path)
    raw_lines = path.read_bytes().splitlines(keepends=True)
    rows, valid_bytes, truncated = [], 0, False
    for index, raw in enumerate(raw_lines):
        try:
            row = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if not allow_truncated or index != len(raw_lines) - 1 or raw.endswith((b"\n", b"\r")):
                raise ValueError(f"{path.name}: invalid JSON on line {index + 1}") from None
            warnings.warn(f"{path.name}: truncated last JSON line ignored "
                          f"(line {index + 1})", RuntimeWarning, stacklevel=2)
            truncated = True
            break
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}: JSON object expected on line {index + 1}")
        rows.append(row)
        valid_bytes += len(raw)
    if repair_tail and raw_lines and not raw_lines[-1].endswith(b"\n"):
        with path.open("r+b") as out:
            if truncated:
                with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".partial-",
                                                 delete=False) as archive:
                    archive.write(raw_lines[-1])
                    archive.flush()
                    os.fsync(archive.fileno())
                out.truncate(valid_bytes)
            else:
                out.seek(0, 2)
                out.write(b"\n")
    return rows


def _self_check():
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "results.jsonl"
        first = b'{"kind":"entry_done"}\n'
        for fragment in (b'{"kind":', b'{"kind":"part', b'{"kind":"\xc3'):
            original = first + fragment
            path.write_bytes(original)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                assert read_results(path) == [{"kind": "entry_done"}]
                assert len(caught) == 1 and "truncated" in str(caught[0].message)
                assert path.read_bytes() == original
                assert read_results(path, repair_tail=True) == [{"kind": "entry_done"}]
            assert path.read_bytes() == first
            with path.open("ab") as out:
                out.write(b'{"kind":"run_start"}\n')
            assert len(read_results(path)) == 2
        for invalid in (first + b'{"kind":\n', b'{"kind":\n' + first,
                        first + b'{"kind":\n{"kind":', b'[]\n'):
            path.write_bytes(invalid)
            try:
                read_results(path, repair_tail=True)
            except ValueError:
                pass
            else:
                raise AssertionError("corruption accepted")
            assert path.read_bytes() == invalid
        path.write_bytes(first.rstrip(b"\n"))
        assert read_results(path, repair_tail=True) == [{"kind": "entry_done"}]
        assert path.read_bytes() == first
        path.write_bytes(b"")
        assert read_results(path, repair_tail=True) == []


if __name__ == "__main__":
    _self_check()
    print("results: auto-test ok")
