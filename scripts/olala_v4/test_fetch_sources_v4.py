"""Offline fixtures for source selection, provenance and the v4 reader."""

import gzip
import importlib.util
import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if importlib.util.find_spec("numpy") is None:
    raise unittest.SkipTest("Olala v4 fixtures require NumPy")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_sources_v4 as fetch
from common import encoded, parse, sha


FR, DE, CODE, OTHER, CHAT, TOOLS = fetch.SHARDS


class Tokenizer:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=list(map(ord, text)))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def chat(i, when=None):
    return dict(conversation_id=str(i), sources=[dict(
        license="MIT", source_record_id=f"original-{i}", source_url="example",
        conversation_date=when)], messages=[
            dict(role="user", content=f"Question {i}"),
            dict(role="assistant", content="Réponse"),
            dict(role="user", content="Pourquoi ?"),
            dict(role="assistant", content="é" * 1700)])


class Sources(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.template = Mock()
        self.template.render.side_effect = lambda messages, **kw: "preamble" + "".join(
            "<|im_start|>" + m["role"] + m["content"]
            + ("<|channel_start|>tools" if m.get("tool_calls") else "") for m in messages)

    def test_seed_dates_provenance_and_deduplication(self):
        stream = [chat(i, "2026-04-30" if i < 10 else "2026-05-01T04:00:00Z")
                  for i in range(20)]
        stream.extend([chat(16), chat(25, None)])
        stream[-1]["sources"][0]["license"] = "unknown"

        def run(seed):
            return list(fetch.sample(CHAT, stream, self.template, Tokenizer(), fetch.Overlap([]),
                                     seed, 5, set()))

        docs = run(42)
        self.assertEqual(docs, run(42))
        self.assertNotEqual(docs, run(7))
        self.assertEqual(len({d["id"] for d in docs}), 5)
        for doc in docs:
            self.assertEqual(doc["dataset"], CHAT.dataset)
            self.assertEqual(doc["revision"], CHAT.revision)
            self.assertEqual(doc["file"], CHAT.file)
            self.assertEqual(doc["license"], "MIT")
            self.assertEqual(doc["domain"], "chat")
            self.assertTrue(10 <= doc["row_id"] < 20)
            self.assertEqual(doc["upstream_id"], f'original-{doc["row_id"]}')
            self.assertTrue(doc["text"].startswith("<|im_start|>user"))
        all_docs = fetch.sample(CHAT, stream, self.template, Tokenizer(), fetch.Overlap([]),
                                1, 25, set())
        self.assertEqual(len(list(all_docs)), 20)

    def test_short_prompt_reservation(self):
        rows = [chat(i) for i in range(4)]
        for row in rows[:2]:
            row["messages"][1]["content"] = "Long response " * 100
        docs = fetch.sample(CHAT, rows, self.template, Tokenizer(), fetch.Overlap([]),
                            42, 2, set())
        self.assertEqual({doc["row_id"] for doc in docs}, {2, 3})

    @patch.object(fetch.build, "STRATA", ("chat-independent", "chat-greedy"))
    def test_shared_chat_openings_exhaust_short_prompts(self):
        # The first 112 documents have only 54 distinct openings. The rest
        # show a second user turn after 255 tokens, so sample ranks them later.
        rows = [chat(i) for i in range(224)]
        for i, row in enumerate(rows):
            turns = row["messages"]
            if 53 <= i < 112:
                turns[0]["content"] = "Shared question"
            if i >= 112:
                turns[1]["content"] = "y" * 300
            turns[-1]["content"] = "x" * (91_000 if i < 12 else 4500) + str(i)

        def publish(count):
            docs = fetch.sample(CHAT, rows, self.template, Tokenizer(), fetch.Overlap([]),
                                20261217, count, set())
            used = set()
            with redirect_stdout(io.StringIO()):
                fetch.publish(self.root, docs, Tokenizer(), 32, 20261217, set(), used)
            return used

        with self.assertRaisesRegex(ValueError, "chat-greedy: exhausted .* for 512 tokens"):
            publish(112)
        used = publish(fetch.sample_size("chat", 32))
        self.assertEqual(len(used), (3 + 32) * 2 * 4)

    def test_unicode_overlap_in_continuation_and_short_chat(self):
        phrase = "Événement " * 7
        old = fetch.Overlap([dict(kind="raw", text="start " + phrase + "end"),
                             dict(kind="chat", messages=[dict(role="user", content="你好，世界！")])])
        row = dict(identifier="book", publication_date="1870", text="Bücher " * 1000)
        clean = fetch.document(DE, 0, row, None)
        self.assertEqual(clean["language"], "de")
        self.assertEqual(clean["text"], row["text"])
        self.assertTrue(old.matches("prefix 你好,世界! suffix"))
        row["text"] += "E\u0301VE\u0301NEMENT\n  " * 7
        self.assertEqual(list(fetch.sample(DE, [row], None, Tokenizer(), old, 42, 1, set())), [])

    def test_file_identity_and_license(self):
        row = dict(code="fn main() {}", repo_name="owner/project", path="main.rs",
                   license="apache-2.0", language="Rust")
        doc = fetch.document(CODE, 2, row, None)
        self.assertEqual(doc["id"], fetch.document(OTHER, 5, row, None)["id"])
        self.assertEqual(doc["license"], "Apache-2.0")
        self.assertIsNone(fetch.document(CODE, 3, dict(row, license="unknown"), None))
        prose = dict(complete_text="Un été", file_id="42", date="1830")
        self.assertEqual(fetch.document(FR, 1, prose, None)["text"], "Un été")

    def test_tool_call_and_response(self):
        messages = [dict(role="system", content="omit"),
                    dict(role="user", content="question"),
                    dict(role="assistant", content=None, tool_calls=[dict(
                        id="c1", function=dict(name="weather", arguments='{"city":"Lyon"}'))]),
                    dict(role="tool", content="sunny", tool_call_id="c1", name="weather")]
        row = dict(session_id="s", messages=messages)
        doc = fetch.document(TOOLS, 4, row, self.template)
        self.assertEqual(doc["license"], "CC-BY-4.0")
        turns = self.template.render.call_args.kwargs["messages"]
        self.assertEqual([m["role"] for m in turns], ["user", "assistant", "tool"])
        self.assertEqual(turns[1]["tool_calls"][0]["function"]["arguments"], {"city": "Lyon"})
        self.assertEqual(turns[2]["tool_call_id"], "c1")
        incomplete = dict(row, messages=messages[:-1])
        self.assertIsNone(fetch.document(TOOLS, 4, incomplete, self.template))
        messages[2]["tool_calls"][0]["function"]["arguments"] = "bad json"
        self.assertIsNone(fetch.document(TOOLS, 4, row, self.template))

    def test_download_preflight_and_cache_integrity(self):
        path = self.root / CHAT.file
        with gzip.open(path, "wb") as file:
            file.write(encoded(chat(1)) + b"\n")
        size = path.stat().st_size
        hub = Mock()
        hub.hf_hub_url.side_effect = lambda **kw: kw["revision"]
        hub.get_hf_file_metadata.side_effect = lambda rev, token: SimpleNamespace(
            size=size, commit_hash=rev, etag=sha(path))
        hub.hf_hub_download.return_value = str(path)
        with patch.dict(sys.modules, {"huggingface_hub": hub}), \
                patch.object(fetch, "SHARDS", (CHAT, TOOLS)), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "exceed"):
                list(fetch.download(self.root, 2 * size - 1))
            hub.hf_hub_download.assert_not_called()
            files = list(fetch.download(self.root, 2 * size))
            self.assertEqual(files, [(CHAT, path), (TOOLS, path)])
            self.assertEqual(list(fetch.rows(path)), [chat(1)])
            request = hub.hf_hub_download.call_args.kwargs
            self.assertIs(request["token"], False)
            self.assertEqual(request["cache_dir"], self.root / "downloads")
            self.assertEqual(request["revision"], TOOLS.revision)

            def corrupt(**kwargs):
                path.write_bytes(b"x" * size)
                return path

            hub.hf_hub_download.side_effect = corrupt
            with self.assertRaisesRegex(ValueError, "mismatch"):
                list(fetch.download(self.root, 2 * size))

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "optional fetch dependency")
    def test_parquet_row_numbers_across_batches(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.root / FR.file
        data = [dict(complete_text=f"été {i}", file_id=str(i), date="1890") for i in range(70)]
        pq.write_table(pa.Table.from_pylist(data), path, row_group_size=20)
        self.assertEqual(list(fetch.rows(path)), data)

    def test_real_builder_pilot_then_disjoint_32k_holdout(self):
        def docs():
            def fixture(shard, i):
                tail = "x" * (91_000 if i < 8 else 4500)
                if shard == FR:
                    return dict(complete_text=f"été {i} " + tail, file_id=str(i), date="1870")
                if shard == CODE:
                    return dict(code=f"fn f{i}() " + tail, repo_name="a/b", path=f"{i}.rs",
                                language="Rust", license="mit")
                if shard == CHAT:
                    row = chat(i)
                    row["messages"][-1]["content"] = tail
                    return row
                return dict(session_id=str(i), messages=[
                    dict(role="user", content=f"lookup {i}"),
                    dict(role="assistant", tool_calls=[dict(id="c", function=dict(
                        name="lookup", arguments="{}"))]),
                    dict(role="tool", tool_call_id="c", name="lookup", content=tail)])

            seen = set()
            for shard in (FR, CODE, CHAT, TOOLS):
                stream = (fixture(shard, i) for i in range(80))
                yield from fetch.sample(shard, stream, self.template, Tokenizer(),
                                        fetch.Overlap([]), 99, 80, seen)

        dest = self.root / "sources.jsonl"
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "exhausted"):
                fetch.publish(self.root, [], Tokenizer(), 32, 99, set(), set())
            self.assertFalse(dest.exists())
            used = set()
            fetch.publish(self.root, docs(), Tokenizer(), 32, 99, set(), used)
        self.assertEqual(len(dest.read_bytes().splitlines()), 320)
        self.assertEqual(parse(dest.read_bytes().splitlines()[0])["domain"], "prose")
        self.assertEqual(len(used), (32 + 3) * 8 * 4)


if __name__ == "__main__":
    unittest.main()
