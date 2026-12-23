"""CPU-only harness tests: no server, weights, network, or GPU."""

import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import contracts as c
from launcher import configuration, diagnostic_text, log_tail, server, stop, verify_mode
from matrix import CHAT, MESSAGES, SPEECH, Case, Matrix
from run import FAIL, OK, UNSUPPORTED, execute_case, write_report
from transport import Clients


def chat():
    return {"id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": "test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Bonjour"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}}


def chunks(with_usage=False):
    def chunk(delta, reason=None):
        return {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "test",
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
    result = [chunk({"role": "assistant"}), chunk({"content": "Bonjour"}), chunk({}, "stop")]
    if with_usage:
        for item in result:
            item["usage"] = None
        result.append(dict(result[0], choices=[], usage=chat()["usage"]))
    return result


def message():
    return {"id": "msg-test", "type": "message", "role": "assistant", "model": "test",
            "content": [{"type": "text", "text": "Bonjour"}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 3, "output_tokens": 1}}


def events():
    initial = dict(message(), content=[], stop_reason=None, usage={"input_tokens": 3, "output_tokens": 0})
    return [{"type": "message_start", "message": initial},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Bonjour"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 1}},
            {"type": "message_stop"}]


class Contracts(unittest.TestCase):
    def test_valid_chat_and_message(self):
        c.chat(chat(), "test", 8)
        c.anthropic(message(), "test", 8)

    def test_missing_fields_are_not_filled_by_sdk_defaults(self):
        for key in ("id", "created", "usage", "model", "choices"):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                value = chat()
                del value[key]
                c.chat(value, "test", 8)

    def test_reject_coercion_boolean_and_inconsistent_usage(self):
        for value in (True, "1", -1, 0.5, 9):
            with self.subTest(value=value), self.assertRaises(AssertionError):
                body = chat()
                body["usage"]["completion_tokens"] = value
                c.chat(body, "test", 8)

    def test_content_and_finish_reason(self):
        for content, reason in (("", "stop"), ([], "stop"), ("Bonjour", "unknown"), ("Bonjour", "tool_calls")):
            with self.subTest(content=content, reason=reason), self.assertRaises(AssertionError):
                value = chat()
                value["choices"][0]["message"]["content"] = content
                value["choices"][0]["finish_reason"] = reason
                c.chat(value, "test", 8)

    def test_embeddings_shape_dimension_normalization(self):
        body = {"object": "list", "model": "test", "data": [
            {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}]}
        c.embeddings(body, "test", 1, 2)
        for vector in ([1.0], [0.0, 0.0], [float("nan"), 0], [True, 0], [2.0, 0]):
            with self.subTest(vector=vector), self.assertRaises(AssertionError):
                body["data"][0]["embedding"] = vector
                c.embeddings(body, "test", 1, 2)

    def test_models_require_exact_registry(self):
        body = {"object": "list", "data": [{"id": "test", "object": "model", "created": 0, "owned_by": "local"}]}
        c.models(body, ["test"])
        with self.assertRaises(AssertionError):
            c.models(body, ["other"])

    def test_error_envelopes_are_not_interchangeable(self):
        value = {"error": {"type": "invalid_request_error", "message": "body trop grand"}}
        c.error(value, contains="body")
        with self.assertRaises(AssertionError):
            c.error(value, anthropic=True)
        c.error(dict(value, type="error"), anthropic=True)

    def test_sse_crlf_comments_and_multiline(self):
        payload = b': ping\r\nevent: message\r\ndata: {"a":\r\ndata: 1}\r\n\r\n'
        self.assertEqual(list(c.sse_frames(payload.splitlines(keepends=True))), [("message", '{"a":\n1}')])

    def test_sse_truncation_and_malformed_utf8(self):
        for payload in (b'data: {}\n', b'data: \xff\n\n', b'garbage\n\n'):
            with self.subTest(payload=payload), self.assertRaises((AssertionError, UnicodeDecodeError)):
                list(c.sse_frames(payload.splitlines(keepends=True)))

    def test_openai_stream_with_and_without_usage(self):
        for usage in (False, True):
            self.assertEqual(c.openai_stream(chunks(usage), "test", 8, usage), "Bonjour")

    def test_openai_stream_truncation_identity_and_order(self):
        invalid = []
        invalid.append(chunks()[:-1])
        invalid.append(chunks()[1:])
        invalid.append(chunks() + [chunks()[1]])
        changed = chunks()
        changed[1]["id"] = "other"
        invalid.append(changed)
        changed = chunks()
        changed[1]["created"] = 2
        invalid.append(changed)
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(AssertionError):
                c.openai_stream(value, "test", 8)

    def test_openai_missing_usage_and_tool_fragments(self):
        with self.assertRaises(AssertionError):
            c.openai_stream(chunks(), "test", 8, True)
        missing_null = chunks(True)
        del missing_null[0]["usage"]
        with self.assertRaises(AssertionError):
            c.openai_stream(missing_null, "test", 8, True)
        value = chunks()
        value[1]["choices"][0]["delta"] = {"tool_calls": [{"index": 0, "id": "call-1", "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":'}}]}
        continuation = copy.deepcopy(value[1])
        continuation["choices"][0]["delta"] = {"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}
        value.insert(2, continuation)
        value[-1]["choices"][0]["finish_reason"] = "tool_calls"
        c.openai_stream(value, "test", 8, tools=True)
        value[2]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] = "INVALID"
        with self.assertRaises(json.JSONDecodeError):
            c.openai_stream(value, "test", 8, tools=True)

    def test_anthropic_stream_reconstructs_message(self):
        self.assertEqual(c.anthropic_stream(events(), "test", 8), message())

    def test_anthropic_stream_rejects_order_and_truncation(self):
        invalid = [events()[:-1], events()[1:], events() + [events()[-1]]]
        wrong = events()
        wrong[2]["index"] = 1
        invalid.append(wrong)
        wrong = events()
        wrong[2], wrong[3] = wrong[3], wrong[2]
        invalid.append(wrong)
        wrong = events()
        del wrong[3]
        invalid.append(wrong)
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(AssertionError):
                c.anthropic_stream(value, "test", 8)

    def test_anthropic_stream_tool_input_json(self):
        value = events()
        value[1]["content_block"] = {"type": "tool_use", "id": "tool-1", "name": "get_weather", "input": {}}
        value[2]["delta"] = {"type": "input_json_delta", "partial_json": '{"city":"Paris"}'}
        value[4]["delta"]["stop_reason"] = "tool_use"
        c.anthropic_stream(value, "test", 8, tools=True)
        value[2]["delta"]["partial_json"] = '{"city":'
        with self.assertRaises(json.JSONDecodeError):
            c.anthropic_stream(value, "test", 8, tools=True)


class Runner(unittest.TestCase):
    def test_unsupported_is_never_a_pass(self):
        action = Mock()
        row = execute_case(Case(CHAT, "tools", action, "known unsupported"), "test", "ar")
        self.assertEqual(row["status"], UNSUPPORTED)
        self.assertFalse(row["executed"])
        action.assert_not_called()

    def test_expected_rejection_failure_is_not_hidden(self):
        case = Case(CHAT, "unsupported_fixture", Mock(side_effect=AssertionError("accepted")), "expected 501",
                    verify_rejection=True)
        row = execute_case(case, "test", "ar")
        self.assertEqual(row["status"], FAIL)
        self.assertTrue(row["executed"])

    def test_successful_rejection_remains_unsupported(self):
        case = Case(CHAT, "unsupported_fixture", lambda: None, "expected 501", verify_rejection=True)
        self.assertEqual(execute_case(case, "test", "ar")["status"], UNSUPPORTED)

    def test_report_counts_and_redaction(self):
        case = Case(CHAT, "simple", Mock(side_effect=ValueError("private-location")))
        row = execute_case(case, "test", "ar", ["private-location"])
        report = {"revision": "test", "suite": "full", "results": [row]}
        with tempfile.TemporaryDirectory() as temporary:
            write_report(Path(temporary), report)
            data = json.loads((Path(temporary) / "report.json").read_text())
            self.assertEqual(data["counts"], {FAIL: 1})
            self.assertNotIn("private-location", (Path(temporary) / "report.md").read_text())

    def test_matrix_is_unique_and_smoke_reuses_same_cases(self):
        for family in ("chat", "embed", "stt", "tts", "audio"):
            matrix = Matrix(None, "test", family)
            keys = [(case.endpoint, case.option) for case in matrix.cases]
            self.assertEqual(len(keys), len(set(keys)))
            self.assertTrue(all(case in matrix.cases for case in matrix.selected("smoke")))
            self.assertTrue(all(case.action or case.unsupported for case in matrix.cases))

    def test_n_rejection_is_a_gate_not_a_static_skip(self):
        matrix = Matrix(None, "test", "chat")
        case = next(case for case in matrix.cases if case.option == "n_rejected")
        self.assertFalse(case.unsupported)

    def test_complete_pcm_runs_only_with_tts(self):
        clients = Mock()
        samples = b"\xff\x1f\x01\xe0" * 24000
        clients.wire.return_value = (200, {"Content-Type": "audio/pcm", "Content-Length": str(len(samples)),
                                           "X-Saragossa-Audio-Sample-Rate": "24000"}, samples)
        for family in ("tts", "audio", "chat", "stt", "embed"):
            clients.wire.reset_mock()
            case = next(case for case in Matrix(clients, "test", family).cases if case.option == "format_pcm")
            row = execute_case(case, "test", "ar")
            if family in {"tts", "audio"}:
                self.assertEqual(row["status"], OK, row)
                self.assertEqual(row["metrics"], {"sample_rate": 24000, "duration_seconds": 2.0})
                endpoint, body = clients.wire.call_args.args
                self.assertEqual(endpoint, SPEECH)
                self.assertEqual(body["response_format"], "pcm")
                self.assertIs(body["stream"], False)
            else:
                self.assertEqual(row["status"], UNSUPPORTED)
                clients.wire.assert_not_called()

    def test_pcm_rejects_bad_headers_wav_truncation_and_silence(self):
        clients = Mock()
        matrix = Matrix(clients, "test", "tts")
        samples = b"\x00\x80" * 48000
        for overrides, audio in [
            ({"content-type": "audio/wav"}, samples),
            ({"x-saragossa-audio-sample-rate": ""}, samples),
            ({"x-saragossa-audio-sample-rate": "0"}, samples),
            ({"content-length": "4"}, samples),
            ({}, b"RIFF" + samples), ({}, samples[:-1]), ({}, samples[:4]), ({}, bytes(len(samples))),
        ]:
            headers = {"content-type": "audio/pcm", "x-saragossa-audio-sample-rate": "24000",
                       "content-length": str(len(audio)), **overrides}
            clients.wire.return_value = (200, headers, audio)
            with self.assertRaises(AssertionError):
                matrix.speech_format("pcm")

    def test_speech_codecs_require_individual_response_format_rejections(self):
        clients = Mock()
        cases = {case.option: case for case in Matrix(clients, "test", "audio").cases if case.endpoint == SPEECH}
        for fmt in ("mp3", "opus", "aac", "flac"):
            case = cases["format_" + fmt]
            error = {"type": "invalid_request_error", "message": "codec unavailable", "param": "response_format"}
            clients.wire.return_value = (400, {}, json.dumps({"error": error}).encode())
            row = execute_case(case, "test", "ar")
            self.assertTrue(row["executed"])
            self.assertEqual(row["status"], UNSUPPORTED, row)
            self.assertEqual(clients.wire.call_args.args[1]["response_format"], fmt)
            for status, param in [(200, "response_format"), (400, "voice")]:
                error["param"] = param
                clients.wire.return_value = (status, {}, json.dumps({"error": error}).encode())
                self.assertEqual(execute_case(case, "test", "ar")["status"], FAIL)

    def test_families_do_not_mislabel_tools(self):
        for flint in (False, True):
            matrix = Matrix(None, "test", "chat", flint)
            tool = next(case for case in matrix.cases if case.endpoint == CHAT and case.option == "tools_auto")
            self.assertEqual(bool(tool.unsupported), not flint)
            none = next(case for case in matrix.cases if case.endpoint == MESSAGES and case.option == "tools_none")
            self.assertTrue(none.unsupported)

    def test_ar_clears_inherited_flags_and_uses_explicit_alias(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "config.json").write_text('{"model_type":"qwen3_5"}')
            with patch.dict(os.environ, {"E2E_QWEN38_MODEL": str(path), "SARAGOSSA_RUST_MTP_DECODE": "1",
                                         "SARAGOSSA_RUST_DFLASH_DRAFT_DIR": "inherited", "RETI_RUST_MTP_DECODE": "1"}):
                _, _, args, env, _ = configuration("qwen38", "ar")
            self.assertEqual(args, ["--model", "qwen38=" + str(path.resolve())])
            self.assertEqual(env["SARAGOSSA_RUST_MTP_DECODE"], "0")
            self.assertNotIn("SARAGOSSA_RUST_DFLASH_DRAFT_DIR", env)
            self.assertNotIn("RETI_RUST_MTP_DECODE", env)
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")

    def test_stop_escalates_and_waits_without_starting_a_process(self):
        process = Mock(pid=123, poll=Mock(return_value=None))
        process.wait.side_effect = [subprocess.TimeoutExpired("fake", 10), 0]
        with patch("launcher.os.killpg") as kill:
            stop(process)
        self.assertEqual(kill.call_count, 2)
        self.assertEqual(process.wait.call_count, 2)

    def test_server_cleanup_after_case_failure_without_network_or_process(self):
        process = Mock(pid=123, poll=Mock(return_value=None))
        health = io.BytesIO(b'{"status":"ok"}')
        health.status = 200
        registry = io.BytesIO(b'{"object":"list","data":[]}')
        registry.status = 200
        opener = Mock()
        opener.open.side_effect = [health, registry]
        reservation = Mock()
        reservation.getsockname.return_value = ("127.0.0.1", 12345)
        with patch("launcher.subprocess.Popen", return_value=process), \
             patch("launcher.socket.socket") as sock, \
             patch("launcher.urllib.request.build_opener", return_value=opener), \
             patch("launcher.os.killpg") as kill:
            sock.return_value.__enter__.return_value = reservation
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                with server(Path("unused"), [], {}, 1) as (_, _, log, _):
                    self.assertTrue(log.exists())
                    raise RuntimeError("test failure")
        kill.assert_called_once()
        process.wait.assert_called_once()
        self.assertFalse(log.exists())

    def test_auxiliary_profiles_use_exact_cli_flags_without_dummy_llm(self):
        with tempfile.TemporaryDirectory() as temporary:
            env = {name: temporary for name in (
                "E2E_E5_MODEL", "E2E_WHISPER_MODEL", "E2E_QWEN3_TTS_MODEL")}
            for target, flags in (("e5", ["--embed-model"]), ("whisper", ["--stt-model"]),
                                  ("qwen3_tts", ["--tts-model"]),
                                  ("audio", ["--tts-model", "--stt-model"])):
                with self.subTest(target=target), patch.dict(os.environ, env):
                    _, _, args, _, _ = configuration(target, "ar")
                    self.assertEqual(args[::2], flags)
                    self.assertEqual(args[1::2], [str(Path(temporary).resolve())] * len(flags))

    def test_startup_diagnostics_survive_cleanup_and_reach_both_reports(self):
        for failure in ("exit", "timeout", "spawn"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as output:
                diagnostic = {"mode": "ar"}
                process = Mock(pid=123, poll=Mock(return_value=7 if failure == "exit" else None))
                def launch(command, **kwargs):
                    self.assertIs(kwargs["stdout"], kwargs["stderr"])
                    kwargs["stdout"].write(("stdout marker\nstderr marker\nkey=" +
                        command[command.index("--api-key") + 1] +
                        "\nmodel=/private/weights/model\n" +
                        "cached=/Users/another/cache/model\n").encode())
                    if failure == "spawn":
                        raise OSError("synthetic spawn failure")
                    return process
                opener = Mock()
                opener.open.side_effect = OSError("not ready")
                reservation = Mock()
                reservation.getsockname.return_value = ("127.0.0.1", 12345)
                with patch("launcher.subprocess.Popen", side_effect=launch), \
                     patch("launcher.socket.socket") as sock, \
                     patch("launcher.urllib.request.build_opener", return_value=opener), \
                     patch("launcher.time.monotonic", side_effect=[0, 2]), \
                     patch("launcher.stop") as stopped:
                    sock.return_value.__enter__.return_value = reservation
                    with self.assertRaises((AssertionError, OSError)):
                        with server(Path("unused"), ["--embed-model", "/private/weights/model"],
                                    {}, 1, diagnostic, ["/private/weights/model"]):
                            self.fail("failed server must not be yielded")
                self.assertEqual(stopped.call_count, int(failure != "spawn"))
                self.assertFalse(diagnostic["ready"])
                self.assertEqual(diagnostic["returncode"], 7 if failure == "exit" else None)
                self.assertIn("stdout marker", diagnostic["log_tail"])
                self.assertIn("stderr marker", diagnostic["log_tail"])
                self.assertNotIn("e2e-", diagnostic["log_tail"])
                self.assertNotIn("/private/", json.dumps(diagnostic))
                self.assertNotIn("/Users/", json.dumps(diagnostic))
                report = {"revision": "test", "suite": "full", "results": [],
                          "server_diagnostics": [diagnostic]}
                write_report(Path(output), report)
                for name in ("report.json", "report.md"):
                    saved = (Path(output) / name).read_text()
                    self.assertIn("stderr marker", saved)
                    self.assertNotIn("/private/", saved)

    def test_log_tail_is_bounded_and_redacts_discovered_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "log"
            path.write_text("old line\n" * 2000 + "last line\n")
            tail = log_tail(path)
            self.assertLessEqual(len(tail.splitlines()), 40)
            self.assertLessEqual(len(tail.encode()), 8192)
            self.assertTrue(tail.endswith("last line"))
        self.assertEqual(diagnostic_text('path="/Users/person/model with spaces"', []),
                         "path=<local>")

    def test_mode_cannot_silently_fall_back(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "log"
            path.write_text("saragossa serve completion model=test decode_path=ar\n")
            verify_mode("ar", path, "test")
            with self.assertRaises(AssertionError):
                verify_mode("mtp", path, "test")
            path.write_text("saragossa serve MTP actif model=test sidecar=x\n"
                            "saragossa serve drafter DFlash actif model=test block_size=8\n"
                            "saragossa serve completion model=test decode_path=mtp\n")
            verify_mode("dflash", path, "test")

    @unittest.skipUnless(importlib.util.find_spec("openai") and importlib.util.find_spec("anthropic"),
                         "official SDKs not installed; stdlib contract tests remain available")
    def test_pinned_sdk_clients_and_official_response_models_offline(self):
        clients = Clients("http://127.0.0.1:1", "local-test-key", 1)
        self.assertEqual(clients.anthropic.auth_headers, {"Authorization": "Bearer local-test-key"})
        self.assertEqual(clients.openai.auth_headers, {"Authorization": "Bearer local-test-key"})
        clients.close()
        from openai.types.chat import ChatCompletion, ChatCompletionChunk
        from anthropic.types import Message
        c.chat(ChatCompletion.model_validate(chat()).model_dump(exclude_unset=True), "test", 8)
        c.anthropic(Message.model_validate(message()).model_dump(exclude_unset=True), "test", 8)
        c.openai_stream([ChatCompletionChunk.model_validate(x).model_dump(exclude_unset=True)
                         for x in chunks(True)], "test", 8, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
