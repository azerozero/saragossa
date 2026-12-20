"""Optional CPU tests with the pinned Python source and random miniature layers."""

from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

if importlib.util.find_spec("numpy") is None:
    raise unittest.SkipTest("Olala v4 fixtures require NumPy")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import export_v4 as export


@unittest.skipUnless((c.MODEL / "modeling_olala.py").is_file(), "needs local Olala source")
@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "transformers", "einops")),
                     "needs the PyTorch export environment")
class FullPrefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("modeling_olala.py", "configuration_olala.py"):
            c.require(c.sha(c.MODEL / name) == c.PINS[name], f"unexpected {name}")
        cls.enterClassContext(patch.dict(os.environ, export.ENV))
        import torch
        cls.torch = torch
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(c.TORCH_THREADS)
        cls.enterClassContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(42)
        with patch.object(sys, "path", [str(c.MODEL.parent), *sys.path]):
            cls.upstream = importlib.import_module("hfmodel.modeling_olala")
        # Construct a tiny random M/V/M stack directly. No checkpoint API.
        config = cls.upstream.OlalaConfig(
            layers_config="MVM", vocab_size=32, pad_token_id=0, bos_token_id=1, eos_token_id=2,
            hidden_size=16, base_depth=3, num_attention_heads=4, num_signal_heads_diff=3, head_dim=8,
            mamba_d_state=8, mamba_headdim=8, mamba_mimo_dim=2, moe=True,
            moe_num_routed_experts=4, moe_num_active_experts=2, moe_routed_input_dim=8,
            moe_routed_intermediate_size=16, moe_shared_intermediate_size=16,
            geodesic_update=True, mixer_gn=False, token_shift_attn=True, use_completed_p=True,
            softcap_attn=150., slw_wsize=c.CONTEXT, max_position_embeddings=c.CONTEXT)
        cls.model = cls.upstream.OlalaForCausalLM(config).eval()

    def test_attention_matches_pinned_eager_all_rows_and_bounds_scratch(self):
        torch = self.torch
        # Same GQA ratio, dtype and head dimension as the pinned V mixer.
        for n in (1024, 1025, 1137):
            q, k, v = [torch.randn(1, n, h, 128).bfloat16() for h in (8, 2, 2)]
            options = dict(causal=True, window_size=(32768, 0), softcap=150., softmax_scale=1 / 128)
            expected = self.upstream.eager_attention_forward(q, k, v, **options)
            with patch.object(torch, "matmul", wraps=torch.matmul) as matmul:
                actual = export.blocked_attention(q, k, v, **options)
                self.assertEqual(matmul.call_count, 2 * ((n + 511) // 512))
                for call in matmul.call_args_list:
                    self.assertEqual(call.args[0].size(2), 512)
                    self.assertIn(n, call.args[1].shape[-2:])
            self.assertEqual(actual.dtype, q.dtype)
            self.assertTrue(actual.is_contiguous())
            self.assertTrue(torch.equal(actual, expected))
        with self.assertRaisesRegex(ValueError, "contract"):
            export.blocked_attention(q, k[:, :-1], v[:, :-1], **options)

    def test_full_prefill_and_two_forced_steps_match_eager(self):
        torch = self.torch
        eager = export.model_step(self.model, plain_eager=True)
        candidate = export.model_step(self.model)
        original = self.upstream.eager_attention_forward
        for n in (4096, 4097, 6144):
            prompt = [i % 31 + 1 for i in range(n)]
            control, state = eager(prompt, 0, None)
            with patch.object(export, "blocked_attention", wraps=export.blocked_attention) as blocked:
                actual, cache = candidate(prompt, 0, None)
                self.assertEqual(blocked.call_count, int(n > 4096))
                self.assertIs(self.upstream.eager_attention_forward, original)
                self.assertGreater(np.ptp(actual), 0.)
                self.assertEqual(actual.tobytes(), control.tobytes())
                for attr in ("mamba3_angle_states", "mamba3_ssm_states", "mamba3_k_states",
                             "mamba3_v_states"):
                    for i in (0, 2):
                        self.assertTrue(torch.equal(getattr(cache, attr)[i], getattr(state, attr)[i]))
                for pos, token in enumerate((7, 9), n):
                    control, state = eager([token], pos, state)
                    actual, cache = candidate([token], pos, cache)
                    self.assertTrue(np.isfinite(actual).all())
                    self.assertEqual(actual.tobytes(), control.tobytes())
                    self.assertEqual(cache.past_length, [pos + 1] * 3)
                self.assertEqual(blocked.call_count, int(n > 4096))
        with self.assertRaisesRegex(ValueError, "single cached"):
            candidate([1, 2], n + 2, cache)
        with self.assertRaisesRegex(ValueError, "budget"):
            eager([1] * 8193, 0, None)

    def test_upstream_bf16_control_uses_the_same_schedule(self):
        model = deepcopy(self.model).bfloat16()
        prompt = [i % 31 + 1 for i in range(4097)]
        streams = []
        for plain in (True, False):
            step = export.model_step(model, plain_eager=plain)
            rows = export.rows_for(step, prompt, [3], 2, c.PLAIN_LIMIT, 32)
            streams.append([row.tobytes() for row, _ in rows])
        self.assertEqual(streams[0], streams[1])

    def test_mamba_cached_step_matches_one_more_row_in_the_scan(self):
        torch = self.torch
        mixer = self.model.model.layers[0].mixer
        states = self.upstream.HybridOlalaDynamicCache(self.model.config)
        full = self.upstream.HybridOlalaDynamicCache(self.model.config)
        with torch.inference_mode():
            x = torch.randn(1, 4098, self.model.config.hidden_size)
            mixer(x[:, :-1], cache_params=states)
            step = mixer(x[:, -1:], cache_params=states)[0]
            scan = mixer(x, cache_params=full)[0]
        torch.testing.assert_close(step, scan[:, -1:], atol=1e-5, rtol=1e-4)
        for attr in ("mamba3_angle_states", "mamba3_ssm_states", "mamba3_k_states",
                     "mamba3_v_states"):
            a, b = getattr(states, attr)[0], getattr(full, attr)[0]
            if attr == "mamba3_angle_states":
                a = torch.remainder(a, 2 * torch.pi)
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_32k_attention_shapes_without_allocating_the_scores(self):
        torch = self.torch
        q, k, v = [torch.empty(1, 32768, h, 128, device="meta", dtype=torch.bfloat16)
                   for h in (48, 12, 12)]
        with patch.object(torch.nn.functional, "softmax", wraps=torch.nn.functional.softmax) as sm:
            result = export.blocked_attention(q, k, v, causal=True, window_size=(32768, 0),
                                              softcap=150., softmax_scale=1 / 128)
        self.assertEqual(result.shape, q.shape)
        self.assertEqual(sm.call_count, 64)
        for call in sm.call_args_list:
            self.assertEqual(call.args[0].shape, (1, 48, 512, 32768))
            self.assertEqual(call.kwargs, dict(dim=-1, dtype=torch.float32))

    def test_restores_eager_on_failure_and_rejects_missing_calls(self):
        original = self.upstream.eager_attention_forward
        with self.assertRaises(InterruptedError), export.query_blocked(self.model, 4097):
            self.assertIsNot(self.upstream.eager_attention_forward, original)
            raise InterruptedError
        self.assertIs(self.upstream.eager_attention_forward, original)
        with self.assertRaisesRegex(ValueError, "missing attention"), export.query_blocked(self.model, 4097):
            pass
        self.assertIs(self.upstream.eager_attention_forward, original)


if __name__ == "__main__":
    unittest.main()
