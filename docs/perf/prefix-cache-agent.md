# Prefix cache: TTFT of an agent turn (24 Nov 2026)

Model: Qwen3.8-27B 4-bit, M5 Max. Measurement: `prefill_ms` of turn N+1
(+58 to +103 tokens) of an agent conversation, via
`bench/tour_agent_ttft.py`. Raw data: local bench logs.

| Context | Case | prefill_ms | Reused tokens |
|---|---|---|---|
| 16k | cold | 19.0 s | 0 |
| 16k | RAM cache | 0.30 s | prompt N |
| 16k | SSD cache, before fix | 19.7 s | 0 |
| 16k | SSD cache, after fix | 1.87 s | 15232 |
| 16k | edit in the middle of the prompt | 20.6 to 21.8 s | 0 (expected) |
| 32k | cold | 45.1 s | 0 |
| 32k | RAM cache | 0.44 s | prompt N |
| 32k | SSD cache, after fix | not re-measured | |

The fix (`2d53374`) makes the MTP prefill reread the longest aligned boundary
of the SSD index: the exact key of prompt N+1 is never there.

## Known limits

- `prefix_ssd skipped reason=writer_busy`: the SSD writer has a single slot,
  so the write of the full prompt is lost if it is busy.
- A shorter RAM hit is still preferred over a longer SSD boundary.
