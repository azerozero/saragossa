# Archived performance notes

These notes describe earlier implementations and completed experiments.
For current settings, see [acceleration defaults](../../acceleration-defaults.md).

| Note | What the experiment covered |
|---|---|
| [Flash-Next conversion](flashnext-convert.md) | FP8 to q4e8 tensor conversion before the Metal port |
| [Flash-Next CPU reference](flashnext-cpu-ref.md) | Uncached f32 comparisons before [resident decode](../flashnext-resident.md) |
| [Qwen4 prefill profiling](qwen4-prefill-profile.md) | AR versus MTP depth 1, using a local runner and prompt files outside the repository |
| [Qwen3.8 quantization](quant-campagne-42bpw.md) | The 4.200 bpw candidate failed the runtime criterion. The [measurements](data/quant-campagne-42bpw/) accompany the report. |
| [Prefix cache latency](prefix-cache-agent.md) | RAM and SSD reuse on the next turn of a Qwen3.8 conversation |
