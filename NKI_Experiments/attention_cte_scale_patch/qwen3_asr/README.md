# Qwen3-ASR-0.6B results: `attention_cte` scale patch

November 30, 2026. The same patch file and the same two `attention_cte.py` files as in Sections 2 and 3 of the [main report](../README.md), tested in a speech-to-text model.

Results are reported for prompts of 512, 1,024, 1,792, 1,920 and 4,096 tokens, with the first-token output of both kernels checked against a CPU reference.

## 1 Setup

- **Model:** Qwen3-ASR-0.6B, BF16; decoder with 28 layers, 16 query and 8 key/value heads, head size 128 (softmax scale 1/√128). The patched kernel runs in decoder prefill, causal attention. The audio encoder (head size 64) uses the same plain torch code in both arms.
- **Hardware and software:** trn2.48xlarge (spot, ap-south-2); torch 2.14.0, torch-neuronx 2.14.3.0.1, NKI 0.7.0, neuronx-cc 2.28.7631.0, transformers 4.57.6, qwen-asr 0.0.6.
- **Model path:** fixed-shape functions over the official qwen-asr modules, with the decoder calling the kernel directly. Encoder attention is limited to windows of 104 tokens (about 8 s). On CPU this path matched the official model at all nine lengths checked (128 to 4,096 tokens): same first token and top 10, largest relative score difference 0.0003%.
- **Inputs:** public LibriSpeech clips (`hf-internal-testing/librispeech_asr_dummy`), joined and trimmed to give exact decoder prompt lengths.
- **Measurement:** concurrency 1, batch size 1; 3 paired repeats, each the median of 20 warm requests. TPS = decoder prompt tokens ÷ TTFT. Processes compiled in parallel and were measured one at a time, on separate NeuronCore groups that were swapped between the two kernels on each repeat.

## 2 Decoder TTFT and prefill throughput

Token ids on the host to first token on the host, with the audio already encoded (the same definition as Table 1 of the main report).

| Prompt tokens | Audio | TTFT orig (ms) | TTFT patched (ms) | TPS orig | TPS patched | TPS change | Range, 3 pairs |
|---|---|---|---|---|---|---|---|
| 512 | 38 s | 13.54 | 13.48 | 37,826 | 37,971 | +0.38% | -0.07% to +0.75% |
| 1,024 | 78 s | 22.10 | 22.00 | 46,331 | 46,543 | +0.46% | -1.88% to +1.15% |
| 1,792 | 137 s | 34.19 | 34.24 | 52,410 | 52,330 | -0.15% | -0.55% to -0.08% |
| 1,920 | 147 s | 39.64 | 39.58 | 48,434 | 48,507 | +0.15% | -0.69% to +0.34% |
| 4,096 | 314 s | 95.93 | 94.54 | 42,697 | 43,324 | +1.47% | +1.01% to +1.55% |

**Table 1:** Qwen3-ASR-0.6B decoder. Positive TPS change means the patched kernel is faster.

## 3 TTFT and prefill throughput including the audio encoder

Audio features on the host to first token on the host. Audio feature extraction is not included.

| Prompt tokens | Audio | TTFT orig (ms) | TTFT patched (ms) | TPS orig | TPS patched | TPS change | Range, 3 pairs |
|---|---|---|---|---|---|---|---|
| 512 | 38 s | 45.27 | 45.34 | 11,309 | 11,293 | -0.15% | -0.15% to +0.11% |
| 1,024 | 78 s | 83.46 | 83.36 | 12,270 | 12,284 | +0.12% | -0.79% to +0.35% |
| 1,792 | 137 s | 139.21 | 139.29 | 12,873 | 12,865 | -0.06% | -0.07% to -0.03% |
| 1,920 | 147 s | 151.77 | 151.75 | 12,650 | 12,653 | +0.02% | -0.14% to +0.08% |
| 4,096 | 314 s | 311.73 | 310.73 | 13,140 | 13,182 | +0.32% | +0.32% to +0.55% |

**Table 2:** Qwen3-ASR-0.6B encoder and decoder. Encoder time, the same code in both arms, was about 32 ms at 512 tokens and 216 ms at 4,096.

## 4 Output check

Scores for the first generated token, compared with the official qwen-asr model on CPU (float32, windowed encoder attention). Each cell shows the largest score difference relative to the largest reference score, and how many of the top 10 tokens agree. The three repeats of each kernel gave identical scores.

| Prompt tokens | Original kernel | Patched kernel |
|---|---|---|
| 512 | 2.3%, 10/10 | 2.4%, 10/10 |
| 1,024 | 2.6%, 9/10 | 2.7%, 9/10 |
| 1,792 | 4.4%, 9/10 | 2.8%, 9/10 |
| 1,920 | 3.2%, 9/10 | 2.2%, 9/10 |
| 4,096 | 2.7%, 10/10 | 2.4%, 10/10 |

**Table 3:** Output scores against the CPU reference. At all five lengths, both kernels give the same first token as the reference.

## 5 Findings

- **Including the encoder,** prefill TPS with the patch is within 0.4% of the original at all five lengths in Table 2.
- **Decoder only,** it is within 0.5% at four lengths. At 4,096 tokens the patched kernel was faster in all three pairs: +1.47% median (+1.01% to +1.55%).
- **Output scores:** both kernels give the same first token as the reference, with 9 or 10 of the top 10 tokens in agreement.

## Files

| File | Contents |
|---|---|
| [`results/prefill_tps_decoder.csv`](results/prefill_tps_decoder.csv) | Decoder TTFT and TPS |
| [`results/prefill_tps_asr.csv`](results/prefill_tps_asr.csv) | The same, including the audio encoder |
| [`results/timings/`](results/timings/) | Timing records for each run |
| [`results/output_score_comparison.jsonl`](results/output_score_comparison.jsonl) | Output score comparisons |
| [`results/cpu_path_check.json`](results/cpu_path_check.json) | CPU check of the model path |
| [`results/inputs_manifest.json`](results/inputs_manifest.json) | Inputs used |
| [`results/environment.txt`](results/environment.txt), [`results/batches.log`](results/batches.log) | Software versions and run log |

The scripts that produced and summarized these results are in this folder.
