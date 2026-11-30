# attention_cte: Softmax-Scale Patch A/B

HolboxAI Model Performance Engineering

November 25, 2026

## 1 Overview

This report isolates the effect of one patch to the nkilib **prefill attention kernel** (`attention_cte`). For a non-power-of-two softmax scale (1/√128), the patch keeps scores in fp32 and applies the scale inside the softmax `exp`, instead of multiplying it into the bf16 Q tile on `range_select` paths. It also enables sequence packing at this scale.

### 1.1 Setup

- **Hardware:** trn2.48xlarge (16× Trainium2, 64 NeuronCores), spot, ap-south-2.
- **Software:** SDK 2.33.1, torch-neuronx 2.14, NKI 0.7.0, neuronx-cc 2.28.
- **A/B:** two library copies differing only in `attention_cte.py` (base `ad2f1b9`; patch: 2 files, +100 / −22), run order alternated.
- **Model test:** Qwen3-0.6B, BF16, 28 layers, head size 128, 2 logical NeuronCores; a custom forward pass calls the kernel directly. Concurrency 1, random token IDs; 3 repeats, each the median of 20 warm requests.
- **Kernel test:** Qwen3-235B per-device shape (batch 16, head size 128, causal), device time, 5 repeats.

### 1.2 Position in the inference pipeline

```text
Audio input -> Audio encoder -> Decoder prefill -> First token -> Decode loop
                     ^                  ^
          Audio-MLP NKI report   This patch: attention_cte
           (encoder MLP)         (prefill self-attention)
|<----------------------- TTFT window ------------------>|
```

**Figure 1:** Position of each change, drawn on a speech-to-text pipeline. In a text-only model the pipeline starts at decoder prefill. This patch was measured on the text-only Qwen3-0.6B (Sections 2 and 3) and on Qwen3-ASR-0.6B (Section 4).

Both changes act before the first token, so both belong to the TTFT window. They target different blocks: the reference report changes the **audio encoder's MLP**; this patch changes **self-attention in decoder prefill**.

## 2 Results

### 2.1 Model TTFT and prefill throughput

| Prompt tokens | TTFT orig (ms) | TTFT patched (ms) | Change | TPS orig | TPS patched | Change |
|---|---|---|---|---|---|---|
| 512 | 13.38 | 13.36 | -0.15% | 38,258 | 38,315 | +0.15% |
| 2,048 | 36.87 | 37.21 | +0.91% | 55,539 | 55,036 | -0.91% |
| 4,096 | 94.66 | 94.04 | -0.65% | 43,272 | 43,554 | +0.65% |

**Table 1:** Qwen3-0.6B. TPS = prefill input tokens/s (prompt length ÷ TTFT).

### 2.2 Prefill kernel latency

| Prompt tokens | Original (ms) | Patched (ms) | Change in time |
|---|---|---|---|
| 512 | 0.107 | 0.101 | -4.99% (within spread) |
| 1,024 | 0.216 | 0.219 | +1.30% (within spread) |
| 2,048 | 0.505 | 0.535 | +5.85% |
| 4,096 | 1.354 | 1.330 | -1.75% |
| 8,192 | 4.427 | 4.397 | -0.67% |

**Table 2:** One `attention_cte` call. Within spread: paired runs moved in both directions.

## 3 Conclusion

| Metric | Original | Patched | Change | Faster / better |
|---|---|---|---|---|
| TTFT, 512 tokens (ms) | 13.38 | 13.36 | -0.15% | Even (<1%) |
| TTFT, 2,048 tokens (ms) | 36.87 | 37.21 | +0.91% | Even (<1%) |
| TTFT, 4,096 tokens (ms) | 94.66 | 94.04 | -0.65% | Even (<1%) |
| Kernel latency, 2,048 tokens (ms) | 0.505 | 0.535 | +5.85% | Original |
| Kernel latency, 4,096 tokens (ms) | 1.354 | 1.330 | -1.75% | Patched |
| Kernel latency, 8,192 tokens (ms) | 4.427 | 4.397 | -0.67% | Even (<1%) |
| Sequence packing, head size 128 | Fails | Passes | Fixed | Patched |

**Table 3:** Summary comparison.

### 3.1 Interpretation

The patch is a **functional fix**: sequence packing now runs at head size 128. **TTFT and prefill TPS stay within 1%** at all three prompt lengths. At kernel level the effect depends on length: slower at 2,048 tokens, slightly faster at 4,096 and 8,192. In the 9 model outputs checked against plain PyTorch attention (of 18 timed runs), the first token and top 10 candidates matched.

## 4 Qwen3-ASR-0.6B

November 30, 2026. The same patch file and the same two `attention_cte.py` files as in Sections 2 and 3, tested in a speech-to-text model. Code and results are in [`qwen3_asr/`](qwen3_asr/).

### 4.1 Setup

- **Model:** Qwen3-ASR-0.6B, BF16; decoder with 28 layers, 16 query and 8 key/value heads, head size 128 (softmax scale 1/√128). The patched kernel runs in decoder prefill, causal attention. The audio encoder (head size 64) uses the same plain torch code in both arms.
- **Hardware and software:** trn2.48xlarge (spot, ap-south-2); torch 2.14.0, torch-neuronx 2.14.3.0.1, NKI 0.7.0, neuronx-cc 2.28.7631.0, transformers 4.57.6, qwen-asr 0.0.6.
- **Model path:** fixed-shape functions over the official qwen-asr modules, with the decoder calling the kernel directly. Encoder attention is limited to windows of 104 tokens (about 8 s). On CPU this path matched the official model at all nine lengths checked (128 to 4,096 tokens): same first token and top 10, largest relative score difference 0.0003%.
- **Inputs:** public LibriSpeech clips (`hf-internal-testing/librispeech_asr_dummy`), joined and trimmed to give exact decoder prompt lengths.
- **Measurement:** concurrency 1, batch size 1; 3 paired repeats, each the median of 20 warm requests. TPS = decoder prompt tokens ÷ TTFT. Processes compiled in parallel and were measured one at a time, on separate NeuronCore groups that were swapped between the two kernels on each repeat.

### 4.2 Decoder TTFT and prefill throughput

Token ids on the host to first token on the host, with the audio already encoded (the same definition as Table 1).

| Prompt tokens | Audio | TTFT orig (ms) | TTFT patched (ms) | TPS orig | TPS patched | TPS change | Range, 3 pairs |
|---|---|---|---|---|---|---|---|
| 512 | 38 s | 13.54 | 13.48 | 37,826 | 37,971 | +0.38% | -0.07% to +0.75% |
| 1,024 | 78 s | 22.10 | 22.00 | 46,331 | 46,543 | +0.46% | -1.88% to +1.15% |
| 1,792 | 137 s | 34.19 | 34.24 | 52,410 | 52,330 | -0.15% | -0.55% to -0.08% |
| 1,920 | 147 s | 39.64 | 39.58 | 48,434 | 48,507 | +0.15% | -0.69% to +0.34% |
| 4,096 | 314 s | 95.93 | 94.54 | 42,697 | 43,324 | +1.47% | +1.01% to +1.55% |

**Table 4:** Qwen3-ASR-0.6B decoder. Positive TPS change means the patched kernel is faster.

### 4.3 TTFT and prefill throughput including the audio encoder

Audio features on the host to first token on the host. Audio feature extraction is not included.

| Prompt tokens | Audio | TTFT orig (ms) | TTFT patched (ms) | TPS orig | TPS patched | TPS change | Range, 3 pairs |
|---|---|---|---|---|---|---|---|
| 512 | 38 s | 45.27 | 45.34 | 11,309 | 11,293 | -0.15% | -0.15% to +0.11% |
| 1,024 | 78 s | 83.46 | 83.36 | 12,270 | 12,284 | +0.12% | -0.79% to +0.35% |
| 1,792 | 137 s | 139.21 | 139.29 | 12,873 | 12,865 | -0.06% | -0.07% to -0.03% |
| 1,920 | 147 s | 151.77 | 151.75 | 12,650 | 12,653 | +0.02% | -0.14% to +0.08% |
| 4,096 | 314 s | 311.73 | 310.73 | 13,140 | 13,182 | +0.32% | +0.32% to +0.55% |

**Table 5:** Qwen3-ASR-0.6B encoder and decoder. Encoder time, the same code in both arms, was about 32 ms at 512 tokens and 216 ms at 4,096.

### 4.4 Output check

Scores for the first generated token, compared with the official qwen-asr model on CPU (float32, windowed encoder attention). Each cell shows the largest score difference relative to the largest reference score, and how many of the top 10 tokens agree. The three repeats of each kernel gave identical scores.

| Prompt tokens | Plain torch on Trainium | Original kernel | Patched kernel |
|---|---|---|---|
| 512 | 2.0%, 10/10 | 2.3%, 10/10 | 2.4%, 10/10 |
| 1,024 | 2.0%, 9/10 | 2.6%, 9/10 | 2.7%, 9/10 |
| 1,792 | 2.5%, 10/10 | 4.4%, 9/10 | 2.8%, 9/10 |
| 1,920 | 2.5%, 10/10 | 3.2%, 9/10 | 2.2%, 9/10 |
| 2,048 | **96.0%, 0/10, wrong** | **106.8%, 0/10, wrong** | **96.5%, 0/10, wrong** |
| 2,176 | **98.9%, 0/10, wrong** | **101.0%, 0/10, wrong** | **97.9%, 0/10, wrong** |
| 4,096 | **99.2%, 0/10, wrong** | 2.7%, 10/10 | 2.4%, 10/10 |

**Table 6:** Output scores against the CPU reference.

- **512, 1,024, 1,792, 1,920 and 4,096 tokens:** both kernels give the same first token as the reference, with 9 or 10 of the top 10 in agreement.
- **2,048 and 2,176 tokens:** the original kernel, the patched kernel and plain torch attention on Trainium all give wrong outputs, so the timings at these lengths are not valid and are left out of Tables 4 and 5. At each length all Trainium runs produced identical encoder output. The CPU decoder, given the encoder output from the original-kernel run, matches the reference (differences 0.24% and 0.35%, 10/10), which places the mismatch in the Trainium decoder run.
- **4,096 tokens:** plain torch attention on Trainium gives a wrong output, while both kernels match the reference.

### 4.5 Findings

- **Including the encoder,** prefill TPS with the patch is within 0.4% of the original at all five lengths in Table 5.
- **Decoder only,** it is within 0.5% at four lengths. At 4,096 tokens the patched kernel was faster in all three pairs: +1.47% median (+1.01% to +1.55%).
- **Output scores** match the reference closely for both kernels at the five lengths in Tables 4 and 5.
