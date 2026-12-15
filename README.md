# ncnn MoE Runtime

A C++20 runtime for sparse Mixture-of-Experts transformer inference on CPU and
Vulkan. It compiles a model package into an immutable execution graph, keeps
Expert weights outside the dense working set, and exposes independent Sessions
for prefill, decode, generation, batching, and speculative decoding.

## Supported

| Model | Package `model_type` | Notes |
| --- | --- | --- |
| GPT-OSS-20B / 120B | `gpt_oss` | Routed + shared Experts, native text interface |
| DeepSeek-V4-Flash / Vision / DSpark | `deepseek_v4` | MLA/GatedDelta paths, DSpark decoding, optional DeepSeekV4-ViT image input + `exp_probs_b_vl` routing |
| Qwen3 dense | `qwen3` | Dense Transformer |
| Qwen3.5 / Qwen3.6 | `qwen3_5`, `qwen3_5_moe` | Dense and MoE, native C++ Qwen-ViT image/video input, optional MXFP4 Expert sidecar |
| Qwen3.8-Flash-Next | `qwen4_exp` | MoE backbone, native C++ Qwen-ViT image/video input, optional MXFP4 Expert sidecar |
| Qwen4-35B-A3B | `qwen4_moe` | Gated-Residual hybrid MoE with QSA indexer + PLE, native Qwen4 tiktoken tokenizer/chat encoding, continuous image/video with Vulkan mRoPE, one gated-residual MTP draft layer, optional MXFP4 main+MTP Expert sidecar |
| Gemma-4 26B-A4B / Dense | `gemma4`, `gemma4_text` | Dense or parallel dense+MoE FFN, partial RoPE, native C++ Gemma4-ViT + USM Conformer audio |
| Phi-mini-MoE-instruct | `phimoe` | CPU and Hybrid |
| Ling-3.0-tiny | `bailing_hybrid` | Hybrid attention/FFN layout |
| Nemotron-Labs-Image / NemotronH | `nemotron_h` | Mamba2 selective scan, NoPE attention, routed/shared UpDown Experts, native C++ L24SQ-ViT image I/O |

Supported weight formats:

```text
BF16, FP8 E4M3, INT4, INT8, MxFp4,
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K,
Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, IQ4_XS
```

FP8 checkpoints may mix blockwise (`weight_scale_inv`) and per-tensor
(`weight_scale`) scales; per-tensor scales also cover one scale shared by all
shards of a sharded embedding table. Routed FP8 Experts execute on Vulkan as a
whole-Expert gate/up/SwiGLU/down macro chain over the blockwise FP8 weights, so
`--backend hybrid` keeps attention, shared Experts, routed Experts, and the
dense chain on the GPU (mixed BF16/FP8 checkpoints degrade to the CPU Expert
waves only when the Expert GPU cache cannot be created). FP8 QSA/GatedDeltaNet
and PLE projections plus the gated-residual LM head run through the same FP8
chain; INT8 dense weights (per-output-row scale) execute on Vulkan as BF16
device copies built at operator-construction time, keeping the INT8 payload for
CPU. PLE embedding shards support native Qn_K row decoding on the GPU, and
INT4/INT8 PLE rows decode from their self-contained group scales. QSA,
GatedDeltaNet, PLE key/value, shared-Expert, and LM-head projections select
their Vulkan operator per projection, so BF16, FP8, Qn_K, and INT8 weights may
be mixed inside one layer. Qwen4 GGUF packages expose their `nextn` block as the
MTP draft layer; MTP speculative decoding is opt-in (`--speculative`). The
verification window batches all draft rows in one target forward and replays the
accepted prefix through Gated DeltaNet, draft acceptance is reported
(`Spec accepted/draft`) and
drafting stops after repeated rejections. Full-resident Expert banks accept
Qn_K/INT4/FP8 weights next to the MXFP4/BF16 layouts.

Optional package tools:

```text
tools/import_quantized.py          AWQ/GPTQ/GGUF -> native Safetensors
tools/compile_expert_artifact.py   Routed BF16 Experts -> MXFP4 sidecar (Qwen3.6/Qwen3.8/Qwen4/Gemma-4/Nemotron-H)
tools/align_safetensors.py         Rewrite Safetensors shards with aligned payload offsets
tools/ncnn_moe.py                  Unified CLI/TUI entry point (run/chat/gen/inspect/sessions)
```

Native text requires tokenizer assets from the model package. Token-ID input
works without them.

Some F32/BF16 Safetensors exports start their payload at an unaligned offset.
The runtime then copies large float weights to host memory instead of mapping
them, which can exhaust the automatic host-memory budget on memory-tight
machines. Repack such a checkpoint once with
`python tools/align_safetensors.py PATH/TO/MODEL` (writes
`PATH/TO/MODEL-aligned`) and load the aligned directory instead.

## Quick Start

Build the worker first; see [Build](#build). The default worker location is
`build-ncnn/Release/ncnn_moe_worker.exe` on Windows and
`build-ncnn/ncnn_moe_worker` on Linux/macOS.

A model path is a Safetensors directory or a GGUF file supported by the
built-in adapters.

### Python CLI

```bash
python -m pip install -r requirements.txt

python tools/ncnn_moe.py inspect --model PATH/TO/MODEL
python tools/ncnn_moe.py run --model PATH/TO/MODEL --prompt "Hello" --max-new-tokens 32
python tools/ncnn_moe.py chat --model PATH/TO/MODEL
python tools/ncnn_moe.py gen --model PATH/TO/NEMOTRON-H --prompt "A red fox" --size 1024x1024 -o fox.png
python tools/ncnn_moe.py sessions list
```

Common options:

```text
--backend auto|cpu|hybrid
--device N
--memory-mb N
--expert-memory auto|eager|on-demand
--expert-cache-mb N
--gpu-cache-mb N
--expert-host-layers N
--io-threads N
--profile-expert-time    Attribute routed Expert wall-clock time (host vs device) in `stats` events
--no-dense-decode-f16    Keep the scalar Qn_K dense projection path for prefill; by default dense
                         projections are decoded to F16 and run through the cooperative-matrix GEMM
```

### Static host/GPU expert placement (`--expert-host-layers`)

`--expert-host-layers N` keeps the routed Experts of the first `N` main layers
in file-backed host storage on the CPU, while the remaining layers use the GPU
Expert cache/upload path (`0` = automatic all-device placement; speculative/MTP
draft Experts always stay device-side).

The option is a load-time placement decision, so it is a runtime-process option
of the worker (`--expert-host-layers`), not a per-generation request field:

```bash
# 12 of 40 layers' Experts on the GPU, the other 28 layers' Experts on the host CPU
python tools/ncnn_moe.py run --model PATH/TO/QWEN4 --backend hybrid \
    --expert-host-layers 28 --gpu-cache-mb 8700 --prompt "Hello"
```


### Multimodal input and output

All vision and audio encoders run in the native C++ engine (`src/multimodal/`) on CPU and Hybrid Vulkan backends (zero PyTorch dependency):

```bash
python tools/ncnn_moe.py run --model PATH/TO/QWEN3.5 --prompt "Describe it" --image cat.png
python tools/ncnn_moe.py run --model PATH/TO/QWEN3.8 --prompt "Summarize clip" --video clip.gif
python tools/ncnn_moe.py run --model PATH/TO/GEMMA4 --prompt "Transcribe this clip" --audio clip.wav
python tools/ncnn_moe.py run --model PATH/TO/DEEPSEEK_V4 --prompt "Read the chart" --image chart.png
python tools/ncnn_moe.py gen --model PATH/TO/NEMOTRON-H --prompt "A red fox" --size 1024x1024 -o fox.png
```

- **Qwen3.5 / Qwen3.6 / Qwen3.8** (`qwen3_5`, `qwen3_5_moe`, `qwen4_exp`): dynamic `vision_config` + `mrope_section`, multi-image and 3D temporal-tube video with interleaved mRoPE; supports Hybrid/Vulkan execution by retaining host weights for `AttentionBlockMrope` layers.
- **Qwen4-35B-A3B** (`qwen4_moe`): Gated-Residual + QSA + PLE hybrid backbone, continuous image/video input with interleaved mRoPE applied inside the Vulkan QSA/norm-rope kernels so multimodal prefill stays on the GPU, native Qwen4 tiktoken tokenizer and chat encoding (`--reasoning-effort`), and a single gated-residual MTP draft layer. `python tools/compile_expert_artifact.py PATH/TO/QWEN4` writes the optional MXFP4 main+MTP Expert sidecar (about 17 GiB instead of 64 GiB BF16), which directly raises the GPU Expert-cache hit rate on a 16 GiB card.
- **Gemma-4** (`gemma4`, `gemma4_text`): dense or parallel MoE text backbone, Gemma4-ViT image and per-frame video input, plus native C++ USM Conformer (`audio_config`) log-mel WAV input; runs on both CPU and Vulkan/Hybrid.
- **DeepSeek-V4-Vision** (`deepseek_v4`): DeepSeekV4-ViT + aligner projection with `exp_probs_b_vl` (`router.selection_bias_vl`) and automatic hash-routing bypass on vision tokens.
- **Nemotron-Labs-Image** (`nemotron_h`): native C++ L24SQ-ViT encoder (`--image`) and decoder (`decode_image` worker op / `gen` command) without PyTorch.

Known tradeoff: Qwen3.5/3.6/3.8 mRoPE models run the multimodal prefill through
CPU attention (`AttentionBlockMrope` layers keep host copies of their attention
weights); Qwen4 (`qwen4_moe`) instead evaluates mRoPE inside the Vulkan
QSA/norm-rope kernels. Chat turns that only add text reuse the committed KV
prefix, so the image is not re-encoded or re-prefilled on every turn.

### Worker JSONL
```bash
build-ncnn/Release/ncnn_moe_worker.exe PATH/TO/MODEL
```

Then send one JSON object per line:

```json
{"op":"create_session","session_id":"demo"}
{"op":"generate","session_id":"demo","messages":[{"role":"user","content":"Reply with exactly: OK"}],"max_new_tokens":8}
{"op":"shutdown"}
```

### C++ API

```cpp
#include "ncnn/moe/runtime.h"

ncnn::moe::Runtime runtime;
ncnn::moe::Option opt;
opt.hybrid_mode = ncnn::moe::HybridMode::Auto;

auto model = runtime.load_model("PATH/TO/MODEL", opt);
if (!model) return;
auto session = runtime.create_session(model.value());
if (!session) return;

auto prompt = model.value()->encode(
    R"([{"role":"user","content":"Hello"}])");
if (!prompt) return;

ncnn::moe::GenerationOptions options;
options.max_new_tokens = 32;
options.stop_tokens = model.value()->stop_tokens();
auto generated = session.value()->generate(prompt.value(), options);
```

`Model` is immutable and shared. Each `Session` owns KV/recurrent state,
sampling state, and reusable execution scratch.

## Build

Requirements: CMake 3.21+, a C++20 compiler, Git, and Python 3.10+ for the CLI.
Vulkan execution also requires a Vulkan driver.

```bash
git clone --recurse-submodules https://github.com/crafcat7/ncnn-MoE-Runtime.git
cd ncnn-MoE-Runtime

cmake -S . -B build-ncnn -DNCNN_MOE_BUILD_TESTS=OFF
cmake --build build-ncnn --config Release --target ncnn_moe_worker --parallel
```

Presets:

```bash
cmake --preset worker-release
cmake --build --preset worker-release
```

Presets and the direct `cmake -S . -B build-ncnn` command above share one
convention: the worker lands in `build-ncnn/`, which is also the CLI default, so
no `--worker` override is needed.

Useful options:

| Option | Meaning |
| --- | --- |
| `NCNN_MOE_USE_VULKAN` | Enable Vulkan |
| `NCNN_MOE_ENABLE_OPENMP` | Enable OpenMP |
| `NCNN_MOE_ENABLE_X86_SIMD` | Build AVX2/AVX512 kernels |
| `NCNN_MOE_ENABLE_ARM_SVE2` | Build ARM SVE2 MXFP4 kernels |
| `NCNN_MOE_ENABLE_MSVC_MP` | MSVC multiprocessor compilation |
| `NCNN_MOE_ENABLE_LTO` | Enable Release LTO |
| `NCNN_MOE_OPT_LEVEL` | `O0`, `O1`, `O2`, `O3`, or `Os` |
| `NCNN_MOE_SIZE_OPTIMIZE_COLD_PATHS` | Size-optimize loader/tokenizer paths |

Tests:

```bash
cmake -S . -B build-test -DNCNN_MOE_BUILD_TESTS=ON
cmake --build build-test --config Release --parallel
ctest --test-dir build-test -C Release --output-on-failure

# Run a single suite or case (ncnn-style granular testing):
ctest --test-dir build-test -C Release -R ncnn_moe_cpu_kernels --output-on-failure
build-test/Release/ncnn_moe_tests.exe --list
build-test/Release/ncnn_moe_tests.exe --suite cpu_kernels
build-test/Release/ncnn_moe_tests.exe --case norm_kernels
```

Python CLI tests:

```bash
python tests/test_worker_python.py
```

They are also registered with ctest as `ncnn_moe_python_cli` when a Python 3
interpreter is available at configure time.

## Features

- Compile once: `Net` owns `Layer[]`, `Blob[]`, compiled plans, and the final
  execution order. Decode does not rebuild or reschedule a graph per token.
- Hybrid CPU/Vulkan placement at plan time, including persistent Vulkan
  segments for supported Attention/FFN layer ranges.
- MoE-aware Expert management: router prediction, route grouping, host ARC
  cache, GPU cache, victim cache, resident Expert banks, and on-demand streaming.
- Shared Expert overlap and device-resident routed aggregation where supported.
- Native Vulkan paths for standard Attention, latent Attention, GatedDeltaNet,
  dense projections, and supported Experts.
- Qwen4-style Gated-Residual Vulkan chain: fused QKV+gate+indexer projection,
  subgroup-reduced QSA with compact selected-block tables, split-K decode, BF16
  index cache, and fused `down`+`inject` GatedResidual projections.
- Hybrid Gated-Residual Expert execution can keep hot Experts Vulkan-resident
  while cold BF16 Experts run zero-copy from mmap on the AVX-512-BF16 CPU and are
  merged by `GatedResidualLayer_vulkan`.
- CPU SIMD dispatch for AVX2, AVX-512, BF16, VNNI, Arm NEON, and SVE/SVE2, with
  workload-aware OpenMP scheduling.
- Direct quantized execution for FP8, MXFP4, Qn_K, INT4/INT8, and GGUF-native
  Q4/Q5/Q8/IQ formats without expanding every weight to BF16.
- Host-memory budgeting, mmap/direct/buffered Expert I/O, graph arena planning
  from Blob lifetimes, and separate KV/recurrent Session state.
- `BatchScheduler` for multi-Session decode and DSpark/MTP speculative decoding
  with transactional KV commit/rollback.
- Native tokenizer/chat-template support and a strict JSONL worker protocol;
  Python is the control plane, not the inference data path.

## License

BSD 2-Clause License. See [LICENSE](LICENSE).
