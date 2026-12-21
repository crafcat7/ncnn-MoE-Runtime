# ncnn MoE Runtime

A C++11 inference runtime for dense and Mixture-of-Experts (MoE) transformers
on CPU and Vulkan. Load a model once and share its weights across sessions.
Each session keeps its own KV cache, recurrent state and sampler.

## Build

```bash
git clone --recurse-submodules https://github.com/crafcat7/ncnn-MoE-Runtime.git
cd ncnn-MoE-Runtime
cmake --preset worker-release
cmake --build --preset worker-release --parallel
```

> Vulkan is enabled by default. The bundled `glslang` requires a C++14-capable
> compiler. Vulkan execution requires a driver, or MoltenVK on macOS.
> For a CPU-only build, add `-DNCNN_MOE_USE_VULKAN=OFF` to the configure command.

The CLI searches `build-ncnn/`, `build-test/` and `build/`, including their
`Release/` subdirectories. For a custom build or the separate `worker-release-cpu`
preset (`build-ncnn-cpu/`), pass `--worker PATH` or set `NCNN_MOE_WORKER`.

## Quick start

Use Python 3.10+ for the CLI. Replace `PATH/TO/MODEL` with a Safetensors
directory containing `config.json`, a GGUF file, or a directory containing a
single GGUF package. Keep all numbered shards together.

```bash
python -m pip install -r requirements.txt
python tools/ncnn_moe.py inspect --model PATH/TO/MODEL
python tools/ncnn_moe.py run --model PATH/TO/MODEL --prompt "Hello" --no-thinking --max-new-tokens 32
python tools/ncnn_moe.py chat --model PATH/TO/MODEL
```

Use `python tools/ncnn_moe.py sessions list` to find a saved chat, then pass
`--session ID` to `chat` with the same model. Use `--ephemeral` for an unsaved chat.

### Runtime options

| Option | Effect |
| --- | --- |
| `--backend` | Use `auto` (default), `cpu` or `hybrid` (CPU and Vulkan). |
| `--device 0` | Select a Vulkan device or supply a list such as `0,1`. |
| `--memory-mb`, `--expert-cache-mb`, `--gpu-cache-mb` | Set the host memory budget, CPU expert cache and GPU expert cache in MiB. |
| `--expert-memory` | Select `auto`, `eager` or `on-demand` expert loading. |
| `--expert-host-layers N` | In hybrid mode, keep routed experts in the first `N` main layers on the CPU. |
| `--prefill-chunk-size N` | Limit prompt tokens per batch. The CLI default of `0` uses automatic GPU chunking or one CPU batch. |
| `--speculative` | Enable MTP or DSpark speculative decoding for text prompts on compatible models. The CLI defaults to off. |

Use `inspect --json` to check the selected backend, memory plan and model
capabilities. Run `python tools/ncnn_moe.py run --help` for all generation options.

## Supported models

The built-in adapters recognize the following identifiers. Media support depends
on the package's configuration and encoder or decoder weights.

| Model | Safetensors `model_type` | GGUF `general.architecture` | Optional media |
| --- | --- | --- | --- |
| GPT-OSS 20B / 120B | `gpt_oss` | `gpt-oss` | — |
| DeepSeek-V4 | `deepseek_v4` | `deepseek4` | Image |
| Qwen3 dense | `qwen3` | `qwen3` | — |
| Qwen3.5 / 3.6 | `qwen3_5`, `qwen3_5_moe` | `qwen35`, `qwen35moe` | Image, video |
| Qwen3.8-Flash-Next | `qwen4_exp` | `qwen4exp` | Image, video |
| Qwen4-35B-A3B | `qwen4_moe` | `qwen4moe` | Image, video |
| Gemma 4 | `gemma4`, `gemma4_text` | — | Image, video, audio |
| Phi-mini-MoE-instruct | `phimoe` | — | — |
| Ling-3.0-tiny | `bailing_hybrid` | — | — |
| Nemotron-H / Nemotron-Labs-Image | `nemotron_h` | — | Image input and output |

Text prompts require a supported tokenizer. For models without one, send token
IDs through the [JSONL worker](examples/README.md#jsonl-worker) or the C++ API.
See [multimodal examples](examples/README.md#multimodal-input-and-output) for
image, video and audio commands.

### Weights and conversion

Weight support depends on the model, tensor role and backend. The loaders handle
FP32, FP16, BF16, FP8 E4M3, INT4, INT8, MXFP4, NVFP4 and
[GGUF block formats](src/models/gguf.cpp) including K-quants, IQ and TQ.
Supported GGUF packages load directly.

| Tool | Use |
| --- | --- |
| [import_quantized.py](tools/import_quantized.py) | Convert supported AWQ, GPTQ or GGUF weights to Safetensors. GGUF conversion requires `--config`. |
| [compile_expert_artifact.py](tools/compile_expert_artifact.py) | Create an optional MXFP4 sidecar for supported BF16 routed experts. |
| [align_safetensors.py](tools/align_safetensors.py) | If the CLI warns about unaligned payloads, write an aligned copy to `<model>-aligned` to allow memory mapping. For stacked GPT-OSS MXFP4 with all four expert tensors of each layer in one shard, add `--pack-experts` to write a `<model>-experts` copy with one contiguous range per expert. |

## C++ API

With the SDK installed, use `find_package(ncnn_moe CONFIG REQUIRED)` and link
against `ncnn::moe`. The example uses the [public API](include/ncnn/moe/runtime.h)
and takes the model path as its first argument.

```cpp
#include <ncnn/moe/runtime.h>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    ncnn::moe::Runtime runtime;
    ncnn::moe::Model model;
    ncnn::moe::Session session;
    if (argc != 2 || runtime.load_model(argv[1], &model) != 0
        || runtime.create_session(&model, &session) != 0)
        return 1;

    const char chat[] = R"([{"role":"user","content":"Hello"}])";
    std::vector<int32_t> ids;
    if (model.encode_chat(chat, sizeof(chat) - 1, &ids, /*enable_thinking=*/false) != 0)
        return 1;

    ncnn::moe::GenerationOptions opt;
    opt.max_new_tokens = 32;
    opt.stop_tokens = model.stop_tokens();
    ncnn::moe::GenerationResult result;
    auto generator = session.create_generator();
    if (generator.run(ids.data(), ids.size(), opt, &result) != 0)
        return 1;

    std::string pending, text;
    for (const auto& token : result.tokens)
    {
        if (token.is_stop_token)
            break;
        if (model.decode_token(token.token_id, &pending, &text) != 0)
            return 1;
        std::cout << text;
    }
    if (model.decode_token(-1, &pending, &text, true) != 0)
        return 1;
    std::cout << text << '\n';
}
```

### Optional encoders

Link `ncnn::moe_core` for text or externally computed embeddings. Pass valid
token IDs to `Prefill::run` and supply [MultimodalPrefill](include/ncnn/moe/session.h)
to replace selected rows. Each span contains contiguous float rows of width
`model.descriptor().hidden_size`. Row indices are relative to the full input
of this call, including when the runtime splits it into chunks. The caller
owns the arrays until the call returns.

Link `ncnn::moe_embeddings` for the built-in BMP, video frame and WAV methods.
It includes the core dependency. The default `ncnn::moe` target includes both.
When linking archives manually, put `ncnn_moe_embeddings` before `ncnn_moe`.

Configure with `-DNCNN_MOE_BUILD_VISION=OFF` or `-DNCNN_MOE_BUILD_AUDIO=OFF`
to omit either encoder. Both default to `ON`. The embeddings target exports
`NCNN_MOE_WITH_VISION` and `NCNN_MOE_WITH_AUDIO` as 0 or 1. Disabled methods
return `NCNN_MOE_ERR_UNSUPPORTED`. External embeddings work with both disabled.

## Tests

```bash
cmake --preset dev-tests
cmake --build --preset dev-tests --parallel
ctest --test-dir build-test -C Release --output-on-failure
```

Append `-R "^ncnn_moe_attention$"` to run only the attention tests.
CMake also registers the Python CLI and media preprocessing tests when it
finds a Python interpreter.

## License

[BSD 2-Clause](LICENSE)
