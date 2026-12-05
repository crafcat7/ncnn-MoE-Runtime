# Example entry points

The user-facing entry point is the unified Python CLI from the repository root:

```powershell
python tools\ncnn_moe.py inspect --model PATH
python tools\ncnn_moe.py run --model PATH --prompt "Hello"
python tools\ncnn_moe.py gen --model PATH "A cinematic photograph of a red fox in snow" --size 1024x1024 -o fox.png
python tools\ncnn_moe.py chat --model PATH
```

Build the long-lived native worker:

```powershell
cmake -S . -B build-ncnn -DNCNN_MOE_BUILD_TESTS=OFF
cmake --build build-ncnn --config Release --target ncnn_moe_worker --parallel
```

`ncnn_moe.py` automatically searches `build-ncnn/` and `build-test/` for `ncnn_moe_worker(.exe)`; pass `--worker PATH` or set `NCNN_MOE_WORKER=PATH` to override.

## Worker ↔ Python boundary (`ncnn-moe-v3`)

- **Streamlined worker options** (`7` core switches):
  - `--backend auto|cpu|hybrid`
  - `--device N[,N...]`
  - `--memory-mb N`
  - `--expert-cache-mb N`
  - `--gpu-cache-mb N`
  - `--expert-memory auto|eager|on-demand`
  - `--io-threads N`
- **Native tokenizer & multimodal framing in C++**:
  - `messages` accepts both text strings and structured content parts (`{"type":"text","text":"..."}`, `{"type":"image","height":H,"width":W,"codes":[...]}`).
  - `generate` supports `assistant_prefix` and `extra_stop_tokens` (strings or IDs) directly in C++.
  - Streaming events separate text tokens (`{"e":"t","id":...,"s":"..."}`) from batched visual codebook tokens (`{"e":"v","ids":[...]}`), eliminating string decoding and reducing IPC overhead by >15× during image generation.
- **L24SQ-ViT image tokenizer (`tools/vision_l24sq.py`)**:
  - Automatically loads `Nemotron-Labs-Image-Tokenizer/` (`l24sq_vit`) on demand using PyTorch + Pillow + NumPy (no `transformers` dependency) with automatic offload after each encode/decode step.
  - Supports `--image PATH` / `@image.png` / `/img PATH` for image input, `gen` / `/gen [WxH] <prompt>` for image output, live 2D visual grid progress, and clickable terminal links to the saved image path.
