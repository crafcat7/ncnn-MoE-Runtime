# Example entry points

See the root [README](../README.md) for build instructions and the full quick
start. The user-facing entry point is the unified Python CLI from the
repository root:

```powershell
python tools\ncnn_moe.py inspect --model PATH
python tools\ncnn_moe.py run --model PATH --prompt "Hello"
python tools\ncnn_moe.py run --model PATH --prompt "Describe it" --image cat.png
python tools\ncnn_moe.py gen --model PATH "A cinematic photograph of a red fox in snow" --size 1024x1024 -o fox.png
python tools\ncnn_moe.py chat --model PATH
```

`ncnn_moe.py` searches `build-ncnn/` and `build-test/` for
`ncnn_moe_worker(.exe)`; pass `--worker PATH` or set `NCNN_MOE_WORKER=PATH` to
override it.

## Worker JSONL boundary (`ncnn-moe-v3`)

The native worker owns the tokenizer and multimodal framing, so Python only
sends JSON events. Worker options: `--backend auto|cpu|hybrid`, `--device N[,N...]`,
`--memory-mb N`, `--expert-cache-mb N`, `--gpu-cache-mb N`,
`--expert-memory auto|eager|on-demand`, `--expert-io-mode auto|mmap|direct|buffered`,
and `--io-threads N`.

- `messages` accepts text strings and structured content parts
  (`{"type":"text","text":"..."}`, `{"type":"image","height":H,"width":W,"codes":[...]}`).
- `generate` supports `assistant_prefix` and `extra_stop_tokens` (strings or IDs)
  directly in C++.
- Streaming events separate text tokens (`{"e":"t","id":...,"s":"..."}`) from
  batched visual codebook tokens (`{"e":"v","ids":[...]}`), eliminating per-token
  string decoding during image generation.
- `stats` replies include process/GPU telemetry; `done` carries timing and cache
  metrics.

## L24SQ-ViT image tokenizer (`tools/vision_l24sq.py`)

- Loads `Nemotron-Labs-Image-Tokenizer/` (`l24sq_vit`) next to the model on
  demand with PyTorch + Pillow + NumPy (no `transformers` dependency) and offloads
  the weights after each encode/decode step unless `--keep-vision-loaded` is set.
- `--image PATH` / `@image.png` / `/img PATH` attach input images; `gen` or
  `/gen [WxH] <prompt>` decode generated visual grids into PNG files, with live
  2D grid progress and clickable terminal links to the saved path.
