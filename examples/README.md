# Worker and multimodal examples

[Build the worker](../README.md#build) and run these commands from the repository
root. The [quick start](../README.md#quick-start) covers text generation and chat.

## JSONL worker

Start the native worker with a model that includes a supported tokenizer.
On Windows with Visual Studio, use `build-ncnn/Release/ncnn_moe_worker.exe`.

```bash
build-ncnn/ncnn_moe_worker PATH/TO/MODEL --backend cpu
```

Wait for `ready` with `protocol` set to `ncnn-moe-v3`. Send one UTF-8 JSON
object per line on stdin. Read the event name from `e` on stdout.

1. Create a session and wait for `session_created`.

   ```json
   {"op":"create_session","session_id":"demo"}
   ```

2. Send a prompt. Read `t` events for text tokens and `v` events for visual
   token IDs until `done` or `error`. The worker runs one generation at a time.

   ```json
   {"op":"generate","session_id":"demo","messages":[{"role":"user","content":"Hello"}],"enable_thinking":false,"max_new_tokens":32}
   ```

3. After `done`, send the next turn or shut down. Sending `shutdown` during
   generation cancels the active request.

   ```json
   {"op":"shutdown"}
   ```

Each `generate` request takes either the full `messages` history or an array of
new `prompt_tokens` IDs. For token IDs, pass `stop_tokens` explicitly if needed.
The worker reports prefix reuse, timing and cache counters in `done`.

The native worker accepts `--profile-expert-time` for per-layer timings in
`stats` and `--no-dense-decode-f16` to disable the F16 cooperative-matrix
prefill path for quantized dense weights. Pass these flags directly to
[ncnn_moe_worker](ncnn_moe_worker.cpp). See [WorkerClient](../tools/worker_client.py)
for the Python protocol implementation.

## Multimodal input and output

Check `model.multimodal.inputs` and `model.multimodal.outputs` in the inspection
result to choose a command for your model.

```bash
python tools/ncnn_moe.py inspect --model PATH/TO/MODEL --json
python tools/ncnn_moe.py run --model PATH/TO/QWEN3.5 --image cat.png --prompt "Describe the image"
python tools/ncnn_moe.py run --model PATH/TO/QWEN4 --video clip.gif --prompt "Summarize the clip"
python tools/ncnn_moe.py run --model PATH/TO/GEMMA4 --audio clip.wav --prompt "Transcribe the audio"
python tools/ncnn_moe.py gen --model PATH/TO/NEMOTRON-H --prompt "A red fox" --size 1024x1024 -o fox.png
```

The CLI uses Pillow for images and animated GIFs. It also accepts a directory
of video frames. Install `ffmpeg` on `PATH` for video containers and audio
conversion. A 16-bit PCM WAV file can be read directly.

Nemotron-Labs-Image uses the native L24SQ encoder and decoder. Its
`Nemotron-Labs-Image-Tokenizer/` subdirectory must contain `config.json` and
`model.safetensors`. Both dimensions passed to `--size` must be multiples of 16.

In `chat`, attach files with `/image`, `/video` or `/audio` before sending a prompt.
Use `/gen 1024x1024 A red fox` with an image generation model.
