# VibeCaptioner

VibeCaptioner is a lightweight autocaptioning pipeline for short `.mp4` clips. It does
not load VLM weights inside the captioning process. Instead, it talks to a long-lived
external model server, so repeated captioning runs can reuse the already-loaded model.

The default backend is an OpenAI-compatible vLLM server, which is the preferred path for
NVIDIA GPU machines. An Ollama adapter is included for simpler local setups.

## Install

```bash
python install.py
```

The installer creates/syncs a local `.venv`, installs the default full feature set, selects
a suitable PyTorch wheel where possible, checks `ffmpeg`/`ffprobe`, and prints actionable
feedback if the environment is missing something.

Useful installer variants:

```bash
python install.py --profile core          # captioning only, no collector/Torch
python install.py --profile dev           # full install plus pytest
python install.py --torch cu126           # force a PyTorch CUDA wheel
python install.py --torch cpu             # force CPU Torch
python install.py --no-uv                 # use stdlib venv + pip
python install.py --dry-run               # show commands without running them
```

## Typical Usage

Start a model server once in a separate terminal. For vLLM:

```bash
uv sync --extra collector --extra dev --extra vllm
vibecaptioner serve-vllm --model Qwen/Qwen2.5-VL-7B-Instruct --port 8001
```

The `collector` and `dev` extras do not install the vLLM server. If you only need to run
the captioner against an already-running server, you can skip `--extra vllm`.

Then caption a folder of clips:

```bash
vibecaptioner caption ./clips \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --backend vllm \
  --base-url http://127.0.0.1:8001/v1 \
  --output-dir captions
```

For Ollama:

```bash
ollama serve
vibecaptioner warmup --backend ollama --model llava:latest
vibecaptioner caption ./clips --backend ollama --model llava:latest
```

## Pipeline

Each clip goes through four stages:

1. A high-resolution, low-fps pass creates a first structured scene JSON draft.
2. A low-resolution, high-fps pass refines motion, actions, and temporal details.
3. A verification pass scores factual support. If the score is below the threshold, the
   pipeline runs one escalated higher-detail pass. If verification still fails, the clip
   is marked `not_captionable`.
4. A final text pass rewrites the verified scene JSON into one LTX-style natural-language
   caption paragraph.

The final caption is generated from the structured JSON only. It should describe visible
subjects, objects, environment, action, camera, and audible content when available, while
avoiding unsupported names or invented facts.

## Outputs

Outputs mirror the input tree under `--output-dir`:

```text
captions/
  clip_a.scene.json
  clip_a.txt
  nested/
    clip_b.scene.json
    clip_b.txt
  dataset.json
  failures.jsonl
  .cache/
```

`dataset.json` is compatible with the LTX trainer convention:

```json
[
  {
    "video": "/absolute/path/to/clip_a.mp4",
    "caption": "A detailed single-paragraph caption..."
  }
]
```

## Useful Flags

```bash
vibecaptioner caption ./clips --model MODEL \
  --recursive \
  --overwrite \
  --verify-threshold 0.75 \
  --draft-fps 1 \
  --draft-max-edge 1024 \
  --motion-fps 12 \
  --motion-size 128 \
  --escalate-fps 8 \
  --escalate-max-edge 768 \
  --max-frames 96
```

## Tests

```bash
uv run pytest
```

Live model tests are intentionally not part of the default suite. Use the mocked tests for
local development, then run a small manual caption batch against your chosen server.

## Sakugabooru Clip Collection

The optional collector downloads videos for a Sakugabooru tag query, chooses random
timestamps, finds the surrounding scene with PySceneDetect and TransNetV2 together, and
cuts LTX-2.3-valid clips whose frame count is `frames % 8 == 1` with a hard max of 81.

Install the heavy optional dependencies first:

```bash
uv sync --extra collector --extra dev
```

Collect clips:

```bash
uv run python scripts/collect_sakugabooru_clips.py "animated effects" \
  --count 25 \
  --output-dir sakuga_clips \
  --seed 123
```

The same helper is available through the CLI:

```bash
uv run vibecaptioner collect-sakuga "animated effects" \
  --count 25 \
  --output-dir sakuga_clips
```

Collected clips are written directly into `--output-dir`. Original downloads are cached
under `.downloads/`, and `metadata.jsonl` records the source post, random timestamp,
detector intervals, final frame range, and frame count.

Scene detection runs on an exact frame-trimmed low-resolution window around the random
timestamp rather than on the whole source video. The defaults are `--detector-window-seconds 12`
and `--detector-max-edge 480`, giving the detectors more context and detail around each
candidate clip while keeping collection practical. Increase the window, or set it to `0`
to scan the full source video, if you want the most conservative scene boundaries.

By default the collector uses `--transnetv2-device cuda`. If you need to avoid CUDA
initialization stalls or warnings on a machine where PyTorch was installed for a newer
CUDA runtime than the available NVIDIA driver, pass `--transnetv2-device cpu`.

The collector dependency pins Torch to the 2.7.x line so normal installs resolve to
CUDA 12.6-era wheels instead of drifting to the newest CUDA runtime. If you want to force
an exact wheel for the current machine, run:

```bash
uv run python scripts/install_torch_for_driver.py
```

That helper reads `nvidia-smi` and selects the official PyTorch `cu128`, `cu126`, `cu118`,
or CPU wheel index. You can override it explicitly:

```bash
uv run python scripts/install_torch_for_driver.py --target cu126
```

For faster debugging, use only PySceneDetect:

```bash
uv run vibecaptioner collect-sakuga "animated effects" \
  --count 5 \
  --output-dir sakuga_clips \
  --detectors pyscenedetect
```

## Anime Clip Deduplication

After collection, you can remove near-duplicate clips while keeping a diverse spread of
semantic content, anime tags, motion strength, and visual style.

Install the dedupe dependencies:

```bash
uv sync --extra dedupe --extra dev
```

Run a dry pass first:

```bash
uv run vibecaptioner dedupe-clips sakuga_clips \
  --keep-ratio 0.7 \
  --dry-run
```

Then move rejected clips into `sakuga_clips/.dedupe_rejected`:

```bash
uv run vibecaptioner dedupe-clips sakuga_clips --keep-ratio 0.7
```

The same workflow is available as a script:

```bash
uv run python scripts/dedupe_clips.py sakuga_clips --keep-ratio 0.7
```

The deduper samples frames from each clip, caches feature vectors under `.dedupe_cache/`,
and writes `dedupe_manifest.json` with kept clips, rejected clips, nearest kept matches,
similarity breakdowns, motion bins, and any hard duplicate relationships found from
`metadata.jsonl`.

For faster first passes on large collections, lower `--sample-frames` to 4. For machines
with more VRAM or CPU memory, raise `--model-batch-size` from the default `32` so OpenCLIP
and the anime tagger process more sampled frames per inference call.

## Motion Threshold Preview And Pruning

To tune motion thresholds before captioning, copy examples that would be filtered out:

```bash
uv run python scripts/preview_motion_filter.py sakuga_clips \
  --low-threshold 0.35 \
  --high-threshold 8.0
```

Preview examples are copied under `.motion_preview/`, while source clips stay untouched.
The command also writes `motion_scores.csv` and `motion_preview_manifest.json` with every
clip's score, decision, reason, and copied preview path.

After reviewing the examples, move rejected clips aside with the same thresholds:

```bash
uv run python scripts/prune_motion_filter.py sakuga_clips \
  --low-threshold 0.35 \
  --high-threshold 8.0
```

Pruned clips are moved into `.motion_rejected/`, preserving nested paths. The pruner never
deletes clips.
