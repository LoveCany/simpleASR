# simpleASR

simpleASR is a local command-line tool for turning Japanese audio or video into translation-ready ASS subtitles. It combines high-accuracy speech recognition, timestamp alignment, Japanese-aware cue segmentation, and an optional JSON review workflow for external AI tools.

## Features

- Faster Whisper Large-v2 and Large-v3 through CTranslate2.
- Qwen3-ASR-1.7B with Qwen3-ForcedAligner-0.6B timestamps.
- A shared adapter interface for language, device, precision, and context hints.
- Japanese-aware sentence and line breaking with punctuation, pauses, linguistic boundaries, and kinsoku rules.
- Long-audio timestamp protection through FFmpeg clock correction and low-energy chunk boundaries.
- Translation-ready ASS output and an AI-editable review JSON format.
- Offline inference after the selected models have been downloaded.

## Engines

| Engine | Recognition model | Timestamp source |
| --- | --- | --- |
| `faster-whisper-v2` | Whisper Large-v2 | Whisper word timestamps |
| `faster-whisper-v3` | Whisper Large-v3 | Whisper word timestamps |
| `qwen3-asr` | Qwen3-ASR-1.7B | Qwen3-ForcedAligner-0.6B |

The Qwen backend first recognizes every audio chunk, then moves the ASR model out of GPU memory and aligns the same chunks with ForcedAligner. Its default 170-second low-energy window stays below the current runtime's 180-second alignment limit. Progress includes both chunk counts and processed source-audio duration.

## Requirements

- Python 3.10–3.12; Python 3.11 is recommended.
- [uv](https://docs.astral.sh/uv/) for reproducible installation.
- [FFmpeg](https://ffmpeg.org/) available on `PATH`.
- Windows or Linux with an NVIDIA GPU is strongly recommended. The locked environment uses the official PyTorch CUDA 13.0 index and includes the Windows CUDA 12 libraries required by CTranslate2.
- Enough disk space for the selected models. Qwen also requires system RAM for staged GPU loading.

## Installation

Clone the repository, enter its directory, and install only the runtime environment:

```
uv sync --locked --no-dev
uv run --no-sync simpleasr doctor
```

The repository includes a ready-to-use `config.json`. The project is installed as an editable application by uv, so use the `simpleasr` command through `uv run`; modifying `PYTHONPATH` or invoking `src.simpleasr` is not required.

If `doctor` reports that FFmpeg is missing, install it with your operating system's package manager and open a new terminal before continuing.

## Downloading models

Model downloads use the official international Hugging Face endpoint and are stored under `models/` by default. Inference only accepts complete local model directories and does not silently download missing files.

```
uv run --no-sync simpleasr download-models --engine faster-whisper-v2
uv run --no-sync simpleasr download-models --engine faster-whisper-v3

# Downloads both Qwen3-ASR-1.7B and Qwen3-ForcedAligner-0.6B.
uv run --no-sync simpleasr download-models --engine qwen3-asr
```

Use `--engine all` to download every supported model.

## Transcription

```
uv run --no-sync simpleasr transcribe input.mkv `
  --engine faster-whisper-v3 `
  --language ja `
  --context "Character names, place names, and specialist vocabulary" `
  -o output.ass
```

Select another backend without changing the rest of the workflow:

```
uv run --no-sync simpleasr transcribe input.mkv --engine faster-whisper-v2 -o output-v2.ass
uv run --no-sync simpleasr transcribe input.mkv --engine qwen3-asr -o output-qwen.ass
```

Command-line values override `config.json`. Shared concepts such as `language`, `device`, `precision`, and `context` are mapped by each adapter. Whisper-specific decoding and VAD settings and Qwen-specific memory settings remain in their own configuration sections.

Before loading a model, simpleASR resolves the selected engine's execution plan:
required local model paths, supported language, active route and device/precision
policy. Invalid active settings fail early. Non-default settings belonging to
another engine (or to disabled native VAD) are reported as unused; their values
remain in the JSON so switching engines does not require rewriting the config.
Qwen's full ASR + ForcedAligner route requires an explicit supported alignment
language. Actual device availability and hardware-specific precision support
remain runtime checks.

## Qwen long-audio and GPU behavior

Pure Qwen ASR accepts longer inputs, but it does not return the text boundaries needed to assign a full transcript safely to shorter alignment windows. simpleASR therefore uses the longest shared safe window for recognition and alignment:

1. Search for a low-energy boundary around each 170-second target.
2. Preserve every source sample without overlap or gaps.
3. Finish recognition for all chunks.
4. Move the 1.7B ASR model to system memory and move the 0.6B aligner to the GPU.
5. Align each chunk's own transcript and restore its absolute source offset.

The defaults target a 16 GB consumer GPU:

```json
"alignment": {
  "max_window_s": 170.0,
  "boundary_search_s": 5.0,
  "energy_window_ms": 100.0
},
"qwen": {
  "max_new_tokens": 1024,
  "max_inference_batch_size": 1,
  "staged_gpu": true
}
```

If Qwen still runs out of memory, reduce `alignment.max_window_s` to 120, 90, or 60. Disabling `staged_gpu` keeps both models on the GPU and should only be used on devices with substantially more memory.

Example progress output:

```text
[Qwen transcription] 00:05:40 / 01:00:00 | 2/22 (9%)
[Forced alignment] 00:05:40 / 01:00:00 | 2/22 (9%)
```

## Subtitle segmentation

The default policy preserves complete sentences whenever possible. It prefers Japanese sentence punctuation and clear pauses, then searches commas, clause endings, conjunctions, particles, and shorter pauses when a cue would exceed its layout or duration limits. Hard character splitting is only a fallback. Japanese line-start and line-end restrictions are applied when wrapping ASS lines.

The most useful settings are:

- `target_chars_per_cue` and `max_chars_per_cue`
- `max_chars_per_line` and `max_lines`
- `pause_break_ms` and `soft_pause_ms`
- `min_cue_ms` and `max_cue_ms`

## External AI review

Export the stable intermediate representation while transcribing:

```
uv run --no-sync simpleasr transcribe input.mkv `
  --engine faster-whisper-v3 `
  --review-json output.review.json `
  -o output.ass
```

The review file contains the transcript, absolute timestamped units, initial cues, cue-to-unit mappings, and layout constraints. An external AI may adjust cue grouping and text without rerunning ASR. Render the edited document with:

```
uv run --no-sync simpleasr render-review output.review.json -o output.refined.ass
```

The renderer rejects reversed or overlapping timelines.

## Troubleshooting

### `cublas64_12.dll` cannot be loaded

Run `uv sync --locked --no-dev` again. On Windows, simpleASR automatically registers the CUDA runtime directories installed in its virtual environment. Do not copy arbitrary CUDA DLLs into the project directory.

### Models download slowly or from an unexpected endpoint

The downloader explicitly uses `https://huggingface.co`. Proxy, DNS, or network policy outside the application can still affect transfer speed.

### Qwen runs out of GPU memory

Keep `max_inference_batch_size` at `1` and `staged_gpu` enabled. Reduce `alignment.max_window_s` incrementally if necessary.

## Development

Repository architecture, dependency policy, test commands, formatting rules, and release checks are documented in [AGENTS.md](AGENTS.md).

The [architecture roadmap](ARCHITECTURE.md) and [development TODO](TODO.md) describe
the incremental foundation and planned features. Media contexts retain the original
source and exact normalized WAV sample metadata; a separate timeline contract
distinguishes source, model input and synthetic padding. Qwen now validates its
legacy chunk plan against the normalized asset and uses separate recognition,
alignment and compatibility assembly stages. Staged CUDA execution attempts
model offload on failure. A lightweight engine catalog and execution-plan resolver
now validate the active route without importing backend packages. The existing ASR routes,
FFmpeg normalization and subtitle behavior are unchanged. Original media PTS
alignment is not yet established by this metadata.
