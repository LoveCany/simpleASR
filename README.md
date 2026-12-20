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

### Experimental Qwen chunking controls

The legacy low-energy planner remains the default until accuracy is verified
against human references. Two alternative planners preserve the same complete
source audio and use the same window for recognition and forced alignment:

- `fixed`: deterministic windows; a useful control for isolating window length.
- `vad-guided`: Silero speech probabilities on the original 16 kHz sample
  clock; prefer gaps near the target, otherwise cut deterministically at the
  target and record `vad-forced-cut`. No silence is deleted or concatenated.

```powershell
uv run --no-sync simpleasr transcribe input.mkv --engine qwen3-asr `
  --chunk-strategy vad-guided --chunk-target-s 30 --chunk-search-s 5 `
  --acoustic-json output.acoustic.json -o output.ass
```

Equivalent optional config section (does not affect Faster Whisper's native VAD):

```json
"chunking": {
  "strategy": "vad-guided",
  "target_s": 30.0,
  "search_s": 5.0,
  "vad_threshold": 0.35,
  "vad_min_silence_ms": 100,
  "vad_speech_pad_ms": 40,
  "preferred_pause_ms": 350
}
```

For the new strategies, reduce `chunking.target_s` if memory is insufficient;
`alignment.max_window_s` and its search settings only control the legacy route.
For VAD-guided planning, target plus search must fit the aligner hard limit.
VAD tuning is experimental and does not itself refine final word timestamps.
The optional long-pause preference (for example `--preferred-pause-ms 350`)
prefers wider pauses within the search window; this is not sentence recognition.
The default remains zero (nearest-gap planner) until validated against human
references. The example configuration above enables the experimental preference.

### Experimental acoustic refinement

Add `--refine` to transcribe, or replay the same postprocessing against existing
acoustic JSON without loading Qwen or Whisper:

```powershell
uv run --no-sync simpleasr refine-artifact output.acoustic.json --media input.mkv `
  --acoustic-json output-refined.acoustic.json --review-json output-refined.review.json `
  -o output-refined.ass
```

The pass restores source punctuation only at exact aligned-token boundaries,
avoids trusting punctuation at a short computational chunk boundary, and trims
word edges only when independent low-padding VAD and 10 ms RMS evidence agree.
Shifts of 100–350 ms are allowed; ambiguous interior silence and larger shifts
are flagged rather than guessed. Raw recognition/timing units and effective IDs
are preserved. Subtitle segmentation uses restored punctuation, clause semantics,
and VAD-supported pauses, without requiring a subtitle break at every ASR chunk.
Zero-duration or missing words still require selective recognition/alignment
recovery; the refinement is opt-in until manually validated.

### Experimental zero-duration alignment recovery

To attempt targeted local `Qwen3-ForcedAligner-0.6B` recovery on zero-duration
omitted raw timing units without rerunning ASR:

```powershell
uv run --no-sync simpleasr recover-artifact output-refined.acoustic.json `
  --media input.mkv `
  --acoustic-json output-recovered.acoustic.json `
  --review-json output-recovered.review.json `
  -o output-recovered.ass
```

This opt-in pass only loads the local ForcedAligner matching the artifact
manifest (backend version, device, precision, language, and model path), preserves existing raw
spans, recognized text, manifest, refinement metadata, and original effective
units unchanged, and inserts recovered effective units only when a contiguous
omitted group is bracketed by adjacent same-span anchors with sufficient free
gap, exact one-to-one token agreement, bounded anchor agreement, and monotonic
in-gap intervals. When Japanese Nagisa re-tokenization shifts boundaries on the
concatenated retry text, recovery retries once with a verified non-lexical
separator (stripped by the aligner) that preserves the exact raw token sequence,
or abstains. Pass `--context-tokens N` (`1`–`3`, default `0`) to opt into
bounded progressive same-span context-window retries for failed or `< 500 ms`
groups; every included inner and outer anchor must agree within
`--anchor-tolerance-ms`. Pass `--max-anchor-shift-ms M` (`1`–`480`, default `0`;
requires `--context-tokens >= 1`) to additionally opt into bounded local joint
re-alignment on previously `insufficient-gap` groups: only the directly
implicated adjacent anchor(s) may retract inward to an aligner-returned
sub-interval with both endpoints within `M` ms of their original boundaries
(and the outer endpoint also within `--anchor-tolerance-ms`), backed by
verified immutable outer context anchors, positive minimum durations, required
valid speech evidence overlapping each recovered token and revised anchor
(abstaining when speech evidence is unavailable), and no conflicts with
standard recovery or neighboring anchor revisions. Raw timing evidence,
recognized text, links, and unrelated effective units remain unchanged, and all
revised anchor intervals and raw model returns are recorded in recovery
metadata. With both `--context-tokens` and `--max-anchor-shift-ms` enabled,
pass `--edge-anchor-revision` to additionally recover omitted span-edge words
using contiguous neighboring-span context and a bounded owning-span anchor
revision. Recovered words must stay within their original source core, agree
with immutable neighboring and inward context anchors, and overlap verified
speech. Prior recovery results are protected. No timestamp grid snapping is
used. Raw `invalid-interval` issues remain recorded; only verified
links reduce `unprojected-timing`. Use new output paths; existing outputs and
repeated recovery are rejected. Recovered intervals remain model-derived
candidates for review.

To compare plans without loading ASR weights or compare exported acoustic artifacts:

```powershell
uv run --no-sync python -m simpleasr.benchmark plan input.mkv `
  --targets 20 30 45 60 90 -o planning.json
uv run --no-sync python -m simpleasr.benchmark compare fixed.acoustic.json `
  vad.acoustic.json -o comparison.json
```

Add `--reference reference.txt` to `compare` for normalized character error
rate using a human transcript of the same audio. Cut intersections with VAD
speech are diagnostic only, and invalid timing counts do not measure actual
timestamp error or text recall. Keep local sample media and results out of Git.

### Offline comparison report

Compare at least two acoustic artifacts of the **same original input** without
rerunning the recognizer. The first artifact is the diff anchor, not a human reference.

```powershell
uv run --no-sync simpleasr benchmark compare legacy.acoustic.json fixed.acoustic.json vad.acoustic.json `
  --html output/comparison.html --media input.mkv
```

Open `output/comparison.html` in a browser. The report includes coverage,
chunk boundaries, a ranked review queue, normalized timed-text and subtitle
diff modes, identical-text group-edge timing statistics, and raw recognition
text. With `--media`, the same normalization path is used to verify the source,
create an adjacent `.audio.wav` file, and compute a VAD diagnostic track.
Click Listen for a local excerpt rather than playing the entire file.
Without `--media` the report is still useful for static comparison.

Matching sibling `*.review.json` documents are used for actual subtitle cues;
use `--reviews` to specify other paths in the same order. If a review is absent,
cues are reconstructed using default subtitle settings and clearly labeled.
Review transcripts must match the acoustic artifact. Coverage, VAD, low-density
and raw-timing QA flags are hypotheses for manual inspection, not ground truth.
Timing statistics compare identical normalized text in overlapping groups, plus
conservative timed-unit sequence matches near the same time. Neither is a
ground-truth timestamp error, and unmatched or distant units are excluded.
Keep the generated HTML and WAV together.
Reports contain private transcript text and model metadata; do not commit them.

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

An experimental `short_cue_merge_ms` setting (integer milliseconds, default `0` to disable) optionally consolidates display cues shorter than the threshold into a single adjacent compatible cue using existing cue boundaries when real inter-unit silence does not exceed `soft_pause_ms` and the merged cue stays within `min_cue_ms`, `max_cue_ms`, and `max_chars_per_cue`. Strong sentence endings and likely independent replies take precedence over consolidation. Short cues can remain when no compatible neighbor exists. These textual safeguards do not establish speaker identity.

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

### Acoustic evidence (optional)

For timing diagnostics, export a separate versioned acoustic artifact alongside
the existing ASS and review file:

```powershell
uv run --no-sync simpleasr transcribe input.mkv `
  --acoustic-json output.acoustic.json `
  --review-json output.review.json `
  -o output.ass
```

The acoustic JSON stores original recognized spans, raw timing evidence, exact
audio ranges and padding, the effective acoustic transcript with evidence IDs,
the inference-plan manifest and QA issues. It does not contain the temporary WAV
or change the Review v1 schema. It reports timing anomalies without automatically
repairing them. Qwen output with no usable timestamps can still be exported for
diagnosis even when ASS generation fails. The library's
`simpleasr.artifacts.load_artifact()` validates the artifact and exposes
`to_transcript()` for replay without inference. The export may contain private
recognized text, context hints and local model paths; do not commit it.

## Troubleshooting

### `cublas64_12.dll` cannot be loaded

Run `uv sync --locked --no-dev` again. On Windows, simpleASR automatically registers the CUDA runtime directories installed in its virtual environment. Do not copy arbitrary CUDA DLLs into the project directory.

### Models download slowly or from an unexpected endpoint

The downloader explicitly uses `https://huggingface.co`. Proxy, DNS, or network policy outside the application can still affect transfer speed.

### Qwen runs out of GPU memory

Keep `max_inference_batch_size` at `1` and `staged_gpu` enabled. Reduce `alignment.max_window_s` incrementally if necessary.

## Development

Repository architecture, dependency policy, test commands, formatting rules, and release checks are documented in [AGENTS.md](AGENTS.md).

Local development notes (when present) describe the incremental foundation and planned features. Media contexts retain the original
source and exact normalized WAV sample metadata; a separate timeline contract
distinguishes source, model input and synthetic padding. Qwen now validates its
legacy chunk plan against the normalized asset and uses separate recognition,
alignment and compatibility assembly stages. Staged CUDA execution attempts
model offload on failure. A lightweight engine catalog and execution-plan resolver
now validate the active route without importing backend packages. The existing ASR routes,
FFmpeg normalization and subtitle behavior are unchanged. Original media PTS
alignment is not yet established by this metadata.
