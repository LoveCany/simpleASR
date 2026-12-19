# Development guide

This file contains contributor and coding-agent instructions for the entire repository.

## Environment and dependency policy

- Python support is defined by `project.requires-python` in `pyproject.toml`; `.python-version` selects the recommended local interpreter.
- Runtime dependencies belong only in `project.dependencies`.
- Test, lint, formatting, build, and other contributor-only packages belong in `dependency-groups.dev`.
- `uv.lock` is committed and is the reproducible source of exact versions. Update it whenever `pyproject.toml` dependency declarations change.
- Do not add or regenerate `requirements.txt`. Do not commit `.venv`, model weights, caches, generated ASS files, or review JSON. The non-secret `config.json` is the tracked ready-to-use default configuration.
- Use the official PyTorch CUDA index declared in `pyproject.toml`. Model downloads must continue to use the official international Hugging Face endpoint.

Create the contributor environment with:

```powershell
uv sync --locked --group dev
```

Run repository commands through uv rather than activating the environment or changing `PYTHONPATH`:

```powershell
uv run --no-sync simpleasr doctor
uv run --no-sync pytest
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

## Architecture

- `src/simpleasr/cli.py`: command parsing, user-facing status, and errors.
- `src/simpleasr/config.py`: strict JSON configuration schema and defaults.
- `src/simpleasr/pipeline.py`: media-to-transcript-to-ASS orchestration.
- `src/simpleasr/adapters/`: engine adapters that normalize model-specific output into `Transcript` and `TimedUnit`.
- `src/simpleasr/subtitles.py`: Japanese-aware cue segmentation and ASS rendering.
- `src/simpleasr/review.py`: stable external-AI review document and validation.
- `src/simpleasr/download.py`: explicit model download inventory and endpoint.
- `tests/`: unit tests; hardware-heavy model inference must not be required for the default test suite.

Keep engine-specific behavior inside adapters. Downstream subtitle and review code must consume only the shared types. A common option should retain the same meaning across engines; unsupported engine-specific controls belong in the appropriate engine configuration section.

## Qwen invariants

- Qwen recognition for all chunks completes before forced alignment begins.
- With `staged_gpu=true`, only the active model may reside on the GPU.
- Recognition and alignment must use corresponding audio/text chunks; do not align arbitrary pieces of a transcript produced from a longer window.
- Chunking must preserve every source sample without overlaps or gaps and restore absolute offsets after alignment.
- The configured target plus boundary-search range must stay within the installed aligner's hard limit.
- Progress duration must be derived from original sample offsets, not average chunk length.

## Code and tests

- Support the Python versions declared in `pyproject.toml`.
- Add type annotations to new public functions and keep user-facing errors actionable.
- Use Ruff for import ordering and formatting. Avoid unrelated mechanical rewrites in feature changes.
- Add or update tests for adapter parameter mapping, timestamp offsets, progress reporting, subtitle boundaries, and review-schema validation when those areas change.
- Use fake model objects for unit tests. Real GPU/model checks are optional integration verification and must not become normal test requirements.

## Algorithm improvement and review gates

Work in small, independently verifiable changes. Before implementing an algorithm
change, identify the failure case, unchanged baseline, test inputs, expected
improvement, regression metrics, and architectural invariants. Keep baseline
artifacts and configurations available for replay; do not overwrite them.

For each improvement, complete both review gates before starting the next:

1. **Implementation and tests:** implement the smallest coherent change and add
   regression/contract tests (including failure paths). Run lint, format and tests.
2. **Independent code review:** when subagents are available, assign a read-only
   reviewer who did not implement the change. Check contracts, correctness,
   boundaries, resource lifetime, configuration, error handling and tests.
   Report concrete findings with severity and file/line references.
3. **Independent behavior review:** assign a separate reviewer to inspect the
   same-input baseline and new outputs, using benchmark artifacts and actual
   sample inference/replay where appropriate. Specify unchanged parameters,
   scope, omissions, timestamp/subtitle behavior, runtime if measured, and
   any regressions. Avoid simultaneous heavyweight GPU inference; the lead
   coordinates GPU runs. Clearly distinguish proxy metrics from human truth.
4. **Close the loop:** the lead triages both reviews, resolves blocking findings,
   adds regression tests, and reruns the affected checks and comparisons. If the
   change has no verified improvement, keep it opt-in/candidate-only, or reject
   it; do not promote a new default based solely on heuristic metrics. Record
   evidence, limitations, unresolved risks and next action in the local roadmap.

The lead owns the final decision and integration. Review agents must not edit
the same files as implementers or launch GPU jobs without coordination. If an
independent reviewer or real-model verification is unavailable, explicitly
record that limitation instead of treating the review as passed. For the ongoing
Codex–AGY development workflow, the owner authorizes committing and pushing
each independently reviewed round. Summarize the changes and evidence before
publishing. Keep experimental candidates disabled until validated, and exclude
private samples, local reports, session handoffs, and credentials from commits.
Codex owns Git operations; AGY implements and tests within the assigned scope.

Before handing off a change, run:

```powershell
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest
```

## Release checklist

1. Confirm the repository includes an explicit open-source `LICENSE` selected by the owner.
2. Update the version in `pyproject.toml` when publishing a release.
3. Run `uv lock` after dependency changes and commit `uv.lock`.
4. Verify a clean runtime installation with `uv sync --locked --no-dev`.
5. Run lint, format, and tests from the locked contributor environment.
6. Confirm README commands work without `PYTHONPATH` or direct `src.*` module invocation.
7. Confirm no model weights, media, credentials, caches, or virtual environments are included. Review the tracked default `config.json` for accidental machine-specific values.
