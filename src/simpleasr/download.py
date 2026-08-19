from pathlib import Path

ENDPOINT = "https://huggingface.co"
REPOSITORIES = {
    "faster-whisper-v2": ("Systran/faster-whisper-large-v2", "faster-whisper-large-v2"),
    "faster-whisper-v3": ("Systran/faster-whisper-large-v3", "faster-whisper-large-v3"),
    "qwen3-asr": ("Qwen/Qwen3-ASR-1.7B", "Qwen3-ASR-1.7B"),
    "qwen3-aligner": ("Qwen/Qwen3-ForcedAligner-0.6B", "Qwen3-ForcedAligner-0.6B"),
}


def download_models(root: Path, selection: str, revision: str = "main") -> list[Path]:
    from huggingface_hub import snapshot_download

    names = list(REPOSITORIES) if selection == "all" else [selection]
    if selection == "qwen3-asr":
        names.append("qwen3-aligner")
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for name in names:
        repo, dirname = REPOSITORIES[name]
        target = root / dirname
        snapshot_download(repo_id=repo, revision=revision, local_dir=target, endpoint=ENDPOINT, max_workers=8)
        results.append(target)
    return results
