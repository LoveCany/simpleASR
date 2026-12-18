from pathlib import Path

from .engines import ENGINE_REGISTRY, MODEL_SPECS

ENDPOINT = "https://huggingface.co"
REPOSITORIES = {name: (spec.repository, spec.directory) for name, spec in MODEL_SPECS.items()}


def download_models(root: Path, selection: str, revision: str = "main") -> list[Path]:
    if selection == "all":
        names = tuple(REPOSITORIES)
    elif selection in ENGINE_REGISTRY:
        names = ENGINE_REGISTRY[selection].models
    elif selection in REPOSITORIES:
        names = (selection,)
    else:
        raise ValueError(f"unsupported download selection: {selection}")
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    results = []
    for name in names:
        repo, dirname = REPOSITORIES[name]
        target = root / dirname
        snapshot_download(repo_id=repo, revision=revision, local_dir=target, endpoint=ENDPOINT, max_workers=8)
        results.append(target)
    return results
