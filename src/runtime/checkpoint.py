from pathlib import Path


def metadata_path(checkpoint: Path) -> Path:
    if checkpoint.name == "mp_rank_00_model_states.pt":
        return checkpoint.parents[2] / (checkpoint.parent.name + ".json")
    return checkpoint.with_name(checkpoint.name.removesuffix("-trainable.pt") + ".json")
