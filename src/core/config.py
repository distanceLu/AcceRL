import os
from importlib.resources import files
from pathlib import Path
import tomllib


def load_config(path=None, backend=None):
    path = path or os.environ.get("ACCERL_CONFIG")
    if path:
        source = Path(path)
    else:
        source = files("accerl").joinpath("configs", f"{backend or 'pi05'}.toml")
    with source.open("rb") as stream:
        config = tomllib.load(stream)
    return config
