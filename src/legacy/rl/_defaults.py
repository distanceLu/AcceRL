"""Use the same local checkpoint and assets as the AcceRL pi0.5 preset."""

from importlib.resources import files
import tomllib

with files("accerl").joinpath("configs", "pi05_libero.toml").open("rb") as stream:
    MODEL_PATHS = tomllib.load(stream)["defaults"]
