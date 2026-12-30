"""Check the Ray-specific part of the migrated LIBERO rendering setup."""

import json

import pytest

from accerl.legacy.rl.libero_rendering import worker_options
from openpi.shared import libero_rendering


GPU = "GPU-0b1bf914-f1ce-7d88-bbdb-c3c8b541f0ab"
BINDING = {"uuid": GPU, "pci": "0000:30:00.0", "egl_device_id": 1}


@pytest.mark.parametrize("selection,inference_uuid", [("inference", GPU), (GPU, None)])
def test_rollout_gpu_binding(monkeypatch, selection, inference_uuid):
    def resolve(request):
        assert request == GPU
        return BINDING

    monkeypatch.setattr(libero_rendering, "_binding", resolve)
    options = worker_options("egl", selection, inference_uuid, 3, "python")
    assert options["num_gpus"] == 0
    assert options["runtime_env"]["py_executable"] == "python"
    variables = options["runtime_env"]["env_vars"]
    assert variables["CUDA_VISIBLE_DEVICES"] == ""
    assert variables["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] == "1"
    assert variables["ACCERL_RENDER_WORKER"] == "3"
    assert variables["MUJOCO_EGL_DEVICE_ID"] == "1"
    assert json.loads(variables["ACCERL_RENDER_BINDING"]) == BINDING


def test_rollout_egl_requires_a_gpu():
    with pytest.raises(ValueError, match="EGL requires"):
        worker_options("egl", "inference", None, 0, "python")
