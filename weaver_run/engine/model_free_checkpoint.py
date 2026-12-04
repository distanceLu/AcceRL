"""One bounded writer for immutable ModelFree policy evaluation snapshots."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import time


def _sync_directory(path):
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _archive(directory, step):
    parent = directory.parent / "checkpoints_by_step"
    parent.mkdir(exist_ok=True)
    _sync_directory(parent.parent)
    target = parent / f"P{step:06d}"
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        for name in ("latest_weights.pt", "manifest.json"):
            os.link(directory / name, stage / name)
        _sync_directory(stage)
        stage.rename(target)
        _sync_directory(parent)
    return target


class PeriodicCheckpointWriter:
    def __init__(self, directory, save):
        self.directory = Path(directory)
        self.save = save
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-free-checkpoint")
        self.pending = None

    def submit(self, components, metadata):
        previous = self.flush()  # Backpressure precedes the next private tensor copy.
        start = time.perf_counter()
        policy = components["policy"]
        tensors = policy["model"]["state_dict"]
        if set(components) != {"policy"} or any(t.device.type != "cpu" for t in tensors.values()):
            raise ValueError("Periodic ModelFree checkpoint requires a CPU-only policy export")
        # Ray may return tensors backed by object-store memory. Only the writer
        # owns these copies; neither later learner updates nor driver metadata
        # mutations can affect serialization.
        snapshot = deepcopy(components)
        metadata = deepcopy(metadata)
        freeze_seconds = time.perf_counter() - start
        self.pending = self.pool.submit(self._write, snapshot, metadata, freeze_seconds)
        return previous

    def _write(self, snapshot, metadata, freeze_seconds):
        start = time.perf_counter()
        manifest = self.save(snapshot, self.directory, reason="periodic", metadata=metadata, active_kinds=("policy",))
        written = time.perf_counter()
        step = snapshot["policy"]["policy_step"]
        if manifest["steps"]["policy"] != step or manifest["metadata"]["run_id"] != metadata["run_id"]:
            raise RuntimeError("Unexpected published ModelFree checkpoint identity")
        archive = _archive(self.directory, step)
        return dict(policy_step=step, archive=str(archive), weights_bytes=manifest["weights_bytes"],
                    private_cpu_copy_seconds=freeze_seconds, write_and_fsync_seconds=written-start,
                    archive_seconds=time.perf_counter()-written)

    def flush(self):
        if self.pending is not None:
            result = self.pending.result()
            self.pending = None
            return result

    def poll(self):
        if self.pending is not None and self.pending.done():
            return self.flush()

    def close(self):
        try:
            return self.flush()
        finally:
            self.pool.shutdown(wait=True)
