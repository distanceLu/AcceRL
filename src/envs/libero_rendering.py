"""Ray-specific setup for the shared OpenPI LIBERO renderer."""


def worker_options(backend, render_gpu, inference_uuid, worker_id, python):
    from openpi.shared.libero_rendering import worker_variables

    variables = worker_variables(backend, render_gpu, inference_uuid)
    variables.update(
        CUDA_VISIBLE_DEVICES="",
        RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="1",
        ACCERL_RENDER_WORKER=str(worker_id),
    )
    return {"num_gpus": 0, "runtime_env": {"py_executable": str(python), "env_vars": variables}}
