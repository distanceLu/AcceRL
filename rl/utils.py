from experiments.robot.openvla_utils import prepare_images_for_vla, prepare_images_for_vla_batch, normalize_proprio
from prismatic.vla.constants import NUM_ACTIONS_CHUNK, IGNORE_INDEX, ACTION_DIM
import torch
import numpy as np
from typing import Any, Dict, List, Tuple
from collections import OrderedDict, namedtuple
from prismatic.vla.constants import (
    ACTION_PROPRIO_NORMALIZATION_TYPE,
    STOP_INDEX,
    ACTION_TOKEN_BEGIN_IDX
)
from prismatic.vla.datasets.rlds.utils.data_utils import NormalizationType
from transformers.modeling_outputs import CausalLMOutputWithPast
from contextlib import nullcontext
from prismatic.training.train_utils import (
    compute_actions_l1_loss,
    compute_token_accuracy,
    get_current_action_mask,
    get_next_actions_mask,
)
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file
from pathlib import Path
from peft import PeftModel


def normalize_proprio_batch(proprio: np.ndarray, norm_stats: Dict[str, Any]) -> np.ndarray:
    """
    Normalize proprioception data to match training distribution.

    Args:
        proprio: Proprioception data, shape (B, D)
        norm_stats: Normalization statistics. Expected keys:
            - For BOUNDS: "min", "max" (+ optional "mask")
            - For BOUNDS_Q99: "q01", "q99" (+ optional "mask")

    Returns:
        np.ndarray: Normalized proprioception data, shape (B, D)
    """
    proprio = np.asarray(proprio)
    if proprio.ndim != 2:
        raise ValueError(f"proprio must have shape (B, D), got {proprio.shape}")
    B, D = proprio.shape
    dtype = proprio.dtype

    if ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS:
        low = np.asarray(norm_stats["min"], dtype=dtype)
        high = np.asarray(norm_stats["max"], dtype=dtype)
        mask = np.asarray(norm_stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
    elif ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99:
        low = np.asarray(norm_stats["q01"], dtype=dtype)
        high = np.asarray(norm_stats["q99"], dtype=dtype)
        mask = np.asarray(norm_stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
    else:
        raise ValueError("Unsupported action/proprio normalization type detected!")

    # Validate stat shapes
    if low.ndim != 1 or high.ndim != 1 or low.shape[0] != D or high.shape[0] != D:
        raise ValueError(f"Normalization stats must be 1D of length D={D}. "
                         f"Got low={low.shape}, high={high.shape}")
    if mask.ndim != 1 or mask.shape[0] != D:
        raise ValueError(f"mask must be 1D of length D={D}, got {mask.shape}")

    # Broadcast to (B, D)
    low = low.reshape(1, D)
    high = high.reshape(1, D)
    mask = mask.reshape(1, D)

    normalized = np.clip(
        np.where(
            mask,
            2.0 * (proprio - low) / (high - low + np.asarray(1e-8, dtype=dtype)) - 1.0,
            proprio,
        ),
        a_min=-1.0,
        a_max=1.0,
    )
    return normalized


class PromptTokenCache:
    """Worker-local LRU of processed Prismatic tokenizer outputs, keyed by prompt and dtype."""

    CacheInfo = namedtuple("CacheInfo", "hits misses maxsize currsize")

    def __init__(self, processor, maxsize=32):
        if maxsize < 1:
            raise ValueError("Prompt token cache size must be positive")
        self.processor = processor
        self.maxsize = maxsize
        self.entries = OrderedDict()
        self.hits = self.misses = 0

    def cache_info(self):
        return self.CacheInfo(self.hits, self.misses, self.maxsize, len(self.entries))

    def prepare_primary(self, prompt, image, dtype):
        key = (prompt, dtype)
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            inputs = self.processor.image_processor(image, return_tensors="pt").to(dtype=dtype)
            inputs.update({name: tensor.clone() for name, tensor in self.entries[key].items()})
            return inputs

        # PrismaticProcessor returns the tokenizer fields together with pixel_values.
        # The original combined call preserves its tokenizer options and BatchFeature casting.
        inputs = self.processor(prompt, image).to(dtype=dtype)
        inputs["input_ids"], inputs["attention_mask"], inputs["labels"] = process_one_obs(
            inputs["input_ids"], inputs["attention_mask"]
        )
        self.entries[key] = {name: tensor.clone() for name, tensor in inputs.items()
                             if name != "pixel_values"}
        if len(self.entries) > self.maxsize:
            self.entries.popitem(last=False)
        self.misses += 1
        return inputs


def prepare_one_obs(
    cfg: Any,
    processor: Any,
    obs: Dict[str, Any],
    task_label: str,
    torch_dtype: torch.dtype,
    *,
    prompt_cache=None,
) -> Dict:
    """
    Generate action predictions with the VLA policy.

    Args:
        cfg: Configuration object with parameters
        processor: Model processor for inputs
        obs: Observation dictionary
        task_label: Text description of the task
    """
    # Collect all input images
    all_images = [obs["full_image"]]
    if cfg.num_images_in_input > 1:
        all_images.extend([obs[k] for k in obs.keys() if "wrist" in k])

    # Process images
    all_images = prepare_images_for_vla(all_images, cfg)

    # Extract primary image and additional images
    primary_image = all_images.pop(0)

    # Build VLA prompt
    prompt = f"In: What action should the robot take to {task_label.lower()}?\nOut:"
    
    # Process primary image
    if prompt_cache is None:
        inputs = processor(prompt, primary_image).to(dtype=torch_dtype)
    else:
        if prompt_cache.processor is not processor:
            raise ValueError("Prompt token cache belongs to a different processor")
        inputs = prompt_cache.prepare_primary(prompt, primary_image, torch_dtype)

    # Process additional wrist images if any
    if all_images:
        if prompt_cache is None:
            all_wrist_inputs = [processor(prompt, image).to(dtype=torch_dtype) for image in all_images]
        else:
            all_wrist_inputs = [
                processor.image_processor(image, return_tensors="pt").to(dtype=torch_dtype)
                for image in all_images
            ]
        # Concatenate all images
        primary_pixel_values = inputs["pixel_values"]
        all_wrist_pixel_values = [wrist_inputs["pixel_values"] for wrist_inputs in all_wrist_inputs]
        inputs["pixel_values"] = torch.cat([primary_pixel_values] + all_wrist_pixel_values, dim=1)
    # Process proprioception data if used
    proprio = None
    if cfg.use_proprio:
        proprio = obs["state"]
    """
    本样本注释可以方便代码理解和修改，不要删除
    inputs example:
    input_ids torch.Size([1, 34])
    attention_mask torch.Size([1, 34])
    pixel_values torch.Size([1, 12, 224, 224])

    proprio example: (8,), numpy.ndarray
    """
    if prompt_cache is None:
        inputs["input_ids"], inputs["attention_mask"], inputs["labels"] = process_one_obs(
            inputs["input_ids"], inputs["attention_mask"]
        )
    inputs["proprio"] = proprio
    return inputs


def process_one_obs(input_ids, attention_mask):
    assert input_ids.shape[0] == 1 and attention_mask.shape[0] == 1, "Only batch size 1 is supported for now"
    # If the special empty token ('') does not already appear after the colon (':') token in the prompt
    # (after "OUT:" or "ASSISTANT:"), insert it to match the inputs seen at training time
    if not torch.all(input_ids[:, -1] == 29871):
        input_ids = torch.cat(
            (input_ids, torch.unsqueeze(torch.Tensor([29871]).long(), dim=0).to(input_ids.device)), dim=1
        )

    # Create fake labels tensor (needed for action mask)
    labels = input_ids.clone()
    labels[:] = IGNORE_INDEX

    # Prepare inputs by adding necessary tokens
    input_ids, attention_mask = prepare_input_for_action_prediction(input_ids, attention_mask)

    # Update labels tensor for action mask computation later
    labels = prepare_labels_for_action_prediction(labels, input_ids)

    return input_ids, attention_mask, labels


def prepare_input_for_action_prediction(input_ids, attention_mask):
    """Prepares input for action prediction by adding necessary tokens"""
    # Add (ACTION_DIM * NUM_ACTIONS_CHUNK) placeholder tokens to input_ids to simulate action tokens
    placeholder_action_token_ids = (
        torch.ones((input_ids.shape[0], ACTION_DIM * NUM_ACTIONS_CHUNK)).to(input_ids.device).to(input_ids.dtype)
    )
    input_ids = torch.cat([input_ids, placeholder_action_token_ids], dim=-1)

    # Add stop token to sequence (needed in non-causal bi-directional self-attention, as it appears at train time)
    stop_token_id = torch.ones((input_ids.shape[0], 1)).to(input_ids.device).to(input_ids.dtype) * STOP_INDEX
    input_ids = torch.cat([input_ids, stop_token_id], dim=-1)

    # Extend the attention mask to fit the new shape of input
    # Note: Only batch size == 1 supported right now
    mask_extension = (
        torch.ones((attention_mask.shape[0], input_ids.shape[-1] - attention_mask.shape[-1]))
        .to(attention_mask.device)
        .to(attention_mask.dtype)
    )
    attention_mask = torch.cat([attention_mask, mask_extension], dim=-1)

    return input_ids, attention_mask


def prepare_labels_for_action_prediction(labels, input_ids):
    """Creates labels tensor for action prediction if not provided"""
    # Extend labels tensor with fake action labels
    ARBITRARY_ACTION_TOKEN_IDX = ACTION_TOKEN_BEGIN_IDX + 1
    labels_extension = (
        torch.ones((labels.shape[0], input_ids.shape[-1] - labels.shape[-1])).to(labels.device).to(labels.dtype)
        * ARBITRARY_ACTION_TOKEN_IDX
    )
    labels = torch.cat([labels, labels_extension], dim=-1)

    # Replace last label token with stop token
    labels[:, -1] = STOP_INDEX

    return labels


def prepare_one_obs_batch(
    cfg: Any,
    processor: Any,
    obs_batch: List[Dict[str, Any]],
    task_labels: List[str],
    torch_dtype: torch.dtype,
) -> List[Dict]:
    """
    Batch version of prepare_one_obs. Process multiple observations at once.

    Args:
        cfg: Configuration object with parameters
        processor: Model processor for inputs
        obs_batch: List of observation dictionaries
        task_labels: List of text descriptions of tasks
        torch_dtype: Torch dtype for processing

    Returns:
        List[Dict]: List of processed inputs ready for model
    """
    B = len(obs_batch)

    # Collect all input images for batch processing
    all_images_batch = []
    for obs in obs_batch:
        all_images = [obs["full_image"]]
        if cfg.num_images_in_input > 1:
            all_images.extend([obs[k] for k in obs.keys() if "wrist" in k])
        all_images_batch.append(all_images)

    # Batch process all images
    processed_images_batch = prepare_images_for_vla_batch(all_images_batch, cfg)

    # Process each sample
    inputs_list = []
    for i in range(B):
        obs = obs_batch[i]
        task_label = task_labels[i]
        processed_images = processed_images_batch[i]

        # Build VLA prompt
        prompt = f"In: What action should the robot take to {task_label.lower()}?\nOut:"

        # Process primary image
        primary_image = processed_images[0]
        inputs = processor(prompt, primary_image).to(dtype=torch_dtype)

        # Process additional wrist images if any
        if len(processed_images) > 1:
            all_wrist_inputs = [
                processor(prompt, image_wrist).to(dtype=torch_dtype) for image_wrist in processed_images[1:]
            ]
            # Concatenate all images
            primary_pixel_values = inputs["pixel_values"]
            all_wrist_pixel_values = [wrist_inputs["pixel_values"] for wrist_inputs in all_wrist_inputs]
            inputs["pixel_values"] = torch.cat([primary_pixel_values] + all_wrist_pixel_values, dim=1)

        # Process proprioception data if used
        proprio = None
        if cfg.use_proprio and "state" in obs:
            proprio = obs["state"]

        # Process the inputs using the original single-sample logic
        input_ids, attention_mask, labels = process_one_obs(
            inputs["input_ids"], inputs["attention_mask"]
        )
        inputs["input_ids"] = input_ids
        inputs["attention_mask"] = attention_mask
        inputs["labels"] = labels
        inputs["proprio"] = proprio

        inputs_list.append(inputs)

    return inputs_list


def process_one_obs_batch(input_ids_batch, attention_mask_batch):
    """
    Batch version of process_one_obs. Supports batch_size > 1.
    Note: This function expects input_ids_batch and attention_mask_batch to already be properly padded to the same length.

    Args:
        input_ids_batch: [B, seq_len] - batch of input_ids (already padded)
        attention_mask_batch: [B, seq_len] - batch of attention_masks (already padded)

    Returns:
        Tuple of (input_ids_batch, attention_mask_batch, labels_batch)
    """
    B = input_ids_batch.shape[0]

    # If the special empty token ('') does not already appear after the colon (':') token in the prompt
    # (after "OUT:" or "ASSISTANT:"), insert it to match the inputs seen at training time
    # Since we're dealing with padded sequences, we need to find the actual end of each sequence
    for i in range(B):
        # Find the actual length of this sequence (where attention_mask is 1)
        seq_len = attention_mask_batch[i].sum().item()
        if seq_len > 0 and not torch.all(input_ids_batch[i, seq_len-1:seq_len] == 29871):
            # Insert empty token before padding
            empty_token = torch.tensor([29871], dtype=input_ids_batch.dtype, device=input_ids_batch.device)
            attention_ones = torch.tensor([1], dtype=attention_mask_batch.dtype, device=attention_mask_batch.device)

            # Shift everything after seq_len-1 to the right
            input_ids_batch[i, seq_len:] = torch.cat([empty_token, input_ids_batch[i, seq_len:-1]], dim=0)
            attention_mask_batch[i, seq_len:] = torch.cat([attention_ones, attention_mask_batch[i, seq_len:-1]], dim=0)

    # Create fake labels tensor (needed for action mask)
    labels_batch = input_ids_batch.clone()
    labels_batch[:] = IGNORE_INDEX

    # Prepare inputs by adding necessary tokens
    input_ids_batch, attention_mask_batch = prepare_input_for_action_prediction_batch(input_ids_batch, attention_mask_batch)

    # Update labels tensor for action mask computation later
    labels_batch = prepare_labels_for_action_prediction_batch(labels_batch, input_ids_batch)

    return input_ids_batch, attention_mask_batch, labels_batch


def prepare_input_for_action_prediction_batch(input_ids, attention_mask):
    """
    Batch version of prepare_input_for_action_prediction. Supports batch_size > 1.
    """
    B = input_ids.shape[0]

    # Add (ACTION_DIM * NUM_ACTIONS_CHUNK) placeholder tokens to input_ids to simulate action tokens
    placeholder_action_token_ids = (
        torch.ones((B, ACTION_DIM * NUM_ACTIONS_CHUNK), dtype=input_ids.dtype, device=input_ids.device)
    )
    input_ids = torch.cat([input_ids, placeholder_action_token_ids], dim=-1)

    # Add stop token to sequence (needed in non-causal bi-directional self-attention, as it appears at train time)
    stop_token_id = torch.ones((B, 1), dtype=input_ids.dtype, device=input_ids.device) * STOP_INDEX
    input_ids = torch.cat([input_ids, stop_token_id], dim=-1)

    # Extend the attention mask to fit the new shape of input
    seq_len_diff = input_ids.shape[-1] - attention_mask.shape[-1]
    if seq_len_diff > 0:
        mask_extension = torch.ones((B, seq_len_diff), dtype=attention_mask.dtype, device=attention_mask.device)
        attention_mask = torch.cat([attention_mask, mask_extension], dim=-1)

    return input_ids, attention_mask


def prepare_labels_for_action_prediction_batch(labels, input_ids):
    """
    Batch version of prepare_labels_for_action_prediction. Supports batch_size > 1.
    """
    B = labels.shape[0]

    # Extend labels tensor with fake action labels
    ARBITRARY_ACTION_TOKEN_IDX = ACTION_TOKEN_BEGIN_IDX + 1
    seq_len_diff = input_ids.shape[-1] - labels.shape[-1]
    if seq_len_diff > 0:
        labels_extension = (
            torch.ones((B, seq_len_diff), dtype=labels.dtype, device=labels.device) * ARBITRARY_ACTION_TOKEN_IDX
        )
        labels = torch.cat([labels, labels_extension], dim=-1)

    # Replace last label token with stop token
    labels[:, -1] = STOP_INDEX

    return labels
    

def _autocast_ctx(device: torch.device, torch_dtype):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch_dtype)
    return nullcontext()


def run_forward_pass(
    vla,
    action_head,
    proprio_projector,
    batch,
    action_tokenizer,
    device: torch.device,
    use_l1_regression,
    use_proprio,
    use_film,
    torch_dtype: torch.dtype
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute model forward pass and metrics.
    """
    metrics = {}

    # VLA forward pass
    with _autocast_ctx(device, torch_dtype):
        output: CausalLMOutputWithPast = vla(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            pixel_values=batch["pixel_values"].to(torch_dtype).to(device),
            labels=batch["labels"],  # HF内部会处理 dtype/cast
            output_hidden_states=True,
            proprio=batch["proprio"] if use_proprio else None,
            proprio_projector=proprio_projector if use_proprio else None,
            noisy_actions=None,
            noisy_action_projector=None,
            diffusion_timestep_embeddings=None,
            use_film=use_film,
        )

    # Get masks for logging
    ground_truth_token_ids = batch["labels"][:, 1:].to(device)
    current_action_mask = get_current_action_mask(ground_truth_token_ids)
    next_actions_mask = get_next_actions_mask(ground_truth_token_ids)

    num_patches = vla.vision_backbone.get_num_patches() * vla.vision_backbone.get_num_images_in_input()
    if use_proprio:
        num_patches += 1

    # Discrete (next-token) vs continuous (L1/diffusion)
    if not use_l1_regression:
        loss = output.loss
        predicted_token_ids = output.logits[:, num_patches:-1].argmax(dim=2)
        curr_action_accuracy = compute_token_accuracy(
            predicted_token_ids, ground_truth_token_ids, mask=current_action_mask
        )
        curr_action_l1_loss = compute_actions_l1_loss(
            action_tokenizer, predicted_token_ids, ground_truth_token_ids, mask=current_action_mask
        )
        next_actions_accuracy = compute_token_accuracy(
            predicted_token_ids, ground_truth_token_ids, mask=next_actions_mask
        )
        next_actions_l1_loss = compute_actions_l1_loss(
            action_tokenizer, predicted_token_ids, ground_truth_token_ids, mask=next_actions_mask
        )
        metrics.update(
            {
                "loss_value": loss.item(),
                "curr_action_accuracy": curr_action_accuracy.item(),
                "curr_action_l1_loss": curr_action_l1_loss.item(),
                "next_actions_accuracy": next_actions_accuracy.item(),
                "next_actions_l1_loss": next_actions_l1_loss.item(),
            }
        )
    else:
        # Continuous action head path
        last_hidden_states = output.hidden_states[-1]  # (B, seq_len, D)
        text_hidden_states = last_hidden_states[:, num_patches:-1]
        batch_size = batch["input_ids"].shape[0]
        actions_hidden_states = (
            text_hidden_states[current_action_mask | next_actions_mask]
            .reshape(batch_size, NUM_ACTIONS_CHUNK * ACTION_DIM, -1)
            .to(torch_dtype)
        )  # (B, act_chunk_len, D)

        if use_l1_regression:
            predicted_actions = action_head.predict_action(actions_hidden_states)

    return predicted_actions


def batch_process_obs(
    vla,
    inputs_list: List[Dict[str, Any]],
):
    # 目标序列最大长度（对齐到同一个 max_len，确保各 key 同长）
    max_len = max(it["input_ids"].size(1) for it in inputs_list)
    pad_id = int(vla.pad_token_id)  # 例如 Llama 的 <pad>，若无请在模型配置中设置

    # 对每条样本进行右侧 padding
    for it in inputs_list:
        cur_len = it["input_ids"].size(1)
        if cur_len < max_len:
            pad_amt = max_len - cur_len
            bsz = it["input_ids"].size(0)  # 通常为 1

            # input_ids: 用 pad_id
            pad_ids = it["input_ids"].new_full((bsz, pad_amt), pad_id)
            it["input_ids"] = torch.cat([it["input_ids"], pad_ids], dim=1)

            # attention_mask: 用 0
            pad_mask = it["attention_mask"].new_zeros((bsz, pad_amt))
            it["attention_mask"] = torch.cat([it["attention_mask"], pad_mask], dim=1)

            # labels: 用 -100
            pad_labels = it["labels"].new_full((bsz, pad_amt), -100)
            it["labels"] = torch.cat([it["labels"], pad_labels], dim=1)

    # 聚合成 batch，并移动到目标设备
    inputs = {}
    keys = inputs_list[0].keys()
    for k in keys:
        tensors = [it[k] for it in inputs_list]
        inputs[k] = torch.cat(tensors, dim=0).to(vla.device)
    inputs['proprio'] = inputs['proprio'].to(torch.float32)
    return inputs


def my_get_action(vla, cfg, processor, observations, action_head, proprio_projector, torch_dtype: torch.dtype):
    inputs_list = []
    for obs in observations:
        inputs_t = prepare_one_obs(cfg, processor, obs, obs["task_description"], torch_dtype)
        inputs_list.append(inputs_t)
    for inputs_t in inputs_list:
        proprio_t_norm = normalize_proprio(inputs_t['proprio'], vla.norm_stats[cfg.unnorm_key]["proprio"])
        inputs_t["proprio"] = torch.tensor(proprio_t_norm)
        # 基本一致性检查（单条样本内长度应一致）
        assert inputs_t["input_ids"].size(1) == inputs_t["attention_mask"].size(1) == inputs_t["labels"].size(1), \
            "Per-sample sequence lengths of input_ids/attention_mask/labels must match."
    inputs_batch = batch_process_obs(vla, inputs_list)
    norm_action = run_forward_pass(
        vla=vla,
        action_head=action_head,
        proprio_projector=proprio_projector,
        batch=inputs_batch,
        action_tokenizer=None,
        device=vla.device,
        use_l1_regression=cfg.use_l1_regression,
        use_proprio=cfg.use_proprio,
        use_film=cfg.use_film,
        torch_dtype=torch_dtype,
    )
    actions = vla._unnormalize_actions(norm_action[0].float().detach().cpu().numpy(), cfg.unnorm_key)
    return actions


def check_unnorm_key(cfg, model) -> None:
    """Check that the model contains the action un-normalization key."""
    # Initialize unnorm_key
    unnorm_key = cfg.unnorm_key
    assert unnorm_key in model.norm_stats, f"Action un-norm key {unnorm_key} not found in VLA `norm_stats`!"


def get_vla(cfg: Any, torch_dtype: torch.dtype = torch.bfloat16) -> torch.nn.Module:
    """
    只读加载 OpenVLA：不修改 checkpoint 内的 config.json。
    """
    print("Instantiating pretrained VLA policy (read-only, no config.json mutation)...")

    # 1) 显式加载 Config（不会触发 auto_map 也不会写文件）
    vla_cfg = OpenVLAConfig.from_pretrained(
        cfg.pretrained_checkpoint,
        trust_remote_code=True,   # 允许自定义类
    )

    # 2) 显式加载模型（不走 Auto*，不需要 auto_map）
    vla = OpenVLAForActionPrediction.from_pretrained(
        cfg.pretrained_checkpoint,
        config=vla_cfg,
        torch_dtype=torch_dtype,     #bfloat16 
        load_in_8bit=cfg.load_in_8bit,
        load_in_4bit=cfg.load_in_4bit,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(cfg.device)

    # 3) FiLM（若启用）
    if getattr(cfg, "use_film", False):
        from experiments.robot.openvla_utils import _apply_film_to_vla
        vla = _apply_film_to_vla(vla, cfg)

    # 4) 设定输入图像数量
    vla.vision_backbone.set_num_images_in_input(cfg.num_images_in_input)

    vla.eval()

    # 5) 未量化时放到目标设备
    if not cfg.load_in_8bit and not cfg.load_in_4bit:
        vla = vla.to(cfg.device)

    # 6) 加载数据集统计（归一化/反归一化用）
    from experiments.robot.openvla_utils import _load_dataset_stats
    _load_dataset_stats(vla, cfg.pretrained_checkpoint)

    return vla


def normalize_proprio(norm_stats, proprio: Any) -> np.ndarray:
    """
    Normalize proprioception data using self.vla.norm_stats[self.cfg.unnorm_key]["proprio"].
    Accepts numpy array or torch tensor; returns numpy array in [-1, 1].
    """
    # Check if norm_stats is None
    if norm_stats is None:
        raise ValueError(
            "proprio normalization statistics are None. "
            "This usually means the model checkpoint does not contain proprio normalization stats. "
            "Please check if the dataset_statistics.json file contains 'proprio' statistics for the given unnorm_key."
        )
    
    # Convert to numpy
    if isinstance(proprio, torch.Tensor):
        proprio = proprio.detach().cpu().numpy()
    else:
        proprio = np.asarray(proprio)

    if ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS:
        mask = norm_stats.get("mask", np.ones_like(norm_stats["min"], dtype=bool))
        proprio_high, proprio_low = np.array(norm_stats["max"]), np.array(norm_stats["min"])
    elif ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99:
        mask = norm_stats.get("mask", np.ones_like(norm_stats["q01"], dtype=bool))
        proprio_high, proprio_low = np.array(norm_stats["q99"]), np.array(norm_stats["q01"])
    else:
        raise ValueError("Unsupported action/proprio normalization type detected!")

    normalized_proprio = np.clip(
        np.where(
            mask,
            2 * (proprio - proprio_low) / (proprio_high - proprio_low + 1e-8) - 1,
            proprio,
        ),
        a_min=-1.0,
        a_max=1.0,
    )
    return normalized_proprio


class _PreparedBatch(dict):
    """Dict subclass carrying CPU-verified static-layout metadata without adding dict keys."""

    __slots__ = ("unpadded_action_layout", "action_token_indices")

    def __init__(self, *args, unpadded_action_layout: bool = False, action_token_indices: torch.Tensor = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.unpadded_action_layout = bool(unpadded_action_layout)
        self.action_token_indices = action_token_indices


def _is_unpadded_action_layout_cpu(inputs_list: List[Dict[str, Any]], max_len: int) -> bool:
    action_count = ACTION_DIM * NUM_ACTIONS_CHUNK
    if max_len < action_count + 2:
        return False
    for it in inputs_list:
        labels = it.get("labels")
        attention = it.get("attention_mask")
        input_ids = it.get("input_ids")
        if (
            labels is None
            or attention is None
            or input_ids is None
            or labels.device.type != "cpu"
            or attention.device.type != "cpu"
            or input_ids.size(1) != max_len
            or labels.shape != input_ids.shape
            or attention.shape != input_ids.shape
        ):
            return False
        if not bool(
            (attention == 1).all()
            & (labels[:, : -action_count - 1] == IGNORE_INDEX).all()
            & (labels[:, -action_count - 1 : -1] > ACTION_TOKEN_BEGIN_IDX).all()
            & (labels[:, -1] == STOP_INDEX).all()
        ):
            return False
    return True


def _compute_action_token_indices_cpu(inputs_list: List[Dict[str, Any]]) -> Any:
    """Compute per-sample action token positions in labels[:, 1:] on CPU.

    Avoids GPU boolean-mask indexing (aten.nonzero D2H stream sync) when a
    multi-task microbatch contains mixed prompt lengths.
    """
    action_count = ACTION_DIM * NUM_ACTIONS_CHUNK
    rows = []
    for it in inputs_list:
        labels = it.get("labels")
        if labels is None or labels.device.type != "cpu" or labels.ndim != 2 or labels.size(0) != 1:
            return None
        cur_len = labels.size(1)
        if cur_len < action_count + 2:
            return None
        if bool(
            (labels[:, : -action_count - 1] == IGNORE_INDEX).all()
            & (labels[:, -action_count - 1 : -1] > ACTION_TOKEN_BEGIN_IDX).all()
            & (labels[:, -1] == STOP_INDEX).all()
        ):
            start = cur_len - action_count - 2
            rows.append(torch.arange(start, start + action_count, dtype=torch.long))
            continue
        gt = labels[:, 1:]
        mask = get_current_action_mask(gt) | get_next_actions_mask(gt)
        idx = torch.nonzero(mask[0], as_tuple=False).reshape(-1)
        if idx.numel() != action_count:
            return None
        rows.append(idx.to(dtype=torch.long))
    return torch.stack(rows, dim=0) if rows else None


def batch_process_obs(pad_id, inputs_list: List[Dict[str, Any]], device, max_len=None, *, pinned_allocator=None) -> Dict[str, torch.Tensor]:
    """
    Right-pad variable-length sequences across a list of samples and stack into a batch on self.vla.device.
    Expects each item to contain: input_ids, attention_mask, labels, pixel_values, proprio, etc.
    """
    # 目标序列最大长度（对齐到同一个 max_len，确保各 key 同长）
    max_len_t = max(it["input_ids"].size(1) for it in inputs_list)
    if max_len:
        if max_len_t > max_len:
            print(f"Warning! input_ids size: {max_len_t}, max_len: {max_len}")
    else:
        max_len = max_len_t

    unpadded_layout = _is_unpadded_action_layout_cpu(inputs_list, max_len)
    action_token_indices = None if unpadded_layout else _compute_action_token_indices_cpu(inputs_list)

    # 对每条样本进行右侧 padding
    for it in inputs_list:
        cur_len = it["input_ids"].size(1)
        if cur_len < max_len:
            pad_amt = max_len - cur_len
            bsz = it["input_ids"].size(0)  # 通常为 1

            # input_ids: 用 pad_id
            pad_ids = it["input_ids"].new_full((bsz, pad_amt), pad_id)
            it["input_ids"] = torch.cat([it["input_ids"], pad_ids], dim=1)

            # attention_mask: 用 0
            pad_mask = it["attention_mask"].new_zeros((bsz, pad_amt))
            it["attention_mask"] = torch.cat([it["attention_mask"], pad_mask], dim=1)

            # labels: 用 -100
            pad_labels = it["labels"].new_full((bsz, pad_amt), -100)
            it["labels"] = torch.cat([it["labels"], pad_labels], dim=1)

    # 聚合成 batch，并移动到目标设备
    target_is_cpu = torch.device(device).type == "cpu"
    if action_token_indices is None:
        moved_action_indices = None
    elif target_is_cpu and pinned_allocator is not None:
        moved_action_indices = pinned_allocator(
            "__accerl_action_token_indices__",
            tuple(action_token_indices.shape),
            action_token_indices.dtype,
        )
        moved_action_indices.copy_(action_token_indices)
    else:
        moved_action_indices = action_token_indices if target_is_cpu else action_token_indices.to(device)
    inputs: Dict[str, torch.Tensor] = _PreparedBatch(
        unpadded_action_layout=unpadded_layout,
        action_token_indices=moved_action_indices,
    )
    keys = inputs_list[0].keys()
    for k in keys:
        tensors = [it[k] for it in inputs_list]
        if pinned_allocator is not None and target_is_cpu:
            shape = (sum(t.shape[0] for t in tensors), *tensors[0].shape[1:])
            out = pinned_allocator(k, shape, tensors[0].dtype)
            torch.cat(tensors, dim=0, out=out)
            inputs[k] = out
        else:
            stacked = torch.cat(tensors, dim=0)
            inputs[k] = stacked if target_is_cpu else stacked.to(device)
    # inputs["proprio"] = inputs["proprio"].to(torch.float32)
    return inputs


def prepare_inputs_batch(model, inputs_list: List[Dict[str, Any]], max_len=None, *, device=None, pinned_allocator=None) -> Dict[str, torch.Tensor]:
    """
    对多条样本执行：
        - 归一化 proprio 到 [-1, 1]
        - 基本一致性检查
        - 序列右侧 padding 并拼 batch
    """
    inputs_list = inputs_list.copy()
    for i, it in enumerate(inputs_list):
        inputs_list[i] = it.copy()
    # Normalize proprio for each sample and run per-sample checks
    norm_stats = model.get_norm_stats()
    for it in inputs_list:
        if it.get("proprio", None) is None:
            it.pop("proprio", None)
            continue
        # Normalize proprio using internal norm stats
        proprio_norm = normalize_proprio(norm_stats, it["proprio"])
        it["proprio"] = torch.tensor(proprio_norm, dtype=torch.float32).unsqueeze(dim=0)

        # Consistency check
        assert it["input_ids"].size(1) == it["attention_mask"].size(1) == it["labels"].size(1), \
            "Per-sample sequence lengths of input_ids/attention_mask/labels must match."

    # Batchify
    pad_id = int(model.vla.pad_token_id)
    return batch_process_obs(
        pad_id,
        inputs_list,
        model.device if device is None else device,
        max_len,
        pinned_allocator=pinned_allocator,
    )


def compute_num_patches(vla, cfg) -> int:
    num_patches = (
        vla.vision_backbone.get_num_patches()
        * vla.vision_backbone.get_num_images_in_input()
    )
    if cfg.use_proprio:
        num_patches += 1
    return num_patches


def forward_vla(model, batch: Dict[str, torch.Tensor]):
    """
    Single VLA forward that returns output with hidden states.
    """
    ctx = torch.autocast("cuda", dtype=model.model_dtype) if model.device.type == "cuda" else nullcontext()
    with ctx:
        model.vla: OpenVLAForActionPrediction
        output = model.vla.forward(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            pixel_values=batch["pixel_values"].to(model.model_dtype),
            labels=batch["labels"],  # for mask derivation and potential loss
            output_hidden_states=True,
            proprio=batch["proprio"].to(model.model_dtype) if model.cfg.use_proprio else None,
            proprio_projector=model.proprio_projector if model.cfg.use_proprio else None,
            noisy_actions=None,
            noisy_action_projector=None,
            diffusion_timestep_embeddings=None,
            use_film=model.cfg.use_film,
            extra_emb=batch.get("extra_emb", None),  # (B, ?, 4096) or None
            use_llm_loss=False,
        )
    return output


def load_lora_inplace(peft_model: PeftModel, lora_dir: Path):
    st_path = lora_dir / "adapter_model.safetensors"
    if st_path.exists():
        sd = load_file(str(st_path), device="cpu")
    else:
        sd = torch.load(lora_dir / "adapter_model.bin", map_location="cpu")
    set_peft_model_state_dict(peft_model, sd)  # 就地覆盖权重
    peft_model.set_adapter("default")
    peft_model.print_trainable_parameters()


def unfreeze_models(models):
    for model in models:
        for para in model.parameters():
            para.requires_grad = True


def freeze_models(models):
    for model in models:
        for para in model.parameters():
            para.requires_grad = False
