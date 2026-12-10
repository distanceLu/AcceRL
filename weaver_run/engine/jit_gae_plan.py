"""CPU dependency plans preserving the random cohort and original rank shards.

Only selected chunks incur loss/uses. Each rank may duplicate context shared with
another rank; that overhead is explicit, never hidden by resampling episodes.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Node:
    segment: str
    index: int
    selected: int | None = None
    bootstrap: bool = False


@dataclass(frozen=True)
class Bundle:
    nodes: tuple
    selected: tuple


def _segment_prompt_length(segment):
    observations = segment.get('observations')
    if not observations:
        return None
    for obs in observations:
        if isinstance(obs, dict):
            input_ids = obs.get('input_ids')
            if input_ids is not None and hasattr(input_ids, 'shape') and len(input_ids.shape) >= 1:
                return int(input_ids.shape[-1])
    return None


def build_plan(observations, micro, version, *, bucket_by_prompt_length=True):
    if type(micro) is not int or micro < 1 or not observations or len(observations) % micro:
        raise ValueError('JIT requires a full equal-size accumulation window')
    segments, selected = {}, {}
    for pos, obs in enumerate(observations):
        segment = obs['_jit_segment']; sid = segment['segment_id']; index = obs['_jit_index']
        if obs['_jit_version'] != version or type(index) is not int or not 0 <= index < len(segment['rewards']):
            raise ValueError('JIT context version or selected index mismatch')
        if sid in segments and segments[sid]['count'] != segment['count']:
            raise ValueError('Inconsistent JIT segment geometry')
        segments[sid] = segment
        key = (sid, index)
        if key in selected:
            raise ValueError('Duplicate selected chunk')
        selected[key] = pos
    segment_items = list(segments.items())
    if bucket_by_prompt_length and len(segment_items) > 1:
        lengths = [_segment_prompt_length(seg) for _, seg in segment_items]
        if all(length is not None for length in lengths) and len(set(lengths)) > 1:
            # Stable sort by prompt token length groups multi-task episodes into
            # uniform-length microbatches, preserving unpadded FlashAttention and
            # minimizing torch.compile graph fragmentation without altering cohort
            # membership, ReverseGAE order, or accumulated gradients.
            segment_items = [item for _, item in sorted(zip(lengths, segment_items), key=lambda pair: pair[0])]
    nodes = []
    for sid, segment in segment_items:
        first = min(index for name, index in selected if name == sid)
        count = segment['count']
        if (type(count) is not int or count < 1 or len(segment['observations']) != count+1 or len(segment['rewards']) != count
                or len(segment['terminated']) != count or len(segment['truncated']) != count
                or any(segment['terminated'][:-1]) or any(segment['truncated'][:-1])):
            raise ValueError('JIT cannot cross an episode or branch boundary')
        if segment.get('sampling') == 'imagined_trajectories' and segment.get('source') == 'imagined':
            if count != 4 or {i for name,i in selected if name == sid} != set(range(4)):
                raise ValueError('JIT rank must own every chunk of its imagined trajectory')
        if not segment['terminated'][-1]:
            nodes.append(Node(sid, count, bootstrap=True))
        nodes.extend(Node(sid, i, selected.get((sid, i))) for i in range(count-1, first-1, -1))
    bundles, pending, chosen = [], [], []
    for node in nodes:
        pending.append(node)
        if node.selected is not None:
            chosen.append(node.selected)
        if len(chosen) == micro:
            bundles.append(Bundle(tuple(pending), tuple(chosen)))
            pending, chosen = [], []
    if pending or chosen:
        raise ValueError('Incomplete reverse dependency batch')
    if sorted(i for b in bundles for i in b.selected) != list(range(len(observations))):
        raise ValueError('JIT planner changed the sampled cohort')
    return segments, tuple(bundles)
