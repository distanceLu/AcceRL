import json
import random

import numpy as np
import torch

from accerl.envs.libero import make_env


def evaluate_task(args, label, io, policy, task_id):
    env, prompt = make_env(args.libero_repo_dir, task_suite_name=args.benchmark, task_id=task_id,
                           seed=args.seed, cycle_init_states=True)
    rows = []
    try:
        for episode in range(args.episodes):
            episode_seed = args.seed + episode
            random.seed(episode_seed)
            np.random.seed(episode_seed)
            torch.manual_seed(episode_seed)
            observation = env.reset()
            initial_state = int(observation["init_state_index"])
            steps = 0
            reward_sum = 0.0
            success = False
            ended = False
            while steps < args.max_episode_steps and not ended:
                model_obs = io.encode(observation, prompt)
                with torch.no_grad():
                    sample, = policy.sample([model_obs], deterministic=True)
                actions = io.decode(sample.action, observation,
                                                  min(args.execute_horizon, args.max_episode_steps - steps))
                for action in actions:
                    result = env.step(action)
                    if len(result) == 5:
                        observation, reward, terminated, truncated, info = result
                        done = terminated or truncated
                    else:
                        observation, reward, done, info = result
                    steps += 1
                    reward_sum += float(reward)
                    success = bool(env.check_success())
                    ended = success or bool(done) or steps >= args.max_episode_steps
                    if ended:
                        break
            row = {"model": label, "task_id": task_id, "episode": episode,
                   "seed": episode_seed, "init_state_index": initial_state, "success": success,
                   "env_steps": steps, "return": reward_sum}
            rows.append(row)
            print(json.dumps(row), flush=True)
            yield row
    finally:
        env.close()
