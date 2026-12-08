"""The native three-task comparison preserves the ten-task suite's global IDs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from initial_state_scheduler import InitialStateScheduler
from model_free_control import collection_budget
from pipeline_budget import PipelineBudgetConfig


class NativeSubsetTests(unittest.TestCase):
    def test_lease_cycle_survives_snapshot_and_counts_original_tasks(self):
        ids = [5, 7, 8]
        opts = dict(train_task_ids=ids, state_count=500, max_env_steps=20000)
        queue = InitialStateScheduler(**opts)
        seen = []
        for i in range(150):
            lease = queue.acquire('w')
            task, local = divmod(lease['initial_state_id'], 50)
            with self.assertRaisesRegex(ValueError, 'task'):
                queue.finish(lease['token'], action_steps=2, reset_steps=10, success=False,
                             task_suite='libero_10', task_id=task, task_initial_state_id=local)
            queue.finish(lease['token'], action_steps=2, reset_steps=10, success=False,
                         task_suite='libero_spatial', task_id=task, task_initial_state_id=local)
            seen.append((task, local))
            if i == 61:
                queue = InitialStateScheduler.from_snapshot(queue.snapshot())
        self.assertEqual(sorted(seen), [(task, i) for task in ids for i in range(50)])
        scope = collection_budget({'initial_states': queue.status()})['train_task_subset_scope']
        self.assertEqual(scope['task_ids'], ids)
        self.assertEqual(scope['policy_actions_by_task'], {'5': 100, '7': 100, '8': 100})

    def test_pipeline_roundtrip_validates_task_scope(self):
        opts = dict(model_free=True, imagination_workers=0, max_imagine_in_flight=0,
                    initial_state_enabled=True, initial_state_count=500,
                    real_training_action_horizon=220, real_training_action_horizons_by_task=[220]*10)
        self.assertEqual(PipelineBudgetConfig(**opts, train_task_ids=[5,7,8]).to_dict()['train_task_ids'], [5,7,8])
        for invalid in ([5,7,7], [7,8,11], [True,7,8]):
            with self.assertRaises(ValueError):
                PipelineBudgetConfig(**opts, train_task_ids=invalid)
        with self.assertRaises(ValueError):
            PipelineBudgetConfig(**opts, train_task_ids=[5,7,8], train_task_id=5)


if __name__ == '__main__':
    unittest.main()
