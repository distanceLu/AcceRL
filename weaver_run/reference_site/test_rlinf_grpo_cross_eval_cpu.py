import unittest
from weaver_run.reference_site import rlinf_grpo_cross_eval as cross


class CrossEvaluationTest(unittest.TestCase):
    def rows(self):
        return [dict(task_id=t, initial_state_id=i, mode=m, success=i % 3 != 0,
                     steps=212 if i % 3 == 1 else 320 if i % 3 == 2 else 512,
                     env_seed=i, action_seed=i, initial_state_hash=str(i))
                for t in cross.TASKS for i in range(50) for m in cross.MODES]

    def test_same_trajectory_cutoffs_and_paired_grid(self):
        rows = self.rows()
        counts = cross.cutoff_summary(rows, 512)
        self.assertEqual(counts['220']['greedy']['successes'], 51)
        self.assertEqual(counts['512']['greedy']['successes'], 99)
        self.assertEqual(cross.case_signature(rows), cross.case_signature(rows[::-1]))
        with self.assertRaises(ValueError):
            cross.case_signature(rows[:-1])
        with self.assertRaises(ValueError):
            cross.case_signature(rows + rows[:1])
        with self.assertRaises(ValueError):
            cross.cutoff_summary(rows, 220)

    def test_release_auxiliary_tensors_are_explicit(self):
        names = {'policy'} | cross.AUXILIARY
        cross.verify_release_keys({'policy'}, names)
        with self.assertRaises(ValueError):
            cross.verify_release_keys({'policy', 'required'}, names)
        with self.assertRaises(ValueError):
            cross.verify_release_keys({'policy'}, names | {'something_else'})
