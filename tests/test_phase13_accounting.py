import json
import tempfile
import unittest
from pathlib import Path

from elasticmamba.phase13_accounting import arm, duration


class AccountingTest(unittest.TestCase):
    def report(self, mode, warm=False):
        row = dict(policy='RANDOM', layout='native96', seed=1, step=1,
                   checkpoint_sha256='a', schedule_sha256='b', allocation_sha256='c',
                   order_sha256='d', student_s=0., natural_teacher_s=0.,
                   training_loop_s=0., wall_s=0., trainable_parameters=9483264,
                   peak_training_bytes=0, pretraining_peak_bytes=0,
                   minimum_observed_free_MiB=4096, teacher_mode=mode)
        row['counts'] = dict(supervised=10, shared_language=5,
                             student_forwards=4, natural_teacher_padded_positions=100,
                             natural_teacher_forwards=1, **{'retention:color': 5})
        row['cache'] = {'actual': {'teacher_positions': 4, 'teacher_forwards': 1},
                        'cold_equivalent': {'teacher_positions': 50, 'teacher_forwards': 3}}
        row['cache_gate'] = {'passed': True, 'fresh_teacher_positions': 10, 'fresh_teacher_forwards': 1}
        if warm:
            row['cache']['actual'] = {'hits': 99}
        if mode == 'fresh':
            row['counts'].update(fresh_memory_teacher_padded_positions=600, fresh_memory_teacher_forwards=3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'report.json'
            path.write_text(json.dumps(row))
            return arm(path)

    def test_fresh_and_cold_cache_are_charged_with_validation(self):
        fresh, cache = self.report('fresh'), self.report('cache')
        self.assertEqual(fresh['teacher_actual_positions_including_gate'], 714)
        self.assertEqual(fresh['teacher_cold_equivalent_positions_including_gate'], 714)
        self.assertEqual(fresh['teacher_actual_forwards_including_gate'], 6)
        self.assertEqual(cache['teacher_actual_positions_including_gate'], 114)
        self.assertEqual(cache['teacher_cold_equivalent_positions_including_gate'], 160)
        self.assertEqual(cache['student_validation_extra_padded_positions'], 20)

    def test_wholly_warm_counter_omits_zero_miss_fields(self):
        value = self.report('cache', warm=True)
        self.assertEqual(value['teacher_actual_positions_including_gate'], 110)
        self.assertEqual(value['teacher_actual_forwards_including_gate'], 2)
        self.assertEqual(value['teacher_cold_equivalent_positions_including_gate'], 160)

    def test_cpu_wait_is_not_charged_and_overlapping_arms_are_summed(self):
        status = ['WAIT_PARENT 2026-12-12T00:00:00Z', 'START 2026-12-12T01:00:00Z',
                  'ARM_START first 2026-12-12T01:00:00Z',
                  'ARM_START second 2026-12-12T01:00:10Z',
                  'ARM_END first 0 2026-12-12T01:00:30Z',
                  'ARM_END second 1 2026-12-12T01:00:40Z',
                  'FINISHED 2026-12-12T01:00:40Z']
        value = duration(status)
        self.assertEqual(value['designated_process_s'], 60)
        self.assertEqual(value['completed_processes'], 1)
        self.assertEqual(value['failed_processes'], 1)


if __name__ == '__main__':
    unittest.main()
