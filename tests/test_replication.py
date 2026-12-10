import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from model.old_artifacts import replicate_mixed as replication
from environments.landscapes_2d.env_6_holdout import benchmark


class ReplicationTest(unittest.TestCase):
    def test_gpu_guard(self):
        with patch.object(replication.torch.backends.mps, 'is_available', return_value=False), \
                patch.object(replication, 'train_mixed') as train, self.assertRaises(SystemExit):
            replication.main()
        train.assert_not_called()

    def test_runs_both_parents_then_their_exact_selected_checkpoints(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parents = {seed:root/f'parent_{seed}.pt' for seed in (42,20042)}
            for path in parents.values():path.write_bytes(b'parent')
            reference, held_reference = root/'reference', root/'held_reference'
            for path in (reference,held_reference):
                path.mkdir();(path/'test_summary.json').write_text('{"mean_final_cells": 30}')
            trained,held = [],[]
            for seed in parents:
                for name,collection in [('trained',trained),('holdout',held)]:
                    path=root/f'{name}_{seed}';path.mkdir()
                    (path/'test_summary.json').write_text('{"mean_final_cells": 28}')
                    collection.append(path)
            with patch.object(replication, 'PROJECT', root), \
                    patch.object(replication, 'PARENTS', parents), \
                    patch.object(replication, 'REFERENCE', reference), \
                    patch.object(replication, 'REFERENCE_HOLDOUT', held_reference), \
                    patch.object(replication.torch.backends.mps, 'is_available', return_value=True), \
                    patch.object(replication, 'check_protocol', return_value={}), \
                    patch.object(replication, 'train_mixed', side_effect=trained) as train, \
                    patch.object(replication, 'evaluate_holdout', side_effect=held) as evaluate:
                directory=replication.main()
            self.assertEqual([c.kwargs['seed'] for c in train.call_args_list], [42,20042])
            self.assertEqual([c.kwargs['checkpoint'] for c in train.call_args_list], list(parents.values()))
            self.assertEqual([c.kwargs['checkpoint'] for c in evaluate.call_args_list],
                             [p/'selected_checkpoint.pt' for p in trained])
            with (directory/'summary.csv').open() as handle:
                self.assertEqual({r['seed'] for r in csv.DictReader(handle)}, {'42','20042','40042'})
            self.assertEqual(json.loads((directory/'aggregate.json').read_text())['test']['n_models'], 3)
            self.assertTrue((directory/'COMPLETE').exists())

    def test_test_benchmark_does_not_load_holdout(self):
        # Stop before worker creation; the loader must select the requested split.
        with patch.object(benchmark, 'load_holdout', side_effect=AssertionError('holdout loaded')), \
                patch.object(benchmark, 'load_split', return_value=[]) as load, \
                self.assertRaisesRegex(ValueError, 'No holdout instances selected'):
            benchmark.run_benchmark(split='test')
        load.assert_called_once_with('test')


if __name__=='__main__':unittest.main()
