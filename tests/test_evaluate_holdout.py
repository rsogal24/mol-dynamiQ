import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from model.old_artifacts import evaluate_holdout as holdout


class HoldoutTest(unittest.TestCase):
    def test_latest_completed_selection_and_integrity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                holdout.latest_selected_checkpoint(root)
            complete = root/'seed42_complete'; complete.mkdir()
            checkpoint = complete/'selected_checkpoint.pt'; checkpoint.write_bytes(b'frozen weights')
            (complete/'COMPLETE').touch()
            (complete/'selection.json').write_text(json.dumps(dict(
                selected_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())))
            unfinished = root/'seed42_unfinished'; unfinished.mkdir()
            (unfinished/'selected_checkpoint.pt').write_bytes(b'not yet complete')
            self.assertEqual(holdout.latest_selected_checkpoint(root), checkpoint)
            checkpoint.write_bytes(b'changed weights')
            with self.assertRaises(ValueError):
                holdout.latest_selected_checkpoint(root)

    def test_no_cpu_fallback(self):
        with patch.object(holdout.torch.backends.mps, 'is_available', return_value=False), \
                patch.object(holdout, 'evaluate_test') as evaluate, self.assertRaises(SystemExit):
            holdout.main()
        evaluate.assert_not_called()

    def test_launcher_passes_frozen_holdout_to_existing_helper(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root/'selected.pt'; checkpoint.write_bytes(b'weights')
            with patch.object(holdout, 'PROJECT', root), \
                    patch.object(holdout.torch.backends.mps, 'is_available', return_value=True), \
                    patch.object(holdout, 'load_model', return_value=(None, dict(episode=1260, seed=40042))), \
                    patch.object(holdout, 'evaluate_test', return_value=dict(mean_final_cells=25)) as evaluate:
                directory = holdout.main(checkpoint)
            frozen, records, destination, device = evaluate.call_args.args
            self.assertEqual(frozen.read_bytes(), checkpoint.read_bytes())
            self.assertEqual(len(records), 20)
            self.assertTrue(all(r['family']=='curved_channel' for r in records))
            self.assertEqual(evaluate.call_args.kwargs['num_runs'], 20)
            self.assertEqual(str(device), 'mps')
            self.assertEqual(destination, directory)
            self.assertTrue((directory/'COMPLETE').exists())


if __name__ == '__main__':
    unittest.main()
