# Archived fixed-grid DQN

This folder preserves the 257-input, 64-action DQN and the training/evaluation workflow used for the reported 2D results. Existing run directories and checkpoints remain in place.

`original_sources.zip` contains exact pre-migration model source bytes. Readable modules here have package imports and repository-root calculations adjusted for relocation. The holdout launcher follows the existing `env_6_holdout` folder rename. `migration.json` records original and relocated hashes. The replication guard resolves model hashes through this manifest and continues to reject changed environment sources; source drift must be reviewed before claiming an exact historical rerun.

Run archived modules through their new package paths:

```sh
python -m model.old_artifacts.long_run --seeds 42 20042 40042
python -m model.old_artifacts.mixed_landscapes --checkpoint /path/to/fixed_grid/checkpoint.pt
python -m model.old_artifacts.evaluate_holdout --checkpoint /path/to/selected_checkpoint.pt
python -m model.old_artifacts.evaluate_landscapes --checkpoint /path/to/fixed_grid/checkpoint.pt --workers 4
```

These commands require the same local checkpoints and hardware as before. Candidate checkpoints are rejected by the archived evaluation loader. Active `model.model` and `model.training` now implement the candidate architecture and start from fresh weights by default. The old weights do not initialize the candidate encoder.
