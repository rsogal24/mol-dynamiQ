# Graph Report - dyn-rl  (2026-12-10)

## Corpus Check
- 105 files · ~1,789,149 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 152 file(s) not represented in the graph (top: .csv 99, .npz 41, .ipynb 6)

## Summary
- 349 nodes · 888 edges · 13 communities (9 shown, 4 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 42 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `0cdaef6e`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Frozen landscape dataset v1
- test_landscape_plots.py
- old_artifacts/training.py
- model/training.py
- pathlib
- mol-dynamiQ
- json
- mol-dynamiq
- DQN
- numpy
- HoldoutTest
- Test-split heuristic comparison

## God Nodes (most connected - your core abstractions)
1. `Landscape` - 22 edges
2. `load_split()` - 14 edges
3. `load_model()` - 13 edges
4. `train()` - 13 edges
5. `mol-dynamiQ` - 13 edges
6. `main()` - 12 edges
7. `main()` - 12 edges
8. `DQN` - 12 edges
9. `write_json()` - 11 edges
10. `evaluate_test()` - 11 edges

## Surprising Connections (you probably didn't know these)
- `Using the samples` --references--> `load_split()`  [INFERRED]
  src/environments/landscapes_2d/datasets/README.md → src/environments/landscapes_2d/samples.py
- `Using the samples` --references--> `load_holdout()`  [INFERRED]
  src/environments/landscapes_2d/datasets/README.md → src/environments/landscapes_2d/samples.py
- `SampleTest` --uses--> `Landscape`  [INFERRED]
  tests/test_landscape_samples.py → src/environments/landscapes_2d/samples.py
- `CandidateModelTest` --uses--> `CandidateDQN`  [INFERRED]
  tests/test_candidate_model.py → src/model/model.py
- `CandidateTrainingTest` --uses--> `CandidateDQN`  [INFERRED]
  tests/test_candidate_training.py → src/model/model.py

## Import Cycles
- None detected.

## Communities (13 total, 4 thin omitted)

### Community 0 - "Frozen landscape dataset v1"
Cohesion: 0.12
Nodes (14): Audit and reproducibility, Design and interpretation, Primary comparisons, Sensitivity and diagnostics, Smallest useful 3D next step, Three-model 2D evaluation: significance analysis, env_6 benchmark, Fixed-protocol replication (+6 more)

### Community 1 - "test_landscape_plots.py"
Cohesion: 0.07
Nodes (3): LandscapePlotTest, ReplicationTest, cheap_episode()

### Community 2 - "old_artifacts/training.py"
Cohesion: 0.17
Nodes (10): build_observation_vector(), create_device(), main(), summarize(), ReplayMemory, generate_dqn_pos(), landscape_schedule(), optimize_model() (+2 more)

### Community 3 - "model/training.py"
Cohesion: 0.07
Nodes (18): create_device(), Candidate_Encoder, candidate_feature_creation(), CandidateDQN, ReplayMemory, build_candidate_state(), evaluate_policy(), generate_dqn_pos() (+10 more)

### Community 5 - "pathlib"
Cohesion: 0.07
Nodes (19): align(), main(), read(), Using the samples, evaluate_instance(), run_benchmark(), write_csv(), plot_curved_channel() (+11 more)

### Community 6 - "mol-dynamiQ"
Cohesion: 0.08
Nodes (25): Archive and coverage, Candidate model: current development, Computational costs and execution, Dynamics, archive, and information available to policies, Effect sizes and uncertainty, Experimental design and landscape distributions, Failure handling and provenance, Five conventional baselines (+17 more)

### Community 7 - "json"
Cohesion: 0.13
Nodes (23): campaign(), main(), plot_comparison(), read_rows(), saved_dqns(), write_rows(), run_comparison(), latest_selected_checkpoint() (+15 more)

### Community 9 - "DQN"
Cohesion: 0.16
Nodes (5): DQN, LandscapeEvaluationTest, cheap_episode(), MixedLandscapesTest, rollout()

### Community 10 - "numpy"
Cohesion: 0.07
Nodes (50): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check(), double_well_energy() (+42 more)

## Knowledge Gaps
- **1 isolated node(s):** `mol-dynamiq`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 118 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Using the samples` connect `pathlib` to `Frozen landscape dataset v1`?**
  _High betweenness centrality (0.213) - this node is a cross-community bridge._
- **What connects `mol-dynamiq` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Frozen landscape dataset v1` be split into smaller, more focused modules?**
  _Cohesion score 0.11764705882352941 - nodes in this community are weakly interconnected._
- **Why does `Frozen landscape dataset v1` connect `Frozen landscape dataset v1` to `pathlib`?**
  _High betweenness centrality (0.213) - this node is a cross-community bridge._
- **Should `test_landscape_plots.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06906906906906907 - nodes in this community are weakly interconnected._
- **Why does `load_split()` connect `pathlib` to `DQN`, `json`?**
  _High betweenness centrality (0.134) - this node is a cross-community bridge._
- **Should `model/training.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07215541165587419 - nodes in this community are weakly interconnected._