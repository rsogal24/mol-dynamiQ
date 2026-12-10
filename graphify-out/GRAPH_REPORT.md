# Graph Report - dyn-rl  (2026-12-10)

## Corpus Check
- 93 files · ~1,777,866 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 143 file(s) not represented in the graph (top: .csv 93, .npz 40, .ipynb 6)

## Summary
- 282 nodes · 724 edges · 17 communities (12 shown, 5 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 36 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `64e7798a`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Frozen landscape dataset v1
- evaluate_landscapes.py
- matplotlib_pyplot
- training.py
- json
- benchmark.py
- mol-dynamiQ
- compare_dqn.py
- mol-dynamiq
- load_split
- numpy
- ReplicationTest
- Test-split heuristic comparison
- env_5/dynamics.py
- env_4/dynamics.py
- env_3/dynamics.py
- LandscapePlotTest

## God Nodes (most connected - your core abstractions)
1. `Landscape` - 19 edges
2. `train()` - 16 edges
3. `load_split()` - 14 edges
4. `main()` - 12 edges
5. `main()` - 12 edges
6. `DQN` - 12 edges
7. `mol-dynamiQ` - 12 edges
8. `load_model()` - 11 edges
9. `write_json()` - 11 edges
10. `evaluate_test()` - 11 edges

## Surprising Connections (you probably didn't know these)
- `Using the samples` --references--> `load_split()`  [INFERRED]
  src/environments/landscapes_2d/datasets/README.md → src/environments/landscapes_2d/samples.py
- `Using the samples` --references--> `load_holdout()`  [INFERRED]
  src/environments/landscapes_2d/datasets/README.md → src/environments/landscapes_2d/samples.py
- `Using the samples` --references--> `train()`  [INFERRED]
  src/environments/landscapes_2d/datasets/README.md → src/model/training.py
- `SampleTest` --uses--> `Landscape`  [INFERRED]
  tests/test_landscape_samples.py → src/environments/landscapes_2d/samples.py
- `LandscapeEvaluationTest` --uses--> `DQN`  [INFERRED]
  tests/test_evaluate_landscapes.py → src/model/model.py

## Import Cycles
- None detected.

## Communities (17 total, 5 thin omitted)

### Community 0 - "Frozen landscape dataset v1"
Cohesion: 0.12
Nodes (14): Audit and reproducibility, Design and interpretation, Primary comparisons, Sensitivity and diagnostics, Smallest useful 3D next step, Three-model 2D evaluation: significance analysis, env_6 benchmark, Fixed-protocol replication (+6 more)

### Community 2 - "matplotlib_pyplot"
Cohesion: 0.20
Nodes (10): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check(), double_well_energy() (+2 more)

### Community 3 - "training.py"
Cohesion: 0.19
Nodes (11): build_observation_vector(), create_device(), main(), summarize(), ReplayMemory, evaluate_policy(), generate_dqn_pos(), landscape_schedule() (+3 more)

### Community 4 - "json"
Cohesion: 0.27
Nodes (14): latest_selected_checkpoint(), main(), evaluate_landscape(), load_model(), run_evaluation(), write_json(), evaluate_test(), instance_summary() (+6 more)

### Community 5 - "benchmark.py"
Cohesion: 0.09
Nodes (13): evaluate_instance(), run_benchmark(), write_csv(), plot_curved_channel(), generate(), main(), normalized_parameters(), sample_family() (+5 more)

### Community 6 - "mol-dynamiQ"
Cohesion: 0.08
Nodes (24): Archive and coverage, Computational costs and execution, Dynamics, archive, and information available to policies, Effect sizes and uncertainty, Experimental design and landscape distributions, Failure handling and provenance, Five conventional baselines, Installation and reproducibility (+16 more)

### Community 7 - "compare_dqn.py"
Cohesion: 0.24
Nodes (5): align(), main(), read(), cheap_episode(), TrainingMilestonesTest

### Community 9 - "load_split"
Cohesion: 0.15
Nodes (7): load_split(), latest_checkpoint(), DQN, LandscapeEvaluationTest, cheap_episode(), MixedLandscapesTest, rollout()

### Community 10 - "numpy"
Cohesion: 0.33
Nodes (10): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check(), double_well_high_energy_barrier() (+2 more)

### Community 13 - "env_5/dynamics.py"
Cohesion: 0.24
Nodes (10): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check(), plot_quadruple_well() (+2 more)

### Community 14 - "env_4/dynamics.py"
Cohesion: 0.24
Nodes (10): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check(), plot_quadruple_well() (+2 more)

### Community 15 - "env_3/dynamics.py"
Cohesion: 0.24
Nodes (10): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check(), asymmetric_double_well() (+2 more)

## Knowledge Gaps
- **1 isolated node(s):** `mol-dynamiq`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 91 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **5 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Using the samples` connect `Frozen landscape dataset v1` to `load_split`, `training.py`, `benchmark.py`?**
  _High betweenness centrality (0.241) - this node is a cross-community bridge._
- **What connects `mol-dynamiq` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Frozen landscape dataset v1` be split into smaller, more focused modules?**
  _Cohesion score 0.125 - nodes in this community are weakly interconnected._
- **Why does `mol-dynamiQ` connect `mol-dynamiQ` to `Frozen landscape dataset v1`?**
  _High betweenness centrality (0.154) - this node is a cross-community bridge._
- **Should `evaluate_landscapes.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09059233449477352 - nodes in this community are weakly interconnected._
- **Should `benchmark.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09230769230769231 - nodes in this community are weakly interconnected._
- **Should `mol-dynamiQ` be split into smaller, more focused modules?**
  _Cohesion score 0.08333333333333333 - nodes in this community are weakly interconnected._