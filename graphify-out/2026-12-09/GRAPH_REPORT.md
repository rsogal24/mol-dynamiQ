# Graph Report - dyn-rl  (2026-12-09)

## Corpus Check
- 63 files · ~1,759,090 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 79 file(s) not represented in the graph (top: .csv 50, .npz 20, .ipynb 6)

## Summary
- 278 nodes · 700 edges · 9 communities (8 shown, 1 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 35 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `2715ab30`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- mol-dynamiQ
- test_landscape_plots.py
- numpy
- training.py
- evaluate_landscapes.py
- json
- test_landscape_samples.py
- env_1/dynamics.py
- mol-dynamiq

## God Nodes (most connected - your core abstractions)
1. `Landscape` - 19 edges
2. `train()` - 17 edges
3. `mol-dynamiQ` - 15 edges
4. `load_split()` - 12 edges
5. `main()` - 12 edges
6. `main()` - 12 edges
7. `DQN` - 12 edges
8. `load_model()` - 11 edges
9. `write_json()` - 11 edges
10. `evaluate_test()` - 11 edges

## Surprising Connections (you probably didn't know these)
- `Run the DQN training demonstration` --references--> `train()`  [INFERRED]
  README.md → src/model/training.py
- `SampleTest` --uses--> `Landscape`  [INFERRED]
  tests/test_landscape_samples.py → src/environments/landscapes_2d/samples.py
- `LandscapeEvaluationTest` --uses--> `DQN`  [INFERRED]
  tests/test_evaluate_landscapes.py → src/model/model.py
- `Using the samples` --references--> `train()`  [INFERRED]
  src/environments/landscapes_2d/datasets/README.md → src/model/training.py
- `Using the samples` --references--> `load_split()`  [INFERRED]
  src/environments/landscapes_2d/datasets/README.md → src/environments/landscapes_2d/samples.py

## Import Cycles
- None detected.

## Communities (9 total, 1 thin omitted)

### Community 0 - "mol-dynamiQ"
Cohesion: 0.05
Nodes (42): 10. Repository layout, 11. Roadmap and release criteria, 12. Scope and limitations, 13. Research context, 1. Research question and goals, 2. Current implementation and planned deliverables, 3.1 Energy landscape, 3.2 Dynamics and boundaries (+34 more)

### Community 1 - "test_landscape_plots.py"
Cohesion: 0.07
Nodes (4): HoldoutTest, LandscapeEvaluationTest, LandscapePlotTest, ReplicationTest

### Community 2 - "numpy"
Cohesion: 0.10
Nodes (40): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check(), double_well_high_energy_barrier() (+32 more)

### Community 3 - "training.py"
Cohesion: 0.09
Nodes (16): build_observation_vector(), create_device(), main(), summarize(), DQN, ReplayMemory, generate_dqn_pos(), landscape_schedule() (+8 more)

### Community 4 - "evaluate_landscapes.py"
Cohesion: 0.17
Nodes (16): latest_selected_checkpoint(), main(), evaluate_landscape(), latest_checkpoint(), load_model(), run_evaluation(), write_json(), evaluate_test() (+8 more)

### Community 5 - "json"
Cohesion: 0.11
Nodes (13): Using the samples, evaluate_instance(), run_benchmark(), write_csv(), plot_curved_channel(), generate(), main(), normalized_parameters() (+5 more)

### Community 6 - "test_landscape_samples.py"
Cohesion: 0.20
Nodes (3): run_campaign(), select_position(), SampleTest

### Community 7 - "env_1/dynamics.py"
Cohesion: 0.19
Nodes (10): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check(), double_well_energy() (+2 more)

## Knowledge Gaps
- **1 isolated node(s):** `mol-dynamiq`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 93 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **1 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `train()` connect `training.py` to `mol-dynamiQ`, `evaluate_landscapes.py`, `json`?**
  _High betweenness centrality (0.250) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `Landscape` (e.g. with `SampleTest` and `.test_all_gradients_grids_and_stable_trajectories()`) actually correct?**
  _`Landscape` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `mol-dynamiq` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `mol-dynamiQ` be split into smaller, more focused modules?**
  _Cohesion score 0.045454545454545456 - nodes in this community are weakly interconnected._
- **Why does `Run the DQN training demonstration` connect `mol-dynamiQ` to `training.py`?**
  _High betweenness centrality (0.207) - this node is a cross-community bridge._
- **Should `test_landscape_plots.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06628787878787878 - nodes in this community are weakly interconnected._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.09696969696969697 - nodes in this community are weakly interconnected._