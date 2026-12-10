# Graph Report - dyn-rl  (2026-12-09)

## Corpus Check
- 88 files · ~1,760,009 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 137 file(s) not represented in the graph (top: .csv 87, .npz 40, .ipynb 6)

## Summary
- 286 nodes · 728 edges · 13 communities (8 shown, 5 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 37 edges (avg confidence: 0.87)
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
- Landscape
- test_landscape_samples.py
- json
- mol-dynamiq
- DQN
- HoldoutTest
- ReplicationTest
- Test-split heuristic comparison

## God Nodes (most connected - your core abstractions)
1. `Landscape` - 19 edges
2. `train()` - 17 edges
3. `mol-dynamiQ` - 15 edges
4. `load_split()` - 14 edges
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
- `Using the samples` --references--> `train()`  [INFERRED]
  src/environments/landscapes_2d/datasets/README.md → src/model/training.py
- `Using the samples` --references--> `load_split()`  [INFERRED]
  src/environments/landscapes_2d/datasets/README.md → src/environments/landscapes_2d/samples.py
- `Using the samples` --references--> `load_holdout()`  [INFERRED]
  src/environments/landscapes_2d/datasets/README.md → src/environments/landscapes_2d/samples.py

## Import Cycles
- None detected.

## Communities (13 total, 5 thin omitted)

### Community 0 - "mol-dynamiQ"
Cohesion: 0.05
Nodes (42): 10. Repository layout, 11. Roadmap and release criteria, 12. Scope and limitations, 13. Research context, 1. Research question and goals, 2. Current implementation and planned deliverables, 3.1 Energy landscape, 3.2 Dynamics and boundaries (+34 more)

### Community 2 - "numpy"
Cohesion: 0.07
Nodes (50): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check(), double_well_energy() (+42 more)

### Community 3 - "training.py"
Cohesion: 0.13
Nodes (12): build_observation_vector(), create_device(), main(), summarize(), ReplayMemory, generate_dqn_pos(), landscape_schedule(), optimize_model() (+4 more)

### Community 4 - "evaluate_landscapes.py"
Cohesion: 0.21
Nodes (16): latest_selected_checkpoint(), main(), evaluate_landscape(), latest_checkpoint(), load_model(), run_evaluation(), write_json(), evaluate_test() (+8 more)

### Community 5 - "Landscape"
Cohesion: 0.15
Nodes (6): plot_curved_channel(), generate(), main(), normalized_parameters(), sample_family(), Landscape

### Community 6 - "test_landscape_samples.py"
Cohesion: 0.20
Nodes (3): run_campaign(), select_position(), SampleTest

### Community 7 - "json"
Cohesion: 0.13
Nodes (11): align(), main(), read(), Using the samples, evaluate_instance(), run_benchmark(), write_csv(), load_holdout() (+3 more)

### Community 9 - "DQN"
Cohesion: 0.16
Nodes (4): DQN, LandscapeEvaluationTest, MixedLandscapesTest, rollout()

## Knowledge Gaps
- **1 isolated node(s):** `mol-dynamiq`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 94 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **5 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `train()` connect `training.py` to `mol-dynamiQ`, `evaluate_landscapes.py`, `Landscape`, `json`, `DQN`?**
  _High betweenness centrality (0.240) - this node is a cross-community bridge._
- **What connects `mol-dynamiq` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `mol-dynamiQ` be split into smaller, more focused modules?**
  _Cohesion score 0.045454545454545456 - nodes in this community are weakly interconnected._
- **Why does `Run the DQN training demonstration` connect `mol-dynamiQ` to `training.py`?**
  _High betweenness centrality (0.200) - this node is a cross-community bridge._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.07122736418511066 - nodes in this community are weakly interconnected._
- **Should `training.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12698412698412698 - nodes in this community are weakly interconnected._
- **Should `json` be split into smaller, more focused modules?**
  _Cohesion score 0.12878787878787878 - nodes in this community are weakly interconnected._