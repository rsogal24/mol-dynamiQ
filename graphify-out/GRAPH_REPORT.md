# Graph Report - dyn-rl  (2026-12-09)

## Corpus Check
- 19 files · ~407,377 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: .ipynb 5, (none) 2)

## Summary
- 166 nodes · 335 edges · 9 communities (7 shown, 2 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 7 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `9c65cee7`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- mol-dynamiQ
- test_landscape_plots.py
- numpy
- training.py
- env_3/dynamics.py
- env_5/dynamics.py
- env_2/dynamics.py
- LandscapePlotTest
- mol-dynamiq

## God Nodes (most connected - your core abstractions)
1. `mol-dynamiQ` - 15 edges
2. `train()` - 12 edges
3. `ReplayMemory` - 7 edges
4. `run_episode()` - 7 edges
5. `gen_traj()` - 6 edges
6. `build_observation_vector()` - 6 edges
7. `main()` - 6 edges
8. `8. Evaluation protocol for the research release` - 6 edges
9. `count_visits()` - 5 edges
10. `DQN` - 5 edges

## Surprising Connections (you probably didn't know these)
- `Run the DQN training demonstration` --references--> `train()`  [INFERRED]
  README.md → src/model/training.py
- `run_episode()` --calls--> `count_visits()`  [EXTRACTED]
  src/model/training.py → src/environments/landscapes_2d/env_1/dynamics.py
- `run_episode()` --calls--> `gen_traj()`  [EXTRACTED]
  src/model/training.py → src/environments/landscapes_2d/env_1/dynamics.py
- `main()` --calls--> `train()`  [EXTRACTED]
  src/model/long_run.py → src/model/training.py
- `gen_traj()` --calls--> `double_well_gradient()`  [EXTRACTED]
  src/environments/landscapes_2d/env_1/dynamics.py → src/environments/landscapes_2d/env_1/landscapes.py

## Import Cycles
- None detected.

## Communities (9 total, 2 thin omitted)

### Community 0 - "mol-dynamiQ"
Cohesion: 0.06
Nodes (34): 10. Repository layout, 11. Roadmap and release criteria, 12. Scope and limitations, 13. Research context, 1. Research question and goals, 2. Current implementation and planned deliverables, 3.1 Energy landscape, 3.2 Dynamics and boundaries (+26 more)

### Community 1 - "test_landscape_plots.py"
Cohesion: 0.09
Nodes (5): run_comparison(), main(), summarize(), cheap_episode(), TrainingMilestonesTest

### Community 2 - "numpy"
Cohesion: 0.19
Nodes (20): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check(), double_well_energy() (+12 more)

### Community 3 - "training.py"
Cohesion: 0.15
Nodes (9): build_observation_vector(), create_device(), DQN, ReplayMemory, evaluate_policy(), generate_dqn_pos(), optimize_model(), run_episode() (+1 more)

### Community 4 - "env_3/dynamics.py"
Cohesion: 0.23
Nodes (10): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check(), asymmetric_double_well() (+2 more)

### Community 5 - "env_5/dynamics.py"
Cohesion: 0.24
Nodes (10): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check(), plot_quadruple_well() (+2 more)

### Community 6 - "env_2/dynamics.py"
Cohesion: 0.24
Nodes (10): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check(), double_well_high_energy_barrier() (+2 more)

## Knowledge Gaps
- **1 isolated node(s):** `mol-dynamiq`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 59 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `train()` connect `training.py` to `mol-dynamiQ`, `test_landscape_plots.py`?**
  _High betweenness centrality (0.351) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `train()` (e.g. with `Run the DQN training demonstration` and `.push()`) actually correct?**
  _`train()` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `mol-dynamiq` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `mol-dynamiQ` be split into smaller, more focused modules?**
  _Cohesion score 0.05714285714285714 - nodes in this community are weakly interconnected._
- **Why does `Run the DQN training demonstration` connect `mol-dynamiQ` to `training.py`?**
  _High betweenness centrality (0.327) - this node is a cross-community bridge._
- **Should `test_landscape_plots.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08712121212121213 - nodes in this community are weakly interconnected._