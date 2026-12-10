# Test-split heuristic comparison

One frozen seed-40042 DQN; 20 ordinary test landscapes, 20 matched seeds each, 100,000 steps per campaign. Equal landscape weighting. This is descriptive; no significance tests are claimed here. Family rows in dqn_comparison.csv contain five landscapes each.

| Baseline | Baseline mean | DQN mean | DQN gain | Landscape wins/ties/losses |
|---|---:|---:|---:|---|
| continuous | 18.750 | 29.448 | +10.698 | 20/0/0 |
| random_restart | 24.670 | 29.448 | +4.777 | 20/0/0 |
| least_visited | 25.965 | 29.448 | +3.482 | 20/0/0 |
| inverse_count | 26.565 | 29.448 | +2.883 | 20/0/0 |
| frontier | 27.090 | 29.448 | +2.358 | 17/0/3 |

## Family breakdown

Each family contains five test landscapes. Strongest means the highest observed heuristic mean; this is descriptive, not a selection rule for training.

| Family | DQN | Strongest heuristic | Heuristic mean | DQN gain |
|---|---:|---|---:|---:|
| asymmetric_double_well | 25.800 | frontier | 24.700 | +1.100 |
| double_well | 24.880 | frontier | 23.540 | +1.340 |
| four_well | 32.470 | inverse_count | 29.540 | +2.930 |
| unequal_barrier_four_well | 34.640 | frontier | 30.610 | +4.030 |

The additional training seeds are pending MPS execution. Do not tune the fixed replication protocol from this comparison.
