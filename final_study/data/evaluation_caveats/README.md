# Evaluation caveats: where each number comes from

This folder backs Section V-F ("Evaluation Caveats") of `final_study/report/final_report.tex`.
It holds the scripts and their text outputs. The episode files themselves stay on the cluster.

## The runs

These runs are **not** among the report's 2,843 benchmark episodes.

| | |
|---|---|
| Code | `main` at `679cc28`, plus `stall-main.patch` (stall detection and escape) and `guard-main.patch` (first keep-out filter) |
| Predictor | 300M, `PAPER=1`, A100 |
| Planner | preset `cem32`: upstream `cem()`, one batch of 32 samples, top 4 kept, 15 iterations on the first step and 10 on each later step, search radius 0.30 m; 5,920 rollouts per 18-step episode |
| Setups | `setups/obstacle.txt` on `main` (50 setups, 10 kitchens). The report's Table V uses seeds 0 to 19, which are in this list |
| Main run folder | `/scratch/ym3637/outputs_main/obstacle_paper/` (`cem32_300m_*`, `cem32_stall_300m_*`, `ray_gn_300m_*`) |
| Earlier runs | `/scratch/ym3637/outputs/obstacle_paper/` (20 midterm seeds 375 to 991, kitchen 0; branch `feature/sid_branch` at `39466e8` with local patches) |

## Definitions

- **Inside the margin**: the step began with an arm joint within 0.15 rad of its limit
  (`min_j min(q_j - lower_j, upper_j - q_j) < 0.15`, from the joint angles logged in each episode file).
  0.15 rad is the wrapper's `_REACH_JOINT_LIMIT_MARGIN_RAD` (`robot_env.py` in the RoboJEPA release).
- **Stalled**: a commanded translation of at least 2 cm changed the distance to the goal by at most 1 mm.
- **Froze**: at least one step of the episode began inside the margin.
- **Flagged**: the planner's own stall signal, from encoder features only: command of at least 2 cm and
  (observed feature change) / (predicted feature change) below 0.2.

## Claim by claim

| Claim in Section V-F | Value | Output file | Where in the file |
|---|---|---|---|
| The arm cannot leave the guard's state (Reach) | 200 of 200 sub-steps zeroed; 0 of 12 probes moved the arm | not here | Study E008, branch `ashesh`: `studies/ashesh/episodes/E008-frozen-arm` |
| Setups that lost steps to the guard | 26 of 50 | `outputs/zone_geometry_cem32.txt` | rows with "Steps begun inside the margin" above 0; also the line "setups that froze (26)" |
| ... among the 20 setups of Table V | 9 of 20 | `outputs/zone_geometry_cem32.txt` | seeds 0 to 19 with a count above 0: 2, 6, 7, 8, 9, 16, 17, 18, 19 |
| Freezes that lasted to the end of the episode | 48 of 48 | `outputs/frozen_setups.txt` | every "seed (frozen steps/steps, first at step)" entry has frozen steps = 18 - first step: 25 (`cem32_300m`), 21 (`cem32_stall_300m`), 2 (`ray_gn_300m`) |
| Stalled steps that began inside the margin | 245 of 269 | `outputs/joint_check.txt` | row `cem32_300m`, columns 2 and 3 |
| Moving steps that began inside the margin | 6 of 625 | `outputs/joint_check.txt` | row `cem32_300m`, columns 4 and 5 |
| Final reward, froze / never froze | 0.342 / 0.733 | `outputs/zone_geometry_cem32.txt` | "mean final" in the two summary lines |
| Two runs of this configuration, mean final reward | 0.530 and 0.452 | `outputs/two_runs.txt` | second line |
| ... setups differing by more than 0.3 | 9 of 50 | `outputs/two_runs.txt` | third line |
| Stalled steps flagged from features | 179 of 194 | `outputs/run_diagnostics.txt` | third table, row `cem32_stall_300m`, column "Caught" |
| Moving steps flagged (false alarms) | 0 of 448 | `outputs/run_diagnostics.txt` | same row, column "False alarms" |
| Sidesteps not carried out | 81 of 82 | `outputs/side_check.txt` | first line |
| Keep-out filter only delayed the freezes | onset at steps 9, 11, 4 instead of 3, 8, 3 (seeds 22, 27, 37); final reward +0.028 (95% -0.080 to +0.140), 8 setups | `outputs/pair_check_guard_v1.txt` | columns "Steps begun inside the margin A (first)" and "same, B"; the line starting "final:" |
| Scale, Smooth+Patch, 300M and 1B | Reach 0.882, 0.820; ObjectReach 0.814, 0.740; ObstacleReach 0.670, 0.605; ObjectPush 0.083, 0.111 | not here | means of `final_reward` by task and predictor in the team file `smoothed_gn_patch_300m_1b.csv` |
| Scale, Smooth+Patch, 4B | 0.815, 0.765, 0.679, 0.185 | not here | the team's 80/40/50/40 summary table; no per-setup file was available |
| ObjectPush median at 300M | 0.000 | not here | median of `final_reward` in `smoothed_gn_patch_300m_1b.csv`, task ObjectPush, predictor 300M |
| Opposite trend at n = 20 | 0.759, 0.779, 0.803, 0.827 | the report | Table IV, row Smooth+Patch |

"The other run" in the two-run comparison is the row `CEM, 32 samples` / `ObstacleReach` of the team file
`main_table_300m_1202.csv` (same preset, confirmed by the team; run on a different date).

## Regenerating the outputs

No GPU. Run from a checkout that has `planners/run_diagnostics.py` (`main` with `stall-main.patch`), with the
`robo_jepa` conda environment active.

```bash
R=<this folder>
M=/scratch/ym3637/outputs_main/obstacle_paper
O=/scratch/ym3637/outputs/obstacle_paper
python planners/run_diagnostics.py $M           > $R/outputs/run_diagnostics.txt
python $R/scripts/frozen_setups.py $M           > $R/outputs/frozen_setups.txt
python $R/scripts/joint_check.py $M             > $R/outputs/joint_check.txt
python $R/scripts/zone_geometry.py $M cem32_300m > $R/outputs/zone_geometry_cem32.txt
python $R/scripts/side_check.py $M              > $R/outputs/side_check.txt
python $R/scripts/two_runs.py $M <path to main_table_300m_1202.csv> > $R/outputs/two_runs.txt
python $R/scripts/pair_check.py <folder holding cem32_300m_* and the first cem32_guard_300m_* runs> cem32_300m cem32_guard_300m > $R/outputs/pair_check_guard_v1.txt
python $R/scripts/within_setup.py $O cem32 cem32rerun cem32draw2 cem32d2log cem32_stalllog_d0 cem32_stalllog_d1 > $R/outputs/within_setup.txt
```

## Known limits

- The counts were taken when the run folder held 49 to 50 `cem32_300m`, 37 to 38 `cem32_stall_300m` and
  8 `ray_gn_300m` episodes. If episodes were added since, regenerated outputs can differ from the report.
- Freeze rates were not measured for the planners of the report's Table V.
- The keep-out filter result is for its first version (3 cm buffer). The second version (5 cm buffer and a
  push back out, `guard2-main.patch`) passes a closed-loop test on a simulated arm and was not run on the task.
- `outputs/within_setup.txt` is supporting material that the report does not quote: within 4 setups that froze
  in some runs only, freezing changed the final reward by -0.16 (95% -0.45 to +0.12).
- The two team files named above are not in this repository.
