# EffAI Hardware Efficiency, Telemetry & Energy Report

## 1. Cross-Hardware Wave 0 Saturation & OOM Wall

| Profile | GPU | Prec | Size | Mode | B_max | B_oom | B* | step@B1 (ms) | step@B8 (ms) | step@B16 (ms) | step@B* (ms) | Sp@B1 | Sp@B8 | Sp@B* | VRAM@B8 (MB) | VRAM@B* (MB) | H1 ms/roll@B* | CEM-Off (s) | Ray-GN (s) | CEM/RayGN VRAM |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rtx8000_fp16` | Quadro RTX 8000 | `fp16` | `22m` | `eager` | 256 | 512 | 16 | 37.32 | 47.46 | 68.16 | 68.16 | --- | --- | --- | 1,618 | 2,338 | 13.695 | 628.60 | 6.22 | 16.54x |
| `rtx8000_fp16` | Quadro RTX 8000 | `fp16` | `22m` | `compiled` | 256 | 512 | 8 | 10.82 | 19.41 | 64.07 | 19.41 | 3.45x | 2.44x | 1.76x | 1,689 | 1,689 | 6.072 | 342.00 | 2.64 | 1.13x |
| `rtx8000_fp16` | Quadro RTX 8000 | `fp16` | `50m` | `eager` | 256 | 512 | 16 | 53.10 | 72.73 | 107.68 | 107.68 | --- | --- | --- | 2,258 | 3,408 | 16.993 | 887.01 | 9.27 | 19.71x |
| `rtx8000_fp16` | Quadro RTX 8000 | `fp16` | `50m` | `compiled` | 256 | 512 | 16 | 9.87 | 30.52 | 55.94 | 55.94 | 5.38x | 2.38x | 1.93x | 2,347 | 3,579 | 10.470 | 577.64 | 4.00 | 1.16x |
| `rtx8000_fp16` | Quadro RTX 8000 | `fp16` | `100m` | `eager` | 128 | 256 | 128 | 74.50 | 109.53 | 194.83 | 1298.17 | --- | --- | --- | 3,221 | 31,247 | 23.205 | 1306.91 | 13.62 | 11.35x |
| `rtx8000_fp16` | Quadro RTX 8000 | `fp16` | `100m` | `compiled` | 128 | 256 | 16 | 12.76 | 47.76 | 90.26 | 90.26 | 5.84x | 2.29x | 1.80x | 3,326 | 5,281 | 13.665 | 769.62 | 5.60 | 1.86x |
| `rtx8000_fp16` | Quadro RTX 8000 | `fp16` | `300m` | `eager` | 64 | 128 | 64 | 125.07 | 220.04 | 380.01 | 1357.75 | --- | --- | --- | 6,518 | 34,788 | 48.114 | 2709.77 | 26.23 | 6.33x |
| `rtx8000_fp16` | Quadro RTX 8000 | `fp16` | `300m` | `compiled` | 64 | 128 | 16 | 23.49 | 109.82 | 209.33 | 209.33 | 5.33x | 2.00x | 1.62x | 6,659 | 10,786 | 32.996 | 1838.96 | 12.38 | 1.19x |
| `rtx8000_fp16` | Quadro RTX 8000 | `fp16` | `1b` | `eager` | 64 | 128 | 64 | 217.51 | 466.90 | 810.06 | 2956.97 | --- | --- | --- | 8,695 | 32,985 | 99.676 | 5613.77 | 51.97 | 4.22x |
| `rtx8000_fp16` | Quadro RTX 8000 | `fp16` | `1b` | `compiled` | 64 | 128 | 16 | 52.84 | 287.16 | 542.86 | 542.86 | 4.12x | 1.63x | 1.36x | 12,094 | 15,739 | 74.700 | 4207.09 | 29.46 | 1.52x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `22m` | `eager` | 256 | 512 | 256 | 54.90 | 61.17 | 69.20 | 614.33 | --- | --- | --- | 1,617 | 23,782 | 5.833 | 328.52 | 8.18 | 16.54x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `22m` | `compiled` | 256 | 512 | 256 | 25.87 | 33.28 | 50.54 | 573.74 | 2.12x | 1.84x | 1.07x | 1,608 | 23,495 | 5.549 | 312.49 | 4.34 | 16.43x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `50m` | `eager` | 256 | 512 | 256 | 78.56 | 84.54 | 102.23 | 792.02 | --- | --- | --- | 2,258 | 38,605 | 7.388 | 416.08 | 11.01 | 19.70x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `50m` | `compiled` | 256 | 512 | 256 | 35.73 | 42.89 | 60.89 | 733.47 | 2.20x | 1.97x | 1.08x | 2,224 | 37,648 | 7.029 | 395.85 | 5.64 | 19.47x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `100m` | `eager` | 128 | 256 | 128 | 119.40 | 114.88 | 135.58 | 574.97 | --- | --- | --- | 3,221 | 31,247 | 10.564 | 594.97 | 15.43 | 11.35x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `100m` | `compiled` | 128 | 256 | 128 | 46.02 | 56.68 | 74.95 | 495.49 | 2.60x | 2.03x | 1.16x | 3,165 | 30,432 | 9.390 | 528.87 | 7.28 | 11.22x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `300m` | `eager` | 64 | 128 | 64 | 180.93 | 190.27 | 231.89 | 560.80 | --- | --- | --- | 6,517 | 34,788 | 19.921 | 1121.94 | 24.81 | 6.33x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `300m` | `compiled` | 64 | 128 | 64 | 76.34 | 85.27 | 126.34 | 470.08 | 2.37x | 2.23x | 1.19x | 6,442 | 34,195 | 17.347 | 976.96 | 11.22 | 6.28x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `1b` | `eager` | 64 | 128 | 64 | 295.40 | 320.54 | 423.92 | 1106.41 | --- | --- | --- | 8,675 | 32,825 | 36.874 | 2076.76 | 41.35 | 4.20x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `1b` | `compiled` | 64 | 128 | 32 | 129.84 | 140.57 | 228.57 | 435.13 | 2.27x | 2.28x | 1.27x | 8,590 | 18,602 | 30.554 | 1720.78 | 18.04 | 2.40x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `2b` | `eager` | 32 | 64 | 32 | 295.22 | 376.55 | 535.31 | 874.60 | --- | --- | --- | 15,695 | 35,733 | 58.121 | 3273.39 | 46.41 | 2.55x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `2b` | `compiled` | 32 | 64 | 32 | 126.86 | 187.23 | 353.27 | 687.63 | 2.33x | 2.01x | 1.27x | 15,594 | 35,338 | 47.329 | 2665.57 | 23.18 | 2.54x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `4b` | `eager` | 16 | 32 | 16 | 384.92 | 549.17 | 847.09 | 847.09 | --- | --- | --- | 20,279 | 30,967 | 112.568 | 6339.84 | 63.33 | 1.75x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `4b` | `compiled` | 16 | 32 | 16 | 156.22 | 314.32 | 610.62 | 610.62 | 2.46x | 1.75x | 1.39x | 20,156 | 30,723 | 83.483 | 4701.74 | 32.94 | 1.75x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `8b` | `eager` | 8 | 16 | 8 | 517.59 | 849.99 | --- | 849.99 | --- | --- | --- | 35,423 | 35,423 | 220.731 | 12431.55 | 96.82 | 1.14x |
| `a100_fp16_o1` | NVIDIA A100-SXM4-40GB | `fp16` | `8b` | `compiled` | 8 | 16 | 8 | 217.01 | 548.66 | --- | 548.66 | 2.38x | 1.55x | 1.55x | 35,275 | 35,275 | 147.969 | 8333.63 | 56.40 | 1.14x |

## 3. Live GPU Power, Energy & Utilization Telemetry (`nvidia-smi`)

| Label | Files | GPUs | Duration (s) | Active (s) | Idle p10 (W) | Active Mean (W) | Active p95 (W) | Peak (W) | Total Energy (kJ) | Active Energy (kJ) | Mean SM (%) | p95 SM (%) | Mean Mem (%) | Peak VRAM (MiB / %) | Peak Temp (C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wave2_a100` | 222 | 1 | 1339113.0 | 796526.7 | 50.9 | 276.8 | 402.2 | 444.6 | 249824.77 | 220517.31 | 75.1 | 100.0 | 22.9 | 39,412 (96.2%) | 80.0 |
| `effai_ablation` | 7 | 1 | 59110.3 | 32672.8 | 52.2 | 131.8 | 355.5 | 393.0 | 5749.03 | 4306.39 | 36.9 | 87.0 | 12.1 | 30,644 (74.8%) | 62.0 |
| `wave0_4b` | 1 | 1 | 626.4 | 188.1 | 49.6 | 243.4 | 404.7 | 435.1 | 69.24 | 45.78 | 64.1 | 100.0 | 25.7 | 40,400 (98.6%) | 69.0 |
| `wave0_8b` | 1 | 1 | 713.4 | 185.1 | 43.2 | 222.0 | 403.4 | 412.8 | 65.79 | 41.09 | 58.2 | 100.0 | 21.9 | 35,014 (85.5%) | 68.0 |
| `wave1_4b` | 5 | 1 | 4753.0 | 2531.3 | 50.0 | 75.1 | 195.0 | 217.1 | 305.09 | 190.20 | 20.5 | 50.0 | 3.5 | 21,910 (53.5%) | 50.0 |
| `wave1_8b` | 1 | 1 | 1238.1 | 930.8 | 59.9 | 162.5 | 251.5 | 270.4 | 170.10 | 151.28 | 44.4 | 56.0 | 15.3 | 32,194 (78.6%) | 64.0 |

## 4. Closed-Loop EffAI Energy, VRAM & Pareto Efficiency

> **Attribution note:** `exact_window_trapezoid` integrates measured `nvidia-smi` power over exact per-call `[t_start, t_end]` windows from `plan_log.jsonl`; `active_power_x_plan_s` multiplies measured active-phase single-GPU wattage by exact logged `plan_s` when episode timestamps do not overlap telemetry logs.

| Task | Size | Planner | Final Reward | Plan (s) | Peak VRAM (GB) | Power (W) | Energy/ep (J) | mJ/rollout | Rew/J | Rew/s | Pareto (T/E/V) | Energy Method |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `objreach` | `300m` | `300m_cem128` | 0.285 | 53.17 | 18.38 | 276.9 | 14,719.7 | 22999.53 | 0.00002 | 0.0054 | `Y/-/-` | `active_power_x_plan_s` |
| `objreach` | `300m` | `300m_cem3_r010` | 0.609 | 303.79 | 18.38 | 276.9 | 84,103.9 | 5475.51 | 0.00001 | 0.0020 | `-/-/-` | `active_power_x_plan_s` |
| `objreach` | `300m` | `300m_cem3_r030` | 0.430 | 299.68 | 18.38 | 97.6 | 27,994.5 | 1822.56 | 0.00002 | 0.0014 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `300m` | `300m_gn_ls_backtrack` | 0.200 | 175.05 | 5.43 | 124.8 | 21,820.8 | 131252.96 | 0.00001 | 0.0011 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `300m` | `300m_gn_ls_seq` | 0.495 | 91.42 | 5.44 | 276.9 | 25,310.5 | 164193.73 | 0.00002 | 0.0054 | `-/-/Y` | `active_power_x_plan_s` |
| `objreach` | `300m` | `300m_gn_plain` | 0.432 | 96.90 | 5.49 | 128.7 | 16,522.2 | 51343.14 | 0.00003 | 0.0045 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `300m` | `300m_gn_smooth` | 0.530 | 113.18 | 18.44 | 129.1 | 15,216.5 | 8202.95 | 0.00003 | 0.0047 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `300m` | `300m_gn_smooth_patch` | 0.758 | 113.23 | 18.45 | 53.6 | 6,074.0 | 3274.39 | 0.00013 | 0.0067 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `300m` | `300m_gn_tr` | 0.202 | 171.08 | 5.43 | 276.9 | 47,362.9 | 291464.07 | 0.00000 | 0.0012 | `-/-/Y` | `active_power_x_plan_s` |
| `objreach` | `300m` | `300m_grid_oracle_patch_r010` | 0.630 | 70.64 | 18.65 | 128.9 | 9,860.5 | 5258.94 | 0.00006 | 0.0089 | `Y/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `300m` | `300m_grid_oracle_r010` | 0.617 | 70.96 | 18.64 | 129.2 | 9,735.1 | 5192.05 | 0.00006 | 0.0087 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `300m` | `300m_lbfgs32_r010` | 0.550 | 277.75 | 20.82 | 163.3 | 49,934.3 | 23969.98 | 0.00001 | 0.0020 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `300m` | `300m_lbfgs32_r030` | 0.226 | 282.46 | 20.82 | 116.8 | 30,009.7 | 14664.64 | 0.00001 | 0.0008 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `300m` | `300m_ray_gn_patch_r010` | 0.699 | 179.00 | 5.86 | 92.5 | 16,652.1 | 57729.55 | 0.00004 | 0.0039 | `-/-/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `300m` | `300m_ray_gn_r010` | 0.601 | 171.65 | 5.85 | 276.9 | 47,520.3 | 181375.30 | 0.00001 | 0.0035 | `-/-/Y` | `active_power_x_plan_s` |
| `objreach` | `300m` | `300m_ray_gn_r030` | 0.612 | 186.67 | 5.89 | 123.4 | 22,770.5 | 83058.68 | 0.00003 | 0.0033 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `1b` | `1b_cem128` | 0.429 | 61.72 | 18.61 | 72.7 | 4,948.5 | 7732.05 | 0.00009 | 0.0069 | `Y/Y/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `1b` | `1b_cem3_r010` | 0.794 | 502.36 | 18.61 | 153.9 | 76,833.7 | 5002.19 | 0.00001 | 0.0016 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `1b` | `1b_cem3_r030` | 0.704 | 508.35 | 18.61 | 148.1 | 74,694.5 | 4862.93 | 0.00001 | 0.0014 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `1b` | `1b_gn_ls_seq` | 0.532 | 100.00 | 7.75 | 141.4 | 13,592.1 | 94422.71 | 0.00004 | 0.0053 | `-/-/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `1b` | `1b_gn_smooth` | 0.822 | 142.55 | 18.67 | 155.0 | 21,978.5 | 11848.27 | 0.00004 | 0.0058 | `Y/Y/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `1b` | `1b_gn_smooth_patch` | 0.779 | 143.64 | 18.68 | 138.2 | 17,206.1 | 9275.54 | 0.00005 | 0.0054 | `-/Y/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `1b` | `1b_grid_oracle_patch_r010` | 0.633 | 95.69 | 18.88 | 276.9 | 26,492.8 | 14129.50 | 0.00002 | 0.0066 | `-/-/-` | `active_power_x_plan_s` |
| `objreach` | `1b` | `1b_grid_oracle_r010` | 0.705 | 96.48 | 18.88 | 276.9 | 26,710.6 | 14245.65 | 0.00003 | 0.0073 | `Y/-/-` | `active_power_x_plan_s` |
| `objreach` | `1b` | `1b_lbfgs32_r010` | 0.835 | 565.26 | 14.95 | 179.5 | 99,316.7 | 46376.33 | 0.00001 | 0.0015 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `1b` | `1b_lbfgs32_r030` | 0.131 | 553.77 | 14.95 | 178.6 | 94,487.8 | 44738.52 | 0.00000 | 0.0002 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `1b` | `1b_ray_gn_patch_r010` | 0.708 | 191.86 | 8.22 | 276.9 | 53,117.2 | 178395.17 | 0.00001 | 0.0037 | `-/-/-` | `active_power_x_plan_s` |
| `objreach` | `1b` | `1b_ray_gn_r010` | 0.816 | 190.27 | 8.16 | 276.9 | 52,676.4 | 194270.45 | 0.00002 | 0.0043 | `-/-/Y` | `active_power_x_plan_s` |
| `objreach` | `1b` | `1b_ray_gn_r030` | 0.649 | 95.02 | 8.37 | 145.2 | 13,212.2 | 47948.44 | 0.00005 | 0.0068 | `Y/Y/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `4b` | `4b_cem128` | 0.488 | 96.35 | 20.17 | 276.9 | 26,674.9 | 41679.57 | 0.00002 | 0.0051 | `Y/Y/-` | `active_power_x_plan_s` |
| `objreach` | `4b` | `4b_gn_smooth_patch` | 0.803 | 318.50 | 20.33 | 114.1 | 38,128.9 | 20554.66 | 0.00002 | 0.0025 | `-/Y/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `4b` | `4b_ray_gn_patch_r010` | 0.831 | 198.71 | 18.05 | 276.9 | 55,013.4 | 181203.69 | 0.00002 | 0.0042 | `Y/Y/Y` | `active_power_x_plan_s` |
| `objreach` | `8b` | `8b_cem128` | 0.376 | 148.58 | 26.59 | 276.9 | 41,133.1 | 64270.50 | 0.00001 | 0.0025 | `Y/Y/Y` | `active_power_x_plan_s` |
| `objreach` | `8b` | `8b_gn_smooth_patch` | 0.827 | 472.85 | 26.77 | 171.2 | 83,556.6 | 45044.00 | 0.00001 | 0.0018 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `objreach` | `8b` | `8b_ray_gn_patch_r010` | 0.801 | 239.29 | 26.66 | 276.9 | 66,246.7 | 223015.41 | 0.00001 | 0.0034 | `Y/Y/Y` | `active_power_x_plan_s` |
| `obstacle` | `300m` | `300m_cem128` | 0.461 | 261.25 | 10.58 | 84.5 | 21,522.0 | 9341.16 | 0.00002 | 0.0018 | `-/Y/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `300m` | `300m_cem128_v0` | 0.439 | 264.06 | 10.58 | 85.5 | 21,962.3 | 9532.26 | 0.00002 | 0.0017 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `300m` | `300m_cem_gn_v0` | 0.486 | 356.37 | 11.03 | 100.8 | 34,246.4 | 12450.96 | 0.00001 | 0.0014 | `-/Y/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `300m` | `300m_gn_smooth` | 0.660 | 813.03 | 11.01 | 148.3 | 119,043.2 | 17826.17 | 0.00001 | 0.0008 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `300m` | `300m_gn_smooth_patch` | 0.746 | 817.69 | 11.02 | 177.1 | 152,624.8 | 22854.87 | 0.00001 | 0.0009 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `300m` | `300m_ray_gn_h5` | 0.330 | 238.74 | 10.84 | 150.7 | 34,643.7 | 21570.08 | 0.00001 | 0.0014 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `300m` | `300m_ray_gn_patch_h5` | 0.596 | 226.45 | 10.48 | 276.9 | 62,692.0 | 39374.45 | 0.00001 | 0.0026 | `Y/Y/Y` | `active_power_x_plan_s` |
| `obstacle` | `1b` | `1b_cem128` | 0.393 | 460.37 | 8.64 | 150.4 | 68,410.1 | 29691.89 | 0.00001 | 0.0008 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `1b` | `1b_cem128_v0` | 0.448 | 459.37 | 8.64 | 143.2 | 64,955.1 | 28192.33 | 0.00001 | 0.0010 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `1b` | `1b_cem_gn_v0` | 0.376 | 673.48 | 8.99 | 276.9 | 186,450.9 | 67801.55 | 0.00000 | 0.0006 | `-/-/-` | `active_power_x_plan_s` |
| `obstacle` | `1b` | `1b_gn_smooth` | 0.664 | 1404.50 | 8.97 | 171.4 | 220,654.4 | 33041.98 | 0.00000 | 0.0005 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `1b` | `1b_gn_smooth_patch` | 0.622 | 1391.92 | 8.98 | 276.9 | 385,351.7 | 57704.65 | 0.00000 | 0.0004 | `Y/-/-` | `active_power_x_plan_s` |
| `obstacle` | `1b` | `1b_ray_gn_h5` | 0.424 | 461.77 | 8.89 | 151.2 | 69,252.4 | 43812.61 | 0.00001 | 0.0009 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `1b` | `1b_ray_gn_patch_h5` | 0.293 | 462.17 | 8.90 | 149.1 | 67,707.9 | 42317.45 | 0.00000 | 0.0006 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `4b` | `4b_cem128` | 0.607 | 1219.64 | 15.05 | 193.0 | 173,506.8 | 75306.77 | 0.00000 | 0.0005 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `4b` | `4b_cem128_v0` | 0.503 | 1173.18 | 15.05 | 201.4 | 214,565.3 | 93127.31 | 0.00000 | 0.0004 | `Y/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `4b` | `4b_ray_gn_patch_h5` | 0.407 | 959.63 | 15.27 | 200.9 | 188,464.5 | 119459.04 | 0.00000 | 0.0004 | `Y/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `8b` | `8b_cem128` | 0.444 | 2382.72 | 22.27 | 199.9 | 351,802.0 | 152691.83 | 0.00000 | 0.0002 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `8b` | `8b_cem128_v0` | 0.357 | 2394.36 | 22.27 | 209.5 | 432,717.2 | 187811.31 | 0.00000 | 0.0001 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `obstacle` | `8b` | `8b_ray_gn_patch_h5` | 0.262 | 2194.19 | 22.47 | 201.3 | 376,340.4 | 240456.04 | 0.00000 | 0.0001 | `Y/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `300m` | `300m_cem128` | 0.054 | 317.84 | 10.58 | 139.6 | 44,098.6 | 19140.03 | 0.00000 | 0.0002 | `Y/Y/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `300m` | `300m_cem128_v0` | 0.103 | 323.19 | 10.58 | 148.3 | 47,964.0 | 20817.71 | 0.00000 | 0.0003 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `300m` | `300m_cem_gn_v0` | 0.002 | 450.01 | 11.03 | 145.4 | 63,327.4 | 24093.50 | 0.00000 | 0.0000 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `300m` | `300m_gn_smooth` | 0.002 | 925.17 | 11.01 | 147.7 | 145,464.6 | 21782.66 | 0.00000 | 0.0000 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `300m` | `300m_gn_smooth_patch` | 0.051 | 915.48 | 11.43 | 164.9 | 149,126.0 | 22330.94 | 0.00000 | 0.0001 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `300m` | `300m_ray_gn_h5` | 0.002 | 263.66 | 10.45 | 276.9 | 72,994.8 | 73743.25 | 0.00000 | 0.0000 | `Y/-/Y` | `active_power_x_plan_s` |
| `push` | `300m` | `300m_ray_gn_patch_h5` | 0.087 | 336.04 | 10.48 | 146.2 | 48,872.4 | 29653.77 | 0.00000 | 0.0003 | `-/-/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `1b` | `1b_cem128_v0` | 0.062 | 566.81 | 9.56 | 194.9 | 133,249.0 | 57833.79 | 0.00000 | 0.0001 | `Y/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `1b` | `1b_cem_gn_v0` | 0.002 | 765.40 | 8.99 | 276.9 | 211,901.5 | 81922.79 | 0.00000 | 0.0000 | `-/-/-` | `active_power_x_plan_s` |
| `push` | `1b` | `1b_gn_smooth` | 0.002 | 1518.66 | 8.97 | 206.5 | 324,372.6 | 48573.31 | 0.00000 | 0.0000 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `1b` | `1b_gn_smooth_patch` | 0.068 | 1488.93 | 8.98 | 208.3 | 302,562.8 | 45307.40 | 0.00000 | 0.0001 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `1b` | `1b_ray_gn_patch_h5` | 0.078 | 569.78 | 8.92 | 195.9 | 101,405.0 | 61907.82 | 0.00000 | 0.0001 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `4b` | `4b_cem128_v0` | 0.194 | 1226.82 | 15.05 | 215.2 | 265,326.3 | 115159.00 | 0.00000 | 0.0002 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `4b` | `4b_ray_gn_patch_h5` | 0.053 | 1110.60 | 15.28 | 198.8 | 230,067.2 | 142431.29 | 0.00000 | 0.0001 | `Y/Y/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `8b` | `8b_cem128_v0` | 0.142 | 2457.72 | 22.27 | 206.3 | 424,110.6 | 184075.77 | 0.00000 | 0.0001 | `-/-/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `push` | `8b` | `8b_ray_gn_patch_h5` | 0.226 | 2332.98 | 22.48 | 202.3 | 391,888.2 | 241296.98 | 0.00000 | 0.0001 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `22m` | `22m_cem128` | 0.785 | 8.49 | 3.73 | 276.9 | 2,349.8 | 3671.64 | 0.00033 | 0.0925 | `Y/-/-` | `active_power_x_plan_s` |
| `reach` | `22m` | `22m_cem_heavy` | 0.895 | 46.23 | 23.51 | 276.9 | 12,798.6 | 1470.42 | 0.00007 | 0.0194 | `-/-/-` | `active_power_x_plan_s` |
| `reach` | `22m` | `22m_gn_plain` | 0.906 | 40.65 | 1.50 | 130.5 | 2,093.4 | 4891.76 | 0.00043 | 0.0223 | `-/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `22m` | `22m_gn_smooth` | 0.858 | 20.86 | 3.79 | 143.8 | 2,950.7 | 1590.68 | 0.00029 | 0.0411 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `22m` | `22m_gn_smooth_patch` | 0.767 | 21.66 | 3.80 | 276.9 | 5,997.1 | 3232.92 | 0.00013 | 0.0354 | `-/-/-` | `active_power_x_plan_s` |
| `reach` | `22m` | `22m_ray_gn_patch_r010` | 0.721 | 14.39 | 1.64 | 276.9 | 3,983.3 | 12928.52 | 0.00018 | 0.0501 | `-/-/-` | `active_power_x_plan_s` |
| `reach` | `22m` | `22m_ray_gn_r010` | 0.945 | 13.78 | 1.55 | 276.9 | 3,813.8 | 12746.71 | 0.00025 | 0.0686 | `-/-/Y` | `active_power_x_plan_s` |
| `reach` | `22m` | `22m_ray_gn_r030` | 0.968 | 13.62 | 1.60 | 152.6 | 2,185.3 | 7240.81 | 0.00044 | 0.0710 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `50m` | `50m_cem128` | 0.796 | 9.56 | 5.64 | 276.9 | 2,646.9 | 4135.71 | 0.00030 | 0.0833 | `Y/Y/Y` | `active_power_x_plan_s` |
| `reach` | `50m` | `50m_cem_heavy` | 0.814 | 70.24 | 19.36 | 276.9 | 19,444.6 | 2233.99 | 0.00004 | 0.0116 | `-/-/-` | `active_power_x_plan_s` |
| `reach` | `50m` | `50m_gn_plain` | 0.701 | 18.01 | 2.01 | 85.8 | 785.1 | 1577.14 | 0.00089 | 0.0389 | `-/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `50m` | `50m_gn_smooth` | 0.855 | 24.63 | 5.70 | 276.9 | 6,819.8 | 3676.46 | 0.00013 | 0.0347 | `Y/Y/Y` | `active_power_x_plan_s` |
| `reach` | `50m` | `50m_gn_smooth_patch` | 0.673 | 24.43 | 5.71 | 276.9 | 6,763.9 | 3646.29 | 0.00010 | 0.0276 | `-/-/-` | `active_power_x_plan_s` |
| `reach` | `50m` | `50m_ray_gn_patch_r010` | 0.592 | 13.84 | 2.21 | 165.6 | 2,283.9 | 7302.67 | 0.00026 | 0.0428 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `50m` | `50m_ray_gn_r010` | 0.749 | 15.11 | 2.16 | 157.9 | 2,552.6 | 8164.51 | 0.00029 | 0.0495 | `-/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `50m` | `50m_ray_gn_r030` | 0.718 | 14.99 | 2.17 | 276.9 | 4,150.3 | 12853.33 | 0.00017 | 0.0479 | `-/-/-` | `active_power_x_plan_s` |
| `reach` | `100m` | `100m_cem128` | 0.690 | 10.80 | 8.63 | 276.9 | 2,988.8 | 4670.07 | 0.00023 | 0.0639 | `Y/-/-` | `active_power_x_plan_s` |
| `reach` | `100m` | `100m_cem_heavy` | 0.826 | 79.76 | 15.90 | 95.1 | 7,142.1 | 820.55 | 0.00012 | 0.0104 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `100m` | `100m_gn_plain` | 0.881 | 19.24 | 2.79 | 276.9 | 5,325.8 | 11258.49 | 0.00016 | 0.0458 | `-/-/Y` | `active_power_x_plan_s` |
| `reach` | `100m` | `100m_gn_smooth` | 0.791 | 29.95 | 8.69 | 152.0 | 4,748.3 | 2559.74 | 0.00017 | 0.0264 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `100m` | `100m_gn_smooth_patch` | 0.749 | 29.72 | 8.70 | 124.9 | 3,823.4 | 2061.14 | 0.00020 | 0.0252 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `100m` | `100m_ray_gn_patch_r010` | 0.806 | 15.95 | 3.05 | 138.8 | 2,288.6 | 7746.07 | 0.00035 | 0.0505 | `Y/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `100m` | `100m_ray_gn_r010` | 0.899 | 16.75 | 3.04 | 161.7 | 1,875.0 | 6362.24 | 0.00048 | 0.0537 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `100m` | `100m_ray_gn_r030` | 0.889 | 16.12 | 3.01 | 276.9 | 4,463.2 | 14904.54 | 0.00020 | 0.0551 | `Y/-/Y` | `active_power_x_plan_s` |
| `reach` | `300m` | `300m_cem128` | 0.738 | 15.34 | 18.38 | 79.6 | 858.0 | 1340.58 | 0.00086 | 0.0481 | `Y/Y/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `300m` | `300m_cem3_r010` | 0.900 | 260.75 | 18.38 | 276.9 | 72,189.4 | 4699.83 | 0.00001 | 0.0034 | `-/-/-` | `active_power_x_plan_s` |
| `reach` | `300m` | `300m_cem3_r030` | 0.948 | 261.04 | 18.38 | 276.9 | 72,268.0 | 4704.95 | 0.00001 | 0.0036 | `-/-/-` | `active_power_x_plan_s` |
| `reach` | `300m` | `300m_cem_heavy` | 0.877 | 148.91 | 18.38 | 276.9 | 41,224.7 | 4736.29 | 0.00002 | 0.0059 | `-/-/-` | `active_power_x_plan_s` |
| `reach` | `300m` | `300m_cem_official` | 0.926 | 936.31 | 18.38 | 138.3 | 128,804.2 | 2287.01 | 0.00001 | 0.0010 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `300m` | `300m_gn_ls_backtrack` | 0.177 | 20.26 | 5.43 | 123.6 | 3,007.6 | 15109.54 | 0.00006 | 0.0087 | `-/-/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `300m` | `300m_gn_ls_seq` | 0.895 | 28.76 | 5.44 | 62.2 | 1,252.5 | 6379.03 | 0.00072 | 0.0311 | `-/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `300m` | `300m_gn_plain` | 0.641 | 25.62 | 5.49 | 141.9 | 3,264.8 | 6543.96 | 0.00020 | 0.0250 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `300m` | `300m_gn_smooth` | 0.910 | 45.25 | 18.44 | 130.6 | 6,328.0 | 3411.31 | 0.00014 | 0.0201 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `300m` | `300m_gn_smooth_patch` | 0.703 | 44.89 | 18.45 | 137.4 | 6,156.1 | 3318.65 | 0.00011 | 0.0157 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `300m` | `300m_gn_tr` | 0.177 | 19.61 | 5.43 | 114.5 | 2,255.4 | 11749.71 | 0.00008 | 0.0090 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `300m` | `300m_grid_oracle_patch_r010` | 0.863 | 35.72 | 18.65 | 152.4 | 5,361.5 | 2859.45 | 0.00016 | 0.0242 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `300m` | `300m_grid_oracle_r010` | 0.939 | 35.81 | 18.64 | 162.9 | 5,789.8 | 3087.89 | 0.00016 | 0.0262 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `300m` | `300m_lbfgs32_r010` | 0.878 | 82.36 | 19.28 | 276.9 | 22,802.1 | 11038.99 | 0.00004 | 0.0107 | `-/-/-` | `active_power_x_plan_s` |
| `reach` | `300m` | `300m_lbfgs32_r030` | 0.745 | 86.39 | 19.28 | 276.9 | 23,916.1 | 11560.39 | 0.00003 | 0.0086 | `-/-/-` | `active_power_x_plan_s` |
| `reach` | `300m` | `300m_ray_gn_patch_r010` | 0.905 | 21.32 | 6.18 | 144.4 | 3,062.3 | 10019.10 | 0.00030 | 0.0425 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `300m` | `300m_ray_gn_r010` | 0.892 | 20.93 | 6.04 | 94.8 | 1,208.7 | 4065.06 | 0.00074 | 0.0426 | `-/Y/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `300m` | `300m_ray_gn_r030` | 0.980 | 19.66 | 5.68 | 139.2 | 2,819.5 | 9739.32 | 0.00035 | 0.0498 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `1b` | `1b_cem128` | 0.747 | 24.17 | 18.61 | 141.2 | 3,411.1 | 5329.89 | 0.00022 | 0.0309 | `Y/Y/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `1b` | `1b_cem_heavy` | 0.870 | 266.39 | 18.61 | 131.9 | 35,124.2 | 4035.41 | 0.00003 | 0.0033 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `1b` | `1b_gn_plain` | 0.698 | 45.05 | 7.80 | 132.4 | 5,927.4 | 12315.37 | 0.00012 | 0.0155 | `-/-/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `1b` | `1b_gn_smooth` | 0.788 | 73.44 | 18.67 | 118.6 | 7,649.6 | 4123.77 | 0.00010 | 0.0107 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `1b` | `1b_gn_smooth_patch` | 0.616 | 73.30 | 18.68 | 131.5 | 10,013.9 | 5398.32 | 0.00006 | 0.0084 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `1b` | `1b_ray_gn_patch_r010` | 0.805 | 38.54 | 8.40 | 142.4 | 5,628.4 | 18294.86 | 0.00014 | 0.0209 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `1b` | `1b_ray_gn_r010` | 0.951 | 31.05 | 8.31 | 141.0 | 4,370.2 | 13820.90 | 0.00022 | 0.0306 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `1b` | `1b_ray_gn_r030` | 0.905 | 30.70 | 8.35 | 190.7 | 5,820.1 | 17941.18 | 0.00015 | 0.0295 | `Y/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `2b` | `2b_cem128` | 0.825 | 35.31 | 22.12 | 160.4 | 5,685.9 | 8884.20 | 0.00015 | 0.0233 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `2b` | `2b_cem_heavy` | 0.870 | 428.63 | 22.12 | 142.6 | 61,092.7 | 7018.92 | 0.00001 | 0.0020 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `2b` | `2b_gn_plain` | 0.584 | 38.30 | 13.97 | 144.2 | 5,489.5 | 11484.33 | 0.00011 | 0.0153 | `-/-/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `2b` | `2b_gn_smooth` | 0.852 | 102.81 | 22.24 | 160.7 | 16,322.3 | 8799.10 | 0.00005 | 0.0083 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `2b` | `2b_gn_smooth_patch` | 0.657 | 103.44 | 22.25 | 160.6 | 16,484.6 | 8886.58 | 0.00004 | 0.0063 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `2b` | `2b_ray_gn_patch_r010` | 0.777 | 31.08 | 14.94 | 143.3 | 4,354.8 | 13772.28 | 0.00018 | 0.0250 | `-/Y/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `2b` | `2b_ray_gn_r010` | 0.913 | 31.05 | 14.89 | 157.6 | 4,771.3 | 15025.44 | 0.00019 | 0.0294 | `-/-/-` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `2b` | `2b_ray_gn_r030` | 0.944 | 29.94 | 14.43 | 146.1 | 4,359.3 | 14222.74 | 0.00022 | 0.0315 | `Y/Y/Y` | `exact_window_trapezoid_multi_gpu_mean` |
| `reach` | `4b` | `4b_cem128` | 0.802 | 59.16 | 20.17 | 276.9 | 16,379.1 | 25592.35 | 0.00005 | 0.0136 | `-/-/-` | `active_power_x_plan_s` |
| `reach` | `4b` | `4b_gn_smooth` | 0.867 | 182.08 | 20.32 | 276.9 | 50,409.3 | 27174.80 | 0.00002 | 0.0048 | `Y/Y/Y` | `active_power_x_plan_s` |
| `reach` | `4b` | `4b_ray_gn_r030` | 0.865 | 40.13 | 18.57 | 276.9 | 11,108.7 | 34504.53 | 0.00008 | 0.0216 | `Y/Y/Y` | `active_power_x_plan_s` |
| `reach` | `8b` | `8b_cem128` | 0.819 | 105.70 | 26.59 | 276.9 | 29,264.3 | 45725.55 | 0.00003 | 0.0077 | `-/-/Y` | `active_power_x_plan_s` |
| `reach` | `8b` | `8b_gn_smooth` | 0.862 | 329.74 | 26.76 | 276.9 | 91,287.9 | 49211.83 | 0.00001 | 0.0026 | `-/-/-` | `active_power_x_plan_s` |
| `reach` | `8b` | `8b_ray_gn_r030` | 0.891 | 75.06 | 26.66 | 276.9 | 20,780.5 | 66306.75 | 0.00004 | 0.0119 | `Y/Y/Y` | `active_power_x_plan_s` |

## 5. Additional Cross-Precision & Cross-GPU Highlights

- **Cross-GPU:** `rtx8000_fp16` (Quadro RTX 8000) vs `a100_fp16_o1` (NVIDIA A100-SXM4-40GB):
  - `wm-22m` (compiled): 2.4261 vs 2.2412 ms/sample (1.08x speedup; B_max 256 -> 256)
  - `wm-22m` (eager): 4.2601 vs 2.3997 ms/sample (1.77x speedup; B_max 256 -> 256)
  - `wm-50m` (compiled): 3.4964 vs 2.8651 ms/sample (1.22x speedup; B_max 256 -> 256)
  - `wm-50m` (eager): 6.7299 vs 3.0938 ms/sample (2.17x speedup; B_max 256 -> 256)
  - `wm-100m` (compiled): 5.6414 vs 3.8710 ms/sample (1.46x speedup; B_max 128 -> 128)
  - `wm-100m` (eager): 10.1420 vs 4.4919 ms/sample (2.26x speedup; B_max 128 -> 128)
  - `wm-300m` (compiled): 13.0829 vs 7.3450 ms/sample (1.78x speedup; B_max 64 -> 64)
  - `wm-300m` (eager): 21.2148 vs 8.7625 ms/sample (2.42x speedup; B_max 64 -> 64)
  - `wm-1b` (compiled): 33.9287 vs 13.5979 ms/sample (2.50x speedup; B_max 64 -> 64)
  - `wm-1b` (eager): 46.2027 vs 17.2877 ms/sample (2.67x speedup; B_max 64 -> 64)

