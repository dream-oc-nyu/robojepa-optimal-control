/* Audited ground-truth experiment data extracted directly from:
 * - findings/results_summary.json & results_summary.csv
 * - findings/probes/probe_{22m,100m,300m,1b}.json
 * - experiments/runs/obstacle_paper/* /ep_ts1_0.npz
 * - findings/reports/prelim_report_2/prelim_report_2.tex (Table I & Appendix)
 */

window.DECK_DATA = {
  tokens: {
    canvas: '#FAF9F6',
    surface: '#F2EFE9',
    surfaceElevated: '#FFFFFF',
    border: '#DFDBD2',
    ink: '#18181B',
    inkSecondary: '#52525B',
    inkMuted: '#71717A',
    failure: '#B43427',
    failureSoft: '#FBF0EE',
    failureBorder: '#E5B2AC',
    cobalt: '#164B9A',
    cobaltMid: '#3B74C4',
    cobaltSoft: '#EDF3FB',
    emerald: '#176B45',
    emeraldMid: '#2D8A5E',
    emeraldSoft: '#EBF6F0',
    goal: '#9A6300',
    goalFill: '#E3A71C',
    goalSoft: '#FDF6E6'
  },

  // Controlled same-GPU H=1 Reach Pareto (RTX 8000 uncompiled fp16, rho=0.30m, n=4 seeds 0..3)
  paretoH1: [
    { id: '22m_ray_l1', label: 'Ray-GN L1 (22M)', group: 'raygn', planS: 6.3, rolls: 304, finalR: 0.9803, dT: 0.55, lx: 10, ly: -14 },
    { id: '300m_ray_l1', label: 'Ray-GN L1 (300M)', group: 'raygn', planS: 22.2, rolls: 278, finalR: 0.9865, dT: 0.38, lx: -8, ly: -18, hero: true },
    { id: '300m_ray_l2', label: 'Ray-GN L2 (300M)', group: 'raygn', planS: 23.9, rolls: 308, finalR: 0.9882, dT: 0.33, lx: 12, ly: -2, hero: true },
    { id: '1b_ray_l2', label: 'Ray-GN L2 (1B)', group: 'raygn', planS: 48.6, rolls: 324, finalR: 0.9558, dT: 1.32, lx: -12, ly: 18 },
    { id: '1b_ray_l1', label: 'Ray-GN L1 (1B)', group: 'raygn', planS: 51.5, rolls: 332, finalR: 0.9210, dT: 2.26, lx: 12, ly: 4 },
    { id: '300m_adam', label: 'Adam K=4 (300M)', group: 'grad', planS: 84.4, rolls: 740, finalR: 0.9577, dT: 1.23, lx: 12, ly: -4 },
    { id: '300m_cem128', label: 'CEM-128 (300M)', group: 'cem', planS: 39.2, rolls: 640, finalR: 0.8900, dT: 3.19, lx: 12, ly: 4 },
    { id: '1b_cem128', label: 'CEM-128 (1B)', group: 'cem', planS: 75.8, rolls: 640, finalR: 0.8444, dT: 4.49, lx: 12, ly: 4 },
    { id: '22m_cem_h', label: 'CEM-Heavy (22M)', group: 'cem', planS: 189.7, rolls: 8704, finalR: 0.9686, dT: 0.90, lx: -12, ly: 18 },
    { id: '300m_cem_h', label: 'CEM-Heavy (300M)', group: 'cem', planS: 526.8, rolls: 8704, finalR: 0.9797, dT: 0.58, lx: -12, ly: -16 }
  ],

  // Unified H=1 ObjectReach (n=20 setups)
  objectReach20: {
    scales: ['300M (n = 20)', '1B (n = 20)'],
    series: [
      { key: 'cem_off', label: 'CEM official (56k)†', role: 'baseline', values: [0.230, 0.396], rolls: '56,320' },
      { key: 'lbfgs', label: 'L-BFGS K=32 (5.9k)†', role: 'grad', values: [0.301, 0.545], rolls: '~5,900' },
      { key: 'cem3', label: 'CEM-3 ρ=0.1 (15.4k)†', role: 'cem3', values: [0.432, 0.677], rolls: '15,360' },
      { key: 'raygn', label: 'Ray-GN ρ=0.1 (~260)', role: 'raygn', values: [0.673, 0.741], rolls: '258–265' }
    ]
  },

  // Probe B: Foreign-goal contraction across scales (H=5, r=5cm, n=2)
  probeB: {
    scales: ['22M', '100M', '300M', '1B'],
    view0: [0.00010, 0.00063, 0.00363, 0.00646],
    dual: [-0.01557, -0.02254, -0.02427, -0.01447],
    view1: [-0.03123, -0.04572, -0.05217, -0.03540]
  },

  // Probe C: ObstacleReach Detour Margin (>0 prefers obstacle detour over straight collision)
  probeC: {
    scales: ['22M', '100M', '300M', '1B'],
    native: [-0.00268, 0.00080, 0.00191, -0.00550],
    view0: [-0.00306, -0.00284, 0.00519, -0.00067],
    view1: [-0.00107, 0.00452, -0.00138, -0.00874]
  },

  // H=5 ObstacleReach Seed 1 exact closed-loop distance-to-goal trajectories (cm, steps 0..18, 300M)
  obstacleSeed1: {
    steps: [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18],
    cemDual: [49.24, 48.02, 38.31, 36.90, 37.14, 37.01, 36.86, 36.14, 36.17, 36.19, 36.20, 36.21, 36.21, 36.21, 36.21, 36.21, 36.22, 36.22, 36.22],
    cemV0:   [49.24, 44.85, 45.10, 44.57, 44.30, 44.10, 35.95, 32.07, 32.07, 32.07, 32.07, 32.07, 32.07, 32.07, 32.07, 32.07, 32.07, 32.07, 32.07],
    ray15D:  [49.24, 41.30, 30.97, 25.51, 25.73, 26.10, 27.70, 24.29, 35.15, 27.02, 27.02, 26.94, 26.80, 28.07, 25.95, 32.73, 31.19, 29.97, 28.19],
    cemGnV0: [49.24, 64.31, 58.17, 46.00, 44.07, 28.10, 37.06, 43.04, 38.26, 40.14, 40.65, 35.71, 30.15, 26.45, 39.76, 42.14, 51.42, 30.86, 13.31]
  },

  // In-loop episode latency breakdown on RTX 8000 uncompiled fp16 (H=1)
  latencyH1: [
    { label: '300M Ray-GN ObjReach', env: 20.2, fwd: 16.0, tax: 5.4, total: 41.6, msPerRoll: 81 },
    { label: '300M Ray-GN Reach', env: 18.4, fwd: 16.8, tax: 5.4, total: 40.6, msPerRoll: 80 },
    { label: '300M CEM-128 Reach', env: 24.5, fwd: 38.7, tax: 0.5, total: 63.7, msPerRoll: 61 },
    { label: '300M Adam Reach (K=4)', env: 24.0, fwd: 15.7, tax: 68.7, total: 108.4, msPerRoll: 325, bwdTax: true },
    { label: '1B Ray-GN ObjReach', env: 23.8, fwd: 30.6, tax: 10.7, total: 65.1, msPerRoll: 160 },
    { label: '1B CEM-128 Reach', env: 26.1, fwd: 75.8, tax: 0.0, total: 101.9, msPerRoll: 118 }
  ],

  // Speaker notes for presenter HUD (N key) — researcher voice, ~4:45–5:00 pacing
  notes: [
    {
      time: '0:00 – 0:30',
      title: 'Title & Thesis',
      cues: [
        'Open directly with the mental model: world-model MPC is a runner (the optimizer) following a compass (the frozen world model).',
        'RoboJEPA plans zero-shot with CEM sampling at up to 56,320 rollouts per episode. We keep the ViT-G encoder and predictor completely frozen and ask: can geometry-aware optimization replace brute-force sampling?',
        'Headline result upfront: ~260 forward passes, zero backpropagation, no retraining.'
      ]
    },
    {
      time: '0:30 – 1:15',
      title: 'The Bottleneck',
      cues: [
        'Beat 1: Review the frozen loop briefly — current cameras and goal image go through frozen ViT-G; predictor P rolls out actions U; every planner minimizes the exact same L1 feature distance.',
        'Beat 2: Why is RoboJEPA slow? Official CEM sprays 56,320 random action sequences per episode; even 8.7k-rollout CEM-Heavy takes 527 seconds on an RTX 8000.',
        'Beat 3: Early team baselines seemed to vindicate CEM — autodiff Adam/L-BFGS paid a 5.3x backward-pass tax and picked up small-scale patch noise, while plain Gauss–Newton stalled 24.8 cm from the goal. So we stopped tuning hyperparameters and probed the geometry.'
      ]
    },
    {
      time: '1:15 – 2:30',
      title: 'Curved-Manifold Shrinkage & Ray-GN (Hero)',
      cues: [
        'Beat 1: Look at the geometry before any equations. As the arm moves, predicted latent features trace a sharply curved manifold M toward z_goal.',
        'Beat 2: First, we avoid backprop completely: symmetric ±2 cm finite-difference perturbations in one batched forward pass estimate a smooth local Jacobian J_k that filters out ViT patch jitter.',
        'Beat 3: Now watch what happened to plain Gauss–Newton. The direction d_k actually points right along the tangent toward the goal — but because M curves away, the linear 1x step shrinks to millimeters. Look at the top-right robot clip: the arm barely moves, stalling at 24.79 cm.',
        'Beat 4: The fix costs one parallel forward pass. Ray-GN evaluates six step lengths α ∈ {0.25, 1, 2, 4, 8, 16} along that exact Gauss–Newton ray simultaneously. 70–85% of accepted L1 steps jump 4x to 16x along the curve, dropping error 65x from 24.8 cm to 0.33–0.38 cm with zero backprop.'
      ]
    },
    {
      time: '2:30 – 3:35',
      title: 'Single-Step Results & Scaling Synergy',
      cues: [
        'Beat 1 (Left Pareto): On controlled same-GPU H=1 Reach (RTX 8000, n=4), Ray-GN snaps straight into the top-left corner — 0.33–0.38 cm error in 22–24 seconds, beating 8.7k-rollout CEM-Heavy at 28–31x fewer rollouts and 22–24x less planning time, and beating autodiff Adam in nearly 4x less time.',
        'Beat 2 (Right ObjectReach n=20): Across 20 held-out RoboCasa setups carrying grasped objects (0/20 dropped), Ray-GN in ~260 rollouts outperforms 56k official CEM, 15.4k CEM-3, and 5.9k L-BFGS on both 300M and 1B — 58 to 218x fewer rollouts.',
        'Beat 3 (Scaling): Crucially, scaling 300M to 1B now yields a statistically significant lift: 0.673 → 0.741 final reward (paired Wilcoxon p = 0.028) and -31% goal error (p = 0.011). Note in passing: that scaling only kicks in when searching inside the predictor\'s identifiable action region — happy to pull up Appendix A1 in Q&A if anyone wants the ±10 cm clipping geometry.'
      ]
    },
    {
      time: '3:35 – 4:25',
      title: 'Multi-Step Limits (H=5)',
      cues: [
        'Beat 1: What happens when we scale horizon to 5 steps around an obstacle? Probing across 22M to 1B reveals a clean sensor pathology: the wrist camera (View 1) contracts toward completely unrelated foreign goals as the arm moves, while the fixed side camera (View 0) stays clean ≥ 0.',
        'Beat 2: Look at Seed 1 around the StandMixer. Dual-view CEM jams straight into the mixer at 36.2 cm. Simply scoring on View 0 lifts CEM on both seeds (0.493 → 0.556) at zero cost, and proposing 64 View-0 trajectories then polishing the top two with Ray-GN arcs cleanly over the mixer to 13.3 cm (0.585 mean).',
        'Beat 3: Equally important are the boundaries we found. On the released short-horizon 1B checkpoint, our offline detour probe turned negative (-0.0055) before we ran closed-loop tests — and overnight runs confirmed sharper local optimizers exploited that misranked minimum harder than noisy CEM. And on contact-rich ObjectPush, both planners stall near zero: that is a physics ceiling of the frozen 300M predictor.'
      ]
    },
    {
      time: '4:25 – 5:00',
      title: 'Synthesis & Next Milestones',
      cues: [
        'Takeaway in one line: separate planner geometry from model fidelity.',
        'On single-step reaching, the compass is accurate — geometry-aware Ray-GN replaces brute-force sampling at 58–218x lower rollout cost and unlocks 1B scaling.',
        'On 5-step tasks across strictly frozen 22M → 1B checkpoints, fixed side-camera scoring isolates wrist drift while short-horizon 1B detour inversion and contact-rich ObjectPush expose frozen dynamics limits cleanly.',
        'End cleanly and invite Q&A — Appendix drawer (A key) is ready for clipping, full Table I, latency breakdown, probes, or evidence audit.'
      ]
    }
  ]
};
