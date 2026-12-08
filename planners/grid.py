"""Grid search: the oracle of the one-step tasks (Reach, ObjectReach). plan(problem, x0) -> (x, sims), see core.py.

The other planners are judged by the score they reach, which mixes two things: how good the model's cost J is, and how
well the optimizer minimizes it. The grid takes the optimizer out: it scores J on a grid over the whole search set and
executes the best point, so up to the grid's resolution it finds the action the model itself rates best, the global
minimum of J. Run closed loop, its score is what the model allows with this horizon:
    oracle score - a planner's score    what a better optimizer could still win on this model
    1 - oracle score                    what only a better model (or a longer horizon) could win

The grid is exhaustive in 3 dimensions only: a plan of R steps would need GRID_N^(3R) rollouts, so it refuses R > 1
(ObstacleReach, ObjectPush plan 5 steps).

    GRID_N      points per axis (default 5; odd, so that the zero action and the faces of the box are on the grid)
    GRID_ZOOMS  refinements (default 2): a GRID_N^3 grid again, centred on the best point so far and spanning one
                spacing of the previous grid either way, so each zoom divides the spacing by (GRID_N - 1) / 2
Rollouts per call: (1 + GRID_ZOOMS) x GRID_N^3, 375 by default (final spacing 1.25 cm on the 0.10 m box). There are no
random samples: a setup gives the same plan every run. EXTRA: grid_spacing_cm, the spacing of the finest grid.
"""

import torch

if __package__:
    from . import core
else:
    import core


def plan_grid(problem, x0):
    """GRID_N^3 points over the search set (the cube around it, projected onto it), then GRID_ZOOMS finer grids around
    the best point; returns the best point scored."""
    if problem.R != 1:
        raise NotImplementedError(f"grid: one-step plans only, this call plans {problem.R} steps")
    n, zooms = core.env("GRID_N", 5), core.env("GRID_ZOOMS", 2)
    t = torch.linspace(-1, 1, n, device=x0.device)
    unit = torch.stack(torch.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 1, 3)  # [n^3, R=1, 3]
    center, half = torch.zeros(1, 3, device=x0.device), problem.domain.radius
    best_J, best_x = float("inf"), None
    for _ in range(1 + zooms):
        X = core.project(center + half * unit, problem.box, problem.maxnorm)
        J = problem.score.J(problem.features(X))
        i = int(J.argmin())
        if J[i].item() < best_J:
            best_J, best_x = J[i].item(), X[i]
        core.TRACE.append((core.ROLLOUTS, best_J))
        center, half = best_x, 2 * half / (n - 1)  # half becomes this grid's spacing: the next grid spans one either way
    core.EXTRA["grid_spacing_cm"] = round(100 * half, 3)
    return best_x, None
