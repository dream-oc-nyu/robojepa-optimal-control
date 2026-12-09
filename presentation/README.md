# RoboJEPA Optimal Control Presentation (`v4.1`)

Self-contained offline 5-minute (+ 2-minute Q&A) presentation deck at native **4K 60fps** on the shared `presentation` branch.

## 1. Preview Locally (Zero Installs)

```bash
git fetch origin
git checkout presentation
cd presentation
python3 serve.py
```

Open **`http://localhost:8080/`** in Chrome, Safari, or Firefox.

### Controls
- `Space` / `→` / `←` — Next / previous beat
- `R` — Replay current beat animation
- `N` — Toggle synced presenter notes + 5:00 timer
- `A` — Toggle Q&A Appendix drawer (`A1–A5`)
- `1`–`5` — Jump directly to Act 1–5
- `F` — Fullscreen

## 2. How to Edit & Push Back to Reconcile

You do **not** need Manim or LaTeX installed to edit. Pull the latest `presentation`, make your edits, commit, and push back to `presentation` so we can reconcile on the same branch (we'll re-render any edited Manim scenes at 4K60):

```bash
git pull --rebase origin presentation
# ... edit files ...
git add presentation/
git commit -m "presentation: <summary of edits>"
git push origin presentation
```

### Live-Reload Edits (refresh browser to see immediately)
- **Presenter notes / spoken narrative:** `deck.js` (`ACT_NOTES`, lines 35–66)
- **Q&A Appendix drawer (tables, claims, numbers, interactive charts):** `index.html`, `data.js`, `scenes.js`

### Animated Slide Scripts (Python — we will re-render modified scenes at 4K60)
| Beats | Act | Script |
| :--- | :--- | :--- |
| 1–4 | Act 1 · Start & Problem (Real arm → CEM vs. Geometry) | `manim/scene1_embodied.py` |
| 5–6 | Act 2 · Local Gradient (±2 cm FD) & Gauss–Newton Direction | `manim/scene2a_impact_gn.py` |
| 7 | Act 2 · 3D Curved Manifold & Plain GN Stall | `manim/scene2b_gradient_problem3d.py` |
| 8–9 | Act 3 · Embodied Flashback & Parallel Ray Forecasting | `manim/scene2c_flashback_ray.py` |
| 10 | Act 3 · 3D Ray-GN Payoff (`0.38 cm`) | `manim/scene2d_ray_payoff3d.py` |
| 11–12 | Act 4 · Reach & 20-Seed ObjectReach Pareto Frontiers | `manim/scene3_scaling.py` |
| 13–14 | Act 5 · 3D Cost Valley & World-Model Faithfulness | `manim/scene4_cost_valley3d.py` |
| 15 | Act 5 · Closing Synthesis | `manim/scene5_takeaway.py` |
| App A1 | Q&A Appendix A1 · 3D Action-Ball Clipping Shelf | `manim/scene_app_clipping3d.py` |

Shared colors, typography, and layout constants live in `manim/theme.py` and `DESIGN.md`.

### Prefer Leaving Comments Instead of Editing Python?
Add beat-by-beat notes in **`FEEDBACK.md`** and push them to `presentation`.

### Optional: Local Preview Re-Render
If you already have `manim`, `manim-slides`, and LaTeX installed:
```bash
cd presentation/manim
manim-slides render -qm scene3_scaling.py Act3_SingleStepScaling
```
