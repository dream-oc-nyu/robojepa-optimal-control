/* Native Manim-Slides Live Keynote Controller (v3 — Intuitive Embodied Story + KaTeX + 4K60)
 * Double-buffered zero-flicker video playback across all 16 beats (5 Acts, 8 scenes),
 * synced 5:00 presenter notes HUD (N key, KaTeX-rendered), and 5-tab Q&A Appendix Drawer (A key).
 */

(function () {
  const manifest = window.MANIM_MANIFEST;
  const slides = manifest.slides;
  const appA1Clips = manifest.appendixA1;
  const total = slides.length;

  function typesetMath(el) {
    if (!el || typeof window.renderMathInElement !== 'function') return;
    window.renderMathInElement(el, {
      delimiters: [
        { left: '\\[', right: '\\]', display: true },
        { left: '\\(', right: '\\)', display: false }
      ],
      throwOnError: false
    });
  }

  // Group indices by Act label for a clean 5-pill footer bar
  const acts = [];
  slides.forEach((s, idx) => {
    let g = acts.find((a) => a.label === s.act);
    if (!g) {
      g = { label: s.act, time: s.time, startIdx: idx, count: 0 };
      acts.push(g);
    }
    g.count += 1;
  });

  // Per-scene presenter notes synced directly to the natural spoken narrative (~4:55 total)
  const ACT_NOTES = {
    Act1_EmbodiedToMPC: [
      'Beat 1 (Start & Goal): Open directly with the robot — here is the current camera image of the arm, here is the goal image, and a frozen world model \\(\\mathcal{P}\\) predicts what happens if we move. Underneath is the exact same problem: start, obstacle, goal. How do we get there?',
      'Beat 2 (Option 1 — Random Guessing): One way is just to keep trying random trajectories until something gets close. That is what standard CEM does — burning 56,320 random rollouts per episode (527 s on Heavy CEM).',
      'Beat 3–4 (Option 2 — Geometry & Gradient): Another way is to be aware of the geometry and work around the obstacle. Instead of blind trial-and-error, we measure how nudging an action moves the predicted state — using the world model’s local gradient \\(J_F = \\partial F / \\partial U\\) (~260 rollouts, 218× fewer).'
    ],
    Act2a_ImpactAndGN: [
      'Beat 1 (Measuring the Gradient Without Backprop): Nudge each action axis by \\(\\pm 2\\text{ cm}\\) in a single parallel forward pass and watch how the frozen predictor shifts the state. That symmetric difference gives the local sensitivity \\(J_F\\) with zero backpropagation.',
      'Beat 2 (Gauss–Newton Steering Direction): Combine that local sensitivity \\(J_F\\) with the target gap \\(r_k = F(U_k) - z_{\\text{goal}}\\) to solve directly for the steering direction \\(d_k\\).'
    ],
    Act2b_GradientProblem3D: [
      'The Problem With the Gradient: A linear tangent step assumes a flat world, but the frozen predictor maps flat actions onto a curved 3D latent manifold \\(\\mathcal{M}\\). Curvature foreshortens a plain \\(1\\times\\) step into millimeters — right direction, wrong length, stalling at \\(d_T = 24.8\\text{ cm}\\).'
    ],
    Act2c_ConfidenceFlashback: [
      'Beat 1 (Embodied Flashback): Flash back to the robot arm and obstacle — how do we fix tiny steps? We do not always move one step at a time. When we are uncertain or rounding a tight bend, we take tiny steps (\\(0.25\\times\\text{–}1\\times\\)) and verify; when our world model is faithful, we commit confidently in one shot (\\(4\\times\\text{–}16\\times\\)).',
      'Beat 2 (Ray Forecasting Intuition): That is why we do ray forecasting (Ray-GN) — test six commitment lengths \\(\\alpha \\in \\{0.25, 1, 2, 4, 8, 16\\}\\) along \\(d_k\\) simultaneously in one parallel batch, and automatically leap when the model is faithful or stay cautious when it bends.'
    ],
    Act2d_RayPayoff3D: [
      '3D Ray-GN Payoff: Back on the curved 3D manifold, all six ray probes lift off the action plane and glide right over the curve onto \\(z_{\\text{goal}}\\). 70–85% of accepted steps pick \\(\\alpha \\ge 4\\), dropping error \\(65\\times\\) from \\(24.8\\text{ cm}\\) down to \\(0.38\\text{ cm}\\) in 278 rollouts.'
    ],
    Act3_SingleStepScaling: [
      'Beat 1 (Same-GPU Reach Pareto Frontier): On identical RTX 8000 hardware (300M frozen), we plot reward \\(r_T\\) (higher is better) vs. rollouts. Ray-GN sits right at the top-left Pareto knee at \\(r_T = 0.987\\) in 278 rollouts and 22 s — \\(6.8\\times\\) higher reward than Plain GN (\\(0.146\\)), \\(28\\times\\) fewer rollouts and \\(22\\text{–}24\\times\\) faster than Heavy CEM (\\(0.980\\)), with zero backprop.',
      'Beat 2 (20-Seed ObjectReach Pareto Frontier): Across 20 matched object-reach seeds (0/20 dropped), only the two Gauss–Newton planners sit on the Pareto frontier: Ray-GN leads at 1B (\\(0.741\\) mean, \\(0.935\\) median in 258 rollouts, scaling significantly from 300M \\(0.673 \\to 0.741\\), \\(p = 0.028\\)), while teammate Mingyuan’s Smoothed GN + Patch (1,855 rollouts) achieves \\(0.817\\) on 300M with \\(0/20\\) zero-reward stalls. (If asked about the action domain / calibration shelf, press A for Appendix A1.)'
    ],
    Act4_CostValley3D: [
      'Beat 1 (3D Faithful Cost Surface): Transition from speed to faithfulness — every planner minimizes the frozen world model’s predicted cost \\(J_{\\text{pred}}(U)\\), never true physics. When the latent manifold encodes cost-to-goal faithfully so the real obstacle detour sits in the deepest valley, sharper local optimization wins cleanly.',
      'Beat 2 (3D Unfaithful / Inverted Cost Valley): Watch the 3D surface flip on short-horizon 1B (\\(H=5\\)): the straight collision valley sinks deeper than the detour. Now a sharper optimizer (Ray-GN / Hybrid) faithfully plunges straight into the wrong minimum (\\(r_T = 0.306 / 0.292\\)) while noisy CEM spills over into the detour (\\(0.430\\)). Echoes Laiz & Schneider (2026, "Understanding the Limits of Latent World Models"): task reward alone does not mean the latent dynamics faithfully model physics — a planner can only exploit what the manifold actually encodes.'
    ],
    Act5_FrozenTakeaway: [
      'Closing Synthesis: Three takeaways across strictly frozen 22M → 1B checkpoints: (1) Optimizer geometry — forward-only Ray-GN conquers curved latent manifolds in ~260 rollouts with zero backprop; (2) Pareto frontier — Gauss–Newton owns reward-vs-compute (Ray-GN leads at 1B, teammate patch weighting cuts 0-stalls at 300M); (3) Faithfulness limit — once search geometry is solved, remaining failures expose unfaithful latent cost surfaces (Laiz & Schneider, 2026). Press [A] for Q&A Appendix (A1 Action Shelf, A4 Multi-Camera & Probes).'
    ]
  };

  const state = {
    idx: 0,
    activeSlot: 0,
    appendixOpen: false,
    appendixTab: 'a1',
    clipMode: 'wide',
    notesOpen: false,
    timerRunning: false,
    timerStart: 0,
    timerElapsed: 0
  };

  const vidSlots = [document.getElementById('vidA'), document.getElementById('vidB')];
  const actPillBar = document.getElementById('actPillBar');
  const beatPipsWrap = document.getElementById('beatPips');
  const slideCounter = document.getElementById('slideCounter');
  const progressFill = document.getElementById('progressFill');
  const btnPrev = document.getElementById('btnPrev');
  const btnReplay = document.getElementById('btnReplay');
  const btnNext = document.getElementById('btnNext');
  const btnNotes = document.getElementById('btnNotes');
  const btnAppendix = document.getElementById('btnAppendix');
  const notesHud = document.getElementById('notesHud');
  const notesMeta = document.getElementById('notesMeta');
  const notesList = document.getElementById('notesList');
  const notesTimer = document.getElementById('notesTimer');
  const timerToggle = document.getElementById('timerToggle');
  const timerReset = document.getElementById('timerReset');
  const appendixDrawer = document.getElementById('appendixDrawer');
  const appendixBackdrop = document.getElementById('appendixBackdrop');
  const btnCloseAppendix = document.getElementById('btnCloseAppendix');
  const appendixTabs = Array.from(document.querySelectorAll('.appendix-tab'));
  const appendixPanels = Array.from(document.querySelectorAll('.app-panel'));
  const appA1Video = document.getElementById('appA1Video');
  const clipToggle = document.getElementById('clipToggle');

  // Build Act navigation pills
  const actButtons = acts.map((a, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'act-pill';
    b.textContent = a.label;
    b.title = `Jump to ${a.label} (${a.time}) [Key ${i + 1}]`;
    b.addEventListener('click', () => goTo(a.startIdx, true));
    actPillBar.appendChild(b);
    return b;
  });

  function preloadNext(nextIdx) {
    if (nextIdx < 0 || nextIdx >= total) return;
    const standby = vidSlots[1 - state.activeSlot];
    const targetSrc = slides[nextIdx].src;
    if (standby.dataset.src !== targetSrc) {
      standby.dataset.src = targetSrc;
      standby.src = targetSrc;
      standby.poster = slides[nextIdx].poster;
      standby.loop = slides[nextIdx].loop;
      standby.load();
    }
  }

  function playBeat(idx, playMotion = true) {
    const s = slides[idx];
    const nextSlot = 1 - state.activeSlot;
    const curVid = vidSlots[state.activeSlot];
    const newVid = vidSlots[nextSlot];

    const alreadyLoaded = newVid.dataset.src === s.src && newVid.readyState >= 2;
    if (!alreadyLoaded) {
      newVid.dataset.src = s.src;
      newVid.src = s.src;
      newVid.poster = s.poster;
      newVid.loop = s.loop;
      newVid.load();
    } else {
      newVid.loop = s.loop;
    }

    const reveal = () => {
      newVid.classList.add('is-live');
      curVid.classList.remove('is-live');
      curVid.pause();
      state.activeSlot = nextSlot;
      preloadNext(idx + 1);
    };

    const startPlayback = () => {
      const dur = Number.isFinite(newVid.duration) && newVid.duration > 0 ? newVid.duration : 0;
      if (playMotion) {
        try { newVid.currentTime = 0; } catch (_) {}
        reveal();
        const p = newVid.play();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      } else {
        newVid.pause();
        const targetT = Math.max(0, dur - 0.04);
        if (Math.abs(newVid.currentTime - targetT) > 0.08 && dur > 0.1) {
          newVid.onseeked = () => {
            newVid.onseeked = null;
            if (state.idx === idx) reveal();
          };
          try { newVid.currentTime = targetT; } catch (_) { reveal(); }
        } else {
          reveal();
        }
      }
    };

    if (newVid.readyState >= 2) {
      startPlayback();
    } else {
      newVid.onloadeddata = () => {
        newVid.onloadeddata = null;
        if (state.idx === idx) startPlayback();
      };
    }
  }

  function syncChrome() {
    const s = slides[state.idx];
    slideCounter.textContent = `${state.idx + 1} / ${total}` + (s.loop ? ' · loop' : '');
    progressFill.style.width = `${(((state.idx + 1) / total) * 100).toFixed(1)}%`;

    acts.forEach((a, i) => {
      actButtons[i].classList.toggle('active', a.label === s.act);
    });

    beatPipsWrap.innerHTML = '';
    for (let i = 1; i <= s.actBeats; i++) {
      const pip = document.createElement('span');
      pip.className = 'beat-pip' + (i < s.beatInAct ? ' done' : (i === s.beatInAct ? ' current' : ''));
      beatPipsWrap.appendChild(pip);
    }

    const notes = ACT_NOTES[s.scene] || [];
    notesMeta.textContent = `${s.act} · Beat ${s.beatInAct}/${s.actBeats} · Target ${s.time}`;
    notesList.innerHTML = notes.map((c) => `<li>${c}</li>`).join('');
    typesetMath(notesList);

    updateHash();
  }

  function updateHash() {
    if (state.appendixOpen) {
      history.replaceState(null, '', `#appendix/${state.appendixTab}`);
    } else {
      history.replaceState(null, '', `#beat/${state.idx + 1}`);
    }
  }

  function goTo(idx, playMotion = true) {
    state.idx = Math.max(0, Math.min(total - 1, idx));
    syncChrome();
    playBeat(state.idx, playMotion);
  }

  function next() {
    if (state.appendixOpen) return;
    if (state.idx + 1 < total) goTo(state.idx + 1, true);
  }

  function prev() {
    if (state.appendixOpen) return;
    if (state.idx > 0) goTo(state.idx - 1, false);
  }

  function replay() {
    if (state.appendixOpen && state.appendixTab === 'a1') {
      playAppendixA1(state.clipMode, true);
      return;
    }
    const v = vidSlots[state.activeSlot];
    try { v.currentTime = 0; } catch (_) {}
    const p = v.play();
    if (p && typeof p.catch === 'function') p.catch(() => {});
  }

  function playAppendixA1(mode, playMotion = true) {
    state.clipMode = mode;
    const clip = appA1Clips.find((c) => c.mode === mode) || appA1Clips[0];
    if (!clip || !appA1Video) return;
    if (clipToggle) {
      clipToggle.querySelectorAll('button').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
    }
    appA1Video.poster = clip.poster;
    appA1Video.src = clip.src;
    appA1Video.load();
    appA1Video.onloadeddata = () => {
      appA1Video.onloadeddata = null;
      if (playMotion) {
        appA1Video.currentTime = 0;
        const p = appA1Video.play();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      } else {
        appA1Video.currentTime = Math.max(0, (appA1Video.duration || 1) - 0.04);
        appA1Video.pause();
      }
    };
  }

  function setAppendix(open, tabId) {
    state.appendixOpen = open;
    if (tabId) state.appendixTab = tabId;
    appendixDrawer.classList.toggle('open', open);
    appendixBackdrop.classList.toggle('open', open);
    btnAppendix.classList.toggle('active', open);

    appendixTabs.forEach((t) => t.classList.toggle('active', t.dataset.app === state.appendixTab));
    appendixPanels.forEach((p) => p.classList.toggle('active', p.id === `app-${state.appendixTab}`));

    if (open) {
      vidSlots[state.activeSlot].pause();
      const activePanel = document.getElementById(`app-${state.appendixTab}`);
      typesetMath(activePanel);
      if (state.appendixTab === 'a1') {
        playAppendixA1(state.clipMode, true);
      } else if (window.DECK_SCENES) {
        requestAnimationFrame((now) => window.DECK_SCENES.render(now, state));
      }
    } else if (appA1Video) {
      appA1Video.pause();
    }
    updateHash();
  }

  function toggleNotes(force) {
    state.notesOpen = typeof force === 'boolean' ? force : !state.notesOpen;
    notesHud.classList.toggle('open', state.notesOpen);
    btnNotes.classList.toggle('active', state.notesOpen);
    if (state.notesOpen) typesetMath(notesHud);
  }

  btnNext.addEventListener('click', next);
  btnPrev.addEventListener('click', prev);
  btnReplay.addEventListener('click', replay);
  btnNotes.addEventListener('click', () => toggleNotes());
  btnAppendix.addEventListener('click', () => setAppendix(!state.appendixOpen));
  btnCloseAppendix.addEventListener('click', () => setAppendix(false));
  appendixBackdrop.addEventListener('click', () => setAppendix(false));

  appendixTabs.forEach((t) => t.addEventListener('click', () => setAppendix(true, t.dataset.app)));
  if (clipToggle) {
    clipToggle.querySelectorAll('button').forEach((btn) => {
      btn.addEventListener('click', () => playAppendixA1(btn.dataset.mode, true));
    });
  }

  document.getElementById('manimStage').addEventListener('click', next);

  window.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'Escape') {
      if (state.appendixOpen) setAppendix(false);
      else if (state.notesOpen) toggleNotes(false);
      return;
    }
    if (e.key === 'a' || e.key === 'A') { e.preventDefault(); setAppendix(!state.appendixOpen); return; }
    if (e.key === 'n' || e.key === 'N') { e.preventDefault(); toggleNotes(); return; }
    if (e.key === 'r' || e.key === 'R') { e.preventDefault(); replay(); return; }
    if (e.key === 'f' || e.key === 'F') {
      e.preventDefault();
      if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
      else document.exitFullscreen?.();
      return;
    }
    if (state.appendixOpen) {
      if (e.key >= '1' && e.key <= '5') setAppendix(true, `a${e.key}`);
      return;
    }
    if (e.key === ' ' || e.key === 'ArrowRight' || e.key === 'PageDown') { e.preventDefault(); next(); }
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp' || e.key === 'Backspace') { e.preventDefault(); prev(); }
    else if (e.key >= '1' && e.key <= String(acts.length)) {
      goTo(acts[parseInt(e.key, 10) - 1].startIdx, true);
    }
  });

  function formatClock(ms) {
    const sec = Math.floor(ms / 1000);
    return `${String(Math.floor(sec / 60)).padStart(2, '0')}:${String(sec % 60).padStart(2, '0')} / 05:00`;
  }
  timerToggle.addEventListener('click', () => {
    if (state.timerRunning) {
      state.timerElapsed += performance.now() - state.timerStart;
      state.timerRunning = false;
      timerToggle.textContent = 'Start';
    } else {
      state.timerStart = performance.now();
      state.timerRunning = true;
      timerToggle.textContent = 'Pause';
    }
  });
  timerReset.addEventListener('click', () => {
    state.timerRunning = false;
    state.timerElapsed = 0;
    timerToggle.textContent = 'Start';
    notesTimer.textContent = formatClock(0);
  });

  setInterval(() => {
    if (state.timerRunning) {
      notesTimer.textContent = formatClock(state.timerElapsed + (performance.now() - state.timerStart));
    }
  }, 250);

  function applyHash() {
    const h = window.location.hash;
    const am = h.match(/^#appendix\/(a[1-5])$/);
    if (am) { setAppendix(true, am[1]); return; }
    const bm = h.match(/^#beat\/(\d+)$/);
    if (bm) { setAppendix(false); goTo(parseInt(bm[1], 10) - 1, true); return; }
    goTo(0, true);
  }

  window.addEventListener('hashchange', applyHash);
  window.addEventListener('resize', () => {
    if (state.appendixOpen && window.DECK_SCENES) {
      window.DECK_SCENES.render(performance.now(), state);
    }
  });

  window.DECK_API = {
    goTo: (idx, playMotion = false) => goTo(idx, playMotion),
    setAppendix,
    toggleNotes,
    setClipMode: (mode) => playAppendixA1(mode, false),
    getState: () => ({ ...state, total })
  };

  typesetMath(appendixDrawer);
  applyHash();
})();
