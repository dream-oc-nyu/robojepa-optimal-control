// Minimal deck controller: scale the 1920x1080 slides to the window, arrow keys / space / click to move,
// F for fullscreen, the slide number in the URL hash (#3), KaTeX for \( \) and \[ \].
(function () {
  const slides = Array.from(document.querySelectorAll('.slide'));
  let idx = Math.max(0, Math.min(slides.length - 1, (parseInt(location.hash.slice(1), 10) || 1) - 1));

  function fit() {
    const s = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
    slides.forEach((el) => { el.style.transform = `scale(${s}) translate(-50%, -50%)`; });
  }

  function show(i) {
    idx = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((el, k) => {
      el.classList.toggle('active', k === idx);
      el.querySelectorAll('video').forEach((v) => { if (k === idx) { v.currentTime = 0; v.play().catch(() => {}); } else v.pause(); });
    });
    const n = slides[idx].querySelector('.page-num');
    if (n) n.textContent = `${idx + 1} / ${slides.length}`;
    history.replaceState(null, '', `#${idx + 1}`);
  }

  window.addEventListener('keydown', (e) => {
    if (['ArrowRight', 'ArrowDown', ' ', 'PageDown'].includes(e.key)) { e.preventDefault(); show(idx + 1); }
    else if (['ArrowLeft', 'ArrowUp', 'PageUp'].includes(e.key)) { e.preventDefault(); show(idx - 1); }
    else if (e.key === 'Home') show(0);
    else if (e.key === 'End') show(slides.length - 1);
    else if (e.key === 'f' || e.key === 'F') {
      if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen();
    }
  });
  window.addEventListener('resize', fit);

  if (window.renderMathInElement) {
    window.renderMathInElement(document.body, {
      delimiters: [{ left: '\\[', right: '\\]', display: true }, { left: '\\(', right: '\\)', display: false }],
      throwOnError: false,
    });
  }
  fit();
  show(idx);
})();
