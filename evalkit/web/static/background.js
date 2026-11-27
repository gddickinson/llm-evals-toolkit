// Faint "results matrix" background: a sparse grid of item x model cells that slowly flip between right (accent)
// and wrong (accent2), like an eval being re-run. Cheap (redraws a few cells every ~120 ms); off under
// prefers-reduced-motion.
export function background(canvas) {
  if (!canvas || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const g = canvas.getContext('2d');
  const css = getComputedStyle(document.documentElement);
  const ok = css.getPropertyValue('--accent').trim() || '#c3ff3d';
  const bad = css.getPropertyValue('--accent2').trim() || '#ff3d8b';
  const S = 26;
  let cols = 0, cells = [];
  const draw = i => {
    const c = cells[i], x = (i % cols) * S, y = Math.floor(i / cols) * S;
    g.clearRect(x, y, S, S);
    if (!c.on) return;
    g.globalAlpha = 0.35; g.fillStyle = c.right ? ok : bad;
    g.fillRect(x + S / 2 - 2.5, y + S / 2 - 2.5, 5, 5);
    g.globalAlpha = 1;
  };
  const fit = () => {
    canvas.width = innerWidth; canvas.height = innerHeight;
    cols = Math.ceil(innerWidth / S);
    const rows = Math.ceil(innerHeight / S);
    cells = Array.from({ length: cols * rows }, () => ({ on: Math.random() < 0.12, right: Math.random() < 0.7 }));
    g.clearRect(0, 0, canvas.width, canvas.height);
    cells.forEach((c, i) => draw(i));
  };
  fit(); addEventListener('resize', fit);
  let last = 0;
  const tick = t => {
    requestAnimationFrame(tick);
    if (document.hidden || t - last < 120 || !cells.length) return;
    last = t;
    for (let k = 0; k < 6; k++) {
      const i = Math.floor(Math.random() * cells.length), c = cells[i];
      if (Math.random() < 0.5) c.on = Math.random() < 0.12; else c.right = Math.random() < 0.7;
      draw(i);
    }
  };
  requestAnimationFrame(tick);
}
