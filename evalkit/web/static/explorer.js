// Error-bar explorer: a live, in-browser calculator for how big an eval must be (Wilson interval for one model,
// paired-comparison power and minimum detectable effect), redrawn as the sliders move. Works on the static site.
import { $, $$, app, esc, route, tip } from './core.js';
import { plotSvg } from './plot.js';
import { Z, mde, power, wilson } from './explorer_math.js';

const slider = (id, label, min, max, step, val, help) => `<div class="ctl"><label for="${id}">${label} <b id="${id}-v"></b> ${tip(help)}</label>
  <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"></div>`;

route('explorer', () => {
  app().innerHTML = `<p class="kicker">interactive · runs in your browser</p><h1>Error-bar explorer</h1>
    <p class="lead">How many questions does an eval need? Move the sliders to see the 95% interval on one model's accuracy and
      the power to detect a difference between two models answered on the same items.</p>
    <div class="side"><div class="panel">
      ${slider('n', 'Items', 20, 5000, 10, 300, 'Number of questions in the eval set.')}
      ${slider('pa', 'Accuracy of model A', 0.05, 0.95, 0.01, 0.75, 'True accuracy of the baseline model.')}
      ${slider('d', 'Difference B - A', 0.005, 0.2, 0.005, 0.03, 'The true gain you hope to detect.')}
      ${slider('rho', 'Outcome correlation', 0, 0.9, 0.05, 0.4, 'How much the two models succeed on the same items (phi correlation). Same-family models: often 0.3-0.6.')}
      <div class="ctl"><label for="conf">Confidence ${tip('Two-sided confidence level (1 - significance level).')}</label>
        <select id="conf"><option>0.9</option><option selected>0.95</option><option>0.99</option></select></div>
      <p class="small mute">Same formulas as the <a href="#/tool/power_analysis">power_analysis</a> and
        <a href="#/tool/accuracy_ci">accuracy_ci</a> tools (normal approximation; the tools add a simulation check).</p>
    </div><div><div class="tiles" id="ex-tiles"></div><div id="ex-plot"></div><div id="ex-plot2"></div></div></div>`;
  const draw = () => {
    const v = id => +$('#' + id).value;
    const n = v('n'), pa = v('pa'), d = Math.min(v('d'), 0.99 - pa), rho = v('rho'), z = Z[$('#conf').value];
    ['n', 'pa', 'd', 'rho'].forEach(id => { $('#' + id + '-v').textContent = $('#' + id).value; });
    const [lo, hi] = wilson(pa, n, z), pw = power(n, pa, d, rho, z), m = mde(n, pa, rho, z, 0.8);
    const tile = (val, lab, help) => `<div class="tile"><b>${esc(val)}</b><span>${lab} ${tip(help)}</span></div>`;
    $('#ex-tiles').innerHTML = tile(`±${((hi - lo) / 2).toFixed(3)}`, "half-width of A's interval", 'Wilson interval for accuracy A with this many items.')
      + tile(isNaN(pw) ? 'n/a' : pw.toFixed(2), 'power for the difference', 'Chance a paired test finds the difference if it is real. 0.8 is the usual target.')
      + tile(isNaN(m) ? 'n/a' : m.toFixed(3), 'detectable difference (80% power)', 'Smaller true gains are mostly invisible at this size.');
    const ns = Array.from({ length: 60 }, (_, i) => Math.round(20 * Math.pow(250, i / 59)));
    $('#ex-plot').innerHTML = '<h3>Power against eval size</h3>' + plotSvg({ logx: true, xlabel: 'items', ylabel: 'power', series: [
      { name: `difference ${d.toFixed(3)}, rho ${rho}`, x: ns, y: ns.map(k => power(k, pa, d, rho, z)), kind: 'line' },
      { name: 'rho = 0 (unrelated models)', x: ns, y: ns.map(k => power(k, pa, d, 0, z)), kind: 'line', dash: true },
      { name: 'your n', x: [n, n], y: [0, 1], kind: 'line', color: 'var(--accent3)' }] });
    $('#ex-plot2').innerHTML = '<h3>Interval half-width against eval size</h3>' + plotSvg({ logx: true, xlabel: 'items', ylabel: '± accuracy', series: [
      { name: `accuracy ${pa}`, x: ns, y: ns.map(k => { const [a, b] = wilson(pa, k, z); return (b - a) / 2; }), kind: 'line' }] });
  };
  $$('#app input, #app select').forEach(e => e.addEventListener('input', draw));
  draw();
});
