// Maths for the error-bar explorer (pure functions, tested by explorer.test.mjs). Same formulas as
// evalkit.core_stats: Wilson interval and the normal-approximation power of a paired comparison.

export const Z = { 0.9: 1.6449, 0.95: 1.96, 0.99: 2.5758 };

function erf(x) { // Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7)
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x >= 0 ? y : -y;
}
export const Phi = x => 0.5 * (1 + erf(x / Math.SQRT2));

export function wilson(p, n, z) {
  const den = 1 + z * z / n, mid = (p + z * z / (2 * n)) / den;
  const half = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den;
  return [mid - half, mid + half];
}

// Variance of one item's paired difference for accuracies pa, pa + d and phi correlation rho (NaN if impossible).
export function pairedVar(pa, d, rho) {
  const pb = pa + d, p11 = pa * pb + rho * Math.sqrt(pa * (1 - pa) * pb * (1 - pb));
  const p10 = pa - p11, p01 = pb - p11;
  if (p10 < -1e-12 || p01 < -1e-12 || 1 - p11 - p10 - p01 < -1e-12) return NaN;
  return p10 + p01 - (p10 - p01) ** 2;
}

export function power(n, pa, d, rho, z) {
  const v = pairedVar(pa, d, rho);
  if (!(v > 0)) return NaN;
  const s = Math.abs(d) * Math.sqrt(n / v);
  return Phi(s - z) + Phi(-s - z);
}

export function mde(n, pa, rho, z, target = 0.8) {
  for (let d = 0.0005; d < 1 - pa; d += 0.0005) { if (power(n, pa, d, rho, z) >= target) return d; }
  return NaN;
}
