// Node test for the explorer maths (run by tests/test_web.py::test_js): Wilson interval and paired power.
import assert from 'node:assert/strict';
import { mde, pairedVar, power, wilson } from './explorer_math.js';

const [lo, hi] = wilson(0.5, 10, 1.96);
assert.ok(Math.abs(lo - 0.2366) < 1e-3 && Math.abs(hi - 0.7634) < 1e-3);
assert.ok(Number.isNaN(pairedVar(0.9, 0.05, -0.9)));
// n = 1881 gives ~80% power for pa 0.75, delta 0.03, rho 0.4 (evalkit.core_stats.paired_n returns 1881)
assert.ok(Math.abs(power(1881, 0.75, 0.03, 0.4, 1.96) - 0.8) < 0.01);
assert.ok(mde(2000, 0.75, 0.4, 1.96) < mde(500, 0.75, 0.4, 1.96));
console.log('explorer ok');
