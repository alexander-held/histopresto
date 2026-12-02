// Second derivatives with a group of parameters shifted at once: same matrix as one at a time, from fewer calls.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { Model, hessian, infer, parseWorkspace } from "@histopresto/core";

const read = (file) => fs.readFileSync(new URL(`../../${file}`, import.meta.url), "utf8");

function close(H, expected, tolerance) {
  const scale = Math.max(...expected.map(Math.abs));
  H.forEach((v, i) => assert.ok(Math.abs(v - expected[i]) <= tolerance * scale, `element ${i}: ${v}, expected ${expected[i]}`));
}

test("grouped parameters of a function", () => {
  // x0 and x1 have no mixed second derivative; defined for x0 >= 0 only
  let calls = 0;
  const fg = (x, g) => {
    calls++;
    if (x[0] < 0) return Infinity;
    g[0] = 3 * x[0] ** 2 + x[2];
    g[1] = 6 * x[1] + 2 * x[2];
    g[2] = x[0] + 2 * x[1] + 4 * x[2] ** 3;
    return x[0] ** 3 + 3 * x[1] ** 2 + x[0] * x[2] + 2 * x[1] * x[2] + x[2] ** 4;
  };
  const idx = [0, 1, 2];
  const steps = [1e-4, 2e-4, 1e-4];
  const H = hessian(fg, Float64Array.of(1, 2, 3), idx, steps, [1, 1, 0]);
  assert.equal(calls, 4);
  close(H, [6, 0, 1, 0, 6, 2, 1, 2, 108], 1e-7);
  assert.equal(H[1], 0);
  // the group steps out of the range where the function is defined: one at a time, as without a group
  calls = 0;
  const edge = Float64Array.of(0, 2, 3);
  const fallback = hessian(fg, edge, idx, steps, [1, 1, 0]);
  assert.equal(calls, 2 + 7);
  assert.deepEqual(fallback, hessian(fg, edge, idx, steps));
});

test("lone gammas of a model", async () => {
  const model = new Model(parseWorkspace(read("tests/cross/lone_gammas.json")), 0);
  // stat_B and shape_B share their bins, k is also a normfactor
  assert.deepEqual(model.names.filter((_, p) => model.loneGamma[p]).sort(), ["free_E[0]", "free_E[1]", "shape_D[0]", "shape_D[1]", "stat_A[0]", "stat_A[1]", "stat_A[2]"]);
  for (const file of ["tests/cross/lone_gammas.json", "js/app/examples/search.json", "tests/reference/workspaces/large.json", "tests/reference/workspaces/everything.json", "tests/cross/poisson_staterror.json"]) {
    const m = new Model(parseWorkspace(read(file)), 0);
    const lik = m.likelihood(m.observed);
    const base = await infer.fit(m, lik);
    assert.ok(base.status.converged, file);
    const idx = Array.from(base.inner);
    const steps = idx.map((p) => 1e-4 * (m.prefitUnc[p] > 0 ? m.prefitUnc[p] : Math.max(Math.abs(base.pars[p]), 1)));
    const group = idx.map((p) => m.loneGamma[p]);
    let calls = 0;
    const fg = (x, g) => (calls++, lik.value(x, g));
    const H = hessian(fg, base.pars, idx, steps, group);
    const lone = group.reduce((a, b) => a + b, 0);
    assert.equal(calls, 2 * (idx.length - lone) + (lone ? 2 : 0), file);
    close(H, hessian(lik.value, base.pars, idx, steps), 1e-7);
  }
});
