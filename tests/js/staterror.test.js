// Constraint of staterror modifiers: Gaussian as in pyhf, or Poisson where "staterror_constraints" says so.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { Model, parseWorkspace, combineWorkspaces } from "@histopresto/core";

const WORKSPACE = fs.readFileSync(new URL("../cross/poisson_staterror.json", import.meta.url), "utf8");
const build = (ws) => new Model(parseWorkspace(ws), 0);
const changed = (change) => {
  const ws = JSON.parse(WORKSPACE);
  change(ws);
  return ws;
};
const set = (model, name) => model.sets.find((s) => s.name === name);
const close = (a, b, tolerance, label) => {
  assert.equal(a.length, b.length, label);
  a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) <= tolerance * Math.max(Math.abs(v), Math.abs(b[i]), 1e-300) || Math.abs(v - b[i]) <= 1e-10, `${label} ${i}: ${v}, ${b[i]}`));
};

test("Poisson constraint", () => {
  const model = build(WORKSPACE);
  assert.deepEqual(["stat_A", "stat_B", "stat_C"].map((n) => set(model, n).kind), ["poisson", "poisson", "normal"]);
  // samples that share the modifier: the uncertainty of their sum; bins without uncertainty are fixed
  close(set(model, "stat_A").factors, [55 ** 2 / 26, 46 ** 2 / 17, 34 ** 2 / 1], 1e-14, "stat_A");
  assert.deepEqual(set(model, "stat_A").aux, set(model, "stat_A").factors);
  assert.deepEqual(set(model, "stat_B").fixed, [false, true, false]);
  close(set(model, "stat_B").factors, [(20 / 3) ** 2, 1, 25], 1e-14, "stat_B");
  close([model.prefitUnc[model.names.indexOf("stat_A[0]")]], [Math.sqrt(26) / 55], 1e-14, "prefit");
});

test("Gaussian is the default", () => {
  for (const constraints of [undefined, {}, { stat_A: "gaussian", unused: "poisson" }]) {
    const model = build(changed((ws) => (ws.staterror_constraints = constraints)));
    assert.ok(model.sets.filter((s) => s.name.startsWith("stat_")).every((s) => s.kind === "normal"));
  }
});

test("a Poisson staterror of one sample is a shapesys modifier", () => {
  const oneSample = (type) =>
    build(
      changed((ws) => {
        ws.channels[0].samples[0].modifiers.pop();
        for (const channel of ws.channels) for (const sample of channel.samples) for (const m of sample.modifiers) if (m.type === "staterror") m.type = type;
        ws.staterror_constraints = { stat_A: "poisson", stat_B: "poisson", stat_C: "poisson" };
      }),
    );
  const a = oneSample("staterror");
  const b = oneSample("shapesys");
  assert.deepEqual(a.names, b.names);
  assert.deepEqual(a.fixed, b.fixed);
  close(a.observed, b.observed, 1e-13, "data");
  close(a.prefitUnc, b.prefitUnc, 1e-13, "prefit");
  const likA = a.likelihood(a.observed);
  const likB = b.likelihood(b.observed);
  for (let k = 0; k < 5; k++) {
    const pars = a.init.map((v, p) => (a.fixed[p] ? v : v + 0.3 * Math.sin(7 * k + 3 * p + 1)));
    close(a.expectedData(pars), b.expectedData(pars), 1e-13, "expected data");
    const gradA = new Float64Array(pars.length);
    const gradB = new Float64Array(pars.length);
    close([likA.value(pars, gradA)], [likB.value(pars, gradB)], 1e-13, "-2lnL");
    close(gradA, gradB, 1e-10, "gradient");
  }
});

test("settings", () => {
  const configure = (key, constraint = "gaussian") =>
    changed((ws) => {
      ws.staterror_constraints.stat_C = constraint;
      ws.measurements[0].config.parameters.push({ name: "stat_C", [key]: [0.1, 0.2] });
    });
  assert.deepEqual(set(build(configure("sigmas")), "stat_C").sigmas, [0.1, 0.2]);
  assert.throws(() => build(configure("factors")), /Parameter "stat_C" does not use the "factors" setting/);
  assert.throws(() => build(configure("sigmas", "poisson")), /Parameter "stat_C" does not use the "sigmas" setting/);
});

test("malformed", () => {
  assert.throws(() => build(changed((ws) => (ws.staterror_constraints = ["stat_A"]))), /• "staterror_constraints" is not an object/);
  assert.throws(() => build(changed((ws) => (ws.staterror_constraints = { stat_A: "Poisson" }))), /• the staterror constraint of "stat_A" is neither "gaussian" nor "poisson"/);
});

test("combined", () => {
  const part = (names, name, ws = JSON.parse(WORKSPACE)) => ({
    name,
    workspace: parseWorkspace({ ...ws, channels: ws.channels.filter((c) => names.includes(c.name)), observations: ws.observations.filter((o) => names.includes(o.name)) }),
  });
  const whole = build(WORKSPACE);
  const combined = combineWorkspaces([part("A", "a"), part("BC", "b")]);
  assert.deepEqual(combined.staterror_constraints, JSON.parse(WORKSPACE).staterror_constraints);
  const model = new Model(combined, 0);
  assert.deepEqual(model.names, whole.names);
  assert.equal(model.likelihood(model.observed).value(model.init), whole.likelihood(whole.observed).value(whole.init));

  // one name with different constraints; a workspace that does not give one has a Gaussian constraint
  const renamed = changed((ws) => (ws.channels[2].samples[0].modifiers[0].name = "stat_A"));
  assert.deepEqual(combineWorkspaces([part("A", "a"), part("C", "b", renamed)]).staterror_constraints, { stat_A: "poisson" });
  delete renamed.staterror_constraints;
  assert.throws(() => combineWorkspaces([part("A", "a"), part("C", "b", renamed)]), /The staterror modifier "stat_A" has a Poisson constraint in a and a Gaussian constraint in b\./);
  const without = changed((ws) => delete ws.staterror_constraints);
  assert.deepEqual(combineWorkspaces([part("A", "a", without), part("C", "b", renamed)]).staterror_constraints, { stat_A: "gaussian" });
});
