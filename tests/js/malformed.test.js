// Malformed workspaces are reported with a message, not a crash.
import test from "node:test";
import assert from "node:assert/strict";
import { Model, parseWorkspace } from "@histopresto/core";

const workspace = (channels, parameters = []) =>
  JSON.stringify({
    channels,
    observations: [{ name: "A", data: [10] }],
    measurements: [{ name: "meas", config: { poi: "mu", parameters } }],
    version: "1.0.0",
  });
const sample = (modifiers) => ({ name: "signal", data: [8], modifiers });
const mu = { name: "mu", type: "normfactor", data: null };

test("channel or sample that is null", () => {
  const good = { name: "A", samples: [sample([mu])] };
  assert.throws(() => parseWorkspace(workspace([null, good])), /The workspace has problems:\n• a channel has no name$/);
  assert.throws(() => parseWorkspace(workspace([{ name: "A", samples: [null, sample([mu])] }])), /• a sample in channel "A" has no name/);
});

test("lumi without inits and bounds", () => {
  const lumi = { name: "lumi", type: "lumi", data: null };
  const ws = parseWorkspace(workspace([{ name: "A", samples: [sample([mu, lumi])] }], [{ name: "lumi", auxdata: [1], sigmas: [0.02] }]));
  assert.throws(() => new Model(ws, 0), /The luminosity parameter "lumi" needs inits, bounds, auxdata and sigmas/);
});
