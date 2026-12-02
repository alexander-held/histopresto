// Reading and checking a pyhf workspace (JSON).

const MODIFIER_TYPES = ["histosys", "lumi", "normfactor", "normsys", "shapefactor", "shapesys", "staterror", "purefunc"];
const isNumber = (v) => typeof v === "number" && Number.isFinite(v);
const isNumberArray = (v, n) => Array.isArray(v) && v.every(isNumber) && (n === undefined || v.length === n);

// returns {channels, observations: {name: data}, measurements, bindings, staterror_constraints}; throws an Error listing what is wrong
function parseWorkspace(input) {
  let ws = input;
  if (typeof input === "string") {
    try {
      ws = JSON.parse(input);
    } catch (e) {
      throw new Error(`This is not valid JSON: ${e.message}`);
    }
  }
  const problems = [];
  const bad = (msg) => problems.push(msg);
  if (!ws || typeof ws !== "object" || !Array.isArray(ws.channels) || ws.channels.length === 0) {
    throw new Error('This does not look like a pyhf workspace: there is no "channels" list.');
  }
  if (!Array.isArray(ws.observations)) {
    throw new Error('This does not look like a pyhf workspace: there is no "observations" list. Model-only specifications without data are not supported.');
  }

  // bins of the first sample of a channel
  const firstData = (channel) => {
    const first = Array.isArray(channel.samples) ? channel.samples[0] : null;
    return first && Array.isArray(first.data) ? first.data : [];
  };

  const seenChannels = new Set();
  for (const channel of ws.channels) {
    const cn = channel && channel.name;
    if (typeof cn !== "string") {
      bad("a channel has no name");
      continue;
    }
    if (seenChannels.has(cn)) bad(`channel "${cn}" appears more than once`);
    seenChannels.add(cn);
    if (!Array.isArray(channel.samples) || channel.samples.length === 0) {
      bad(`channel "${cn}" has no samples`);
      continue;
    }
    const nBins = firstData(channel).length;
    const seenSamples = new Set();
    for (const sample of channel.samples) {
      const sn = sample && sample.name;
      const where = `sample "${sn}" in channel "${cn}"`;
      if (typeof sn !== "string") {
        bad(`a sample in channel "${cn}" has no name`);
        continue;
      }
      if (seenSamples.has(sn)) bad(`${where} appears more than once`);
      seenSamples.add(sn);
      if (!isNumberArray(sample.data) || sample.data.length === 0) {
        bad(`${where} has no numeric "data"`);
        continue;
      }
      if (sample.data.length !== nBins) bad(`${where} has ${sample.data.length} bins, other samples in this channel have ${nBins}`);
      if (!Array.isArray(sample.modifiers)) {
        bad(`${where} has no "modifiers" list`);
        continue;
      }
      const n = sample.data.length;
      for (const mod of sample.modifiers) {
        const label = `modifier "${mod && mod.name}" (${mod && mod.type}) of ${where}`;
        if (!mod || typeof mod.name !== "string" || !MODIFIER_TYPES.includes(mod.type)) {
          bad(`${label} has an unknown type; supported are ${MODIFIER_TYPES.join(", ")}`);
        } else if (mod.type === "normsys") {
          if (!mod.data || !isNumber(mod.data.hi) || !isNumber(mod.data.lo)) bad(`${label} needs data {hi, lo}`);
        } else if (mod.type === "histosys") {
          if (!mod.data || !isNumberArray(mod.data.hi_data, n) || !isNumberArray(mod.data.lo_data, n)) {
            bad(`${label} needs data {hi_data, lo_data} with ${n} bins each`);
          }
        } else if (mod.type === "staterror" || mod.type === "shapesys") {
          if (!isNumberArray(mod.data, n)) bad(`${label} needs a list of ${n} uncertainties as data`);
        }
      }
    }
  }

  const observations = {};
  for (const obs of ws.observations) {
    if (!obs || typeof obs.name !== "string" || !isNumberArray(obs.data)) bad("an observation has no name or no numeric data");
    else observations[obs.name] = obs.data;
  }
  for (const channel of ws.channels) {
    if (!channel || typeof channel.name !== "string" || !Array.isArray(channel.samples) || channel.samples.length === 0) continue;
    const obs = observations[channel.name];
    const nBins = firstData(channel).length;
    if (!obs) bad(`there is no observation for channel "${channel.name}"`);
    else if (obs.length !== nBins) bad(`the observation for channel "${channel.name}" has ${obs.length} bins, the samples have ${nBins}`);
  }

  let measurements = ws.measurements;
  if (!Array.isArray(measurements) || measurements.length === 0) {
    measurements = [{ name: "default", config: { poi: "", parameters: [] } }];
  }
  measurements = measurements.map((m, i) => {
    const config = (m && m.config) || {};
    const parameters = Array.isArray(config.parameters) ? config.parameters : [];
    for (const p of parameters) {
      if (!p || typeof p.name !== "string") bad(`a parameter configuration in measurement ${i} has no name`);
    }
    return {
      name: m && typeof m.name === "string" ? m.name : `measurement ${i}`,
      config: { poi: typeof config.poi === "string" ? config.poi : "", parameters },
    };
  });

  // expressions for purefunc modifiers
  const bindings = ws.bindings === undefined ? [] : ws.bindings;
  if (!Array.isArray(bindings)) bad('"bindings" is not a list');
  else {
    for (const b of bindings) {
      const ok = b && Array.isArray(b.names) && b.names.length > 0 && b.names.every((n) => typeof n === "string");
      if (!ok || typeof b.expression !== "string" || typeof b.language !== "string") bad('a binding needs a list of "names", an "expression" and a "language"');
    }
  }

  // constraint of staterror modifiers by name, "gaussian" (as in pyhf, the default) or "poisson"
  const staterrorConstraints = ws.staterror_constraints === undefined ? {} : ws.staterror_constraints;
  if (!staterrorConstraints || typeof staterrorConstraints !== "object" || Array.isArray(staterrorConstraints)) bad('"staterror_constraints" is not an object');
  else {
    for (const [name, kind] of Object.entries(staterrorConstraints)) {
      if (kind !== "gaussian" && kind !== "poisson") bad(`the staterror constraint of "${name}" is neither "gaussian" nor "poisson"`);
    }
  }

  if (problems.length) {
    const shown = problems.slice(0, 8).map((p) => `• ${p}`);
    if (problems.length > 8) shown.push(`• … and ${problems.length - 8} more`);
    throw new Error(`The workspace has problems:\n${shown.join("\n")}`);
  }
  return { channels: ws.channels, observations, measurements, bindings, staterror_constraints: staterrorConstraints };
}

// Combines parsed workspaces into one, like pyhf's Workspace.combine: every channel may be in one workspace only.
// Measurements with the same name are merged, as are identical bindings and staterror constraints; where workspaces configure a parameter
// or the POI differently, the first one counts and a note says so. Measurements that set nothing are left out
// if there are others (parseWorkspace adds one to a workspace without measurements).
// parts: [{name, workspace}], name is only for messages; returns a workspace like parseWorkspace, with a list of notes
function combineWorkspaces(parts) {
  if (parts.length === 1) return { ...parts[0].workspace, notes: [] };
  const channels = [];
  const observations = {};
  const owner = {};
  for (const { name, workspace } of parts) {
    for (const channel of workspace.channels) {
      if (channel.name in owner) throw new Error(`Channel "${channel.name}" is in both ${owner[channel.name]} and ${name}; workspaces can only be combined if their channels differ.`);
      owner[channel.name] = name;
      channels.push(channel);
      observations[channel.name] = workspace.observations[channel.name];
    }
  }

  const canonical = (v) => JSON.stringify(v, (k, x) => (x && typeof x === "object" && !Array.isArray(x) ? Object.fromEntries(Object.entries(x).sort(([a], [b]) => (a < b ? -1 : 1))) : x));
  const merged = new Map(); // measurement name -> {poi, parameters: Map, differing: Set, pois: Set, count}
  let defining = 0; // workspaces with a measurement that sets something
  for (const { workspace } of parts) {
    const own = workspace.measurements.filter((m) => m.config.poi || m.config.parameters.length);
    if (own.length) defining++;
    for (const m of own) {
      if (!merged.has(m.name)) merged.set(m.name, { poi: "", parameters: new Map(), differing: new Set(), pois: new Set(), count: 0 });
      const into = merged.get(m.name);
      into.count++;
      if (m.config.poi) {
        into.pois.add(m.config.poi);
        if (!into.poi) into.poi = m.config.poi;
      }
      for (const p of m.config.parameters) {
        const known = into.parameters.get(p.name);
        if (!known) into.parameters.set(p.name, p);
        else if (canonical(known) !== canonical(p)) into.differing.add(p.name);
      }
    }
  }
  const notes = [];
  const measurements = [];
  for (const [name, m] of merged) {
    measurements.push({ name, config: { poi: m.poi, parameters: [...m.parameters.values()] } });
    if (m.pois.size > 1) notes.push(`The workspaces name different parameters of interest for measurement "${name}" (${[...m.pois].join(", ")}); ${m.poi} is used.`);
    if (m.differing.size) {
      const shown = [...m.differing].slice(0, 10).join(", ") + (m.differing.size > 10 ? ` and ${m.differing.size - 10} more` : "");
      notes.push(`The workspaces configure ${m.differing.size === 1 ? "a parameter" : `${m.differing.size} parameters`} of measurement "${name}" differently (${shown}); the settings of the first of these workspaces are used.`);
    }
  }
  if ([...merged.values()].some((m) => m.count < defining)) notes.push(`The workspaces have measurements with different names, which are not merged: each one only has the settings of the workspaces that define it.`);

  const bindings = [];
  const bound = new Map(); // name -> {key, name of the workspace}
  for (const { name, workspace } of parts) {
    for (const b of workspace.bindings) {
      const key = canonical(b);
      if (b.names.every((n) => bound.has(n) && bound.get(n).key === key)) continue;
      const clash = b.names.find((n) => bound.has(n));
      if (clash !== undefined) throw new Error(`The binding "${clash}" is defined differently in ${bound.get(clash).name} and ${name}.`);
      for (const n of b.names) bound.set(n, { key, name });
      bindings.push(b);
    }
  }
  // a staterror modifier that several workspaces use needs the same constraint in all of them
  const constraints = new Map(); // staterror name -> {kind, name of the workspace}
  const capital = (s) => s[0].toUpperCase() + s.slice(1);
  for (const { name, workspace } of parts) {
    const own = workspace.staterror_constraints || {};
    for (const channel of workspace.channels) {
      for (const sample of channel.samples) {
        for (const m of sample.modifiers) {
          if (m.type !== "staterror") continue;
          const kind = Object.hasOwn(own, m.name) ? own[m.name] : "gaussian";
          if (!constraints.has(m.name)) constraints.set(m.name, { kind, name });
          const known = constraints.get(m.name);
          if (known.kind !== kind) throw new Error(`The staterror modifier "${m.name}" has a ${capital(known.kind)} constraint in ${known.name} and a ${capital(kind)} constraint in ${name}.`);
        }
      }
    }
  }
  return {
    channels,
    observations,
    measurements: measurements.length ? measurements : parts[0].workspace.measurements,
    bindings,
    staterror_constraints: Object.fromEntries([...constraints].map(([name, c]) => [name, c.kind])),
    notes,
  };
}

export { MODIFIER_TYPES, parseWorkspace, combineWorkspaces };
