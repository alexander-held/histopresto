"""Constraint of staterror modifiers: Gaussian as in pyhf, or Poisson where "staterror_constraints" says so
(same cases as tests/js/staterror.test.js)."""

import copy
import json
import pathlib

import numpy as np
import pytest

import histopresto

WORKSPACE = json.loads((pathlib.Path(__file__).parents[1] / "cross/poisson_staterror.json").read_text())


def build(ws):
    return histopresto.Model(histopresto.parse_workspace(ws), 0)


def changed(change):
    ws = copy.deepcopy(WORKSPACE)
    change(ws)
    return ws


def test_poisson_constraint():
    model = build(WORKSPACE)
    kinds = {s["name"]: s["kind"] for s in model.sets}
    assert [kinds[n] for n in ("stat_A", "stat_B", "stat_C")] == ["poisson", "poisson", "normal"]
    # samples that share the modifier: the uncertainty of their sum; bins without uncertainty are fixed
    stat_a = next(s for s in model.sets if s["name"] == "stat_A")
    assert stat_a["factors"] == pytest.approx([55**2 / 26, 46**2 / 17, 34**2 / 1], rel=1e-14)
    assert stat_a["aux"] == stat_a["factors"]
    stat_b = next(s for s in model.sets if s["name"] == "stat_B")
    assert stat_b["fixed"] == [False, True, False]
    assert stat_b["factors"] == pytest.approx([(20 / 3) ** 2, 1, 25], rel=1e-14)
    p = model.names.index("stat_A[0]")
    assert model.prefit_unc[p] == pytest.approx(26**0.5 / 55, rel=1e-14)


@pytest.mark.parametrize("constraints", [None, {}, {"stat_A": "gaussian", "unused": "poisson"}])
def test_gaussian_is_the_default(constraints):
    def change(ws):
        if constraints is None:
            del ws["staterror_constraints"]
        else:
            ws["staterror_constraints"] = constraints

    model = build(changed(change))
    assert all(s["kind"] == "normal" for s in model.sets if s["name"].startswith("stat_"))


def test_same_as_shapesys():
    """a Poisson staterror of one sample is a shapesys modifier"""

    def one_sample(type_):
        def change(ws):
            ws["channels"][0]["samples"][0]["modifiers"].pop()
            for channel in ws["channels"]:
                for sample in channel["samples"]:
                    for m in sample["modifiers"]:
                        if m["type"] == "staterror":
                            m["type"] = type_
            ws["staterror_constraints"] = {name: "poisson" for name in ("stat_A", "stat_B", "stat_C")}

        return build(changed(change))

    a, b = one_sample("staterror"), one_sample("shapesys")
    assert a.names == b.names
    assert list(a.fixed) == list(b.fixed)
    assert a.observed == pytest.approx(b.observed, rel=1e-13)
    assert a.prefit_unc == pytest.approx(b.prefit_unc, rel=1e-13)
    rng = np.random.default_rng(1)
    lik_a, lik_b = a.likelihood(a.observed), b.likelihood(b.observed)
    for _ in range(5):
        pars = np.where(a.fixed, a.init, a.init + rng.uniform(-0.3, 0.3, len(a.init)))
        assert a.expected_data(pars) == pytest.approx(b.expected_data(pars), rel=1e-13)
        grad_a, grad_b = np.zeros(len(pars)), np.zeros(len(pars))
        assert lik_a.value(pars, grad_a) == pytest.approx(lik_b.value(pars, grad_b), rel=1e-13)
        assert grad_a == pytest.approx(grad_b, rel=1e-10, abs=1e-10)


def test_settings():
    def configure(key):
        return changed(lambda ws: ws["measurements"][0]["config"]["parameters"].append({"name": "stat_C", key: [0.1, 0.2]}))

    assert next(s for s in build(configure("sigmas")).sets if s["name"] == "stat_C")["sigmas"] == [0.1, 0.2]
    with pytest.raises(ValueError, match='Parameter "stat_C" does not use the "factors" setting'):
        build(configure("factors"))
    poisson = changed(lambda ws: ws["staterror_constraints"].update(stat_C="poisson"))
    poisson["measurements"][0]["config"]["parameters"].append({"name": "stat_C", "sigmas": [0.1, 0.2]})
    with pytest.raises(ValueError, match='Parameter "stat_C" does not use the "sigmas" setting'):
        build(poisson)


def test_malformed():
    with pytest.raises(ValueError, match='• "staterror_constraints" is not an object'):
        build(changed(lambda ws: ws.update(staterror_constraints=["stat_A"])))
    with pytest.raises(ValueError, match='• the staterror constraint of "stat_A" is neither "gaussian" nor "poisson"'):
        build(changed(lambda ws: ws.update(staterror_constraints={"stat_A": "Poisson"})))


def test_combined():
    def part(names, name, ws=WORKSPACE):
        channels = [c for c in ws["channels"] if c["name"] in names]
        observations = [o for o in ws["observations"] if o["name"] in names]
        return {"name": name, "workspace": histopresto.parse_workspace({**ws, "channels": channels, "observations": observations})}

    whole = build(WORKSPACE)
    combined = histopresto.combine_workspaces([part("A", "a"), part("BC", "b")])
    assert combined["staterror_constraints"] == WORKSPACE["staterror_constraints"]
    model = histopresto.Model(combined, 0)
    assert model.names == whole.names
    assert model.likelihood(model.observed).value(model.init) == whole.likelihood(whole.observed).value(whole.init)

    # one name with different constraints; a workspace that does not give one has a Gaussian constraint
    def rename(ws):
        ws["channels"][2]["samples"][0]["modifiers"][0]["name"] = "stat_A"

    renamed = changed(rename)
    assert histopresto.combine_workspaces([part("A", "a"), part("C", "b", renamed)])["staterror_constraints"] == {"stat_A": "poisson"}
    del renamed["staterror_constraints"]
    with pytest.raises(ValueError, match='The staterror modifier "stat_A" has a Poisson constraint in a and a Gaussian constraint in b.'):
        histopresto.combine_workspaces([part("A", "a"), part("C", "b", renamed)])
    without = changed(lambda ws: ws.pop("staterror_constraints"))
    assert histopresto.combine_workspaces([part("A", "a", without), part("C", "b", renamed)])["staterror_constraints"] == {"stat_A": "gaussian"}
