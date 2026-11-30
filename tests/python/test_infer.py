"""Edge cases of the inference functions."""

import math
import pathlib

import numpy as np
import pytest

import histopresto
from histopresto import infer

REPO = pathlib.Path(__file__).parents[2]


def test_yields_without_covariance():
    model = histopresto.Model(histopresto.parse_workspace((REPO / "js/app/examples/search.json").read_text()), 0)
    base = infer.fit(model, model.likelihood(model.observed))
    expected = infer.yields(model, base.pars, base)
    base.cov = None
    out = infer.yields(model, base.pars, base)
    for a, b in zip(out.channels, expected.channels, strict=True):
        assert a.sum == b.sum
        assert math.isnan(a.sum_unc) and all(math.isnan(u) for u in a.total_unc) and all(math.isnan(s.sum_unc) for s in a.samples)


def test_lone_gammas():
    model = histopresto.Model(histopresto.parse_workspace((REPO / "tests/cross/lone_gammas.json").read_text()), 0)
    # stat_B and shape_B share their bins, k is also a normfactor
    assert [name for name, lone in zip(model.names, model.lone_gamma) if lone] == ["stat_A[0]", "stat_A[1]", "stat_A[2]"]


@pytest.mark.parametrize("path", ["tests/cross/lone_gammas.json", "js/app/examples/search.json", "tests/reference/workspaces/large.json", "tests/reference/workspaces/everything.json"])
def test_grouped_hessian(path):
    """shifting the lone gammas at once gives the same second derivatives as one parameter at a time"""
    model = histopresto.Model(histopresto.parse_workspace((REPO / path).read_text()), 0)
    lik = model.likelihood(model.observed)
    base = infer.fit(model, lik)
    assert base.status.converged
    steps = infer._step_size(model, base.pars, base.inner)
    H = infer.hessian(lik, base.pars, base.inner, steps, group=model.lone_gamma[base.inner])
    expected = infer.hessian(lik, base.pars, base.inner, steps)
    assert np.max(np.abs(H - expected)) <= 1e-7 * np.max(np.abs(expected))
    assert np.array_equal(H, H.T)
