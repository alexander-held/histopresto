"""Malformed workspaces are reported with a message, not a crash (same cases as tests/js/malformed.test.js)."""

import json

import pytest

import histopresto

MU = {"name": "mu", "type": "normfactor", "data": None}


def workspace(channels, parameters=()):
    return json.dumps(
        {
            "channels": channels,
            "observations": [{"name": "A", "data": [10]}],
            "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": list(parameters)}}],
            "version": "1.0.0",
        }
    )


def sample(modifiers):
    return {"name": "signal", "data": [8], "modifiers": modifiers}


def test_channel_or_sample_that_is_null():
    good = {"name": "A", "samples": [sample([MU])]}
    with pytest.raises(ValueError, match=r"The workspace has problems:\n• a channel has no name$"):
        histopresto.parse_workspace(workspace([None, good]))
    with pytest.raises(ValueError, match='• a sample in channel "A" has no name'):
        histopresto.parse_workspace(workspace([{"name": "A", "samples": [None, sample([MU])]}]))


def test_lumi_without_inits_and_bounds():
    lumi = {"name": "lumi", "type": "lumi", "data": None}
    ws = histopresto.parse_workspace(workspace([{"name": "A", "samples": [sample([MU, lumi])]}], [{"name": "lumi", "auxdata": [1], "sigmas": [0.02]}]))
    with pytest.raises(ValueError, match='The luminosity parameter "lumi" needs inits, bounds, auxdata and sigmas'):
        histopresto.Model(ws, 0)
