import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import power_split  # noqa: E402


def card(name, device, milliwatts):
    return {"instance": name, "device": device, "env": {"power_limit_mw": milliwatts}}


def test_only_devices_with_two_limits_are_split():
    found = power_split.groups([card("a", "a100", 500000), card("b", "a100", 400000), card("c", "a100", 500000),
                                card("d", "h100", 700000), card("e", "h100", 700000)])
    assert found == {"a100": {"400": ["b"], "500": ["a", "c"], "pooled": ["a", "b", "c"]}}


def test_a_card_without_a_power_limit_stops_the_split():
    with pytest.raises(SystemExit, match="no power limit"):
        power_split.groups([card("a", "a100", None)])
