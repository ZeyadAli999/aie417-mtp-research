import pytest

from mtp.overnight_training import learning_rate


def test_linear_rate_covers_every_planned_update():
    initial = 5e-5
    total = 4760
    rates = [learning_rate(initial, step, total) for step in range(total + 1)]
    assert rates[0] == initial
    assert rates[total // 2] == initial / 2
    assert rates[-2] == pytest.approx(initial / total)
    assert rates[-1] == 0
    assert all(a > b for a, b in zip(rates, rates[1:]))
