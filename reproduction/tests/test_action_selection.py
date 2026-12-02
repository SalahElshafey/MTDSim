"""Characterises the original choose_action and proves the tracer replica is equivalent."""
import random

import numpy as np
import pytest


class FakeNetwork:
    """Counts inference calls and always prefers one action."""

    def __init__(self, preferred=3, size=5):
        self.calls = 0
        self.q = np.zeros((1, size))
        self.q[0, preferred] = 10.0

    def predict(self, inputs, verbose="auto"):
        self.calls += 1
        return self.q


STATE, SERIES = np.zeros(5), np.zeros(6)


def _original():
    from mtdnetwork.mtdai.mtd_ai import choose_action

    return choose_action


def test_epsilon_one_never_consults_the_network(seeded):
    network = FakeNetwork()
    actions = [_original()(STATE, SERIES, network, 5, 1.0) for _ in range(500)]
    assert network.calls == 0
    assert set(actions) == {0, 1, 2, 3, 4}


def test_epsilon_zero_always_uses_the_argmax(seeded):
    network = FakeNetwork(preferred=3)
    actions = [_original()(STATE, SERIES, network, 5, 0.0) for _ in range(200)]
    assert network.calls == 200
    assert set(actions) == {3}


def test_action_indices_stay_within_output_size(seeded):
    assert all(0 <= _original()(STATE, SERIES, FakeNetwork(), 5, 1.0) < 5 for _ in range(300))


@pytest.mark.parametrize("epsilon", [0.0, 0.3, 1.0])
def test_tracer_replica_matches_original_and_preserves_rng(tmp_path, epsilon):
    from run_eval import DecisionTracer

    def sequence(chooser):
        random.seed(11)
        np.random.seed(11)
        rng = np.random.default_rng(5)
        result = []
        for _ in range(300):
            network = FakeNetwork(preferred=int(rng.integers(5)))
            result.append(int(chooser(STATE, SERIES, network, 5, epsilon)))
        return result, random.random(), float(np.random.rand())

    class Clock:
        class env:
            now = 0.0

    tracer = DecisionTracer(tmp_path, 10, 0, False)
    tracer.op = Clock
    assert sequence(_original()) == sequence(tracer.choose_action)
