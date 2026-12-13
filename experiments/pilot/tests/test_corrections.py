"""
Tests for the corrections. Run from the repository root:

    python -m pytest experiments/pilot/tests -q

The original behaviour (all corrections off) is covered by reproduction/tests.
"""
import random
from collections import deque

import numpy as np
import pytest
import simpy

FEATURES = {
    "static": ["host_compromise_ratio", "attack_path_exposure", "overall_asr_avg", "roa", "risk"],
    "time": ["mtd_freq", "overall_mttc_avg", "time_since_last_mtd", "shortest_path_variability", "ip_variability", "attack_type"],
}


def _small_world(seed=3):
    from mtdnetwork.component.adversary import Adversary
    from mtdnetwork.component.time_network import TimeNetwork
    from mtdnetwork.data.constants import ATTACKER_THRESHOLD

    random.seed(seed)
    np.random.seed(seed)
    network = TimeNetwork(total_nodes=25)
    return network, Adversary(network=network, attack_threshold=ATTACKER_THRESHOLD)


def _strategies():
    from mtdnetwork.mtd.completetopologyshuffle import CompleteTopologyShuffle
    from mtdnetwork.mtd.ipshuffle import IPShuffle
    from mtdnetwork.mtd.osdiversity import OSDiversity
    from mtdnetwork.mtd.servicediversity import ServiceDiversity

    return [CompleteTopologyShuffle, IPShuffle, OSDiversity, ServiceDiversity]


class _Stop(Exception):
    pass


class _ScriptedNetwork:
    """Greedy Q-network whose argmax follows a script, then raises to end the test."""

    def __init__(self, script):
        self.script = list(script)
        self.index = 0

    def predict(self, inputs, verbose="auto"):
        if self.index >= len(self.script):
            raise _Stop
        q = np.zeros((1, 5))
        q[0, self.script[self.index]] = 1.0
        self.index += 1
        return q


def _operation(network, adversary, env, model, corrections, static_degrade_factor=2000, epsilon=0.0):
    from mtdnetwork.operation.attack_operation import AttackOperation
    from mtdnetwork.operation.mtd_ai_operation import MTDAIOperation
    from mtdnetwork.statistic.security_metric_statistics import SecurityMetricStatistics

    end_event = env.event()
    attack = AttackOperation(env=env, end_event=end_event, adversary=adversary, proceed_time=0)
    attack.proceed_attack()
    return MTDAIOperation(FEATURES, SecurityMetricStatistics(), env=env, end_event=end_event, network=network, scheme="mtd_ai",
                          attack_operation=attack, proceed_time=0, mtd_trigger_interval=100, custom_strategies=_strategies(),
                          adversary=adversary, main_network=model, epsilon=epsilon, attacker_sensitivity=1,
                          static_degrade_factor=static_degrade_factor, corrections=corrections)


def test_unknown_correction_is_rejected():
    from mtdnetwork.mtdai.mtd_ai import resolve_corrections

    with pytest.raises(ValueError):
        resolve_corrections({"no_action_wait": True})  # misspelt on purpose
    assert all(v is False for v in resolve_corrections(None).values())


def test_logged_choice_uses_the_same_random_draws_as_the_original(seeded):
    from mtdnetwork.mtdai.mtd_ai import choose_action, choose_action_logged

    state, series = np.zeros(5), np.zeros(6)
    script = [3, 1, 0, 4, 2, 2, 1, 0, 3, 4]
    random.seed(11); np.random.seed(11)
    original = [int(choose_action(state, series, _ScriptedNetwork(script[i:]), 5, 0.5)) for i in range(len(script))]
    after_original = (random.random(), np.random.rand())
    random.seed(11); np.random.seed(11)
    logged = [choose_action_logged(state, series, _ScriptedNetwork(script[i:]), 5, 0.5)[0] for i in range(len(script))]
    after_logged = (random.random(), np.random.rand())
    assert logged == original
    assert after_logged == after_original


def test_defaults_keep_the_original_same_time_loop():
    network, adversary = _small_world()
    env = simpy.Environment()
    operation = _operation(network, adversary, env, _ScriptedNetwork([0] * 30), corrections=None)
    operation.proceed_mtd()
    with pytest.raises(_Stop):
        env.run(until=500)
    assert env.now == 0


def test_no_action_waits_and_time_advances():
    network, adversary = _small_world()
    env = simpy.Environment()
    operation = _operation(network, adversary, env, _ScriptedNetwork([0] * 200),
                           corrections={"no_action_waits": True, "log_decisions": True})
    operation.proceed_mtd()
    env.run(until=1000)
    log = operation.decision_log
    assert len(log) >= 2
    assert all(d["action"] == 0 and d["outcome"] == "wait" and d["branch"] == "greedy" for d in log)
    times = [d["sim_time"] for d in log]
    assert all(later > earlier for earlier, later in zip(times, times[1:]))  # one decision per interval
    assert len(network.get_mtd_stats().get_record()) == 0  # waiting deploys nothing


def test_register_once_leaves_no_leftover_queue_entry():
    network, adversary = _small_world()
    env = simpy.Environment()
    operation = _operation(network, adversary, env, _ScriptedNetwork([2]),
                           corrections={"register_once": True, "log_decisions": True})
    operation.proceed_mtd()
    with pytest.raises(_Stop):
        env.run(until=1000)
    assert len(network.get_mtd_queue()) == 0
    first = operation.decision_log[0]
    assert first["proposed_mtd"] == first["triggered_mtd"] == "IPShuffle"


def test_bounded_override_only_draws_real_strategies():
    network, adversary = _small_world()
    env = simpy.Environment()
    # A negative factor forces the override at every decision; the model is never asked.
    operation = _operation(network, adversary, env, _ScriptedNetwork([]), static_degrade_factor=-1,
                           corrections={"bounded_override": True, "log_decisions": True})
    operation.proceed_mtd()
    env.run(until=3000)
    log = operation.decision_log
    assert len(log) >= 10
    assert all(d["branch"] == "override" and 1 <= d["action"] <= 4 for d in log)


def test_training_stores_a_transition_for_waiting():
    from mtdnetwork.operation.attack_operation import AttackOperation
    from mtdnetwork.operation.mtd_ai_training import MTDAITraining
    from mtdnetwork.statistic.security_metric_statistics import SecurityMetricStatistics

    network, adversary = _small_world()
    env = simpy.Environment()
    end_event = env.event()
    attack = AttackOperation(env=env, end_event=end_event, adversary=adversary, proceed_time=0)
    attack.proceed_attack()
    memory = deque(maxlen=2000)
    training = MTDAITraining(SecurityMetricStatistics(), FEATURES, env=env, end_event=end_event, network=network,
                             attack_operation=attack, scheme="mtd_ai", adversary=adversary, proceed_time=0,
                             mtd_trigger_interval=100, custom_strategies=_strategies(),
                             main_network=_ScriptedNetwork([0] * 200), target_network=None, memory=memory,
                             gamma=0.95, epsilon=0.0, epsilon_min=0.01, epsilon_decay=0.995,
                             train_start=10 ** 6, batch_size=32,  # no replay updates in this test
                             corrections={"no_action_waits": True, "single_policy_draw": True, "log_decisions": True})
    training.proceed_mtd()
    env.run(until=600)
    assert training.transitions_stored["wait"] >= 2
    assert len(memory) == training.transitions_stored["wait"]
    assert all(transition[2] == 0 for transition in memory)


class _LinearQNetwork:
    """Q-values are a fixed function of the static input, so targets do not depend on fit order. Records fit calls."""

    def __init__(self, scale):
        self.scale = scale
        self.fits = []

    def predict(self, inputs, verbose="auto"):
        static = np.asarray(inputs[0], dtype=float)
        return static.sum(axis=1, keepdims=True) * self.scale + np.arange(5)

    def fit(self, inputs, targets, **kwargs):
        self.fits.append(np.array(targets, dtype=float))


def _replay_memory(size=40):
    rng = np.random.default_rng(4)
    return deque(
        (rng.random(5), rng.random(6), int(rng.integers(5)), float(rng.normal()), rng.random(5), rng.random(6), bool(i % 7 == 0))
        for i in range(size)
    )


def _run_replay(batched):
    from mtdnetwork.mtdai.mtd_ai import replay

    main, target = _LinearQNetwork(1.0), _LinearQNetwork(0.5)
    random.seed(21)
    replay(_replay_memory(), main, target, batch_size=32, gamma=0.95, epsilon=0.0, epsilon_min=0.0, epsilon_decay=1.0,
           train_start=10, batched=batched)
    return main.fits


def test_batched_replay_fits_the_minibatch_in_one_call():
    fits = _run_replay(batched=True)
    assert len(fits) == 1
    assert fits[0].shape == (32, 5)


def test_batched_replay_targets_match_the_per_sample_update():
    per_sample = np.vstack(_run_replay(batched=False))
    batched = _run_replay(batched=True)[0]
    assert per_sample.shape == batched.shape == (32, 5)
    assert np.allclose(per_sample, batched)


# ---------------------------------------------------------------- second set of corrections
ALL = {"no_action_waits": True, "register_once": True, "bounded_override": True, "single_policy_draw": True,
       "terminal_transitions": True, "batched_replay": True, "log_decisions": True, "consistent_state": True,
       "scale_inputs": True, "decision_transitions": True, "fixed_reward": True}


def test_corrections_that_need_another_are_rejected_alone():
    from mtdnetwork.mtdai.mtd_ai import resolve_corrections

    with pytest.raises(ValueError, match="needs no_action_waits"):
        resolve_corrections({"decision_transitions": True})
    with pytest.raises(ValueError, match="needs decision_transitions"):
        resolve_corrections({"fixed_reward": True, "no_action_waits": True})
    assert resolve_corrections(ALL) == ALL


def _measurements(**changes):
    from mtdnetwork.mtdai.observation import STATIC_FEATURES, TIME_FEATURES

    values = {name: 0.0 for name in STATIC_FEATURES + TIME_FEATURES}
    values.update(changes)
    return values


def test_fixed_reward_reads_every_input_by_name():
    from mtdnetwork.mtdai.mtd_ai import security_reward

    before = _measurements(roa=1.0, risk=2.0)
    after = _measurements(roa=3.0, risk=5.0)  # ROA +0.2 and risk +0.3 on their scales of 10
    assert security_reward(before, after, action=0) == pytest.approx(-75 * 0.2 - 75 * 0.3)


def test_fixed_reward_charges_the_deploy_cost_only_for_deployments():
    from mtdnetwork.mtdai.mtd_ai import security_reward

    same = _measurements()
    assert security_reward(same, same, action=0, deploy_cost=2.5) == 0
    assert all(security_reward(same, same, action=a, deploy_cost=2.5) == -2.5 for a in (1, 2, 3, 4))


def test_observation_zeroes_unselected_inputs_and_scales_the_rest():
    from mtdnetwork.mtdai.observation import SCALED_MAX, observe

    static = {"host_compromise_ratio": 0.5, "attack_path_exposure": 0.4, "overall_asr_avg": 0.2, "roa": 900.0, "risk": 5.0}
    series = {"mtd_freq": 0.01, "overall_mttc_avg": 2.0, "time_since_last_mtd": 500.0, "shortest_path_variability": 3.0,
              "ip_variability": 1.0, "attack_type": 7}
    features = {"static": ["roa", "risk"], "time": ["time_since_last_mtd"]}
    raw_state, raw_series = observe(static, series, features)
    assert list(raw_state) == [0, 0, 0, 900.0, 5.0] and list(raw_series) == [0, 0, 500.0, 0, 0, 0]
    state, series_scaled = observe(static, series, features, scaled=True)
    assert list(state) == [0, 0, 0, SCALED_MAX, 0.5]  # ROA 900 / 10 is clipped
    assert list(series_scaled) == [0, 0, 0.25, 0, 0, 0]


def _training(model, corrections, memory, deploy_cost=0.0, interval=100):
    from mtdnetwork.operation.attack_operation import AttackOperation
    from mtdnetwork.operation.mtd_ai_training import MTDAITraining
    from mtdnetwork.statistic.security_metric_statistics import SecurityMetricStatistics

    network, adversary = _small_world()
    env = simpy.Environment()
    end_event = env.event()
    attack = AttackOperation(env=env, end_event=end_event, adversary=adversary, proceed_time=0)
    attack.proceed_attack()
    training = MTDAITraining(SecurityMetricStatistics(), FEATURES, env=env, end_event=end_event, network=network,
                             attack_operation=attack, scheme="mtd_ai", adversary=adversary, proceed_time=0,
                             mtd_trigger_interval=interval, custom_strategies=_strategies(), main_network=model,
                             target_network=None, memory=memory, gamma=0.95, epsilon=0.0, epsilon_min=0.01,
                             epsilon_decay=0.995, train_start=10 ** 6, batch_size=32,  # no replay updates
                             corrections=corrections, deploy_cost=deploy_cost)
    training.proceed_mtd()
    return env, training


def test_every_decision_gets_one_transition_including_suspended_deployments():
    script = [1, 1, 1, 0, 2, 0, 3, 4, 1, 1] * 4  # back-to-back topology shuffles get suspended
    memory = deque(maxlen=2000)
    env, training = _training(_ScriptedNetwork(script), ALL, memory)
    try:
        env.run(until=2500)
    except _Stop:
        pass
    # Every decision is closed by the next one, or as terminal when the network is compromised;
    # only a decision still waiting for its next decision has no transition yet.
    closed = training.decision_log[:-1] if training._pending is not None else training.decision_log
    assert len(closed) >= 10
    assert [t[2] for t in memory] == [d["action"] for d in closed]
    assert training.transitions_stored["wait"] == sum(1 for d in closed if d["action"] == 0)
    assert training.transitions_stored["mtd"] == sum(1 for d in closed if d["action"] > 0)
    assert sum(t[6] for t in memory) == training.transitions_stored["terminal"] <= 1


def test_deploy_cost_lowers_the_reward_of_deployments_only():
    script = [0, 2, 0, 2, 0, 2, 0, 2]
    rewards = {}
    for cost in (0.0, 10.0):
        memory = deque(maxlen=2000)
        env, _ = _training(_ScriptedNetwork(script), ALL, memory, deploy_cost=cost)
        random.seed(5); np.random.seed(5)
        with pytest.raises(_Stop):
            env.run(until=10 ** 6)
        rewards[cost] = [(t[2], t[3]) for t in memory]
    for (action, plain), (_, charged) in zip(rewards[0.0], rewards[10.0]):
        assert charged == pytest.approx(plain - (10.0 if action > 0 else 0.0))


def test_training_observation_is_the_evaluation_observation():
    from mtdnetwork.mtdai.observation import measure_features

    network, adversary = _small_world()
    env = simpy.Environment()
    env.run(until=1)
    for divisor in (1.0, 10.0):
        random.seed(2)
        static, series = measure_features(network, adversary, env.now, 1, mttc_divisor=divisor)
        assert set(static) == set(FEATURES["static"]) and set(series) == set(FEATURES["time"])


@pytest.mark.parametrize("baseline, allowed", [("always_deploy", {1, 2, 3, 4}), ("never_deploy", {0})])
def test_baselines_choose_only_their_actions(baseline, allowed):
    from mtdnetwork.operation.mtd_ai_operation import MTDAIOperation  # noqa: F401  (import check)

    network, adversary = _small_world()
    env = simpy.Environment()
    operation = _operation(network, adversary, env, _ScriptedNetwork([]), corrections=ALL)
    operation.baseline = baseline
    operation.proceed_mtd()
    env.run(until=3000)
    chosen = [d for d in operation.decision_log if d["branch"] == "baseline"]
    assert len(chosen) >= 5
    assert {d["action"] for d in chosen} <= allowed


def test_unknown_baseline_is_rejected():
    network, adversary = _small_world()
    with pytest.raises(ValueError):
        from mtdnetwork.operation.attack_operation import AttackOperation
        from mtdnetwork.operation.mtd_ai_operation import MTDAIOperation
        from mtdnetwork.statistic.security_metric_statistics import SecurityMetricStatistics

        env = simpy.Environment()
        attack = AttackOperation(env=env, end_event=env.event(), adversary=adversary, proceed_time=0)
        MTDAIOperation(FEATURES, SecurityMetricStatistics(), env=env, end_event=env.event(), network=network,
                       scheme="mtd_ai", attack_operation=attack, adversary=adversary, custom_strategies=_strategies(), mtd_trigger_interval=100,
                       main_network=None, epsilon=0.0, attacker_sensitivity=1, baseline="sometimes")
