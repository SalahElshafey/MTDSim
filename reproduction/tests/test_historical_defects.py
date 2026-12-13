"""
Regression tests that PIN the current behaviour of the original code, defects included.
A failure here after a later fix is expected and means the behaviour changed.
"""
import heapq
import inspect
import random
import re
import textwrap

import numpy as np
import pandas as pd
import pytest
import simpy

from conftest import MODEL, REPO_ROOT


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


def _operation(network, adversary, env, end_event, network_model, epsilon):
    from mtdnetwork.operation.attack_operation import AttackOperation
    from mtdnetwork.operation.mtd_ai_operation import MTDAIOperation
    from mtdnetwork.statistic.security_metric_statistics import SecurityMetricStatistics

    attack = AttackOperation(env=env, end_event=end_event, adversary=adversary, proceed_time=0)
    attack.proceed_attack()
    features = {
        "static": ["host_compromise_ratio", "attack_path_exposure", "overall_asr_avg", "roa", "risk"],
        "time": ["mtd_freq", "overall_mttc_avg", "time_since_last_mtd", "shortest_path_variability", "ip_variability", "attack_type"],
    }
    return MTDAIOperation(features, SecurityMetricStatistics(), env=env, end_event=end_event, network=network, scheme="mtd_ai",
                          attack_operation=attack, proceed_time=0, mtd_trigger_interval=100, custom_strategies=_strategies(),
                          adversary=adversary, main_network=network_model, epsilon=epsilon, attacker_sensitivity=1, static_degrade_factor=2000)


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


def test_committed_evaluation_entry_point_crashes_without_strategy_forwarding(isolated_cwd):
    import run

    with pytest.raises(TypeError, match="NoneType"):
        run.mtd_ai_simulation(
            {"static": [], "time": []}, "crash_probe", str(MODEL), 0, 10, 25, new_network=True,
            mtd_interval=[100], network_size=[25], custom_strategies=_strategies(), static_degrade_factor=2000,
        )


def test_evaluation_entry_point_never_passes_epsilon():
    import run

    source = inspect.getsource(run.mtd_ai_simulation)
    assert "epsilon" not in source
    assert inspect.signature(run.execute_ai_model).parameters["epsilon"].default == 1.0


def test_network_size_is_only_a_result_label_for_ai_runs():
    import run

    source = inspect.getsource(run.mtd_ai_simulation)
    assert re.search(r"total_nodes\s*=\s*total_nodes", source)
    call = source[source.index("execute_ai_model("): source.index("evaluation.security_metrics_record")]
    assert "network_size" not in call


def test_no_operation_does_not_advance_simulated_time(isolated_cwd):
    network, adversary = _small_world()
    env = simpy.Environment()
    end_event = env.event()
    scripted = _ScriptedNetwork([0] * 50)
    operation = _operation(network, adversary, env, end_event, scripted, epsilon=0.0)
    operation.proceed_mtd()
    with pytest.raises(_Stop):
        env.run(until=500)
    assert env.now == 0
    assert scripted.index == 50
    assert len(network.get_mtd_stats().get_record()) == 0
    assert adversary.get_attack_stats().get_record().empty or len(adversary.get_compromised_hosts()) == 0


def test_every_chosen_mtd_is_registered_twice(isolated_cwd):
    network, adversary = _small_world()
    env = simpy.Environment()
    operation = _operation(network, adversary, env, env.event(), _ScriptedNetwork([1]), epsilon=0.0)
    queue = network.get_mtd_queue()
    operation._mtd_scheme.register_mtd(mtd_action=2)
    network.scorer.register_mtd(operation._mtd_scheme.register_mtd(2))
    assert len(queue) == 2
    assert {heapq.heappop(queue)[1].get_name() for _ in range(2)} == {"IPShuffle"}


def test_duplicate_registration_makes_every_second_decision_ignored(isolated_cwd):
    """
    Chosen actions 1,2,3,4 register as 1,1,3,3: the leftover queue entry blocks registration of
    decisions 2 and 4. Which copy later runs depends on resource timing, so only registration is pinned.
    """
    network, adversary = _small_world()
    env = simpy.Environment()
    operation = _operation(network, adversary, env, env.event(), _ScriptedNetwork([1, 2, 3, 4]), epsilon=0.0)
    registered = []
    original = operation._mtd_scheme.register_mtd

    def recording(mtd_action=None):
        registered.append(mtd_action)
        return original(mtd_action=mtd_action)

    operation._mtd_scheme.register_mtd = recording
    operation.proceed_mtd()
    with pytest.raises(_Stop):
        env.run(until=20000)
    assert registered == [1, 1, 3, 3]


def test_termination_ratio_parameter_is_ignored(isolated_cwd):
    from mtdnetwork.component.time_network import TimeNetwork

    network, _ = _small_world()
    assert "terminate_compromise_ratio" not in textwrap.dedent(inspect.getsource(TimeNetwork.__init__)).split("super().__init__")[1].split(")")[0]
    assert network.is_compromised(list(range(7))) is True   # 7/25 > 0.25
    assert network.is_compromised(list(range(6))) is False  # 6/25 < 0.25


def test_checkpoint_hcr_divides_by_checkpoint_not_by_hosts():
    source = (REPO_ROOT / "mtdnetwork/statistic/evaluation.py").read_text(encoding="utf-8")
    assert "host_comp_ratio = self.compromised_num(record=sub_record)/comp_num" in source


def test_time_to_compromise_output_is_mean_action_duration():
    source = (REPO_ROOT / "mtdnetwork/statistic/evaluation.py").read_text(encoding="utf-8")
    assert re.search(r"time_to_compromise = sub_record\[.*?\['duration'\]\.sum\(\) / len\(", source, re.S)


def test_reward_depends_on_the_selected_feature_list():
    from mtdnetwork.mtdai.mtd_ai import calculate_reward

    source = inspect.getsource(calculate_reward)
    assert "enumerate(static_features)" in source and "enumerate(time_features)" in source


# The controller inputs are measured in mtdnetwork/mtdai/observation.py, shared by training and evaluation.
def test_shortest_path_variability_uses_two_smallest_lengths_not_two_latest():
    source = (REPO_ROOT / "mtdnetwork/mtdai/observation.py").read_text(encoding="utf-8")
    assert "path_lengths = sorted(len(path) for path in network.scorer.shortest_path_record)" in source
    assert "abs(path_lengths[1] - path_lengths[0])" in source


def test_controller_hcr_is_a_sixty_unit_recent_window():
    from mtdnetwork.mtdai.observation import COMPROMISE_WINDOW

    source = (REPO_ROOT / "mtdnetwork/mtdai/observation.py").read_text(encoding="utf-8")
    assert COMPROMISE_WINDOW == 60
    assert 'record["start_time"] > (now - COMPROMISE_WINDOW)' in source


def test_target_node_none_makes_attack_path_exposure_cover_all_hosts(isolated_cwd):
    network, _ = _small_world()
    assert network.target_node is None
    path, distance = network.get_path_from_exposed(network.target_node, network.graph)
    assert isinstance(path, dict)  # nx.shortest_path(G, source, None) returns paths to every node
    assert len(path) == distance == len(network.graph.nodes)


def test_segment_trials_reconstructs_historical_trials():
    from compare_history import segment_trials

    row = dict(ASR=0.1, time_to_compromise=1.0, host_compromise_ratio=1.0, ROA=1.0, risk=1.0, shortest_path_variability=0.0)
    rows = [dict(row, MEF=0.1, attack_path_exposure=0.2, total_number_of_ports=9.0) for _ in range(5)]
    rows += [dict(row, MEF=0.2, attack_path_exposure=0.3, total_number_of_ports=8.0) for _ in range(2)]
    frame = segment_trials(pd.DataFrame(rows))
    assert frame["trial_id"].nunique() == 2
    assert list(frame["checkpoint"]) == [0.05, 0.1, 0.15, 0.2, 0.25, 0.05, 0.1]


def test_reward_reads_the_wrong_positions_for_a_feature_subset():
    """The state is full width with unselected inputs zeroed, but calculate_reward indexes it by position
    in the selected list, so an ROA-only or risk-only reward never sees ROA or risk change."""
    from mtdnetwork.mtdai.mtd_ai import calculate_reward

    def state(selected, values):
        names = ["host_compromise_ratio", "attack_path_exposure", "overall_asr_avg", "roa", "risk"]
        return np.array([v if n in selected else 0 for n, v in zip(names, values)], dtype=float)

    before, after, series = [0.1, 0.2, 0.3, 1.0, 2.0], [0.1, 0.2, 0.3, 3.0, 5.0], np.zeros(6)
    full = ["host_compromise_ratio", "attack_path_exposure", "overall_asr_avg", "roa", "risk"]
    assert calculate_reward(state(full, before), series, state(full, after), series, full, [], []) == -375.0
    for subset in (["roa"], ["risk"], ["roa", "risk"]):
        assert calculate_reward(state(subset, before), series, state(subset, after), series, subset, [], []) == 0.0
