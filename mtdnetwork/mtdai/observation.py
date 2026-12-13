"""
The eleven MTDShield controller inputs, measured once and shared by training and evaluation.

Before this module, MTDAITraining and MTDAIOperation each carried a copy of the same measurement
code, and the copies had drifted: training divided the MTTC input by 10, evaluation did not, so a
controller was evaluated on a feature ten times larger than the one it was trained on.

`measure_features` reproduces the original measurements exactly, including their known quirks,
which are documented in reproduction/reports/repository_audit.md:
  - host_compromise_ratio, overall_asr_avg and overall_mttc_avg only count attack records that
    started in the last 60 time units (COMPROMISE_WINDOW);
  - overall_mttc_avg is the mean duration of attack actions, not a time to compromise;
  - shortest_path_variability compares the two smallest recorded path lengths;
  - attack_path_exposure averages over every reachable host because the network has no target node;
  - ip_variability does not measure address change: IPShuffle records only the non-exposed hosts'
    addresses, so the lists differ in length and compare position by position (value 1 after an IP
    shuffle, and still 1 when nothing has changed since); CompleteTopologyShuffle records every host,
    the lengths match, and the previous list is compared with itself (value 0). See
    reproduction/reports/technical_report/scripts/diagnose_ip_variability.py.
These are inputs under study, so they are kept as they are; changing them is feature engineering.
"""
import random

import numpy as np

STATIC_FEATURES = ("host_compromise_ratio", "attack_path_exposure", "overall_asr_avg", "roa", "risk")
TIME_FEATURES = ("mtd_freq", "overall_mttc_avg", "time_since_last_mtd", "shortest_path_variability",
                 "ip_variability", "attack_type")

ATTACK_CODES = {"SCAN_HOST": 1, "ENUM_HOST": 2, "SCAN_PORT": 3, "EXPLOIT_VULN": 4, "SCAN_NEIGHBOR": 5, "BRUTE_FORCE": 6}
UNKNOWN_ATTACK = 7
COMPROMISE_WINDOW = 60
ATTACK_ACTIONS = ["SCAN_PORT", "EXPLOIT_VULN", "BRUTE_FORCE"]

# Reference scale of each input: a typical upper value, so that scaled inputs are mostly in [0, 1].
# Ratios are already in [0, 1]. The others come from the 7,886 states recorded in
# reproduction/manifests/observed_state_probe.json, rounded to a readable number, and from the
# simulator's own bounds: risk is CVSS-like (at most 10), attack codes run 1-7, and the
# static-degrade override fires after 2,000 time units without an MTD.
FEATURE_SCALE = {
    "host_compromise_ratio": 1.0,
    "attack_path_exposure": 1.0,
    "overall_asr_avg": 1.0,
    "roa": 10.0,
    "risk": 10.0,
    "mtd_freq": 0.02,
    "overall_mttc_avg": 10.0,
    "time_since_last_mtd": 2000.0,
    "shortest_path_variability": 10.0,
    "ip_variability": 1.0,
    "attack_type": float(UNKNOWN_ATTACK),
}
# Scaled values are clipped here, so rare outliers (ROA reached 467 in the probe) stay bounded.
SCALED_MAX = 5.0


def measure_features(network, adversary, now, attacker_sensitivity, mttc_divisor=1.0):
    """
    Measure every controller input from the simulator.

    Returns two dicts, static and time, keyed in STATIC_FEATURES and TIME_FEATURES order.
    `mttc_divisor` is 10 for the original training code and 1 for the original evaluation code.
    """
    # IP variability: share of host positions whose address differs from the scorer's last record.
    # Kept exactly as the original (an input definition, so a feature-study decision): when both lists
    # have the same length, `longer` and `shorter` are both the previous list and the value is 0.
    previous_ips = network.scorer.current_hosts_ip
    current_ips = [network.graph.nodes[host_id]["host"].ip for host_id in network.nodes]
    if previous_ips:
        longer = current_ips if len(current_ips) > len(previous_ips) else previous_ips
        shorter = current_ips if len(current_ips) < len(previous_ips) else previous_ips
        changed = sum(1 for i in range(len(longer)) if i + 1 > len(shorter) or longer[i] != shorter[i])
        ip_variability = changed / len(current_ips)
    else:
        ip_variability = 0

    attack_path_exposure = network.attack_path_exposure()

    path_lengths = sorted(len(path) for path in network.scorer.shortest_path_record)
    if len(path_lengths) > 1:
        shortest_path_variability = abs(path_lengths[1] - path_lengths[0]) / path_lengths[0]
    else:
        shortest_path_variability = 0

    record = adversary.get_attack_stats().get_record()
    if "compromise_host_uuid" in record.columns:
        recent = record[record["compromise_host_uuid"] != "None"].loc[record["start_time"] > (now - COMPROMISE_WINDOW)]
        compromised_num = len(recent["compromise_host_uuid"].unique())
    else:
        compromised_num = 0
    host_compromise_ratio = compromised_num / len(network.get_hosts())

    time_since_last_mtd = now - network.last_mtd_triggered_time

    mtd_record = network.get_mtd_stats().get_record()
    if len(mtd_record) == 0:
        mtd_freq = 0
    else:
        mtd_freq = len(mtd_record) / (mtd_record.iloc[-1]["finish_time"] - mtd_record.iloc[0]["start_time"])

    exploited = adversary.get_network().get_scorer().get_statistics()["Vulnerabilities Exploited"]
    risk = exploited["risk"][-1] if exploited["risk"] else 0
    roa = exploited["roa"][-1] if exploited["roa"] else 0

    if "cumulative_compromised_hosts" in record.columns:
        sub_record = record[record["cumulative_compromised_hosts"] <= compromised_num]
        attempt_hosts = sub_record[sub_record["current_host_uuid"] != -1]["current_host_uuid"].unique()
        actions = sub_record[sub_record["name"].isin(ATTACK_ACTIONS)]
        port_scans = actions[actions["name"] == "SCAN_PORT"]
        attack_event_num = sum(len(port_scans[port_scans["current_host_uuid"] == host]) for host in attempt_hosts)
        attack_success_rate = compromised_num / attack_event_num
        if compromised_num > 0:
            mean_time_to_compromise = actions["duration"].sum() / len(actions) / mttc_divisor
        else:
            mean_time_to_compromise = 0
    else:
        attack_success_rate = 0
        mean_time_to_compromise = 0

    # Attack type is privileged simulator state, revealed with probability attacker_sensitivity.
    # The original code raised an error when it was withheld; it now reports UNKNOWN_ATTACK.
    if random.random() <= attacker_sensitivity:
        attack_type = ATTACK_CODES.get(adversary.get_curr_process(), UNKNOWN_ATTACK)
    else:
        attack_type = UNKNOWN_ATTACK

    static = {
        "host_compromise_ratio": host_compromise_ratio,
        "attack_path_exposure": attack_path_exposure,
        "overall_asr_avg": attack_success_rate,
        "roa": roa,
        "risk": risk,
    }
    time = {
        "mtd_freq": mtd_freq,
        "overall_mttc_avg": mean_time_to_compromise,
        "time_since_last_mtd": time_since_last_mtd,
        "shortest_path_variability": shortest_path_variability,
        "ip_variability": ip_variability,
        "attack_type": attack_type,
    }
    return static, time


def scale(name, value):
    """One input divided by its reference scale and clipped to [0, SCALED_MAX]."""
    return float(np.clip(value / FEATURE_SCALE[name], 0.0, SCALED_MAX))


def observe(static, time, features, scaled=False):
    """
    The controller's view of the measured inputs: fixed-width arrays in which every input outside
    `features` is zero, as in the original code. With `scaled`, each input is put on its reference scale.
    """
    def value(name, raw):
        return scale(name, raw) if scaled else raw

    state = np.array([value(k, v) if k in features["static"] else 0 for k, v in static.items()])
    series = np.array([value(k, v) if k in features["time"] else 0 for k, v in time.items()])
    return state, series
