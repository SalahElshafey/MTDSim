"""
Diagnostic for the attack-type input when attack information is withheld (finding F-19).

    python reproduction/reports/technical_report/scripts/diagnose_attack_type.py ROOT [ROOT ...]

For each checkout it builds a 25-host evaluation operation with attacker_sensitivity = 0 (the attack
type is never revealed) and asks for one observation. The original code raises UnboundLocalError;
the corrected code reports code 7 (unknown). Each ROOT runs in its own process.
"""
import json
import os
import subprocess
import sys


def worker(root):
    sys.path[:0] = [root]
    os.environ.update({"TF_CPP_MIN_LOG_LEVEL": "2", "MPLBACKEND": "Agg"})
    import random

    import numpy as np
    import simpy

    from mtdnetwork.component.adversary import Adversary
    from mtdnetwork.component.time_network import TimeNetwork
    from mtdnetwork.data.constants import ATTACKER_THRESHOLD
    from mtdnetwork.mtd.ipshuffle import IPShuffle
    from mtdnetwork.operation.attack_operation import AttackOperation
    from mtdnetwork.operation.mtd_ai_operation import MTDAIOperation
    from mtdnetwork.statistic.security_metric_statistics import SecurityMetricStatistics

    random.seed(1); np.random.seed(1)
    network = TimeNetwork(total_nodes=25)
    adversary = Adversary(network=network, attack_threshold=ATTACKER_THRESHOLD)
    env = simpy.Environment()
    attack = AttackOperation(env=env, end_event=env.event(), adversary=adversary, proceed_time=0)
    features = {"static": [], "time": ["attack_type"]}
    op = MTDAIOperation(features, SecurityMetricStatistics(), env=env, end_event=env.event(), network=network,
                        scheme="mtd_ai", attack_operation=attack, adversary=adversary, mtd_trigger_interval=100,
                        custom_strategies=[IPShuffle], main_network=None, epsilon=1.0, attacker_sensitivity=0.0)
    try:
        _, series = op.get_state_and_time_series()
        outcome = {"result": "value", "attack_type": float(series[-1])}
    except Exception as exc:  # the original failure is the finding
        outcome = {"result": "error", "error": f"{type(exc).__name__}: {exc}"}
    print("RESULT " + json.dumps(outcome))


def main(roots):
    report = {}
    for root in roots:
        proc = subprocess.run([sys.executable, __file__, "--worker", root], capture_output=True, text=True)
        line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
        commit = subprocess.check_output(["git", "-C", root, "rev-parse", "--short", "HEAD"], text=True).strip()
        report[commit] = json.loads(line[-1][7:]) if line else {"result": "crashed", "stderr": proc.stderr[-500:]}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        main(sys.argv[1:])
