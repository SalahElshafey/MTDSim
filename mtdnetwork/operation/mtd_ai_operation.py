from mtdnetwork.component.time_generator import exponential_variates
import logging
import simpy
from mtdnetwork.component.mtd_scheme import MTDScheme
from mtdnetwork.statistic.evaluation import Evaluation
import numpy as np
from mtdnetwork.mtdai.mtd_ai import choose_action, choose_action_logged, resolve_corrections
from mtdnetwork.mtdai.observation import ATTACK_CODES, measure_features, observe
import pandas as pd
import random
from mtdnetwork.statistic.security_metric_statistics import SecurityMetricStatistics


# Fixed comparison policies for evaluation. Each takes the number of MTD strategies and returns an
# action; the static-degrade override still applies, exactly as for the controller.
BASELINES = {
    None: None,
    "always_deploy": lambda n: random.randint(1, n),  # a random MTD at every decision: the periodic random schedule
    "never_deploy": lambda n: 0,                     # only the static-degrade override ever deploys
}


class MTDAIOperation:

    def __init__(self, features,security_metrics_record ,env, end_event, network, attack_operation, scheme, adversary,proceed_time=0,
                 mtd_trigger_interval=None, custom_strategies=None, main_network=None, attacker_sensitivity=None, epsilon=None, static_degrade_factor = 2000,
                 corrections=None, baseline=None):
        """
        :param baseline: None to let the controller decide, or a fixed comparison policy from BASELINES
        :param env: the parameter to facilitate simPY env framework
        :param network: the simulation network
        :param attack_operation: the attack operation
        :param scheme:alternatively, simultaneously, randomly
        :param proceed_time:the time to proceed MTD simulation
        :param custom_strategies:specific MTD priority strategy for alternative scheme or single scheme
        :param mtd_trigger_interval:the interval to trigger MTD operations
        :param adversary: the adversary 
        """
        self.env = env
        self.end_event = end_event
        self.network = network
        self.attack_operation = attack_operation
        self.adversary = adversary
        self.attacker_sensitivity = attacker_sensitivity
        self.logging = False

        self.security_metrics_record = security_metrics_record
        self._mtd_scheme = MTDScheme(network=network, scheme=scheme, mtd_trigger_interval=mtd_trigger_interval,
                                     custom_strategies=custom_strategies, security_metric_record = self.security_metrics_record)
        self._proceed_time = proceed_time
        self.features = features
        self.application_layer_resource = simpy.Resource(self.env, 1)
        self.network_layer_resource = simpy.Resource(self.env, 1)
        self.reserve_resource = simpy.Resource(self.env, 1)

        self.main_network = main_network
        self.epsilon = epsilon
        self.evaluation = Evaluation(network=network, adversary=adversary,  security_metrics_record = security_metrics_record)

        self.attack_dict = ATTACK_CODES  # attack-type input codes
        self.mtd_strategies = custom_strategies
        self.static_degrade_factor = static_degrade_factor
        # See mtd_ai.CORRECTIONS; with none switched on the original behaviour is unchanged.
        self.corrections = resolve_corrections(corrections)
        self.decision_log = []
        if baseline not in BASELINES:
            raise ValueError(f"unknown baseline {baseline!r}; expected one of {sorted(b for b in BASELINES if b)}")
        self.baseline = baseline

    def _log_decision(self, branch, action, q_values, static_period):
        """Start a decision record, or return None when decision logging is off."""
        if not self.corrections["log_decisions"]:
            return None
        known = 0 < action <= len(self.mtd_strategies)
        entry = {
            "decision": len(self.decision_log) + 1, "sim_time": float(self.env.now), "branch": branch,
            "action": int(action), "q_values": q_values, "static_period": float(static_period),
            "proposed_mtd": self.mtd_strategies[action - 1].__name__ if known else None,
            "triggered_mtd": None, "from_suspended": False, "outcome": None,
            "start_time": None, "finish_time": None,
        }
        self.decision_log.append(entry)
        return entry

    def proceed_mtd(self):
        if self.network.get_unfinished_mtd():
            for k, v in self.network.get_unfinished_mtd().items():
                self._mtd_scheme.suspend_mtd(v)
        self.env.process(self._mtd_trigger_action())
        

    def _mtd_trigger_action(self):
        """
        trigger an MTD strategy in a given exponential time (next_mtd) in the queue
        Select Execute or suspend/discard MTD strategy
        based on the given resource occupation condition
        """
        while True:
            # terminate the simulation if the network is compromised
            if self.network.is_compromised(compromised_hosts=self.attack_operation.get_adversary().get_compromised_hosts()):
                if not self.end_event.triggered:  # Check if the event has not been triggered yet (will crash without this check)
                    self.end_event.succeed()
                return
            
            state, time_series = self.get_state_and_time_series()
            # self.network.get_security_metric_stats().append_security_metric_record(state, time_series, round(self.env.now, -2))

            entry = None
            # if using the mtd_ai scheme
            if self._mtd_scheme._scheme == 'mtd_ai':
                static_period = self.env.now - self.network.get_last_mtd_triggered_time()

                # Static network degradation factor
                if static_period > self.static_degrade_factor:
                    # The original upper bound n + 1 has no matching strategy.
                    highest = len(self.mtd_strategies) if self.corrections["bounded_override"] else len(self.mtd_strategies) + 1
                    action = random.randint(1, highest)
                    branch, q_values = "override", None

                elif self.baseline is not None:
                    action, branch, q_values = BASELINES[self.baseline](len(self.mtd_strategies)), "baseline", None
                elif self.corrections["log_decisions"]:
                    action, branch, q_values = choose_action_logged(state, time_series, self.main_network, len(self.mtd_strategies) + 1, self.epsilon)
                else:
                    action = choose_action(state, time_series, self.main_network, len(self.mtd_strategies) + 1, self.epsilon)
                    branch, q_values = None, None
                entry = self._log_decision(branch, action, q_values, static_period)

                if self.logging:
                    logging.info('Static period: %s' % (self.env.now - self.network.get_last_mtd_triggered_time()))

                if action > 0 or self.network.get_last_mtd_triggered_time() == 0:
                    self.network.set_last_mtd_triggered_time(self.env.now)
                if self.logging:
                    logging.info('Action: %s' % action)
            else:
                action = 1 #if using a different scheme other than mtd_ai set action to 1 to trigger MTD on timer

            if action > 0:
                # register an MTD
                if not self.network.get_mtd_queue():
                    if self._mtd_scheme._scheme == 'mtd_ai':
                        self._mtd_scheme.register_mtd(mtd_action=action)
                        if self.corrections["register_once"]:
                            self.network.scorer.register_mtd(self.mtd_strategies[action - 1].__name__)
                        else:
                            # Register the mtd in scorer as well (this queues the MTD a second time)
                            self.network.scorer.register_mtd(self._mtd_scheme.register_mtd(action))
                    else:
                        self._mtd_scheme.register_mtd(mtd_action=None)
                        self.network.scorer.register_mtd(self._mtd_scheme.register_mtd(mtd_action=None))
                # trigger an MTD
                from_suspended = bool(self.network.get_suspended_mtd())
                if from_suspended:
                    mtd = self._mtd_scheme.trigger_suspended_mtd()
                else:
                    mtd = self._mtd_scheme.trigger_mtd()
                if entry is not None:
                    entry["triggered_mtd"] = mtd.get_name()
                    entry["from_suspended"] = from_suspended

                if self.logging:
                    logging.info('MTD: %s triggered %.1fs' % (mtd.get_name(), self.env.now + self._proceed_time))

                resource = self._get_mtd_resource(mtd)
                if len(resource.users) == 0:
                    if entry is not None:
                        entry["outcome"] = "executing"
                    self.env.process(self._mtd_execute_action(env=self.env, mtd=mtd, state=state, time_series=time_series, action=action, entry=entry))
                else:
                    # suspend if suspended dict doesn't have the same MTD.
                    # else discard
                    if mtd.get_priority() not in self.network.get_suspended_mtd():
                        self._mtd_scheme.suspend_mtd(mtd)
                        if entry is not None:
                            entry["outcome"] = "suspended"

                        if self.logging:
                            logging.info('MTD: %s suspended at %.1fs due to resource occupation' %
                                    (mtd.get_name(), self.env.now + self._proceed_time))
                    elif entry is not None:
                        entry["outcome"] = "dropped"

                # exponential time interval for triggering MTD operations
                yield self.env.timeout(exponential_variates(self._mtd_scheme.get_mtd_trigger_interval(),
                                                            self._mtd_scheme.get_mtd_trigger_std()))

            elif self.corrections["no_action_waits"]:
                # No action: wait one decision interval without deploying anything.
                if entry is not None:
                    entry["outcome"] = "wait"
                yield self.env.timeout(exponential_variates(self._mtd_scheme.get_mtd_trigger_interval(),
                                                            self._mtd_scheme.get_mtd_trigger_std()))
            elif entry is not None:
                # Without the correction nothing yields, so the loop decides again at the same time.
                entry["outcome"] = "redecide_same_time"

    def _mtd_execute_action(self, env, mtd, state, time_series, action, entry=None):
        """
        Action for executing MTD
        """
        # deploy mtd
        self.network.set_unfinished_mtd(mtd)
        request = self._get_mtd_resource(mtd).request()
        yield request
        start_time = env.now + self._proceed_time
        if entry is not None:
            entry["start_time"] = float(start_time)

        if self.logging:
            logging.info('MTD: %s deployed in the network at %.1fs.' % (mtd.get_name(), start_time))

        yield env.timeout(exponential_variates(mtd.get_execution_time_mean(),
                                               mtd.get_execution_time_std()))

        # if network is already compromised while executing mtd:
        if self.network.is_compromised(compromised_hosts=self.attack_operation.get_adversary().get_compromised_hosts()):
            if entry is not None:
                entry["outcome"] = "abandoned_network_compromised"
            return

        # execute mtd
        mtd.mtd_operation(self.attack_operation.get_adversary())

        finish_time = env.now + self._proceed_time
        duration = finish_time - start_time
        if entry is not None:
            entry["outcome"] = "executed"
            entry["finish_time"] = float(finish_time)
        
        if self.logging:
            logging.info('MTD: %s finished in %.1fs at %.1fs.' % (mtd.get_name(), duration, finish_time))

        self.network.last_mtd_triggered_time = self.env.now


        # release resource
        self._get_mtd_resource(mtd).release(request)
        # append execution records
        self.network.get_mtd_stats().append_mtd_operation_record(mtd, start_time, finish_time, duration)
        # interrupt adversary
        self._interrupt_adversary(env, mtd)

        # Update time since last MTD operation
        self.network.last_mtd_triggered_time = self.env.now



    def _get_mtd_resource(self, mtd):
        """Get the resource to be occupied by the mtd"""
        if mtd.get_resource_type() == 'network':
            return self.network_layer_resource
        elif mtd.get_resource_type() == 'application':
            return self.application_layer_resource
        return self.reserve_resource

    def _interrupt_adversary(self, env, mtd):
        """
        interrupt the attack process of the adversary
        """
        attack_process = self.attack_operation.get_attack_process()
        if attack_process is not None and attack_process.is_alive:
            if mtd.get_resource_type() == 'network':
                self.attack_operation.set_interrupted_mtd(mtd)
                self.attack_operation.get_attack_process().interrupt()
                
                if self.logging:
                    logging.info(
                    'MTD: Interrupted %s at %.1fs!' % (self.attack_operation.get_adversary().get_curr_process(),
                                                       env.now + self._proceed_time))
                self.network.get_mtd_stats().add_total_attack_interrupted()
            elif mtd.get_resource_type() == 'application' and \
                    self.attack_operation.get_adversary().get_curr_process() not in [
                'SCAN_HOST',
                'ENUM_HOST',
                'SCAN_NEIGHBOR']:
                self.attack_operation.set_interrupted_mtd(mtd)
                self.attack_operation.get_attack_process().interrupt()

                if self.logging:
                    logging.info(
                    'MTD: Interrupted %s at %.1fs!' % (self.attack_operation.get_adversary().get_curr_process(),
                                                       env.now + self._proceed_time))
                    
                self.network.get_mtd_stats().add_total_attack_interrupted()

    def get_proceed_time(self):
        return self._proceed_time

    def get_application_resource(self):
        return self.application_layer_resource

    def get_network_resource(self):
        return self.network_layer_resource

    def get_reserve_resource(self):
        return self.reserve_resource

    def get_mtd_scheme(self):
        return self._mtd_scheme
    
    def get_state_and_time_series(self):
        """The controller's observation: the measured inputs, zeroed outside the selected features."""
        measured = measure_features(self.network, self.adversary, self.env.now, self.attacker_sensitivity)
        return observe(*measured, self.features, scaled=self.corrections["scale_inputs"])
