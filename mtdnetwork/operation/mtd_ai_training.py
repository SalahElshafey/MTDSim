from mtdnetwork.component.time_generator import exponential_variates
import logging
import simpy
from mtdnetwork.component.mtd_scheme import MTDScheme
from mtdnetwork.statistic.evaluation import Evaluation
import numpy as np
from mtdnetwork.mtdai.mtd_ai import update_target_model, choose_action, choose_action_logged, replay, calculate_reward, resolve_corrections, security_reward
from mtdnetwork.mtdai.observation import measure_features, observe
import pandas as pd
import random
from mtdnetwork.component.host import Host

class MTDAITraining:

    def __init__(self,security_metric_record, features,env, end_event, network, attack_operation, scheme, adversary, proceed_time=0,
                 mtd_trigger_interval=None, custom_strategies=None, main_network=None, target_network=None, memory=None,
                 gamma=None, epsilon=None, epsilon_min=None, epsilon_decay=None, train_start=None, batch_size=None, attacker_sensitivity = 1, static_degrade_factor = 2000,
                 corrections=None, deploy_cost=0.0):
        """
        :param deploy_cost: reward charged for each decision that deploys an MTD (fixed_reward correction only)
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
        self.logging = False

        self._mtd_scheme = MTDScheme(network=network, scheme=scheme, mtd_trigger_interval=mtd_trigger_interval,
                                     custom_strategies=custom_strategies)
        self.custom_strategies = custom_strategies
     
        self._proceed_time = proceed_time

        self.application_layer_resource = simpy.Resource(self.env, 1)
        self.network_layer_resource = simpy.Resource(self.env, 1)
        self.reserve_resource = simpy.Resource(self.env, 1)
        self.features = features
        self.main_network = main_network
        self.target_network = target_network
        self.memory = memory
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.train_start = train_start
        self.batch_size = batch_size

        self.security_metric_record = security_metric_record
        self.attacker_sensitivity = attacker_sensitivity
        self.static_degrade_factor = static_degrade_factor

        self.evaluation = Evaluation(self.network, self.adversary, self.security_metric_record)
        # See mtd_ai.CORRECTIONS; with none switched on the original behaviour is unchanged.
        self.corrections = resolve_corrections(corrections)
        self.decision_log = []
        self.transitions_stored = {"wait": 0, "mtd": 0, "terminal": 0}
        self.rewards = []  # reward of every transition stored this episode
        self.deploy_cost = deploy_cost
        # The decision awaiting its outcome (decision_transitions correction): its measurements,
        # observation and action. Its transition is stored at the next decision.
        self._pending = None

    def _is_compromised(self):
        return self.network.is_compromised(compromised_hosts=self.attack_operation.get_adversary().get_compromised_hosts())

    def _measure(self):
        """Every input, measured as the original training code does unless consistent_state is on."""
        divisor = 1.0 if self.corrections["consistent_state"] else 10.0
        return measure_features(self.network, self.adversary, self.env.now, self.attacker_sensitivity, mttc_divisor=divisor)

    def _remember(self, state, time_series, action, reward, next_state, next_time_series, done, kind):
        """Add one transition to replay memory and run a replay step."""
        self.memory.append((state, time_series, action, reward, next_state, next_time_series, done))
        self.rewards.append(float(reward))
        self.transitions_stored[kind] += 1
        if done:
            self.transitions_stored["terminal"] += 1
        replay(self.memory, self.main_network, self.target_network, self.batch_size, self.gamma, self.epsilon, self.epsilon_min,
               self.epsilon_decay, self.train_start, batched=self.corrections["batched_replay"])

    def _store_transition(self, state, time_series, action, kind):
        """Original transition: observe the next state now and reward the change in the observed inputs."""
        new_state, new_time_series = self.get_state_and_time_series()
        reward = calculate_reward(state, time_series, new_state, new_time_series, self.features['static'], self.features['time'], self.memory)
        done = bool(self.corrections["terminal_transitions"] and self._is_compromised())
        self._remember(state, time_series, action, reward, new_state, new_time_series, done, kind)

    def _close_pending_decision(self, measured, observed, done):
        """Store the pending decision's transition, now that the next decision point has been reached."""
        if self._pending is None:
            return
        before, state, time_series, action = self._pending
        self._pending = None
        if self.corrections["fixed_reward"]:
            reward = security_reward(before, {**measured[0], **measured[1]}, action, self.deploy_cost)
        else:
            reward = calculate_reward(state, time_series, *observed, self.features['static'], self.features['time'], self.memory)
        self._remember(state, time_series, action, reward, *observed, done, "wait" if action == 0 else "mtd")

    def _choose(self, state, time_series, static_period):
        """Pick an action: forced deployment after a long static period, otherwise the epsilon-greedy policy."""
        if static_period > self.static_degrade_factor:
            highest = len(self.custom_strategies) if self.corrections["bounded_override"] else len(self.custom_strategies) + 1
            return random.randint(1, highest), "override", None
        if self.corrections["log_decisions"]:
            return choose_action_logged(state, time_series, self.main_network, len(self.custom_strategies) + 1, self.epsilon)
        return choose_action(state, time_series, self.main_network, len(self.custom_strategies) + 1, self.epsilon), None, None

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
        per_decision = self.corrections["decision_transitions"]
        while True:
            # terminate the simulation if the network is compromised
            if self._is_compromised():
                if per_decision and self._pending is not None:
                    measured = self._measure()
                    observed = observe(*measured, self.features, scaled=self.corrections["scale_inputs"])
                    self._close_pending_decision(measured, observed, done=self.corrections["terminal_transitions"])
                if not self.end_event.triggered:  # Check if the event has not been triggered yet (will crash without this check)
                    self.end_event.succeed()
                return

            measured = self._measure()
            observed = observe(*measured, self.features, scaled=self.corrections["scale_inputs"])
            if per_decision:
                self._close_pending_decision(measured, observed, done=False)

            state, time_series = observed
            static_period = self.env.now - self.network.get_last_mtd_triggered_time()

            if not self.corrections["single_policy_draw"]:
                # This first decision (hard-coded to 5 actions) is always overwritten below.
                action = choose_action(state, time_series, self.main_network, 5, self.epsilon)

                # Static network degradation factor (if exceed 1000 force to deploy MTD)
                while (self.env.now - self.network.get_last_mtd_triggered_time()) > 2000 and action == 0:
                    action = choose_action(state, time_series, self.main_network, 5, self.epsilon)

            action, branch, q_values = self._choose(state, time_series, static_period)
            if self.corrections["log_decisions"]:
                self.decision_log.append({"sim_time": float(self.env.now), "branch": branch, "action": int(action), "epsilon": float(self.epsilon)})
            if per_decision:
                self._pending = ({**measured[0], **measured[1]}, state, time_series, action)

            if action > 0 or self.network.get_last_mtd_triggered_time() == 0:
                self.network.set_last_mtd_triggered_time(self.env.now)

            if action == 0 and self.corrections["no_action_waits"]:
                # No action: wait one decision interval.
                yield self.env.timeout(exponential_variates(self._mtd_scheme.get_mtd_trigger_interval(),
                                                            self._mtd_scheme.get_mtd_trigger_std()))
                if not per_decision:
                    self._store_transition(state, time_series, 0, "wait")

            if action > 0:
                # register an MTD
                if not self.network.get_mtd_queue():
                    self._mtd_scheme.register_mtd(mtd_action=action)
                    if self.corrections["register_once"]:
                        self.network.scorer.register_mtd(self.custom_strategies[action - 1].__name__)
                    else:
                        # Register the mtd in scorer as well (this queues the MTD a second time)
                        self.network.scorer.register_mtd(self._mtd_scheme.register_mtd(action))
                # trigger an MTD
                if self.network.get_suspended_mtd():
                    mtd = self._mtd_scheme.trigger_suspended_mtd()
                else:
                    mtd = self._mtd_scheme.trigger_mtd()

                if self.logging:
                    logging.info('MTD: %s triggered %.1fs' % (mtd.get_name(), self.env.now + self._proceed_time))

                resource = self._get_mtd_resource(mtd)
                if len(resource.users) == 0:
                    self.env.process(self._mtd_execute_action(env=self.env, mtd=mtd, state=state, time_series=time_series, action=action))
                else:
                    # suspend if suspended dict doesn't have the same MTD.
                    # else discard
                    if mtd.get_priority() not in self.network.get_suspended_mtd():
                        self._mtd_scheme.suspend_mtd(mtd)

                        if self.logging:
                            logging.info('MTD: %s suspended at %.1fs due to resource occupation' %
                                    (mtd.get_name(), self.env.now + self._proceed_time))

                # exponential time interval for triggering MTD operations
                yield self.env.timeout(exponential_variates(self._mtd_scheme.get_mtd_trigger_interval(),
                                                            self._mtd_scheme.get_mtd_trigger_std()))

    def _mtd_execute_action(self, env, mtd, state, time_series, action):
        """
        Action for executing MTD
        """
        # deploy mtd
        self.network.set_unfinished_mtd(mtd)
        request = self._get_mtd_resource(mtd).request()
        yield request
        start_time = env.now + self._proceed_time

        if self.logging:
            logging.info('MTD: %s deployed in the network at %.1fs.' % (mtd.get_name(), start_time))

        yield env.timeout(exponential_variates(mtd.get_execution_time_mean(),
                                               mtd.get_execution_time_std()))

        # if network is already compromised while executing mtd:
        if self.network.is_compromised(compromised_hosts=self.attack_operation.get_adversary().get_compromised_hosts()):
            if self.corrections["terminal_transitions"] and not self.corrections["decision_transitions"]:
                # The episode ended while this MTD ran, so store it as a terminal transition.
                self._store_transition(state, time_series, action, "mtd")
            return

        # execute mtd
        mtd.mtd_operation(self.attack_operation.get_adversary())

        finish_time = env.now + self._proceed_time
        duration = finish_time - start_time

        if self.logging:
            logging.info('MTD: %s finished in %.1fs at %.1fs.' % (mtd.get_name(), duration, finish_time))

        self.network.last_mtd_triggered_time = self.env.now


        # release resource
        self._get_mtd_resource(mtd).release(request)
        # append execution records
        self.network.get_mtd_stats().append_mtd_operation_record(mtd, start_time, finish_time, duration)
        # interrupt adversary
        self._interrupt_adversary(env, mtd)

        # update reinforcement learning model (with decision_transitions, the decision loop does this)
        if not self.corrections["decision_transitions"]:
            self._store_transition(state, time_series, action, "mtd")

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
        return observe(*self._measure(), self.features, scaled=self.corrections["scale_inputs"])
