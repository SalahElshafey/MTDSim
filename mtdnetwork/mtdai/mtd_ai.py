import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, LSTM, Concatenate, ReLU, BatchNormalization, Dropout, Add
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import MeanSquaredError
import numpy as np
import random
from collections import deque
import pandas as pd

from mtdnetwork.mtdai.observation import scale
# Define the neural network architecture
def create_network(state_size, action_size, time_series_size):
    # Static feature extraction module
    static_input = Input(shape=(state_size,))
    x = Dense(128)(static_input)
    x = ReLU()(x)
    x = BatchNormalization()(x)
    x = Dense(64)(x)
    x = ReLU()(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    # Time-series analysis module
    time_series_input = Input(shape=(time_series_size, 1))
    y = LSTM(64, return_sequences=True)(time_series_input)
    y = ReLU()(y)
    y = BatchNormalization()(y)
    y = LSTM(32)(y)
    y = ReLU()(y)
    y = BatchNormalization()(y)
    y = Dropout(0.3)(y)

    # Feature fusion module
    z = Concatenate()([x, y])
    z = Dense(64)(z)
    z = ReLU()(z)
    z = BatchNormalization()(z)
    z = Dropout(0.3)(z)

    # Q-Network output layer
    output = Dense(action_size)(z)

    model = Model(inputs=[static_input, time_series_input], outputs=output)
    model.compile(loss='mean_squared_error', optimizer=Adam(learning_rate=0.001))
    return model

# Define a function to update the target network
def update_target_model(target_network, main_network):
    target_network.set_weights(main_network.get_weights())

# Function to act based on model's output
def choose_action(state, time_series, main_network, action_size, epsilon):
    state = state.reshape((1,-1))
    time_series = time_series.reshape((1,-1))

    if np.random.rand() <= epsilon:
        return random.randrange(action_size)
    act_values = main_network.predict([state, time_series])
    return np.argmax(act_values[0])


# Optional corrections to the controller loop and training. All are off by default, which keeps
# the original behaviour.
CORRECTIONS = {
    "no_action_waits": False,       # action 0 waits one decision interval instead of deciding again at once
    "register_once": False,         # a chosen MTD is queued once instead of twice
    "bounded_override": False,      # the forced deployment draws from 1..n instead of 1..n+1
    "single_policy_draw": False,    # training makes one decision per step instead of two
    "terminal_transitions": False,  # training marks a step that ends the episode as done
    "batched_replay": False,        # replay fits the whole minibatch in one call instead of one sample at a time
    "log_decisions": False,         # record every decision: time, branch, action, Q-values and outcome
    "consistent_state": False,      # training measures MTTC as evaluation does (the original training divided it by 10)
    "scale_inputs": False,          # the controller sees each input divided by a fixed reference scale
    "decision_transitions": False,  # training stores one transition per decision, ending at the next decision
    "fixed_reward": False,          # the reward uses every input on fixed scales, whatever the controller observes
}

# Corrections that only make sense together with another one.
REQUIRES = {"decision_transitions": "no_action_waits", "fixed_reward": "decision_transitions"}


def resolve_corrections(corrections=None):
    unknown = set(corrections or {}) - set(CORRECTIONS)
    if unknown:
        raise ValueError(f"unknown corrections: {sorted(unknown)}")
    resolved = {**CORRECTIONS, **(corrections or {})}
    for correction, needed in REQUIRES.items():
        if resolved[correction] and not resolved[needed]:
            raise ValueError(f"the {correction} correction needs {needed}")
    return resolved


def choose_action_logged(state, time_series, main_network, action_size, epsilon):
    """Same as choose_action, but also returns the branch taken and the Q-values when the model is asked."""
    state = state.reshape((1, -1))
    time_series = time_series.reshape((1, -1))
    if np.random.rand() <= epsilon:
        return random.randrange(action_size), "random", None
    q_values = main_network.predict([state, time_series], verbose=0)[0]
    return int(np.argmax(q_values)), "greedy", [float(v) for v in q_values]

# Learning function
def soft_update_target_model(target_network, main_network, tau=0.1):
    main_weights = np.array(main_network.get_weights())
    target_weights = np.array(target_network.get_weights())
    target_network.set_weights(tau * main_weights + (1 - tau) * target_weights)

# Double Q-learning
def replay(memory, main_network, target_network, batch_size, gamma, epsilon, epsilon_min, epsilon_decay, train_start,
           batched=False):
    if len(memory) < train_start:
        return
    minibatch = random.sample(memory, batch_size)
    if batched:
        _fit_minibatch(minibatch, main_network, target_network, gamma)
        return
    for state, time_series, action, reward, next_state, next_time_series, done in minibatch:
        state = state.reshape((1,-1))
        time_series = time_series.reshape((1,-1))
        next_state = next_state.reshape((1,-1))
        next_time_series = next_time_series.reshape((1,-1))

        target = main_network.predict([state, time_series])


        if done:
            target[0][action] = reward
        else:
            t_next_action = np.argmax(main_network.predict([next_state, next_time_series])[0])
            t_next_q = target_network.predict([next_state, next_time_series])[0][t_next_action]
            target[0][action] = reward + gamma * t_next_q

        main_network.fit([state, time_series], target, epochs=1, verbose=0)

    if epsilon > epsilon_min:
        epsilon *= epsilon_decay


def _fit_minibatch(minibatch, main_network, target_network, gamma):
    """
    Double DQN update on the whole minibatch at once. Fitting one sample at a time gives every
    BatchNormalization layer a batch of one, whose variance is zero, so the stored moving variance
    decays towards zero and the trained network stops responding to its inputs.
    """
    states = np.stack([m[0].reshape(-1) for m in minibatch])
    series = np.stack([m[1].reshape(-1) for m in minibatch])
    actions = np.array([m[2] for m in minibatch], dtype=int)
    rewards = np.array([m[3] for m in minibatch], dtype=float)
    next_states = np.stack([m[4].reshape(-1) for m in minibatch])
    next_series = np.stack([m[5].reshape(-1) for m in minibatch])
    dones = np.array([m[6] for m in minibatch], dtype=bool)

    targets = np.array(main_network.predict([states, series], verbose=0), dtype=float)
    next_actions = np.argmax(main_network.predict([next_states, next_series], verbose=0), axis=1)
    next_q = np.array(target_network.predict([next_states, next_series], verbose=0))[np.arange(len(minibatch)), next_actions]
    targets[np.arange(len(minibatch)), actions] = np.where(dones, rewards, rewards + gamma * next_q)
    main_network.fit([states, series], targets, batch_size=len(minibatch), epochs=1, verbose=0)


def normalize_array(arr, min_val=None, max_val=None):
    if min_val is None:
        min_val = np.min(arr)
    if max_val is None:
        max_val = np.max(arr)
    return (arr - min_val) / (max_val - min_val) if max_val > min_val else arr
# def normalize_array(arr):
#     mean_val = np.mean(arr)
#     std_val = np.std(arr)
    
#     # Avoid division by zero
#     if std_val == 0:
#         return np.zeros_like(arr)  # or return arr, depending on your preference
    
#     return (arr - mean_val) / std_val



# The original reward weights, unchanged. A change that lowers exposure, attack success, ROA or
# risk, or raises MTTC, path variability or IP variability, is rewarded.
REWARD_WEIGHTS = {
    "host_compromise_ratio": 0,
    "attack_path_exposure": -75,
    "overall_asr_avg": -75,
    "roa": -75,
    "risk": -75,
    "mtd_freq": 0,
    "overall_mttc_avg": 75,
    "time_since_last_mtd": 0,
    "shortest_path_variability": 75,
    "ip_variability": 75,
    "attack_type": 0,
}


def security_reward(before, after, action, deploy_cost=0.0):
    """
    Reward for one decision (the fixed_reward correction).

    `before` and `after` map every input name to its measured value at this decision and the next,
    whatever the controller observes, so removing an input from the observation leaves the reward
    unchanged. Each change is put on the input's fixed reference scale instead of the min-max range
    of the current replay memory, which drifts as the memory fills.

    `deploy_cost` is charged once for each decision that deploys an MTD (action > 0). The original
    reward charges nothing for moving, so deploying is never worse than waiting.
    """
    reward = sum(weight * (scale(name, after[name]) - scale(name, before[name]))
                 for name, weight in REWARD_WEIGHTS.items() if weight)
    if action > 0:
        reward -= deploy_cost
    return float(reward)


def calculate_reward( current_state, current_time_series, next_state, next_time_series, static_features, time_features, memory):
 
    reward = 0

    # Check if memory has data for normalization

    if len(memory) > 0:
        memory_states = np.stack([item[0] for item in memory])
        memory_time_series = np.stack([item[5] for item in memory])
        
        # Create DataFrames
        memory_states_df = pd.DataFrame(memory_states)
        memory_time_series_df = pd.DataFrame(memory_time_series)

        # Convert to pandas Series before concatenating
        memory_states_normalized = pd.concat([memory_states_df, pd.Series(current_state).to_frame().T], ignore_index=True)
        memory_time_series_normalized = pd.concat([memory_time_series_df, pd.Series(current_time_series).to_frame().T], ignore_index=True)
        memory_next_states_normalized = pd.concat([memory_states_df, pd.Series(next_state).to_frame().T], ignore_index=True)
        memory_next_time_series_normalized = pd.concat([memory_time_series_df, pd.Series(next_time_series).to_frame().T], ignore_index=True)



        # Print the normalized DataFrames
        # print("Normalized Memory States:\n", memory_states_normalized)
        # print("\nNormalized Memory Time Series:\n", memory_time_series_normalized)
        # print("\nMemory Next States Normalized:\n", memory_next_states_normalized)
        # print("\nMemory Next Time Series Normalized:\n", memory_next_time_series_normalized)


        # Normalize current and next states
        norm_current_state = memory_states_normalized.apply(lambda x: normalize_array(x), axis=0).iloc[-1]
        norm_next_state = memory_next_states_normalized.apply(lambda x: normalize_array(x), axis=0).iloc[-1]

        # Normalize current and next time series
        norm_current_time_series = memory_time_series_normalized.apply(lambda x: normalize_array(x), axis=0).iloc[-1]
        norm_next_time_series = memory_next_time_series_normalized.apply(lambda x: normalize_array(x), axis=0).iloc[-1]

    
    else:
        # Use raw values if memory is empty
        norm_current_state = current_state
        norm_next_state = next_state
        norm_current_time_series = current_time_series
        norm_next_time_series = next_time_series
    # print(norm_current_state, norm_next_state,norm_current_time_series, norm_next_time_series )
    # print(norm_current_state,norm_current_time_series)
    # Calculate reward using normalized or raw values.
    # Note: `index` counts positions in the selected feature list while the arrays are full width, so
    # for any subset of features the deltas are read from the wrong positions. security_reward fixes this.
    for index, feature in enumerate(static_features):
        delta = (norm_next_state[index] - norm_current_state[index])
        reward += delta * REWARD_WEIGHTS.get(feature, 0)

    for index, time_series_feature in enumerate(time_features):
        delta = (norm_next_time_series[index] - norm_current_time_series[index])
        reward += delta * REWARD_WEIGHTS.get(time_series_feature, 0)
    # Print normalized values
    # print("\nNormalized Current State:")
    # print(norm_current_state)

    # print("\nNormalized Next State:")
    # print(norm_next_state)

    # print("\nNormalized Current Time Series:")
    # print(norm_current_time_series)

    # print("\nNormalized Next Time Series:")
    # print(norm_next_time_series)
    # print(reward)
    return reward



