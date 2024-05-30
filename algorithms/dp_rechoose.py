import os
from copy import deepcopy
from datetime import datetime
import random
from utils import get_environments, create_kitchen_environment_from_processed_data

import numpy as np

from deadline_env import Actions, DeadlineEnv

total_test_episodes = 1000
max_ep_len = 41


def weighted_average(cumulative_probabilities_map):
    cumulative_probabilities = sorted(cumulative_probabilities_map.values())
    values = list(cumulative_probabilities_map.keys())

    weighted_sum = 0
    total_weight = cumulative_probabilities[-1]

    for i in range(len(cumulative_probabilities)):
        weight = cumulative_probabilities[i]
        if i > 0:
            weight -= cumulative_probabilities[i - 1]

        weighted_sum += weight * values[i]

    return weighted_sum / total_weight


def weighted_average_density(density_map):
    values = list(density_map.keys())
    probabilities = list(density_map.values())

    total_weighted_sum = sum(value * probability for value, probability in zip(values, probabilities))
    total_weight = sum(probabilities)

    return total_weighted_sum / total_weight


def cumulative_to_density(cumulative_probabilities_map):
    density_probabilities_map = {}

    cumulative_probs = sorted(cumulative_probabilities_map.values())
    values = list(cumulative_probabilities_map.keys())

    for i in range(len(cumulative_probs)):
        density_prob = cumulative_probs[i]
        if i > 0:
            density_prob -= cumulative_probs[i - 1]

        density_probabilities_map[values[i]] = density_prob

    return density_probabilities_map


def get_proba_under(execution, t):
    proba = 0.0
    for e_t in execution:
        if e_t <= t:
            proba += execution[e_t]

    return proba


dp = {}


def compute_success(plan_i, action_i, timestep, cur_planning, execution_time, actions, shared, deadline, p_norm=1):
    if action_i >= len(actions[plan_i]):
        return 1 if execution_time + timestep <= deadline else 0
    if action_i == len(actions[plan_i]) - 1:
        # print("Inside")
        proba = 0.0

        density_planning = cumulative_to_density(actions[plan_i][action_i].P)
        total_prob = 0.0

        for potential in density_planning:
            if potential >= cur_planning:
                total_prob += density_planning[potential]

        # print("Debug: ", density_planning, total_prob)
        for t_inner in range(0, deadline - timestep + 1):

            # print(density_planning, actions[plan_i][action_i].E)
            if (t_inner + cur_planning) not in density_planning:
                continue

            proba += density_planning[t_inner + cur_planning] / total_prob * get_proba_under(
                actions[plan_i][action_i].E, deadline - t_inner - timestep - execution_time)

        if f'{plan_i}_{action_i}_{timestep}_{execution_time}' not in dp:
            dp[f'{plan_i}_{action_i}_{timestep}_{execution_time}'] = {}

        dp[f'{plan_i}_{action_i}_{timestep}_{execution_time}'][tuple(shared)] = proba

        # print("Inner: ", action_i, timestep, proba)
        return proba

    if f'{plan_i}_{action_i}_{timestep}_{execution_time}' in dp and tuple(shared) in dp[
        f'{plan_i}_{action_i}_{timestep}_{execution_time}']:
        return dp[f'{plan_i}_{action_i}_{timestep}_{execution_time}'][tuple(shared)]

    actual_proba = 0.0
    density_planning = cumulative_to_density(actions[plan_i][action_i].P)
    total_prob = 0.0

    for potential in density_planning:
        if potential >= cur_planning:
            total_prob += density_planning[potential]

    # print("Total Prob: ", total_prob)
    # print("Density Planning: ", density_planning)

    for s_i in shared:
        proba = 0.0
        for t_inner in range(0, deadline - timestep + 1):
            if (t_inner + cur_planning) not in density_planning:
                continue

            for e_t in actions[plan_i][action_i].E:
                proba += (density_planning[t_inner + cur_planning] / total_prob * actions[plan_i][action_i].E[e_t] *
                          compute_success(s_i, action_i + 1, timestep + t_inner, 0, execution_time + e_t, actions,
                                             actions[s_i][action_i + 1].shared, deadline, p_norm))

        actual_proba += pow(proba, p_norm)


    # print(actual_proba)
    actual_proba = pow(actual_proba, 1.0 / p_norm)
    # print(actual_proba)

    if f'{plan_i}_{action_i}_{timestep}_{execution_time}' not in dp:
        dp[f'{plan_i}_{action_i}_{timestep}_{execution_time}'] = {}

    dp[f'{plan_i}_{action_i}_{timestep}_{execution_time}'][tuple(shared)] = actual_proba

    return actual_proba


# dp[i][j][k] = probability of success at action i, current timestep j, and cumulative execution time so far
if __name__ == '__main__':
    proba_success = {}

    envs = [create_kitchen_environment_from_processed_data("binned",2, 1)]

    p_norms = [1]

    print("started")

    env = envs[0]
    for i in range(env.n_plans):
        if round(env.state[env.get_ri(i)]) >= len(env.m_actions[i]):
            proba_success[i] = 0
            continue

        dp = {}
        proba_success[i] = compute_success(i, round(env.state[env.get_ri(i)]), 0,
                                           round(env.state[env.get_pt(i)]), round(env.state[env.get_et(i)]),
                                           env.m_actions,
                                           env.m_actions[i][round(env.state[env.get_ri(i)])].shared,
                                           env.deadline, 1)

    print(proba_success)

    for p_norm in p_norms:
        for index, env_2 in enumerate(envs):
            total_reward = 0
            for ep in range(1, total_test_episodes + 1):
                if ep % 2 == 0:
                    print(f"Episode {ep}, Average Reward Per {ep} Episodes: {float(total_reward) / ep}")

                ep_reward = 0
                env = deepcopy(env_2)
                state = env.reset()

                for t in range(1, max_ep_len + 1):
                    proba_success = {}

                    for i in range(env.n_plans):
                        if round(env.state[env.get_ri(i)]) >= len(env.m_actions[i]):
                            proba_success[i] = 0
                            continue

                        dp = {}
                        proba_success[i] = compute_success(i, round(env.state[env.get_ri(i)]), t-1,
                                                           round(env.state[env.get_pt(i)]), round(env.state[env.get_et(i)]),
                                                           env.m_actions,
                                                           env.m_actions[i][round(env.state[env.get_ri(i)])].shared,
                                                           env.deadline, p_norm)


                    # print()
                    action = max(proba_success, key=lambda k: proba_success[k])
                    state, reward, done = env.step(action)
                    ep_reward += reward

                    if done:
                        break

                total_reward += 0 if ep_reward < 0 else 1

            print(
                f"P-Norm {p_norm} - Environment {index + 1} - Average Reward Per {total_test_episodes} Episodes: {float(total_reward) / total_test_episodes}")
