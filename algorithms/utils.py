import copy
import pickle
from copy import deepcopy

import numpy as np

from deadline_env import Actions, DeadlineEnv


def get_environments():
    envs = []
    a11 = Actions({2: 0.2, 3: 0.8, 4: 1}, {1: 1}, [0])
    a12 = Actions({1: 0.2, 3: 0.8, 5: 1}, {1: 1}, [0])
    a13 = Actions({2: 0.5, 4: 1}, {1: 1}, [0])

    a21 = Actions({2: 0.2, 3: 0.8, 4: 1}, {1: 1}, [1, 2, 3])
    a22 = Actions({2: 0.2, 3: 0.8, 4: 1}, {1: 1}, [1, 2])
    a23 = Actions({1: 0.3, 2: 0.4, 3: 0.6, 4: 0.7, 5: 1}, {1: 1}, [1])

    a31 = Actions({2: 0.2, 3: 0.8, 4: 1}, {1: 1}, [1, 2, 3])
    a32 = Actions({2: 0.2, 3: 0.8, 4: 1}, {1: 1}, [1, 2])
    a33 = Actions({1: 0.5, 5: 1}, {1: 1}, [2])

    a41 = Actions({2: 0.2, 3: 0.8, 4: 1}, {1: 1}, [1, 2, 3])
    a42 = Actions({1: 0.1, 2: 0.3, 3: 0.7, 4: 0.9, 5: 1}, {1: 1}, [3])
    a43 = Actions({1: 0.1, 2: 0.3, 3: 0.7, 4: 0.9, 5: 1}, {1: 1}, [3])
    env = DeadlineEnv(4, [[a11, a12, a13], [a21, a22, a23], [a31, a32, a33], [a41, a42, a43]], deadline=14)

    envs.append(env)

    a11_2 = Actions({1: 0.1, 2: 0.3, 5: 0.7, 8: 0.9, 9: 1}, {1: 0.25, 3: 0.5, 5: 0.25}, [0])
    a21_2 = Actions({1: 0.3, 5: 0.7, 9: 1}, {1: 0.25, 3: 0.5, 5: 0.25}, [1])
    env_1 = DeadlineEnv(2, [[a11_2], [a21_2]], 9)

    envs.append(env_1)

    a11_3 = Actions({8: 1}, {5: 1}, [0, 1, 2])
    a12_3 = Actions({1: 0.8, 20: 1}, {1: 0.4, 8: 0.7}, [0])

    a21_3 = Actions({8: 1}, {5: 1}, [0, 1, 2])
    a22_3 = Actions({1: 1}, {1: 0.3, 8: 0.7}, [1])

    a31_3 = Actions({8: 1}, {5: 1}, [0, 1, 2])
    a32_3 = Actions({1: 0.8, 20: 1}, {1: 0.4, 8: 0.7}, [2])

    a41_3 = Actions({8: 1}, {5: 1}, [3])
    a42_3 = Actions({1: 1}, {1: 0.35, 8: 0.65}, [3])
    env_2 = DeadlineEnv(4, [[a11_3, a12_3], [a21_3, a22_3], [a31_3, a32_3], [a41_3, a42_3]], 20)

    envs.append(env_2)

    a11_4 = Actions({1: 0.3, 2: 0.45, 3: 0.55, 4: 0.7, 5: 1}, {1: 1}, [0])
    a21_4 = Actions({2: 0.1, 3: 0.9, 4: 1}, {1: 1}, [1])
    env_3 = DeadlineEnv(2, [[a11_4], [a21_4]], 4)

    envs.append(env_3)

    a11_5 = Actions({8: 1}, {1: 1}, [0, 1, 2])
    a12_5 = Actions({1: 0.33, 10: 1}, {1: 1}, [0])

    a21_5 = Actions({8: 1}, {1: 1}, [0, 1, 2])
    a22_5 = Actions({1: 0.33, 10: 1}, {1: 1}, [1])

    a31_5 = Actions({8: 1}, {1: 1}, [0, 1, 2])
    a32_5 = Actions({1: 0.33, 10: 1}, {1: 1}, [2])

    env_4 = DeadlineEnv(3, [[a11_5, a12_5], [a21_5, a22_5], [a31_5, a32_5]], 14)

    envs.append(env_4)

    return envs


def scale_down_execution_maps(execution_maps, scaling_factor):
    new_map = {}

    for key in execution_maps:
        new_map[key * scaling_factor] = execution_maps[key]

    return new_map


def create_navigation_environment():
    num_plans = 4
    iteration = 0
    planning_times = [None] * num_plans
    exec_times = [None] * num_plans

    for plan_id in range(num_plans):
        with open(f'runs/processed/planning_density_map_{plan_id}_{iteration}.pkl', 'rb') as f:
            planning_times[plan_id] = pickle.load(f)
        f.close()

        with open(f'runs/processed/exec_density_map_{plan_id}_{iteration}.pkl', 'rb') as f:
            exec_times[plan_id] = pickle.load(f)
        f.close()

    actions = [[] for _ in range(num_plans)]

    for plan_id in range(num_plans):
        for action in planning_times[plan_id]:
            actions[plan_id].append(Actions(planning_times[plan_id][action], exec_times[plan_id][action], [plan_id]))

    actions[1][0].shared = [1, 2]
    actions[2][0] = copy.deepcopy(actions[1][0])

    env = DeadlineEnv(num_plans, actions, 20)
    return env
