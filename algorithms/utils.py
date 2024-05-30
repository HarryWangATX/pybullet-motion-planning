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


def create_kitchen_environment_from_processed_data(folder_name, side_iteration=1, top_iteration=1):
    num_side = 2
    num_top = 4

    side_planning_cumulative_density_maps = [None] * num_side
    top_planning_cumulative_density_maps = [None] * num_top

    side_exec_density_maps = [None] * num_side
    top_exec_density_maps = [None] * num_top

    for i in range(num_side):
        with open(f'results/{folder_name}/planning_density_map_{i}_side_{side_iteration}.pkl', 'rb') as f:
            side_planning_cumulative_density_maps[i] = pickle.load(f)
        f.close()

        with open(f'results/{folder_name}/exec_density_map_{i}_side_{side_iteration}.pkl', 'rb') as f:
            side_exec_density_maps[i] = pickle.load(f)
        f.close()

    for i in range(num_top):
        with open(f'results/{folder_name}/planning_density_map_{i}_top_{top_iteration}.pkl', 'rb') as f:
            top_planning_cumulative_density_maps[i] = pickle.load(f)
        f.close()

        with open(f'results/{folder_name}/exec_density_map_{i}_top_{top_iteration}.pkl', 'rb') as f:
            top_exec_density_maps[i] = pickle.load(f)
        f.close()

    # combine side env and top env together

    actions = [[] for _ in range(num_side * num_top)]

    plan_cnt = 0
    for i in range(num_side):
        for j in range(num_top):
            for side_action_id in side_planning_cumulative_density_maps[i]:
                # print(plan_cnt, side_action_id, side_planning_cumulative_density_maps[i][side_action_id])
                actions[plan_cnt].append(Actions(side_planning_cumulative_density_maps[i][side_action_id],
                                                 side_exec_density_maps[i][side_action_id], [plan_cnt]))

            for top_action_id in top_planning_cumulative_density_maps[j]:
                # print(plan_cnt, top_action_id, top_exec_density_maps[j][top_action_id])
                actions[plan_cnt].append(Actions(top_planning_cumulative_density_maps[j][top_action_id],
                                                 top_exec_density_maps[j][top_action_id], [plan_cnt]))

            plan_cnt += 1

    # for i in range(8):
    #     for j in range(len(actions[i])):
    #         print(actions[i][j].P)
    #         print(actions[i][j].E)
    #         print(actions[i][j].shared)
    #         print()
    #
    #     print("=====================================")


    kitchen_env = DeadlineEnv(num_side * num_top, actions, 40)

    return kitchen_env
