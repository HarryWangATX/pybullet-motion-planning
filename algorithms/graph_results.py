import math
import pickle
import argparse
from matplotlib import pyplot as plt
from deadline_env import DeadlineEnv, Actions
from utils import *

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

def graph_given_env(deadline_env, env_name, scale_up=True):
    # remove last element from list

    actions = deadline_env.m_actions

    for plan_id, action in enumerate(actions):
        mn_plan_time = math.inf
        mx_plan_time = -math.inf
        mn_exec_time = math.inf
        mx_exec_time = -math.inf
        for action_id, a in enumerate(action):
            planning_times = a.P
            exec_times = a.E

            with open(f'runs/planning_times_{plan_id}_{action_id}_{0}.pkl', 'rb') as f:
                lst = pickle.load(f)
                for x in lst:
                    mn_plan_time = min(mn_plan_time, round(x))
                    mx_plan_time = max(mx_plan_time, round(x))
            f.close()

            with open(f'runs/exec_times_{plan_id}_{action_id}_{0}.pkl', 'rb') as f:
                lst = pickle.load(f)
                for x in lst:
                    mn_exec_time = min(mn_exec_time, round(x) // 20)
                    mx_exec_time = max(mx_exec_time, round(x) // 20)
            f.close()

        for action_id, a in enumerate(action):
            planning_times = a.P
            exec_times = a.E

            with open(f'runs/planning_times_{plan_id}_{action_id}_{0}.pkl', 'rb') as f:
                planning_times = np.round(pickle.load(f))
            f.close()

            with open(f'runs/exec_times_{plan_id}_{action_id}_{0}.pkl', 'rb') as f:
                exec_times = np.round(pickle.load(f)) // 20
            f.close()


            plt.hist(planning_times, alpha=0.5, label='planning times', range=(max(mn_plan_time - 1, 0), mx_plan_time + 2))
            plt.xlabel('Time')
            plt.ylabel('Frequency')
            plt.title('Planning Time Histogram')

            # save plot
            plt.savefig(f'results/result_graphs/{env_name}/planning_times_{plan_id}_{action_id}.png')

            plt.clf()
            plt.hist(exec_times, color='#ff7f0e', alpha=0.5, label='exec times', range=(max(mn_exec_time - 1, 0), mx_exec_time + 2))
            plt.xlabel('Time')
            plt.ylabel('Frequency')
            plt.title('Execution Time Histogram')

            # save plot

            plt.savefig(f'results/result_graphs/{env_name}/exec_times_{plan_id}_{action_id}.png')
            plt.clf()


if __name__ == '__main__':
    envs = []
    envs.append(create_navigation_environment())

    for index, env in enumerate(envs):
        graph_given_env(env, f"env_{index}", scale_up=True)
        print(f"Graphed env_{index}")