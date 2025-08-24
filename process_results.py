import math
import pickle
import argparse


# load results into dictionary from pickle file

def list_to_density_map(lst, scaling_factor=1.):
    lst.sort()

    lowest_positive = math.inf
    for i in range(len(lst)):
        lst[i] = int(float(lst[i]) * scaling_factor)
        if 0 < lst[i] < lowest_positive:
            lowest_positive = lst[i]

    density_map = {}
    for i in range(len(lst)):
        if lst[i] not in density_map:
            density_map[lst[i]] = 0
        density_map[lst[i]] += 1

    # if a key is 0, merge that with the next highest key

    if 0 in density_map:
        if lowest_positive == math.inf:
            lowest_positive = 1
        density_map[lowest_positive] = density_map[0] + density_map.get(lowest_positive, 0)
        density_map.pop(0)

    for key in density_map:
        density_map[key] /= float(len(lst))

    return density_map


def density_map_to_cumalative_density_map(density_map):
    cumulative_density_map = {}
    total = 0
    for key in density_map:
        total += density_map[key]
        cumulative_density_map[key] = total
    return cumulative_density_map


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument("--n_plans", type=int, help="number of plans")
    parser.add_argument("--iteration", type=int, help="iteration id")

    args = parser.parse_args()

    num_plans = args.n_plans
    iteration_id = args.iteration

    for plan_id in range(num_plans):
        planning_times = {}
        exec_times = {}

        for action_id in range(3):
            with open(f'runs/planning_times_{plan_id}_{action_id}_{iteration_id}.pkl', 'rb') as f:
                planning_times[action_id] = list_to_density_map(pickle.load(f),
                                                                scaling_factor=1 / 10.)
            f.close()

            with open(f'runs/exec_times_{plan_id}_{action_id}_{iteration_id}.pkl', 'rb') as f:
                exec_times[action_id] = list_to_density_map(pickle.load(f),
                                                            scaling_factor=1 / 150.)
            f.close()

        # turn planning time times into a cumulative distribution map
        planning_cumalative_density_map = {}
        for action_id in planning_times:
            planning_cumalative_density_map[action_id] = density_map_to_cumalative_density_map(
                planning_times[action_id])

        # turn exec times into a density map
        exec_density_map = {}
        for action_id in exec_times:
            exec_density_map[action_id] = exec_times[action_id]

        # save the maps
        with open(f'runs/processed/planning_density_map_{plan_id}_{iteration_id}.pkl', 'wb') as f:
            pickle.dump(planning_cumalative_density_map, f)
        f.close()

        with open(f'runs/processed/exec_density_map_{plan_id}_{iteration_id}.pkl', 'wb') as f:
            pickle.dump(exec_density_map, f)
        f.close()

        print(f'Plan {plan_id} processed')
