import pickle
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument("--plan", type=int, help="plan id")
    parser.add_argument("--action", type=int, help="action id")
    parser.add_argument("--iteration", type=int, help="iteration id")

    args = parser.parse_args()

    # load results into dictionary from pickle file

    plan_id = args.plan
    action_id = args.action
    iteration_id = args.iteration

    with open(f'runs/planning_times_{plan_id}_{action_id}_{iteration_id}.pkl', 'rb') as f:
        planning_times = pickle.load(f)
    f.close()

    with open(f'runs/exec_times_{plan_id}_{action_id}_{iteration_id}.pkl', 'rb') as f:
        exec_times = pickle.load(f)
    f.close()


    planning_times.sort()

    # print(planning_times[action_id])

    print("Mean Planning Time:", sum(planning_times) / len(planning_times))
    print("Mean Execution Time:", sum(exec_times) / len(exec_times))
    print()



    # load in processed times

    with open(f'runs/processed/planning_density_map_{plan_id}_{iteration_id}.pkl', 'rb') as f:
        planning_cumalative_density_map = pickle.load(f)
    f.close()

    with open(f'runs/processed/exec_density_map_{plan_id}_{iteration_id}.pkl', 'rb') as f:
        exec_density_map = pickle.load(f)
    f.close()

    print("Planning Cumulative Density Map:", planning_cumalative_density_map)
    print("Execution Density Map:", exec_density_map)

