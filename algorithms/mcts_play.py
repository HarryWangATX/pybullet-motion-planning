from copy import deepcopy

from mcts_stoch import MCTS
from deadline_env import Actions, DeadlineEnv
from total_greedy import compute_total_mean
from utils import *

def print_state(state):
    print(state, state.shape)
    print("Time Step: ", state[0])

    n_plans = (state.shape[0] - 1) // 3

    for i in range(n_plans):
        print(f"PLAN {i + 1}")
        print("Execution Time: ", state[i + 1])
        print("Last Found: ", state[i + n_plans + 1])
        print("Current Planning Time: ", state[i + 1 + 2 * n_plans])
        print("======================")


def play():
    mcts_print = False
    envs = get_environments()
    envs.extend([create_navigation_environment()])

    total_episode = 0

    for index, tmp_env in enumerate(envs):
        total_success = 0
        mean_times = compute_total_mean(tmp_env)
        allocated_time = min(mean_times.values(), key=lambda x: x)
        print(allocated_time)
        for epi in range(total_episode):
            if epi != 0 and epi % 10 == 0:
                # save current success rate to file
                with open("runs/mcts_results.txt", "a") as f:
                    f.write(f"Environment {index + 1} - Average Reward Per {epi} Episodes: {float(total_success) / epi}\n")
                f.close()

            env = deepcopy(tmp_env)
            env.reset()
            # print(env.state)
            mcts = MCTS(deepcopy(env))

            while not env.is_done():
                if mcts_print:
                    print("Current state:")
                    print(env.get_state())

                    print("Thinking...")

                mcts.search(round(allocated_time))
                if mcts_print:
                    num_rollouts, run_time = mcts.statistics()
                    print("Statistics: ", num_rollouts, "rollouts in", run_time, "seconds")
                move = mcts.best_move()

                if mcts_print:
                    print("MCTS chose move: ", move)

                env.step(move, debug=mcts_print)
                mcts.move(move, deepcopy(env))

                if mcts_print:
                    print('\n\n')

            if env.get_reward() > 0:
                total_success += 1

            if mcts_print and env.get_reward() > 0:
                print("Success")
            elif mcts_print:
                print("Failed")

        # print(f"Environment {index + 1} - Average Reward Per {total_episode} Episodes: {float(total_success) / total_episode}")




if __name__ == '__main__':
    play()