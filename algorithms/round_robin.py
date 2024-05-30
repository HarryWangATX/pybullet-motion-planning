from utils import *

if __name__ == '__main__':
    envs = get_environments()
    envs.append(create_kitchen_environment_from_processed_data("binned", 2, 1))
    # get round robin statistics

    run_episodes = 10000
    cnt = 0
    for env in envs:
        env.reset()
        running_reward = 0
        for episode in range(run_episodes):
            action = 0
            env.reset()
            while True:
                state, reward, done = env.step(action)
                action = (action + 1) % env.n_plans

                if done:
                    running_reward += 1 if reward > 0 else 0
                    break

        print(f"Environment {cnt}Round Robin: {running_reward/run_episodes}")
        cnt += 1