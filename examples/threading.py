import multiprocessing
import random

import psutil
from pybullet_tools.motion_env import DeadlineEnv
from pybullet_tools.simulator_controlled import run

# total algorithm time took
# total time of the whole thing
# total time of the motion planning
# whether it meets deadline
# execution time of the plan (combined)
# actions of the algorithm
# run simulation


import time
import numpy as np

def main():
    rect_x = [(2, 12), (12, 22), (22, 32)]  # rectangle x's

    plan_1 = [(2, 12, 0), (12, 12, 0), (22, 12, 0)]
    rect_y_1 = [(8, 16), (8, 16), (8, 16)]
    end_plan_1 = [(12, 12, 0), (22, 12, 0), (32, 12, 0)]

    plan_2 = [(2, 4, 0), (22, 4, 0), (22, 4, 0)]
    rect_y_2 = [(0, 8), (0, 8), (0, 8)]
    end_plan_2 = [(12, 4, 0), (22, 4, 0), (32, 4, 0)]

    plan_3 = [(2, -4, 0), (12, -4, 0), (22, -4, 0)]
    rect_y_3 = [(-8, 0), (-8, 0), (-8, 0)]
    end_plan_3 = [(12, -4, 0), (22, -4, 0), (32, -4, 0)]

    plan_4 = [(2, -12, 0), (12, -12, 0), (22, -12, 0)]
    rect_y_4 = [(-16, -8), (-16, -8), (-16, -8)]
    end_plan_4 = [(12, -12, 0), (22, -12, 0), (32, -12, 0)]

    plans = [plan_1, plan_2, plan_3, plan_4]
    end_plans = [end_plan_1, end_plan_2, end_plan_3, end_plan_4]
    rect_y_plan = [rect_y_1, rect_y_2, rect_y_3, rect_y_4]
    m_actions = [len(plan_1), len(plan_2), len(plan_3), len(plan_4)]
    deadline = 100

    num_plans = 4

    plan_1_status = [-1]
    plan_2_status = [-1]
    plan_3_status = [-1]
    plan_4_status = [-1]

    plan_status = [plan_1_status, plan_2_status, plan_3_status, plan_4_status]

    plan_process = []

    # [(2, 12)] [(8, 16)]

    # start all plans
    conn1, conn2 = multiprocessing.Pipe()

    for i in range(num_plans):
        worker_threads = multiprocessing.Process(target=run, args=(rect_x, rect_y_plan[i], plans[i], end_plans[i], len(plans[i]), plan_status[i], conn2))
        worker_threads.start()
        time.sleep(5)
        print("Starting Thread")
        p = psutil.Process(worker_threads.pid)
        p.suspend()
        plan_process.append(p)


    state = np.zeros(3 * len(plans) + 1)

    print("Simulation Starting")
    action = 0
    while True:
        env = DeadlineEnv(state, len(plans), m_actions, deadline)
        if env.is_done():
            reward = env.get_reward()
            break

        data = -1

        # motion plan for 1 second
        plan_process[action].resume()
        time.sleep(1)
        plan_process[action].suspend()

        action += 1
        action = action % 4

        if conn1.poll():
            data = conn1.recv()

        print(state)
        print(data)

        state[0] += 1

        # update state
        if data != -1:
            state[env.get_pt(action)] = 0
            state[env.get_ri(action)] += 1
            state[env.get_et(action)] += int(data//50)
        else:
            state[env.get_pt(action)] += 1


    print("Win" if reward > 0 else "Lost")


if __name__ == '__main__':
    main()


# def worker_function():
#     print("Process started.")
#
#     # get a random integer
#     random_int = random.randint(5, 10)
#
#     print(f"Worker started for {random_int} seconds...")
#     time.sleep(random_int)
#     print("Worker is finished pausing.")
#
#
# if __name__ == "__main__":
#     # Create a process and pass the events to it
#     worker_process = multiprocessing.Process(target=worker_function)
#
#     # Start the process
#     worker_process.start()
#
#     print("Main PID: ", os.getpid())
#     print("Thread ID: ", worker_process.pid)
#
#     p = psutil.Process(worker_process.pid)
#
#     print("Running for 2.5 seconds")
#     # Let the process run for a while
#     time.sleep(2.5)
#
#     print("Pausing for 2.5 seconds")
#
#     p.suspend()
#     time.sleep(2.5)
#
#     print("Resuming thread")
#
#     cur_time = time.time()
#
#     p.resume()
#
#     worker_process.join()
#
#     end_time = time.time()
#
#     print("Total time paused: ", end_time - cur_time)
