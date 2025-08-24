from collections import deque

import matplotlib.pyplot as plt
import networkx as nx
import pylab
from utils import *


def generate_graph_given_environment(environment, filename):
    G = nx.DiGraph()

    """
    [
        [1, 1, 1],
        [1, 1, 2],
    ]
    """

    shared_array = []

    for plan_id in range(len(environment.m_actions)):
        tmp = []
        for action_id in range(len(environment.m_actions[plan_id])):
            action = environment.m_actions[plan_id][action_id]
            tmp.append(action.shared)

        shared_array.append(tmp)

    """
    1:0,1,2
    2:0,1,2
    3:0,1,2
    4:3
    """

    assign_num_dict = {}
    current_node = deque()
    current_node.append("Start")
    current_number = 1

    for action_id in range(len(shared_array[0])):
        print("Hi")
        cur_level_dict = {}
        for plan_id in range(len(shared_array)):
            shared = shared_array[plan_id][action_id]
            cur_level_dict[tuple(shared)] = current_number
            current_number += 1

        # TODO: Limit children
        sz = len(current_node)
        for i in range(sz):
            nd = current_node.popleft()
            vis = set()
            for key in cur_level_dict:
                if nd == "Start":
                    G.add_edge(nd, str(key))
                else:
                    gd = True
                    for k in key:
                        if k not in nd:
                            gd = False
                            break
                    if gd:
                        G.add_edge(str(nd), str(key))
                    else:
                        continue

                if key not in vis:
                    vis.add(key)
                    current_node.append(key)


    options = {
        'node_color': 'blue',
        'node_size': 10000,
        'width': 3,
        'arrowstyle': '-|>',
        'arrowsize': 12,
    }

    nx.draw_networkx(G, arrows=True, **options)
    pylab.show()


if __name__ == '__main__':
    envs = get_environments()

    generate_graph_given_environment(envs[0], f"env")
