import numpy as np

class DeadlineEnv:
    def __init__(self, states, n_plans, m_actions, deadline):
        self.n_plans = n_plans
        self.m_actions = m_actions
        self.deadline = deadline
        self.state = states

    def set_state(self, state):
        self.state = state

    def get_pt(self, ix):
        return ix + 1 + 2 * self.n_plans

    def get_et(self, ix):
        return ix + 1

    def get_ri(self, ix):
        return ix + 1 + self.n_plans

    def is_done(self):
        if self.state[0] >= self.deadline:
            return True

        for i in range(self.n_plans):
            if self.state[self.get_ri(i)] == self.m_actions[i]:
                if self.state[0] + self.state[self.get_et(i)] <= self.deadline:
                    return True

        return False

    def get_state(self):
        return np.copy(self.state)

    def get_reward(self):
        if not self.is_done():
            return 0

        for i in range(self.n_plans):
            if self.state[self.get_ri(i)] == self.m_actions[i]:
                if self.state[0] + self.state[self.get_et(i)] <= self.deadline:
                    return 1

        return -1
