import numpy as np

class WeakOracle:
    def __init__(self, action_dim):
        self.action_dim = action_dim

    def get_action(self, observation):
        """
        Generates a weak oracle action based on the observation.
        Here, a simple heuristic-based action is provided.
        """

        action = np.random.uniform(-0.1, 0.1, self.action_dim)  # Weak nudge action
        return action


