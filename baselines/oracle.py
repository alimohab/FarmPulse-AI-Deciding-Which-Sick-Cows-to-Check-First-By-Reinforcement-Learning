"""Exact returns in the simulator, with no sampling.

The simulator's transitions are known, so the best possible return can be computed by value iteration. The state
is everything the simulator uses: level, case age in hours, illness load and hours since the start of the simulated case.
Time only moves forward, so one sweep from the 14-day limit back to hour 0 is exact (nothing is left to converge).

The same sweep with a fixed policy instead of the max gives that policy's exact return.
"""
import numpy as np


class Solver:
    def __init__(self, farm):
        c = self.c = farm.core
        self.n_age = c.AGE_EDGES[-1] + 1            # ages from 72 h on behave the same, so they share one index
        self.n_load = c.LOAD_MAX + 1
        self.n_sick = 4 * self.n_load               # x = (level - 1) * n_load + load, then the Normal hours so far
        self.bucket = np.digitize(np.arange(self.n_age), c.AGE_EDGES)
        self.next_age = np.minimum(np.arange(self.n_age) + 1, self.n_age - 1)
        self.steps = [self._one_hour(farm, v) for v in (0.0, farm.sim.vet_step)]

        rows = farm.starts["test"].astype(int)      # start states as a distribution over (age, level, load)
        assert (rows == farm.starts["test"]).all(), "ages and loads must be whole numbers"
        self.start = np.zeros((self.n_age, 4, self.n_load))
        np.add.at(self.start, (np.minimum(rows[:, 1], self.n_age - 1), rows[:, 0] - 1, rows[:, 2]), 1)
        self.start /= self.start.sum()

    def _one_hour(self, farm, vet_step):
        """For one hour: next state [x, next level], its probability [age group, x, next level] and the expected
        reward [age group, x]. State n_x stands for "the case is over"."""
        c, streak = self.c, self.c.NORMAL_STREAK
        self.n_x = self.n_sick + (streak - 1) * self.n_load
        target = np.full((self.n_x, 5), self.n_x)
        prob, reward = np.zeros((3, self.n_x, 5)), np.zeros((3, self.n_x))
        for x in range(self.n_x):
            block, load = divmod(x, self.n_load)
            level, quiet = (block + 1, 0) if block < 4 else (c.NORMAL, block - 3)
            group = np.digitize(load, c.LOAD_EDGES)
            p = farm.P[level, group] if level else np.tile(farm.P_normal[quiet, group], (3, 1))
            better = p[:, 1:] * vet_step
            prob[:, x] = p - np.pad(better, ((0, 0), (1, 0))) + np.pad(better, ((0, 0), (0, 1)))
            for nxt in range(5):
                new_load = c.add_load(nxt, load)
                if nxt > c.NORMAL:
                    target[x, nxt] = (nxt - 1) * self.n_load + new_load
                elif quiet + 1 < streak:
                    target[x, nxt] = (4 + quiet) * self.n_load + new_load     # looks Normal, the case is not over yet
            gain = np.sign(level - np.arange(5)) + c.WELFARE_COST[level] * c.STEP_HOURS / 6
            reward[:, x] = prob[:, x] @ gain
        return target, prob, reward

    def solve(self, policy=None):
        """policy: probabilities [level 1..4, age, action], or None for the best one, which also sees the load.
        Returns the value [age, level, load] of a case and, for the best policy, its actions [age, level, load]."""
        c, A = self.c, self.n_age
        # U[v][age, left, x]: value with `left` hours to go before the next decision (v=1: the vet is visiting)
        U, actions = np.zeros((2, A, max(c.ACTION_HOURS) + 1, self.n_x + 1)), None
        if policy is not None:
            weights = policy.transpose(2, 1, 0)[..., None]                    # [action, age, level, 1]
        for _ in range(c.HORIZON):
            new = np.zeros_like(U)
            for v, (target, prob, reward) in enumerate(self.steps):
                ahead, later = reward[self.bucket][:, None], c.GAMMA * U[v][self.next_age]
                for nxt in range(5):
                    ahead = ahead + later[..., target[:, nxt]] * prob[self.bucket][:, None, :, nxt]
                new[v][:, 1:, :-1] = ahead[:, :-1]
                if v == 0:                                # looks Normal after the interval: no decision until sick again
                    new[:, :, 0, self.n_sick:-1] = ahead[:, 0, self.n_sick:]
            q = np.stack([new[int(a == c.VET)][:, c.ACTION_HOURS[a], :self.n_sick] - c.ACTION_COST[a] for a in range(c.N_ACTIONS)])
            q = q.reshape(c.N_ACTIONS, A, 4, self.n_load)
            q[1:, :, c.URGENT - 1] = q[c.VET, :, c.URGENT - 1]                # Urgent: the vet call is forced
            if policy is None:
                V, actions = q.max(axis=0), q.argmax(axis=0)
            else:
                V = (q * weights).sum(axis=0)
            new[:, :, 0, :self.n_sick] = V.reshape(A, self.n_sick)
            done = np.abs(new - U).max() < 1e-10                              # more hours would not change anything
            U = new
            if done:
                break
        return U[0][:, 0, :self.n_sick].reshape(A, 4, self.n_load), actions

    def score(self, values):
        """Average over the test cows' start states."""
        return float((values * self.start).sum())

    def table_probs(self, table):
        """One action for each of the 15 states -> probabilities [level, age, action]."""
        return np.eye(self.c.N_ACTIONS)[np.asarray(table).reshape(5, 3)[1:][:, self.bucket]]

    def evaluate_table(self, table):
        return self.score(self.solve(self.table_probs(table))[0])
