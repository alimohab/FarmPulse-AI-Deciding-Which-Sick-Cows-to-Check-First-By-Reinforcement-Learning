"""Double DQN and PPO written from scratch in PyTorch (notebook sections 30-35).

Model selection: every ``eval_every`` steps the greedy policy is scored on fixed episodes
from the *training* farms, and each run keeps the weights with the best score (early
stopping on a validation set). The held-out test farm is never used to choose weights.
"""
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import N_ACTIONS, OBS_DIM
from .env import CowCaseEnv
from .policies import evaluate

DEVICE = torch.device("cpu")

EVAL_EVERY = 10_000
EVAL_SEEDS_TRAIN = [21, 22]
EVAL_EPISODES_TRAIN = 300

DQN_CONFIG = {
    "total_steps": 150_000,
    "lr": 5e-4,
    "buffer_size": 50_000,
    "batch_size": 128,
    "learning_starts": 2_000,
    "train_every": 2,
    "target_update": 1_000,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay_steps": 60_000,
    "grad_clip": 10.0,
}

PPO_CONFIG = {
    "total_steps": 150_000,
    "lr": 3e-4,
    "gae_lambda": 0.95,
    "rollout_steps": 2048,
    "epochs": 10,
    "minibatch_size": 256,
    "clip": 0.2,
    "value_coef": 0.5,
    "entropy_coef": 0.01,
    "grad_clip": 0.5,
}


def to_tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEVICE)


def mlp(in_dim, out_dim, hidden=(64, 64)):
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def training_score(policy, P_train, train_records):
    return evaluate(P_train, train_records, policy, EVAL_SEEDS_TRAIN, EVAL_EPISODES_TRAIN)["return"].mean()


# ---------------------------------------------------------------- Double DQN
class ReplayBuffer:
    def __init__(self, capacity, obs_dim):
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.discounts = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.capacity, self.size, self.pos = capacity, 0, 0

    def add(self, obs, action, reward, next_obs, discount, done):
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.discounts[i], self.dones[i] = next_obs, discount, done
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, batch_size)
        return (to_tensor(self.obs[idx]), torch.as_tensor(self.actions[idx], device=DEVICE),
                to_tensor(self.rewards[idx]), to_tensor(self.next_obs[idx]),
                to_tensor(self.discounts[idx]), to_tensor(self.dones[idx]))


class DoubleDQNAgent:
    def __init__(self, cfg, seed):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.q = mlp(OBS_DIM, N_ACTIONS).to(DEVICE)
        self.target = mlp(OBS_DIM, N_ACTIONS).to(DEVICE)
        self.target.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=cfg["lr"])
        self.buffer = None
        self.steps = 0

    def epsilon(self):
        frac = min(self.steps / self.cfg["eps_decay_steps"], 1.0)
        return self.cfg["eps_start"] + frac * (self.cfg["eps_end"] - self.cfg["eps_start"])

    def q_values(self, obs):
        with torch.no_grad():
            return self.q(to_tensor(obs)).cpu().numpy()

    def act(self, obs, greedy=True):
        if not greedy and self.rng.random() < self.epsilon():
            return int(self.rng.integers(N_ACTIONS))
        return int(np.argmax(self.q_values(obs)))

    def update(self):
        obs, actions, rewards, next_obs, discounts, dones = self.buffer.sample(self.cfg["batch_size"], self.rng)
        with torch.no_grad():
            best_next = self.q(next_obs).argmax(dim=1, keepdim=True)
            next_q = self.target(next_obs).gather(1, best_next).squeeze(1)
            targets = rewards + discounts * (1 - dones) * next_q
        q_taken = self.q(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_taken, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg["grad_clip"])
        self.optimizer.step()
        return loss.item()


def train_double_dqn(cfg, seed, P_train, train_records, log=print):
    env = CowCaseEnv(P_train, train_records, seed=seed)
    agent = DoubleDQNAgent(cfg, seed)
    agent.buffer = ReplayBuffer(cfg["buffer_size"], OBS_DIM)
    obs, _ = env.reset()
    ep_return, ep_disc, episodes, evals, losses = 0.0, 1.0, [], [], []
    best = (-np.inf, None, 0)
    for step in range(1, cfg["total_steps"] + 1):
        agent.steps = step
        action = agent.act(obs, greedy=False)
        next_obs, reward, term, trunc, info = env.step(action)
        agent.buffer.add(obs, action, reward, next_obs, info["discount"], float(term))
        ep_return += ep_disc * reward
        ep_disc *= info["discount"]
        obs = next_obs
        if step > cfg["learning_starts"] and step % cfg["train_every"] == 0:
            losses.append(agent.update())
        if step % cfg["target_update"] == 0:
            agent.target.load_state_dict(agent.q.state_dict())
        if term or trunc:
            episodes.append({"step": step, "return": ep_return})
            obs, _ = env.reset()
            ep_return, ep_disc = 0.0, 1.0
        if step % cfg.get("eval_every", EVAL_EVERY) == 0 or step == cfg["total_steps"]:
            score = training_score(agent, P_train, train_records)
            evals.append({"step": step, "return": score, "epsilon": agent.epsilon(),
                          "loss": float(np.mean(losses[-500:])) if losses else np.nan})
            log(f"  DQN seed {seed} | {step:>7} steps | eval return {score:7.3f} | eps {agent.epsilon():.2f}")
            if score > best[0]:
                best = (score, copy.deepcopy(agent.q.state_dict()), step)
    agent.q.load_state_dict(best[1])
    agent.best_score, agent.best_step = float(best[0]), best[2]
    log(f"  DQN seed {seed} | keeping weights from step {best[2]} (training-farm score {best[0]:.3f})")
    agent.buffer = None
    return agent, pd.DataFrame(episodes), pd.DataFrame(evals)


# ---------------------------------------------------------------- PPO
class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = mlp(OBS_DIM, N_ACTIONS)
        self.critic = mlp(OBS_DIM, 1)

    def dist(self, obs):
        return torch.distributions.Categorical(logits=self.actor(obs))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


class PPOAgent:
    def __init__(self, cfg, seed):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.net = ActorCritic().to(DEVICE)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"])

    def probs(self, obs):
        with torch.no_grad():
            return self.net.dist(to_tensor(obs)).probs.cpu().numpy()

    def act(self, obs, greedy=True):
        p = self.probs(obs)
        return int(np.argmax(p)) if greedy else int(self.rng.choice(N_ACTIONS, p=p / p.sum()))

    def sample(self, obs):
        with torch.no_grad():
            x = to_tensor(obs)
            dist = self.net.dist(x)
            action = dist.sample()
            return int(action.item()), float(dist.log_prob(action).item()), float(self.net.value(x).item())

    def advantages(self, rewards, values, discounts, dones, last_value):
        lam = self.cfg["gae_lambda"]
        adv = np.zeros(len(rewards), dtype=np.float32)
        running = 0.0
        for t in reversed(range(len(rewards))):
            next_value = last_value if t == len(rewards) - 1 else values[t + 1]
            not_done = 1.0 - dones[t]
            delta = rewards[t] + discounts[t] * next_value * not_done - values[t]
            running = delta + discounts[t] * lam * not_done * running
            adv[t] = running
        return adv, adv + values

    def update(self, obs, actions, old_log_probs, advantages, returns):
        obs, returns = to_tensor(obs), to_tensor(returns)
        actions = torch.as_tensor(actions, device=DEVICE)
        old_log_probs, advantages = to_tensor(old_log_probs), to_tensor(advantages)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        n = len(obs)
        log = {"policy_loss": [], "value_loss": [], "entropy": []}
        for _ in range(self.cfg["epochs"]):
            for idx in np.array_split(self.rng.permutation(n), max(n // self.cfg["minibatch_size"], 1)):
                idx = torch.as_tensor(idx, device=DEVICE)
                dist = self.net.dist(obs[idx])
                ratio = torch.exp(dist.log_prob(actions[idx]) - old_log_probs[idx])
                clipped = torch.clamp(ratio, 1 - self.cfg["clip"], 1 + self.cfg["clip"])
                policy_loss = -torch.min(ratio * advantages[idx], clipped * advantages[idx]).mean()
                value_loss = F.mse_loss(self.net.value(obs[idx]), returns[idx])
                entropy = dist.entropy().mean()
                loss = policy_loss + self.cfg["value_coef"] * value_loss - self.cfg["entropy_coef"] * entropy
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg["grad_clip"])
                self.optimizer.step()
                log["policy_loss"].append(policy_loss.item())
                log["value_loss"].append(value_loss.item())
                log["entropy"].append(entropy.item())
        return {k: float(np.mean(v)) for k, v in log.items()}


def train_ppo(cfg, seed, P_train, train_records, log=print):
    env = CowCaseEnv(P_train, train_records, seed=seed)
    agent = PPOAgent(cfg, seed)
    obs, _ = env.reset()
    ep_return, ep_disc, episodes, evals, last = 0.0, 1.0, [], [], {}
    best = (-np.inf, None, 0)
    step = 0
    while step < cfg["total_steps"]:
        buf = {k: [] for k in ["obs", "actions", "log_probs", "values", "rewards", "discounts", "dones"]}
        for _ in range(cfg["rollout_steps"]):
            action, log_prob, value = agent.sample(obs)
            next_obs, reward, term, trunc, info = env.step(action)
            buf["obs"].append(obs)
            buf["actions"].append(action)
            buf["log_probs"].append(log_prob)
            buf["values"].append(value)
            buf["rewards"].append(reward)
            buf["discounts"].append(info["discount"])
            buf["dones"].append(float(term))
            ep_return += ep_disc * reward
            ep_disc *= info["discount"]
            step += 1
            if term or trunc:
                episodes.append({"step": step, "return": ep_return})
                next_obs, _ = env.reset()
                ep_return, ep_disc = 0.0, 1.0
                if trunc:
                    buf["dones"][-1] = 1.0
            obs = next_obs
            if step % cfg.get("eval_every", EVAL_EVERY) == 0:
                score = training_score(agent, P_train, train_records)
                evals.append({"step": step, "return": score, **last})
                log(f"  PPO seed {seed} | {step:>7} steps | eval return {score:7.3f}")
                if score > best[0]:
                    best = (score, copy.deepcopy(agent.net.state_dict()), step)
        with torch.no_grad():
            last_value = agent.net.value(to_tensor(obs)).item()
        arr = {k: np.array(v, dtype=np.float32) for k, v in buf.items() if k != "obs"}
        adv, returns = agent.advantages(arr["rewards"], arr["values"], arr["discounts"], arr["dones"], last_value)
        last = agent.update(np.array(buf["obs"], dtype=np.float32), np.array(buf["actions"]),
                            arr["log_probs"], adv, returns)
    score = training_score(agent, P_train, train_records)
    evals.append({"step": step, "return": score, **last})
    if score > best[0]:
        best = (score, copy.deepcopy(agent.net.state_dict()), step)
    agent.net.load_state_dict(best[1])
    agent.best_score, agent.best_step = float(best[0]), best[2]
    log(f"  PPO seed {seed} | keeping weights from step {best[2]} (training-farm score {best[0]:.3f})")
    return agent, pd.DataFrame(episodes), pd.DataFrame(evals)


def load_dqn(path):
    agent = DoubleDQNAgent(DQN_CONFIG, 0)
    agent.q.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    agent.q.eval()
    return agent


def load_ppo(path):
    agent = PPOAgent(PPO_CONFIG, 0)
    agent.net.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    agent.net.eval()
    return agent
