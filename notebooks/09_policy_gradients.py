# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python (portfolio)
#     language: python
#     name: portfolio
# ---

# %% [markdown]
# # Policy Gradients: REINFORCE, Actor-Critic, PPO and SAC on MuJoCo
#
# *Machine Learning for Robotics (TU Dresden, LASR Lab), Exercise 9*
#
# 1. **REINFORCE** with a Gaussian policy on the MuJoCo `Hopper`
# 2. (Homework) an **Actor-Critic** that replaces the Monte Carlo return by a learned value baseline
# 3. **PPO** and **SAC** (Stable-Baselines3, used instead of Ray RLlib) to actually make the hopper hop
# 4. (Homework) another MuJoCo task: the inverted double pendulum
#
# Everything runs on a CPU with a limited budget, so the training runs are shorter than in a real experiment.

# %%
import os
import time

import gymnasium as gym
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from scipy.ndimage import uniform_filter1d
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor
from torch.distributions.normal import Normal

from viz_style import set_style, show_table, PALETTE, BLUE, ORANGE, AQUA, YELLOW, VIOLET, GREY

set_style()
torch.manual_seed(0); np.random.seed(0)
os.makedirs("checkpoints/e09", exist_ok=True)


def smooth(values, window=50):
    return uniform_filter1d(np.asarray(values, dtype=float), size=min(window, len(values)), mode="nearest")


def play_episode(policy, env_name, seed=0, frames_to_keep=6):
    env = gym.make(env_name, render_mode="rgb_array", width=320, height=240)
    state, _ = env.reset(seed=seed)
    frames, score, done = [], 0.0, False
    while not done:
        frames.append(env.render())
        state, reward, terminated, truncated, _ = env.step(policy(state))
        score += reward
        done = terminated or truncated
    env.close()
    picks = np.linspace(0, len(frames) - 1, frames_to_keep).astype(int)
    return score, len(frames), [frames[i] for i in picks], picks


def show_frames(frames, steps, title):
    fig, axes = plt.subplots(1, len(frames), figsize=(2.8 * len(frames), 2.4))
    for ax, frame, step in zip(axes, frames, steps):
        ax.imshow(frame); ax.set_title(f"step {step}", fontsize=11.5); ax.axis("off")
    fig.suptitle(title, y=1.04)
    plt.show()

# %% [markdown]
# ## 1. REINFORCE
#
# The policy outputs the mean and standard deviation of a Gaussian per action dimension. After every episode we
# increase the log-probability of each action in proportion to the return that followed it:
#
# $$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\Big[\sum_t \nabla_\theta \log \pi_\theta(a_t\mid s_t)\, G_t\Big]$$
#
# The returns are normalised per episode (a simple baseline that reduces variance).

# %%
ENV_NAME = "Hopper-v5"
env = gym.make(ENV_NAME)
state_size, action_size = env.observation_space.shape[0], env.action_space.shape[0]
print(f"{ENV_NAME}: state dimension {state_size}, action dimension {action_size} (joint torques in [-1, 1])")


class GaussianPolicy(nn.Module):
    def __init__(self, state_size, action_size, hidden=64):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(state_size, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.mean_head = nn.Linear(hidden, action_size)
        self.std_head = nn.Linear(hidden, action_size)

    def forward(self, state):
        features = self.shared(state)
        return self.mean_head(features), nn.functional.softplus(self.std_head(features)) + 1e-3

    def distribution(self, state):
        mean, std = self(torch.as_tensor(state, dtype=torch.float32))
        return Normal(mean, std)


def run_episode(policy, env):
    """Collect one episode; returns states, actions, rewards, log-probabilities."""
    state, _ = env.reset()
    states, log_probs, rewards = [], [], []
    done = False
    while not done:
        distribution = policy.distribution(state)
        action = distribution.sample()
        log_probs.append(distribution.log_prob(action).sum())
        states.append(state)
        state, reward, terminated, truncated, _ = env.step(action.numpy())
        rewards.append(reward)
        done = terminated or truncated
    return states, torch.stack(log_probs), np.array(rewards), state, terminated


def discounted_returns(rewards, gamma=0.99):
    returns, running = np.zeros_like(rewards), 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def train_reinforce(episodes=2000, lr=1e-3, gamma=0.99, seed=0):
    torch.manual_seed(seed)
    env = gym.make(ENV_NAME)
    env.reset(seed=seed)
    policy = GaussianPolicy(state_size, action_size)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    log = []
    for episode in range(episodes):
        _, log_probs, rewards, _, _ = run_episode(policy, env)
        returns = torch.tensor(discounted_returns(rewards, gamma), dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8) if len(returns) > 1 else returns
        loss = -(log_probs * returns).sum()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        log.append(dict(episode=episode, score=rewards.sum(), length=len(rewards)))
    return policy, pd.DataFrame(log)


start = time.time()
reinforce_policy, reinforce_log = train_reinforce()
reinforce_log["env_steps"] = reinforce_log.length.cumsum()
print(f"REINFORCE: {len(reinforce_log)} episodes, {reinforce_log.env_steps.iloc[-1]:,} steps, {time.time() - start:.0f} s")

# %% [markdown]
# ## 2. (Homework) Actor-Critic
#
# A critic $V_w(s)$ is trained by temporal-difference learning, and the actor uses the **advantage**
# $A(s_t, a_t) = r_{t+1} + \gamma V_w(s_{t+1}) - V_w(s_t)$ instead of the full Monte Carlo return. The bootstrap
# term is dropped when the hopper falls (terminal state), but kept when the episode is only truncated by the time limit.

# %%
class ValueNetwork(nn.Module):
    def __init__(self, state_size, hidden=64):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(state_size, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                    nn.Linear(hidden, 1))

    def forward(self, state):
        return self.layers(state).squeeze(-1)


def train_actor_critic(episodes=2000, actor_lr=1e-3, critic_lr=3e-3, gamma=0.99, seed=0):
    torch.manual_seed(seed)
    env = gym.make(ENV_NAME)
    env.reset(seed=seed)
    actor, critic = GaussianPolicy(state_size, action_size), ValueNetwork(state_size)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_lr)
    log = []
    for episode in range(episodes):
        states, log_probs, rewards, last_state, terminated = run_episode(actor, env)
        states = torch.tensor(np.array(states + [last_state]), dtype=torch.float32)
        values = critic(states)
        next_values = values[1:].detach().clone()
        if terminated:
            next_values[-1] = 0.0
        td_targets = torch.tensor(rewards, dtype=torch.float32) + gamma * next_values
        advantages = (td_targets - values[:-1]).detach()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8) if len(advantages) > 1 else advantages

        critic_loss = nn.functional.mse_loss(values[:-1], td_targets)
        critic_optimizer.zero_grad(); critic_loss.backward(); critic_optimizer.step()
        actor_loss = -(log_probs * advantages).sum()
        actor_optimizer.zero_grad(); actor_loss.backward(); actor_optimizer.step()
        log.append(dict(episode=episode, score=rewards.sum(), length=len(rewards)))
    return actor, pd.DataFrame(log)


start = time.time()
ac_policy, ac_log = train_actor_critic()
ac_log["env_steps"] = ac_log.length.cumsum()
print(f"Actor-Critic: {len(ac_log)} episodes, {ac_log.env_steps.iloc[-1]:,} steps, {time.time() - start:.0f} s")

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for color, (name, log) in zip([BLUE, ORANGE], [("REINFORCE", reinforce_log), ("Actor-Critic", ac_log)]):
    axes[0].scatter(log.episode, log.score, s=4, color=color, alpha=0.15, linewidth=0)
    axes[0].plot(log.episode, smooth(log.score, 100), color=color, linewidth=2.5, label=name)
    axes[1].plot(log.episode, smooth(log.length, 100), color=color, linewidth=2.5, label=name)
axes[0].set_xlabel("episode"); axes[0].set_ylabel("episode return"); axes[0].legend()
axes[0].set_title("Return (dots: single episodes, line: moving average)")
axes[1].set_xlabel("episode"); axes[1].set_ylabel("episode length [steps]"); axes[1].legend()
axes[1].set_title("How long the hopper stays up")
fig.tight_layout()
plt.show()

show_table(pd.DataFrame([dict(method=name, episodes=len(log), env_steps=log.env_steps.iloc[-1],
                              mean_return_last_100=log.score.tail(100).mean(), std_return_last_100=log.score.tail(100).std())
                         for name, log in [("REINFORCE", reinforce_log), ("Actor-Critic", ac_log)]]),
           caption="Vanilla policy gradients on Hopper", index=False)

# %% [markdown]
# **Answers**
# 1. **Exploration.** REINFORCE explores by sampling from its own stochastic policy: the noise is part of the policy,
#    is state-dependent and continuous, and its scale (the learned standard deviation) is optimised together with the
#    mean. $\varepsilon$-greedy instead takes a uniformly random action with fixed probability, irrespective of how
#    good the alternatives are, and only works for discrete actions.
# 2. **Stability and sample efficiency.** REINFORCE is on-policy: every episode is used for exactly one gradient step
#    and then thrown away, and the Monte Carlo return has a very high variance. It therefore needs many more samples
#    than DQN (which reuses data through its replay buffer) and its learning curve is noisy. In exchange it handles
#    continuous actions natively and optimises the objective directly.
# 3. **Actor-Critic.** Replacing $G_t$ by the TD advantage lowers the variance of the gradient (it only depends on one
#    reward and the critic), at the price of some bias from the imperfect critic. In this run it learns faster and
#    more steadily than REINFORCE, but both remain far from a hopping robot with this budget.
#
# ## 3. PPO and SAC with Stable-Baselines3
#
# * **PPO** (on-policy) collects batches of experience and performs several epochs of updates with a *clipped*
#   objective, so the new policy cannot move too far from the one that collected the data, plus generalised advantage
#   estimation (GAE).
# * **SAC** (off-policy) learns twin Q-functions from a replay buffer and a stochastic actor that maximises
#   return **plus entropy**, which keeps exploration alive and makes it very sample-efficient on MuJoCo.
#
# Hyperparameters follow the RL-Zoo settings for Hopper; training budgets are capped for the CPU.

# %%
def train_sb3(algorithm, env_name, timesteps, path, **hyperparameters):
    env = Monitor(gym.make(env_name))
    model = algorithm("MlpPolicy", env, seed=0, verbose=0, device="cpu", **hyperparameters)
    start = time.time()
    model.learn(total_timesteps=timesteps)
    model.save(path)
    log = pd.DataFrame(dict(score=env.get_episode_rewards(), length=env.get_episode_lengths()))
    log["env_steps"] = log.length.cumsum()
    return model, log, time.time() - start


ppo_model, ppo_log, ppo_seconds = train_sb3(
    PPO, ENV_NAME, 500_000, "checkpoints/e09/ppo_hopper", n_steps=512, batch_size=32, gamma=0.999, learning_rate=9.8e-5,
    ent_coef=0.0024, clip_range=0.2, n_epochs=5, gae_lambda=0.99, max_grad_norm=0.7, vf_coef=0.84,
    policy_kwargs=dict(log_std_init=-2, ortho_init=False, activation_fn=nn.ReLU, net_arch=dict(pi=[256, 256], vf=[256, 256])))
print(f"PPO: {ppo_seconds / 60:.1f} min")

sac_model, sac_log, sac_seconds = train_sb3(SAC, ENV_NAME, 80_000, "checkpoints/e09/sac_hopper", learning_starts=10_000)
print(f"SAC: {sac_seconds / 60:.1f} min")

# %%
fig, ax = plt.subplots(figsize=(13, 5.5))
curves = [("REINFORCE", reinforce_log, GREY), ("Actor-Critic", ac_log, VIOLET), (f"PPO ({ppo_seconds / 60:.0f} min)", ppo_log, BLUE),
          (f"SAC ({sac_seconds / 60:.0f} min)", sac_log, ORANGE)]
for name, log, color in curves:
    ax.plot(log.env_steps, smooth(log.score, 30), color=color, linewidth=2.5, label=name)
ax.set_xscale("log"); ax.set_xlabel("environment steps (log)"); ax.set_ylabel("episode return (moving average)")
ax.set_title("Hopper-v5: return as a function of experience")
ax.legend(loc="upper left")
plt.show()

evaluation = []
for name, policy in [("REINFORCE", lambda s: reinforce_policy.distribution(s).mean.detach().numpy()),
                     ("Actor-Critic", lambda s: ac_policy.distribution(s).mean.detach().numpy()),
                     ("PPO", lambda s: ppo_model.predict(s, deterministic=True)[0]),
                     ("SAC", lambda s: sac_model.predict(s, deterministic=True)[0])]:
    results = [play_episode(policy, ENV_NAME, seed=100 + k, frames_to_keep=2)[:2] for k in range(5)]
    evaluation.append(dict(method=name, mean_return=np.mean([r[0] for r in results]),
                           mean_episode_length=np.mean([r[1] for r in results])))
evaluation = pd.DataFrame(evaluation)

fig, ax = plt.subplots(figsize=(9, 4.5))
sns.barplot(evaluation, x="method", y="mean_return", hue="method", palette=[GREY, VIOLET, BLUE, ORANGE], ax=ax)
for container in ax.containers:
    ax.bar_label(container, fmt="%.0f", padding=3)
ax.axhline(2000, color="black", linestyle="--", linewidth=1.2)
ax.text(-0.4, 2050, "hopping well (~2000)", fontsize=11)
ax.set_xlabel(""); ax.set_ylabel("mean return (5 deterministic episodes)"); ax.set_title("Final policies")
plt.show()
show_table(evaluation, caption="Deterministic evaluation (episodes are capped at 1000 steps)", index=False)

best_method = evaluation.loc[evaluation.mean_return.idxmax(), "method"]
best_model = {"PPO": ppo_model, "SAC": sac_model}.get(best_method, sac_model)
score, length, frames, steps = play_episode(lambda s: best_model.predict(s, deterministic=True)[0], ENV_NAME, frames_to_keep=7)
show_frames(frames, steps, f"{best_method} on Hopper-v5: return {score:.0f} over {length} steps")

# %% [markdown]
# **Task 1.** With a few hundred thousand steps the library algorithms reach returns that REINFORCE does not approach:
# the hopper actually hops forward instead of falling or standing still. SAC is the most sample-efficient (off-policy
# replay plus entropy-regularised exploration); PPO needs more samples but each update is cheap, so it is fast in
# wall-clock time. A full run (1-3 M steps) pushes both beyond 3000.
#
# ## 4. (Homework) Another MuJoCo task: the inverted double pendulum
#
# Two poles stacked on a cart, both must stay upright; the maximum return is about 9350 (1000 steps).

# %%
pendulum_model, pendulum_log, pendulum_seconds = train_sb3(SAC, "InvertedDoublePendulum-v5", 20_000,
                                                           "checkpoints/e09/sac_double_pendulum", learning_starts=1000)
score, length, frames, steps = play_episode(lambda s: pendulum_model.predict(s, deterministic=True)[0],
                                            "InvertedDoublePendulum-v5", frames_to_keep=6)

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.scatter(pendulum_log.env_steps, pendulum_log.score, s=12, color=GREY, alpha=0.6, linewidth=0, label="episode")
ax.plot(pendulum_log.env_steps, smooth(pendulum_log.score, 15), color=ORANGE, linewidth=2.5, label="moving average")
ax.axhline(9350, color="black", linestyle="--", linewidth=1.2, label="maximum (~9350)")
ax.set_xlabel("environment steps"); ax.set_ylabel("episode return")
ax.set_title(f"SAC on InvertedDoublePendulum-v5 ({pendulum_seconds / 60:.0f} min)"); ax.legend(loc="upper left")
plt.show()
show_frames(frames, steps, f"Greedy SAC policy: return {score:.0f} over {length} steps")

# %% [markdown]
# SAC learns to balance the double pendulum within about 20 000 interactions. Compared to
# the single cart-pole of exercise 3, the system is much more unstable and strongly non-linear, so a single linear
# controller would struggle, while a learned policy handles it without any model of the dynamics.
