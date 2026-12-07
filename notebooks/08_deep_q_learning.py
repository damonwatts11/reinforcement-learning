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
# # From Tabular Q-Learning to Deep Q-Networks
#
# *Machine Learning for Robotics (TU Dresden, LASR Lab), Exercise 8*
#
# 1. **Tabular Q-learning** on CartPole by discretising the continuous state
# 2. A **DQN** from scratch: neural Q-function, experience replay, target network
# 3. DQN with a library (**Stable-Baselines3**, used here instead of Ray RLlib) on CartPole and LunarLander

# %%
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import uniform_filter1d
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from viz_style import set_style, show_table, PALETTE, BLUE, ORANGE, AQUA, YELLOW, GREY

set_style()
random.seed(0); np.random.seed(0); torch.manual_seed(0)
device = "cpu"                                  # tiny networks: the CPU is faster than a GPU here


def smooth(values, window=50):
    return uniform_filter1d(np.asarray(values, dtype=float), size=window, mode="nearest")


def run_greedy_episode(policy, env_name, seed=0, frames_to_keep=6):
    """Play one episode, return its score and a few rendered frames."""
    env = gym.make(env_name, render_mode="rgb_array")
    state, _ = env.reset(seed=seed)
    frames, score, done = [], 0.0, False
    while not done:
        frames.append(env.render())
        state, reward, terminated, truncated, _ = env.step(policy(state))
        score += reward
        done = terminated or truncated
    env.close()
    picks = np.linspace(0, len(frames) - 1, frames_to_keep).astype(int)
    return score, [frames[i] for i in picks], picks


def show_frames(frames, steps, title):
    fig, axes = plt.subplots(1, len(frames), figsize=(2.8 * len(frames), 2.3))
    for ax, frame, step in zip(axes, frames, steps):
        ax.imshow(frame); ax.set_title(f"step {step}", fontsize=11.5); ax.axis("off")
    fig.suptitle(title, y=1.04)
    plt.show()

# %% [markdown]
# ## 1. Tabular Q-learning on CartPole
#
# The state $(x, \dot x, \theta, \dot\theta)$ is continuous; we cut every dimension into bins and keep a Q-table over
# the resulting grid. The original exercise used the observation-space limits (velocities clipped to $\pm10$) as bin
# ranges, which puts most velocity bins where the pole never goes. Is it better to use realistic ranges? We compare
# both, and a coarser grid.

# %%
def discretize(state, bins, lower, upper):
    scale = (bins - 1) / (upper - lower)
    return tuple(np.round(np.clip(scale * (state - lower), 0, bins - 1)).astype(int))


def tabular_q_learning(env_name="CartPole-v1", episodes=10_000, bins=20, lower=None, upper=None, gamma=0.99, alpha=0.1,
                       eps_start=1.0, eps_end=0.01, eps_decay=0.9995, seed=0):
    env = gym.make(env_name)
    n_actions = env.action_space.n
    if lower is None:
        lower = np.clip(env.observation_space.low, -10, 10)
        upper = np.clip(env.observation_space.high, -10, 10)
    Q = np.zeros((bins,) * len(lower) + (n_actions,))
    rng = np.random.default_rng(seed)
    epsilon, scores = eps_start, []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        cell, score, done = discretize(state, bins, lower, upper), 0.0, False
        while not done:
            action = rng.integers(n_actions) if rng.random() < epsilon else int(np.argmax(Q[cell]))
            state, reward, terminated, truncated, _ = env.step(action)
            next_cell = discretize(state, bins, lower, upper)
            target = reward + (0.0 if terminated else gamma * Q[next_cell].max())
            Q[cell][action] += alpha * (target - Q[cell][action])
            cell, score, done = next_cell, score + reward, terminated or truncated
        epsilon = max(epsilon * eps_decay, eps_end)
        scores.append(score)
    return Q, np.array(scores), (lower, upper)


CARTPOLE_LOWER = np.array([-2.4, -3.0, -0.21, -3.5])
CARTPOLE_UPPER = -CARTPOLE_LOWER

tabular_runs = {}
for name, kwargs in {"original ranges (±10), 20 bins": dict(bins=20),
                     "realistic ranges, 20 bins": dict(bins=20, lower=CARTPOLE_LOWER, upper=CARTPOLE_UPPER),
                     "realistic ranges, 10 bins": dict(bins=10, lower=CARTPOLE_LOWER, upper=CARTPOLE_UPPER)}.items():
    start = time.time()
    Q_table, scores, ranges = tabular_q_learning(**kwargs)
    tabular_runs[name] = dict(Q=Q_table, scores=scores, ranges=ranges, bins=kwargs["bins"], seconds=time.time() - start)

# %%
fig, ax = plt.subplots(figsize=(12, 5))
for color, (name, run) in zip(PALETTE, tabular_runs.items()):
    ax.plot(smooth(run["scores"], 200), color=color, linewidth=2, label=name)
ax.axhline(450, color="black", linestyle="--", linewidth=1.2, label="'solved' (450)")
ax.axhline(300, color=GREY, linestyle=":", linewidth=1.2, label="goal of the exercise (300)")
ax.set_xlabel("episode"); ax.set_ylabel("return (moving average of 200)")
ax.set_title("Tabular Q-learning on CartPole: the bin ranges matter")
ax.legend(fontsize=10.5)
plt.show()

show_table(pd.DataFrame([dict(setting=name, table_entries=run["Q"].size, visited_entries=int((run["Q"] != 0).sum()),
                              mean_return_last_500=run["scores"][-500:].mean(), seconds=run["seconds"])
                         for name, run in tabular_runs.items()]), caption="10 000 training episodes each", index=False)

best_name = max(tabular_runs, key=lambda n: tabular_runs[n]["scores"][-500:].mean())
best = tabular_runs[best_name]
greedy = lambda s: int(np.argmax(best["Q"][discretize(s, best["bins"], *best["ranges"])]))
score, frames, steps = run_greedy_episode(greedy, "CartPole-v1")
show_frames(frames, steps, f"Greedy tabular policy ({best_name}): return {score:.0f}")

# %% [markdown]
# **Answers**
# 1. With a slowly decaying $\varepsilon$ (0.9995 per episode, so exploration lasts several thousand episodes) the
#    tabular agent passes the 300 mark, but the comparison surprised us: the **original $\pm10$ ranges work best** (434
#    on average over the last 500 episodes), then realistic ranges with 10 bins (314), while realistic ranges with 20
#    bins stay at 180. With the coarse velocity bins of the $\pm10$ grid only 1 804 cells are ever visited (5 377 with
#    realistic ranges), so each cell is updated far more often and its value converges sooner. Within a fixed budget
#    of episodes a *coarser* table learns faster; all three curves are still noisy, so none is reliably solved.
# 2. **Discretisation trade-off.** Few bins: states that need different actions share one cell (aliasing), so the
#    policy is coarse. Many bins: the table grows exponentially with the dimension ($\text{bins}^{d}$), most cells
#    are rarely visited, and nothing learned in one cell transfers to its neighbour, so learning needs far more data.
# 3. **LunarLander** has an 8-dimensional state (position, velocity, angle, angular velocity, two leg-contact flags)
#    and 4 discrete actions. With 20 bins the table would have $20^8\cdot 4 \approx 10^{11}$ entries: tabular
#    Q-learning is hopeless, which motivates function approximation.

# %%
lander = gym.make("LunarLander-v3")
print("LunarLander observation space:", lander.observation_space.shape, "| actions:", lander.action_space.n)
print(f"Q-table with 20 bins per dimension: {20 ** 8 * 4:,} entries")

# %% [markdown]
# ## 2. Deep Q-learning from scratch
#
# The Q-table is replaced by a network $Q_\phi(s, \cdot)$ that outputs one value per action. Two ingredients make it work:
#
# * **experience replay**: store transitions and train on random mini-batches (breaks the correlation between
#   consecutive samples and reuses data),
# * a **target network** $Q_{\phi^-}$, a slowly updated copy used for the bootstrap target
#   $y = r + \gamma (1 - d)\max_{a'} Q_{\phi^-}(s', a')$.

# %%
class QNetwork(nn.Module):
    def __init__(self, state_size, action_size, hidden=64):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(state_size, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                    nn.Linear(hidden, action_size))

    def forward(self, state):
        return self.layers(state)


class ReplayBuffer:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def add(self, *transition):
        self.memory.append(transition)

    def sample(self, batch_size):
        states, actions, rewards, next_states, dones = zip(*random.sample(self.memory, batch_size))
        as_tensor = lambda x, dtype=torch.float32: torch.tensor(np.array(x), dtype=dtype)
        return (as_tensor(states), as_tensor(actions, torch.long), as_tensor(rewards), as_tensor(next_states),
                as_tensor(dones))

    def __len__(self):
        return len(self.memory)


class DQNAgent:
    def __init__(self, state_size, action_size, lr=5e-4, gamma=0.99, tau=5e-3, batch_size=64, buffer_size=100_000,
                 update_every=4, use_target_network=True):
        self.q_network = QNetwork(state_size, action_size)
        self.target_network = QNetwork(state_size, action_size)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)
        self.memory = ReplayBuffer(buffer_size)
        self.action_size, self.gamma, self.tau, self.batch_size = action_size, gamma, tau, batch_size
        self.update_every, self.use_target_network, self.steps = update_every, use_target_network, 0

    def act(self, state, epsilon=0.0):
        if random.random() < epsilon:
            return random.randrange(self.action_size)
        with torch.no_grad():
            return int(self.q_network(torch.tensor(state, dtype=torch.float32)).argmax())

    def step(self, state, action, reward, next_state, terminated):
        self.memory.add(state, action, reward, next_state, float(terminated))
        self.steps += 1
        if self.steps % self.update_every == 0 and len(self.memory) >= 1000:
            self.learn(*self.memory.sample(self.batch_size))

    def learn(self, states, actions, rewards, next_states, dones):
        bootstrap_net = self.target_network if self.use_target_network else self.q_network
        with torch.no_grad():
            targets = rewards + self.gamma * (1 - dones) * bootstrap_net(next_states).max(1).values
        predictions = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(predictions, targets)
        self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
        # soft update: target <- tau * online + (1 - tau) * target
        for target_param, param in zip(self.target_network.parameters(), self.q_network.parameters()):
            target_param.data.mul_(1 - self.tau).add_(self.tau * param.data)


def train_dqn(episodes=600, eps_start=1.0, eps_end=0.01, eps_decay=0.99, seed=0, **agent_kwargs):
    env = gym.make("CartPole-v1")
    random.seed(seed); torch.manual_seed(seed)
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, **agent_kwargs)
    epsilon, scores, env_steps = eps_start, [], []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        score, done = 0.0, False
        while not done:
            action = agent.act(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.step(state, action, reward, next_state, terminated)
            state, score, done = next_state, score + reward, terminated or truncated
        epsilon = max(eps_end, eps_decay * epsilon)
        scores.append(score); env_steps.append(agent.steps)
        if len(scores) >= 100 and np.mean(scores[-100:]) >= 450:
            break
    return agent, np.array(scores), np.array(env_steps)


dqn_runs = {}
for name, kwargs in {"DQN": dict(), "DQN without target network": dict(use_target_network=False)}.items():
    start = time.time()
    agent, scores, env_steps = train_dqn(**kwargs)
    dqn_runs[name] = dict(agent=agent, scores=scores, env_steps=env_steps, seconds=time.time() - start)
    print(f"{name}: {len(scores)} episodes, {env_steps[-1]:,} environment steps, {dqn_runs[name]['seconds']:.0f} s")

# %%
tabular_best_steps = np.cumsum(best["scores"])
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
axes[0].plot(tabular_best_steps, smooth(best["scores"], 200), color=GREY, linewidth=2, label=f"tabular ({best_name})")
for color, (name, run) in zip([BLUE, ORANGE], dqn_runs.items()):
    axes[0].plot(run["env_steps"], smooth(run["scores"], 20), color=color, linewidth=2, label=name)
axes[0].set_xscale("log"); axes[0].set_xlabel("environment steps (log)"); axes[0].set_ylabel("return (smoothed)")
axes[0].axhline(450, color="black", linestyle="--", linewidth=1.2)
axes[0].set_title("Sample efficiency: DQN needs far fewer interactions"); axes[0].legend(fontsize=10.5)

efficiency = pd.DataFrame([dict(method=f"tabular\n({best_name.split(',')[1].strip()})", steps=tabular_best_steps[-1],
                                seconds=best["seconds"])] +
                          [dict(method=name.replace(" without", "\nwithout"), steps=run["env_steps"][-1], seconds=run["seconds"])
                           for name, run in dqn_runs.items()])
efficiency["microseconds_per_step"] = 1e6 * efficiency.seconds / efficiency.steps
sns.barplot(efficiency, x="method", y="microseconds_per_step", hue="method", palette=[GREY, BLUE, ORANGE], ax=axes[1])
for container in axes[1].containers:
    axes[1].bar_label(container, fmt="%.0f µs", padding=3)
axes[1].set_xlabel(""); axes[1].set_ylabel("wall-clock time per environment step [µs]")
axes[1].set_title("...but each step is much more expensive")
fig.tight_layout()
plt.show()

dqn_agent = dqn_runs["DQN"]["agent"]
score, frames, steps = run_greedy_episode(dqn_agent.act, "CartPole-v1")
show_frames(frames, steps, f"Greedy DQN policy: return {score:.0f}")

# %% [markdown]
# **Answers**
# 1. A smooth function approximator **generalises**: an update for one state also changes the values of similar
#    states, so the agent can act sensibly in states it has never seen and does not need a bin for every situation.
#    The flip side: updates can also damage the values of other states, which makes learning less stable.
# 2. The network takes the state and outputs **all action values at once** (one output per action). A single forward
#    pass gives $\max_a Q(s, a)$ and the greedy action; this only works for discrete actions (continuous actions need
#    an actor network or an optimisation over $a$).
# 3. DQN reaches a return of 200 after about 20 000 environment steps, the tabular agent only after several hundred
#    thousand: generalisation and replay make DQN more than an order of magnitude more **sample-efficient**. But every
#    DQN step costs a forward and a backward pass, about 20 times more wall-clock time than a table update. When the
#    simulator is cheap, tabular methods can be competitive in real time; on a real robot, sample efficiency is what
#    counts. Our small hand-written DQN also plateaus around 150-200 and is not stable at the top, which is what the
#    tricks of the library implementation below (Huber loss, gradient clipping, tuned schedules) address.
# 4. **Replay** decorrelates the training batches (consecutive states are almost identical, which violates the i.i.d.
#    assumption of SGD) and lets every transition be used many times. Yes, it can also be used for tabular Q-learning
#    (replaying stored transitions is the idea behind Dyna-style methods) and speeds it up.
# 5. With a **target network** the regression target does not move with every gradient step. Without it, increasing
#    $Q(s,a)$ also increases $Q(s',\cdot)$ and therefore its own target, a feedback loop that leads to oscillation and
#    over-estimation. In our run the version without target network never learns at all: its episodes stay around 10
#    steps (orange curve), the Q-values run away and the greedy policy pushes the cart in one direction.
#
# ## 3. DQN with Stable-Baselines3
#
# Libraries bundle the tricks that make DQN robust (Huber loss, gradient clipping, target networks, tuned schedules).
# Ray RLlib (used in the original exercise, with its Rainbow extensions) is heavy to install; Stable-Baselines3 offers
# the same DQN with a simpler API. Hyperparameters are taken from the RL-Zoo tuned configurations. The `Monitor`
# wrapper logs every episode, which replaces TensorBoard for the plots below.

# %%
def train_sb3_dqn(env_name, timesteps, **hyperparameters):
    env = Monitor(gym.make(env_name))
    model = DQN("MlpPolicy", env, seed=0, verbose=0, **hyperparameters)
    start = time.time()
    model.learn(total_timesteps=timesteps)
    return model, pd.DataFrame(dict(episode_return=env.get_episode_rewards(),
                                    timesteps=np.cumsum(env.get_episode_lengths()))), time.time() - start


cartpole_model, cartpole_log, cartpole_seconds = train_sb3_dqn(
    "CartPole-v1", 50_000, learning_rate=2.3e-3, batch_size=64, buffer_size=100_000, learning_starts=1000, gamma=0.99,
    target_update_interval=10, train_freq=256, gradient_steps=128, exploration_fraction=0.16,
    exploration_final_eps=0.04, policy_kwargs=dict(net_arch=[256, 256]))

lander_model, lander_log, lander_seconds = train_sb3_dqn(
    "LunarLander-v3", 150_000, learning_rate=6.3e-4, batch_size=128, buffer_size=50_000, learning_starts=0, gamma=0.99,
    target_update_interval=250, train_freq=4, gradient_steps=-1, exploration_fraction=0.12,
    exploration_final_eps=0.1, policy_kwargs=dict(net_arch=[256, 256]))

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for ax, log, title, goal in [(axes[0], cartpole_log, f"CartPole-v1 ({cartpole_seconds:.0f} s)", 450),
                             (axes[1], lander_log, f"LunarLander-v3 ({lander_seconds:.0f} s)", 200)]:
    ax.scatter(log.timesteps, log.episode_return, s=8, color=GREY, alpha=0.5, linewidth=0, label="episode")
    ax.plot(log.timesteps, smooth(log.episode_return, 30), color=BLUE, linewidth=2.5, label="moving average (30)")
    ax.axhline(goal, color="black", linestyle="--", linewidth=1.2, label=f"solved ({goal})")
    ax.set_xlabel("environment steps"); ax.set_ylabel("episode return"); ax.set_title(title); ax.legend(fontsize=10.5)
fig.suptitle("Stable-Baselines3 DQN with RL-Zoo hyperparameters")
fig.tight_layout()
plt.show()

evaluation_rows = []
for env_name, model in [("CartPole-v1", cartpole_model), ("LunarLander-v3", lander_model)]:
    returns = [run_greedy_episode(lambda s: int(model.predict(s, deterministic=True)[0]), env_name, seed=100 + k,
                                  frames_to_keep=2)[0] for k in range(10)]
    evaluation_rows.append(dict(environment=env_name, mean_return=np.mean(returns), std_return=np.std(returns),
                                min_return=np.min(returns), max_return=np.max(returns)))
show_table(pd.DataFrame(evaluation_rows), caption="Greedy evaluation over 10 new episodes", index=False)

score, frames, steps = run_greedy_episode(lambda s: int(lander_model.predict(s, deterministic=True)[0]), "LunarLander-v3")
show_frames(frames, steps, f"SB3 DQN landing the lunar lander: return {score:.0f}")

# %% [markdown]
# **Answers**
# 1. Logging every episode (and in a full setup the loss, Q-values and exploration rate, e.g. with TensorBoard) is
#    essential: RL curves are noisy, and many failure modes (diverging Q-values, collapsing exploration) are invisible
#    in the return alone.
# 2. With tuned hyperparameters the library DQN solves CartPole within 50 000 steps (500 in every evaluation episode).
#    On LunarLander, 150 000 steps give an average of 218, just above the "solved" threshold of 200, but with a large
#    spread (from -30 to 317): most landings succeed, some still crash. More steps or the Rainbow extensions (double
#    Q, dueling heads, prioritised replay, n-step returns) make the result reliable.
