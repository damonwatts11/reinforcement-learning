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
# # Introduction to Reinforcement Learning: MDPs, Dynamic Programming, Monte Carlo and Q-Learning
#
# *Machine Learning for Robotics (TU Dresden, LASR Lab), Exercise 7*
#
# A 4x4 grid world: the agent (blue) wants to reach the target (red) at the bottom-right corner as fast as possible.
# Actions are right / down / left / up; moving into a wall leaves the agent in place; reaching the target gives
# reward 1 and ends the episode.
#
# 1. The MDP and why we discount
# 2. Policy evaluation and value iteration (we know the model)
# 3. Learning from samples: Monte Carlo control and Q-learning (we don't)

# %%
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from scipy.ndimage import uniform_filter1d

from viz_style import set_style, show_table, PALETTE, BLUE, ORANGE, AQUA, RED, GREY

set_style()
rng = np.random.default_rng(0)

# %%
GRID_SIZE = 4
TARGET = (3, 3)                                      # (column, row), row 0 is the top
MOVES = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])  # right, down, left, up
ACTION_NAMES = ["right", "down", "left", "up"]
ARROWS = [r"$\rightarrow$", r"$\downarrow$", r"$\leftarrow$", r"$\uparrow$"]
ALL_STATES = [(col, row) for row in range(GRID_SIZE) for col in range(GRID_SIZE)]


class GridWorld:
    """Minimal grid world (same dynamics as the gymnasium environment of the exercise, without pygame)."""

    def reset(self, start=None):
        if start is None:
            free_cells = [s for s in ALL_STATES if s != TARGET]
            start = free_cells[rng.integers(len(free_cells))]
        self.agent = np.array(start)
        return tuple(self.agent)

    def step(self, action):
        self.agent = np.clip(self.agent + MOVES[action], 0, GRID_SIZE - 1)
        done = tuple(self.agent) == TARGET
        return tuple(self.agent), float(done), done


def draw_grid(ax, values=None, policy=None, path=None, title="", cmap="seq_blue", fmt="{:.2f}", vmin=None, vmax=None):
    """Draw the grid world: optional cell values (heatmap), policy arrows and an agent path."""
    if values is not None:
        image = ax.imshow(values.T, cmap=cmap, vmin=vmin, vmax=vmax)
        for col, row in ALL_STATES:
            value = values[col, row]
            dark = (value - (vmin if vmin is not None else values.min())) > 0.6 * (
                (vmax if vmax is not None else values.max()) - (vmin if vmin is not None else values.min()))
            label = fmt.format(value) if policy is None else ARROWS[policy[col, row]]
            if (col, row) != TARGET:
                ax.text(col, row, label, ha="center", va="center", fontsize=15 if policy is not None else 12.5,
                        color="white" if dark else "black")
    else:
        ax.imshow(np.zeros((GRID_SIZE, GRID_SIZE)), cmap="Greys", vmin=0, vmax=1)
    ax.add_patch(Rectangle((TARGET[0] - 0.4, TARGET[1] - 0.4), 0.8, 0.8, facecolor=RED, edgecolor="black", linewidth=1.2))
    if path is not None:
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], color=ORANGE, linewidth=3, marker="o", markersize=6)
        ax.add_patch(Circle(path[0], 0.3, facecolor=BLUE, edgecolor="black", linewidth=1.2))
    for line in np.arange(-0.5, GRID_SIZE):
        ax.axhline(line, color="black", linewidth=1.2); ax.axvline(line, color="black", linewidth=1.2)
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(-0.5, GRID_SIZE - 0.5); ax.set_ylim(GRID_SIZE - 0.5, -0.5)
    ax.set_title(title, fontsize=13.5)

# %% [markdown]
# ## 1. A random agent and the undiscounted return

# %%
env = GridWorld()
episode_rows = []
example_path = None
for episode in range(500):
    state = env.reset(start=(0, 0))
    path, rewards = [state], []
    done = False
    while not done:
        state, reward, done = env.step(rng.integers(4))
        path.append(state); rewards.append(reward)
    if example_path is None:
        example_path = path
    steps = len(rewards)
    episode_rows.append(dict(steps=steps, undiscounted=sum(rewards),
                             discounted=sum(0.9 ** t * r for t, r in enumerate(rewards)),
                             step_cost=sum(rewards) - steps))
episodes = pd.DataFrame(episode_rows)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw=dict(width_ratios=[0.8, 1, 1]))
draw_grid(axes[0], path=example_path, title=f"One random episode from (0, 0): {len(example_path) - 1} steps")
for ax, column, label in [(axes[1], "undiscounted", "undiscounted return"), (axes[2], "discounted", r"discounted return ($\gamma$ = 0.9)")]:
    sns.scatterplot(episodes, x="steps", y=column, color=BLUE, s=30, alpha=0.7, ax=ax)
    ax.set_xscale("log"); ax.set_xlabel("episode length (log)"); ax.set_ylabel(label)
axes[1].set_title("Every episode earns exactly 1"); axes[2].set_title("Discounting rewards fast episodes")
fig.tight_layout()
plt.show()

# %% [markdown]
# **Task 1.** Without discounting every episode that reaches the target earns return 1, whether it takes 6 steps or 600,
# so the return gives no incentive to be fast. Two fixes: **discount** future rewards ($G = \sum_t \gamma^t r_t$ with
# $\gamma<1$; a reward that arrives later is worth less) or give a **step penalty** (e.g. -1 per step). Both make the
# return strictly decrease with episode length, as the right panel shows.
#
# ## 2. Dynamic programming
#
# ### Policy evaluation
#
# $V^{\pi}(s) = \sum_a \pi(a\mid s)\left[R(s, a) + \gamma V^{\pi}(s')\right]$, iterated to its fixed point.

# %%
def next_state(state, action):
    return tuple(np.clip(np.array(state) + MOVES[action], 0, GRID_SIZE - 1))


def evaluate_policy(policy_probs, gamma=0.9, sweeps=200):
    """policy_probs(state) -> 4 action probabilities. Returns V as an array indexed [col, row]."""
    V = np.zeros((GRID_SIZE, GRID_SIZE))
    for _ in range(sweeps):
        for state in ALL_STATES:
            if state == TARGET:
                continue
            values = []
            for action in range(4):
                following = next_state(state, action)
                reward = float(following == TARGET)
                values.append(reward + gamma * V[following])
            V[state] = np.dot(policy_probs(state), values)
    return V


uniform = lambda state: [0.25] * 4
always_right = lambda state: [1, 0, 0, 0]
right_then_down = lambda state: [1, 0, 0, 0] if state[0] < GRID_SIZE - 1 else [0, 1, 0, 0]

evaluations = {
    r"random policy, $\gamma$ = 0.9": evaluate_policy(uniform, 0.9),
    r"random policy, $\gamma$ = 0.5": evaluate_policy(uniform, 0.5),
    r"random policy, $\gamma$ = 0": evaluate_policy(uniform, 0.0),
    r"always right, $\gamma$ = 0.9": evaluate_policy(always_right, 0.9),
    r"right, then down at the wall, $\gamma$ = 0.9": evaluate_policy(right_then_down, 0.9),
}
fig, axes = plt.subplots(1, 5, figsize=(20, 4.6))
for ax, (name, V) in zip(axes, evaluations.items()):
    draw_grid(ax, values=V, title=name, vmin=0, vmax=1)
fig.suptitle(r"State values $V^\pi$ under different policies and discount factors", y=1.02)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Tasks**
# 1. With $\gamma = 0$ the agent only values the immediate reward: only the two cells next to the target have a
#    non-zero value (0.25, the chance that the random action hits the target). Smaller $\gamma$ makes values decay faster
#    with distance.
# 2. A **deterministic, state-independent** policy such as "always right" only reaches the target from the last row;
#    from every other cell it bumps into the right wall forever, so their value is exactly 0. A state-*dependent*
#    deterministic policy (right, then down) reaches the target from everywhere, and its values are $\gamma^{d-1}$ with
#    $d$ the number of steps.
# 3. The Q-function follows from $V$ in one step: $Q^\pi(s, a) = R(s, a) + \gamma V^\pi(s')$ (computed below for $V^*$).
#
# ### Value iteration
#
# $V^*(s) = \max_a\left[R(s, a) + \gamma V^*(s')\right]$, $\;\pi^*(s) = \arg\max_a Q^*(s, a)$

# %%
def value_iteration(gamma=0.9, sweeps=200):
    V = np.zeros((GRID_SIZE, GRID_SIZE))
    Q = np.zeros((GRID_SIZE, GRID_SIZE, 4))
    history = []
    for sweep in range(sweeps):
        V_old = V.copy()
        for state in ALL_STATES:
            if state == TARGET:
                continue
            for action in range(4):
                following = next_state(state, action)
                Q[state][action] = float(following == TARGET) + gamma * V[following]
            V[state] = Q[state].max()
        history.append(dict(sweep=sweep + 1, max_change=np.abs(V - V_old).max()))
        if history[-1]["max_change"] == 0:
            break
    return V, Q, pd.DataFrame(history)


V_star, Q_star, vi_history = value_iteration()
optimal_policy = Q_star.argmax(axis=2)

fig, axes = plt.subplots(1, 4, figsize=(20, 4.8), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
draw_grid(axes[0], values=V_star, title=r"$V^*$", vmin=0, vmax=1)
draw_grid(axes[1], values=Q_star[:, :, 0], title=r"$Q^*(s, \mathrm{right})$", vmin=0, vmax=1)
draw_grid(axes[2], values=V_star, policy=optimal_policy, title=r"greedy policy $\arg\max_a Q^*$", vmin=0, vmax=1)
sns.lineplot(vi_history, x="sweep", y="max_change", marker="o", color=BLUE, ax=axes[3])
axes[3].set_title("Value iteration converges in a few sweeps"); axes[3].set_ylabel(r"max $|V_k - V_{k-1}|$")
fig.tight_layout()
plt.show()

print("V* recovered from Q* as max_a Q*(s, a):", np.allclose(Q_star.max(axis=2), V_star))

# %% [markdown]
# **Task.** $V^*(s) = \max_a Q^*(s, a)$: the value of a state is the value of its best action. The check above
# confirms it. Values are $\gamma^{d-1}$ where $d$ is the Manhattan distance to the target (e.g. $0.9^5 = 0.59$ from the
# far corner). Several actions are often equally good (e.g. right or down), so there are many optimal policies.
#
# ## 3. Learning from samples
#
# Now we pretend not to know $R$ and $P$ and learn $Q$ from episodes with an $\varepsilon$-greedy policy
# ($\varepsilon = 0.1$, ties broken at random).

# %%
def epsilon_greedy(Q, state, epsilon=0.1):
    if rng.random() < epsilon:
        return rng.integers(4)
    best = np.flatnonzero(Q[state] == Q[state].max())
    return rng.choice(best)


OPTIMAL_MEAN_LENGTH = np.mean([abs(TARGET[0] - c) + abs(TARGET[1] - r) for c, r in ALL_STATES if (c, r) != TARGET])


def train(method, episodes=20_000, gamma=0.9, alpha=0.2, epsilon=0.1, max_steps=100):
    Q = np.zeros((GRID_SIZE, GRID_SIZE, 4))
    env = GridWorld()
    log, lengths = [], []
    for episode in range(episodes):
        state = env.reset()
        states, actions, rewards = [], [], []
        for step in range(max_steps):
            action = epsilon_greedy(Q, state, epsilon)
            following, reward, done = env.step(action)
            if method == "Q-learning":
                bootstrap = 0.0 if done else gamma * Q[following].max()
                Q[state][action] += alpha * (reward + bootstrap - Q[state][action])      # TD update
            states.append(state); actions.append(action); rewards.append(reward)
            state = following
            if done:
                break
        if method == "Monte Carlo":
            G = 0.0
            for t in reversed(range(len(rewards))):
                G = gamma * G + rewards[t]
                first_visit = all(not (states[i] == states[t] and actions[i] == actions[t]) for i in range(t))
                if first_visit:
                    Q[states[t]][actions[t]] += alpha * (G - Q[states[t]][actions[t]])
        lengths.append(len(rewards))
        if episode % 50 == 0 or episode == episodes - 1:
            log.append(dict(method=method, episode=episode, avg_error=np.abs(Q - Q_star).mean(),
                            max_error=np.abs(Q - Q_star).max()))
    return Q, pd.DataFrame(log), np.array(lengths)


learned, logs, lengths = {}, [], {}
for method in ["Monte Carlo", "Q-learning"]:
    learned[method], log, lengths[method] = train(method)
    logs.append(log)
logs = pd.concat(logs)

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
error_long = logs.melt(["method", "episode"], ["avg_error", "max_error"], var_name="metric", value_name="error")
error_long["metric"] = error_long.metric.map({"avg_error": "mean", "max_error": "max"})
sns.lineplot(error_long, x="episode", y="error", hue="method", style="metric", ax=axes[0], palette=[ORANGE, BLUE])
axes[0].axhline(0, color=GREY, linestyle="--", linewidth=1)
axes[0].set_ylabel(r"$|\hat Q - Q^*|$"); axes[0].set_title(r"Distance to the optimal $Q^*$")
axes[0].legend(fontsize=10.5, ncol=2)

for color, (method, values) in zip([ORANGE, BLUE], lengths.items()):
    axes[1].plot(uniform_filter1d(values.astype(float), 500), color=color, linewidth=2, label=method)
axes[1].axhline(OPTIMAL_MEAN_LENGTH, color="black", linestyle="--", linewidth=1.3, label=f"optimal policy ({OPTIMAL_MEAN_LENGTH:.2f})")
axes[1].set_ylim(2.5, 6); axes[1].set_xlabel("episode"); axes[1].set_ylabel("episode length (moving average of 500)")
axes[1].set_title("Average episode length"); axes[1].legend(fontsize=10.5)
fig.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
draw_grid(axes[0], values=Q_star.max(axis=2), title=r"true $V^*$", vmin=0, vmax=1)
for ax, method in zip(axes[1:], learned):
    draw_grid(ax, values=learned[method].max(axis=2), title=rf"{method}: $\max_a \hat Q(s, a)$", vmin=0, vmax=1)
fig.tight_layout()
plt.show()

show_table(pd.DataFrame([dict(method=m, final_mean_error=np.abs(Q - Q_star).mean(), final_max_error=np.abs(Q - Q_star).max(),
                              mean_length_last_2000=lengths[m][-2000:].mean(), optimal_length=OPTIMAL_MEAN_LENGTH)
                         for m, Q in learned.items()]), caption="After 20 000 episodes", index=False)

# %% [markdown]
# **Answers (Monte Carlo)**
# 1. Plain averaging $V(s)\approx\frac1{N(s)}\sum_i G_i$ weights all returns equally, including the ones collected
#    while the policy was still bad. Since the $\varepsilon$-greedy policy keeps improving, the target is
#    non-stationary; a constant learning rate $\alpha$ (exponential moving average) forgets old returns and tracks the
#    current policy.
# 2. The error does **not** go to zero: Monte Carlo estimates $Q^\pi$ of the $\varepsilon$-greedy policy that is
#    actually executed, not $Q^*$ of the greedy one. Random exploration steps make returns smaller than optimal, and the
#    constant $\alpha$ keeps the estimate noisy. Rarely visited state-action pairs (moving away from the target) stay
#    poorly estimated, which is why the max error stays high.
# 3. The episode length approaches but stays slightly above the optimum: 10 % of the actions are random detours.
#
# **Answers (Q-learning)**
# 1. The update is $Q(s,a) \leftarrow Q(s,a) + \alpha\,(r + \gamma\max_{a'}Q(s',a') - Q(s,a))$, with no bootstrap
#    term at the terminal state.
# 2. Q-learning is **off-policy**: thanks to the max it learns $Q^*$ even while acting $\varepsilon$-greedily, and
#    since the environment is deterministic the error converges (almost) to zero, much faster than Monte Carlo
#    because information propagates every step instead of at the end of an episode.
# 3. The episode length still stays above the optimum, for the same reason as before: the *behaviour* policy explores
#    with probability 0.1. Acting greedily with the learned $\hat Q$ would be optimal.
