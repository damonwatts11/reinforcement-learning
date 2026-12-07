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
# # Model Predictive Control: Random Shooting and the Cross-Entropy Method
#
# *Machine Learning for Robotics (TU Dresden, LASR Lab), Exercise 4*
#
# Model predictive control (MPC) uses a **forward model** of the dynamics to simulate many candidate action
# sequences over a short **horizon**, executes the first action of the best one and re-plans at the next step
# (receding horizon). We
#
# 1. check how well a hand-written non-linear forward model predicts the MuJoCo cart-pole,
# 2. implement a **random shooting** planner,
# 3. implement the **cross-entropy method (CEM)** planner (instead of TorchRL's, written out in plain PyTorch) and use it
#    to swing the pole up from hanging down.

# %%
import time

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import mujoco
import torch

from viz_style import set_style, show_table, PALETTE, BLUE, ORANGE, AQUA, GREY

set_style()
torch.manual_seed(0)
np.random.seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

# %% [markdown]
# ## The environment
#
# The same cart-pole as in the control exercise ($m = 2$, $M = 5$, $l = 0.5$, gear $k = 100$, $\Delta t = 0.02$ s, RK4
# integrator in MuJoCo) on a longer rail.

# %%
class CartPoleEnv:
    def __init__(self, m=2, M=5, l=0.5, g=9.81, k=100, dt=0.02, max_steps=500):
        self.model = mujoco.MjModel.from_xml_string(self._xml(m, M, l, g, k, dt))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, 200, 360)
        self.max_steps = max_steps
        self.reset()

    def reset(self, state=None):
        mujoco.mj_resetData(self.model, self.data)
        if state is None:
            state = np.concatenate([0.1 * np.random.randn(2), np.zeros(2)])
        self.set_state(state)
        self.steps = 0
        return self.get_state()

    def set_state(self, state):
        self.data.qpos = state[:2]
        self.data.qvel = state[2:]
        mujoco.mj_forward(self.model, self.data)

    def get_state(self):
        return np.concatenate([self.data.qpos, self.data.qvel]).copy()

    def step(self, action):
        self.data.ctrl = action
        mujoco.mj_step(self.model, self.data)
        self.steps += 1
        upright = abs(np.arctan2(np.sin(self.data.qpos[1]), np.cos(self.data.qpos[1]))) < np.pi / 12
        return self.get_state(), float(upright), self.steps >= self.max_steps

    def render(self):
        self.renderer.update_scene(self.data, camera="fixed")
        return self.renderer.render().copy()

    @staticmethod
    def _xml(m, M, l, g, k, dt):
        return f"""
        <mujoco model='cartpole'>
          <compiler inertiafromgeom='true' coordinate='local'/>
          <option timestep='{dt}' integrator="RK4" gravity='0 0 {-g}'/>
          <default><joint damping='0.0' solreflimit='.08 1'/><geom contype='0' friction='0. 0. 0.'/></default>
          <worldbody>
            <camera name='fixed' pos='0 -3.5 0' quat='0.707 0.707 0 0'/>
            <light name="top" castshadow="false"/>
            <geom name='floor' pos='0 0 -1' size='4 4 4' type='plane' rgba='.9 .9 .9 1'/>
            <geom name='rail1' type='capsule' pos='0 .07 0' quat='0.707 0 0.707 0' size='0.02 2.2'/>
            <geom name='rail2' type='capsule' pos='0 -.07 0' quat='0.707 0 0.707 0' size='0.02 2.2'/>
            <body name='cart' pos='0 0 0'>
              <joint name='slider' type='slide' limited='true' pos='0 0 0' axis='1 0 0' range='-2 2'/>
              <geom name='cart' type='box' pos='0 0 0' mass='{M}' size='0.2 0.1 0.05' rgba='0.95 0.65 0 1'/>
              <body name='pole' pos='0 0 0'>
                <joint name='hinge' type='hinge' pos='0 0 0' axis='0 1 0'/>
                <geom name='cpole' type='capsule' fromto='0 0 0 0 0 {l}' mass='0' size='0.01 {l}' rgba='0.15 0.45 0.9 1'/>
                <geom type='sphere' size='.05' name='tip' mass='{m}' pos='.001 0 {l}' rgba='0.15 0.45 0.9 1'/>
              </body>
            </body>
          </worldbody>
          <actuator><motor name='slide' joint='slider' gear='{k}' ctrllimited='true' ctrlrange='-1 1'/></actuator>
        </mujoco>"""


def run_episode(policy, env, initial_state=None, render_every=25):
    """Run the closed loop; returns the trajectory, rendered frames and the planning time per step."""
    state = env.reset(initial_state)
    rows, frames, frame_times, plan_times = [], [], [], []
    done = False
    while not done:
        if env.steps % render_every == 0:
            frames.append(env.render()); frame_times.append(env.steps * 0.02)
        start = time.perf_counter()
        action = float(policy(state))
        plan_times.append(time.perf_counter() - start)
        rows.append(dict(time=env.steps * 0.02, x=state[0], theta=state[1], u=action))
        state, reward, done = env.step(action)
        rows[-1]["reward"] = reward
    return pd.DataFrame(rows), frames, frame_times, np.array(plan_times)


def show_frames(frames, times, title, columns=6):
    picks = np.linspace(0, len(frames) - 1, columns).astype(int)
    fig, axes = plt.subplots(1, columns, figsize=(2.9 * columns, 2.2))
    for ax, index in zip(axes, picks):
        ax.imshow(frames[index][40:170]); ax.set_title(f"t = {times[index]:.1f} s", fontsize=11.5); ax.axis("off")
    fig.suptitle(title, y=1.04)
    plt.show()

# %% [markdown]
# ## 1. The forward model
#
# The non-linear equations of motion from the control exercise, integrated with a simple (semi-implicit) Euler step.
# It works on a whole batch of states at once, which is what makes sampling-based planning fast.

# %%
M_CART, M_POLE, LENGTH, GRAVITY, GEAR, DT = 5.0, 2.0, 0.5, 9.81, 100.0, 0.02


def predict_next_states(states, actions):
    """states: (batch, 4) = (x, theta, x_dot, theta_dot); actions: (batch,). Returns the next states."""
    x, theta, x_dot, theta_dot = states.unbind(-1)
    sin, cos = torch.sin(theta), torch.cos(theta)
    x_acc = (GEAR * actions + M_POLE * LENGTH * theta_dot ** 2 * sin - M_POLE * GRAVITY * sin * cos) / (
        M_CART + M_POLE - M_POLE * cos ** 2)
    theta_acc = (GRAVITY * sin - cos * x_acc) / LENGTH
    x_dot = x_dot + x_acc * DT
    theta_dot = theta_dot + theta_acc * DT
    return torch.stack([x + x_dot * DT, theta + theta_dot * DT, x_dot, theta_dot], dim=-1)


env = CartPoleEnv()
comparison_rows = []
for run in range(3):
    true_state = env.reset()
    predicted = torch.tensor(true_state, dtype=torch.float32).unsqueeze(0)
    for step in range(100):
        action = np.random.uniform(-1, 1)
        comparison_rows.append(dict(run=run, step=step, time_ms=step * 20, theta_true=true_state[1],
                                    theta_pred=predicted[0, 1].item(), x_true=true_state[0], x_pred=predicted[0, 0].item()))
        true_state, _, _ = env.step(action)
        predicted = predict_next_states(predicted, torch.tensor([action], dtype=torch.float32))
comparison = pd.DataFrame(comparison_rows)
comparison["angle error"] = (comparison.theta_true - comparison.theta_pred).abs()

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
first = comparison[comparison.run == 0]
axes[0].plot(first.time_ms, first.theta_true, color=BLUE, label=r"$\theta$ MuJoCo")
axes[0].plot(first.time_ms, first.theta_pred, color=BLUE, linestyle="--", label=r"$\theta$ forward model")
axes[0].plot(first.time_ms, first.x_true, color=ORANGE, label=r"$x$ MuJoCo")
axes[0].plot(first.time_ms, first.x_pred, color=ORANGE, linestyle="--", label=r"$x$ forward model")
axes[0].set_xlabel("time [ms]"); axes[0].set_title("Open-loop prediction under random actions"); axes[0].legend(fontsize=10.5)
sns.lineplot(comparison, x="time_ms", y="angle error", hue="run", palette=PALETTE[:3], ax=axes[1])
axes[1].set_yscale("log"); axes[1].set_xlabel("time [ms]"); axes[1].set_ylabel(r"$|\theta_{true} - \theta_{pred}|$ (log)")
axes[1].set_title("Prediction error grows with the horizon"); axes[1].legend(title="run")
fig.tight_layout()
plt.show()

# %% [markdown]
# **Answers**
# 1. Over the first few hundred milliseconds the model is accurate (angle errors around $10^{-2}$ rad, mostly from
#    the simpler Euler integration vs. MuJoCo's RK4); the error then grows because small differences are amplified by
#    the dynamics, and after 1-2 s the open-loop prediction is off by tenths of a radian.
# 2. LQR needs a *linear* model; the non-linear model can only be used after linearising it around an operating point
#    (which is what we did by hand). Iterative LQR (iLQR) repeats this linearisation along a trajectory.
# 3. The non-linear model is valid far from the upright position (e.g. for swing-up) and captures the coupling
#    between cart and pole correctly at large angles.
#
# ## 2. Random shooting MPC
#
# Sample $N$ random action sequences, roll each one through the forward model over the horizon, score them with a
# quadratic cost and apply the first action of the best sequence. Re-plan every step.

# %%
def quadratic_cost(trajectories, weights):
    """trajectories: (candidates, horizon, 4). Angle is wrapped so 'upright' means theta = 0 mod 2 pi."""
    wrapped = trajectories.clone()
    wrapped[..., 1] = torch.atan2(torch.sin(trajectories[..., 1]), torch.cos(trajectories[..., 1]))
    return (wrapped ** 2 * weights).sum(dim=(1, 2))


def rollout(state, action_sequences):
    """Simulate every candidate sequence from the same start state."""
    states = state.expand(len(action_sequences), 4)
    trajectory = []
    for actions in action_sequences.T:
        states = predict_next_states(states, actions)
        trajectory.append(states)
    return torch.stack(trajectory, dim=1)


def random_shooting_policy(horizon=50, num_candidates=5000, weights=(1.0, 2.0, 0.1, 0.1)):
    weights = torch.tensor(weights)

    def policy(state):
        state = torch.tensor(state, dtype=torch.float32)
        candidates = torch.rand(num_candidates, horizon) * 2 - 1           # uniform in [-1, 1]
        costs = quadratic_cost(rollout(state, candidates), weights)
        return candidates[costs.argmin(), 0].item()

    return policy


shooting_trajectory, frames, frame_times, shooting_times = run_episode(random_shooting_policy(), env)
print(f"time upright: {shooting_trajectory.reward.mean():.0%}, planning time per step: {1000 * shooting_times.mean():.1f} ms")
show_frames(frames, frame_times, "Random shooting MPC balancing the pole")

# %% [markdown]
# ### Horizon and number of candidates

# %%
sweep_rows = []
for horizon in [5, 15, 30, 50]:
    for num_candidates in [50, 500, 5000]:
        np.random.seed(1); torch.manual_seed(1)
        env.max_steps = 250
        trajectory, _, _, plan_time = run_episode(random_shooting_policy(horizon, num_candidates), env, render_every=10_000)
        sweep_rows.append(dict(horizon=horizon, candidates=num_candidates, upright=100 * trajectory.reward.mean(),
                               mean_abs_x=trajectory.x.abs().mean(), ms_per_step=1000 * plan_time.mean()))
env.max_steps = 500
sweep = pd.DataFrame(sweep_rows)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.heatmap(sweep.pivot(index="horizon", columns="candidates", values="mean_abs_x"), annot=True, fmt=".2f",
            cmap="seq_blue", linewidths=1, linecolor="white", cbar_kws=dict(label="mean |x| [m]"), ax=axes[0])
axes[0].set_title("Cart drift (lower is better)"); axes[0].invert_yaxis()
sns.barplot(sweep.astype({"candidates": str}), x="horizon", y="ms_per_step", hue="candidates", palette=PALETTE[:3], ax=axes[1])
axes[1].set_ylabel("planning time per step [ms]"); axes[1].set_title("Compute cost"); axes[1].legend(title="candidates")
fig.tight_layout()
plt.show()

# %% [markdown]
# **Answers**
# 1. Longer horizons and more candidates give better control but cost more compute per step; a very short horizon
#    cannot see the consequences of its actions and lets the cart drift.
# 2. Random shooting is trivially parallel, needs no gradients, works with any (non-smooth) cost or model and is easy to
#    implement. But it scales badly with the dimension of the action sequence (horizon x action dim): the chance of
#    sampling a good sequence drops exponentially, and the sampled actions are noisy (jerky control).
# 3. Iterating the forward model compounds its errors (see section 1): plans far into the future are based on wrong
#    predictions. Re-planning at every step (receding horizon) is what keeps MPC robust to this.
#
# ## 3. The cross-entropy method (CEM)
#
# Instead of sampling blindly, CEM keeps a Gaussian over action sequences, samples from it, refits mean and standard
# deviation to the best ("elite") samples and repeats. The mean of the previous plan is shifted by one step to warm-start
# the next one.

# %%
class CEMPlanner:
    def __init__(self, horizon=30, num_candidates=1000, num_elites=50, iterations=10, weights=(1.0, 2.0, 0.0, 0.0)):
        self.horizon, self.num_candidates, self.num_elites, self.iterations = horizon, num_candidates, num_elites, iterations
        self.weights = torch.tensor(weights)
        self.mean = torch.zeros(horizon)

    def reset(self):
        self.mean = torch.zeros(self.horizon)

    def __call__(self, state):
        state = torch.tensor(state, dtype=torch.float32)
        mean, std = self.mean.clone(), torch.ones(self.horizon)
        for _ in range(self.iterations):
            samples = (mean + std * torch.randn(self.num_candidates, self.horizon)).clamp(-1, 1)
            costs = quadratic_cost(rollout(state, samples), self.weights)
            elites = samples[costs.topk(self.num_elites, largest=False).indices]
            mean, std = elites.mean(0), elites.std(0) + 1e-3
        self.mean = torch.cat([mean[1:], torch.zeros(1)])          # warm start for the next step
        return mean[0].item()


cem = CEMPlanner()
cem_trajectory, frames, frame_times, cem_times = run_episode(cem, env)
print(f"CEM balancing: upright {cem_trajectory.reward.mean():.0%}, {1000 * cem_times.mean():.1f} ms per step")

# %% [markdown]
# ### Swing-up: starting with the pole hanging down
#
# Neither PID nor LQR can do this (the linearisation around the top is meaningless at $\theta = \pi$), but MPC with the
# non-linear model can: it discovers that swinging the cart back and forth pumps energy into the pole.

# %%
swing_planner = CEMPlanner(horizon=40, num_candidates=1000, num_elites=50, iterations=8, weights=(0.2, 2.0, 0.0, 0.01))
swing_trajectory, frames, frame_times, swing_times = run_episode(swing_planner, env, initial_state=np.array([0, np.pi, 0, 0]),
                                                                 render_every=8)
show_frames(frames[:12], frame_times[:12], "CEM-MPC swinging the pole up (first 2 seconds)", columns=6)
print(f"swing-up: upright {swing_trajectory.reward.mean():.0%} of the episode, {1000 * swing_times.mean():.1f} ms per step")

# %%
fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
for color, (name, trajectory) in zip([BLUE, AQUA, ORANGE], [("random shooting (from near upright)", shooting_trajectory),
                                                              ("CEM (from near upright)", cem_trajectory),
                                                              ("CEM swing-up (from hanging)", swing_trajectory)]):
    wrapped = np.unwrap(trajectory.theta)
    axes[0].plot(trajectory.time, np.degrees(wrapped), color=color, label=name)
    axes[1].plot(trajectory.time, trajectory.u, color=color, linewidth=1, alpha=0.85)
axes[0].axhspan(-15, 15, color=GREY, alpha=0.15, label=r"counts as upright ($\pm 15^\circ$)")
axes[0].set_ylabel(r"$\theta$ [deg]"); axes[0].legend(fontsize=10.5, loc="upper right")
axes[0].set_title("Pole angle under the three planners")
axes[1].set_ylabel("action u"); axes[1].set_xlabel("time [s]")
fig.tight_layout()
plt.show()

summary = pd.DataFrame([
    dict(planner="random shooting", start="near upright", upright_percent=100 * shooting_trajectory.reward.mean(),
         ms_per_step=1000 * shooting_times.mean(), action_smoothness=np.abs(np.diff(shooting_trajectory.u)).mean()),
    dict(planner="CEM", start="near upright", upright_percent=100 * cem_trajectory.reward.mean(),
         ms_per_step=1000 * cem_times.mean(), action_smoothness=np.abs(np.diff(cem_trajectory.u)).mean()),
    dict(planner="CEM", start="hanging down", upright_percent=100 * swing_trajectory.reward.mean(),
         ms_per_step=1000 * swing_times.mean(), action_smoothness=np.abs(np.diff(swing_trajectory.u)).mean()),
])
summary = summary.rename(columns={"action_smoothness": "mean |u_t - u_(t-1)|"})
show_table(summary, caption="Planner comparison", index=False)

# %% [markdown]
# **Answers**
# 1. More candidates/iterations improve the plan but planning time grows linearly; around 1000 candidates, 30-40
#    steps of horizon and 8-10 iterations is a good trade-off on a CPU. CEM produces much smoother actions than random
#    shooting, because it averages elite sequences.
# 2. Starting hanging down, CEM pumps energy by moving the cart left and right, swings the pole up and then balances
#    it. This is impossible for the linear controllers.
# 3. **LQR** computes a fixed linear feedback law offline from a linearised model and a quadratic cost over an infinite
#    horizon; it is extremely cheap at run time but only valid near the linearisation point and cannot handle
#    constraints. **MPC** solves an optimisation online at every step over a finite horizon, works with non-linear
#    models, arbitrary costs and constraints (like $|u| \le 1$), at the price of much more computation per step.
