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
# # Introduction to Control: MuJoCo, PID and LQR on the Cart-Pole
#
# *Machine Learning for Robotics (TU Dresden, LASR Lab), Exercise 3*
#
# 1. A first **MuJoCo** simulation
# 2. **PID control** of a simple 1-D system
# 3. Balancing an **inverted pendulum on a cart** with a hand-tuned controller
# 4. **LQR**: derive and linearise the equations of motion, compute the optimal gain
# 5. **Model misspecification**: what happens when the model is wrong

# %%
import itertools

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import control
import mujoco

from viz_style import set_style, show_table, PALETTE, BLUE, ORANGE, AQUA, YELLOW, PINK, GREEN, GREY

set_style()
rng = np.random.default_rng(0)


def show_frames(frames, times, title, columns=5):
    """Show a strip of rendered frames (videos do not render on GitHub)."""
    picks = np.linspace(0, len(frames) - 1, columns).astype(int)
    fig, axes = plt.subplots(1, columns, figsize=(3.2 * columns, 3))
    for ax, index in zip(axes, picks):
        ax.imshow(frames[index]); ax.set_title(f"t = {times[index]:.1f} s", fontsize=12); ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()

# %% [markdown]
# ## 1. A first MuJoCo scene
#
# **Task: add an object.** Besides the pendulum, box and ball of the original scene we add a blue capsule with
# a free joint that drops onto the plane.

# %%
scene_xml = """
<mujoco>
  <worldbody>
    <geom size="1 1 .01" type="plane" pos="0 0 -1" rgba=".9 .9 .9 1"/>
    <light name="top" pos="0 0 10"/>
    <body name="pendulum" euler="30 -30 0">
      <joint name="swing" type="hinge" axis="1 -1 0" pos="-.4 0 0"/>
      <geom name="pendulum" type="cylinder" pos="-.4 0 -.2" size=".04 .2" rgba=".5 .5 .5 1"/>
    </body>
    <body name="box" euler="30 30 30">
      <freejoint name="box_joint"/>
      <geom name="box" type="box" size=".1 .1 .1" rgba="1 0 0 1"/>
    </body>
    <body name="ball" pos="0 0 .3">
      <freejoint name="ball_joint"/>
      <geom name="ball" type="sphere" size=".1" rgba="0 1 0 1"/>
    </body>
    <body name="capsule" pos=".35 .25 .6" euler="0 60 20">
      <freejoint name="capsule_joint"/>
      <geom name="capsule" type="capsule" size=".05 .15" rgba=".15 .45 .9 1"/>
    </body>
  </worldbody>
</mujoco>
"""
scene_model = mujoco.MjModel.from_xml_string(scene_xml)
scene_data = mujoco.MjData(scene_model)
renderer = mujoco.Renderer(scene_model, 240, 320)

frames, times, heights = [], [], []
capsule_id = mujoco.mj_name2id(scene_model, mujoco.mjtObj.mjOBJ_BODY, "capsule")
while scene_data.time < 2.5:
    mujoco.mj_step(scene_model, scene_data)
    heights.append(dict(time=scene_data.time, capsule=scene_data.xpos[capsule_id, 2],
                        ball=scene_data.xpos[mujoco.mj_name2id(scene_model, mujoco.mjtObj.mjOBJ_BODY, "ball"), 2]))
    if len(frames) < scene_data.time * 10:
        renderer.update_scene(scene_data)
        frames.append(renderer.render().copy()); times.append(scene_data.time)
show_frames(frames, times, "MuJoCo: objects falling onto the plane (blue capsule added)")

heights = pd.DataFrame(heights).melt("time", var_name="body", value_name="height [m]")
fig, ax = plt.subplots(figsize=(9, 4))
sns.lineplot(heights, x="time", y="height [m]", hue="body", ax=ax)
ax.set_xlabel("time [s]"); ax.set_title("Height of the free bodies"); ax.legend(title="")
plt.show()

# %% [markdown]
# ## 2. PID control of a 1-D system
#
# $u_t = K_p e_t + K_i \sum_\tau e_\tau \Delta t + K_d \frac{e_t - e_{t-1}}{\Delta t}$ with the error $e = $ target $-$ state.
# The process has inertia ($v_{t+1} = 0.9 v_t + 0.05 u_t - 0.01$) and a constant disturbance ($-0.01$, like gravity).
#
# **Task: find reasonable gains.** Instead of sliders we compare a few settings side by side.

# %%
def simulate_pid(kp, ki, kd, time_delta=0.1, duration=30):
    times = np.arange(0, duration, time_delta)
    target = np.where(times >= 5, 1.0, 0.0)
    state = np.zeros(times.size)
    errors = np.zeros(times.size)
    velocity = 0.0
    for i in range(1, times.size):
        previous_error = errors[i - 2] if i > 1 else errors[i - 1]
        u = kp * errors[i - 1] + ki * errors[:i].sum() * time_delta + kd * (errors[i - 1] - previous_error) / time_delta
        velocity = 0.9 * velocity + 0.05 * u - 0.01
        state[i] = np.clip(state[i - 1] + velocity, 0, 3)
        errors[i] = target[i] - state[i]
    return pd.DataFrame(dict(time=times, target=target, state=state))


gain_settings = {"P only (Kp = 0.5)": (0.5, 0, 0),
                 "PI (Kp = 0.5, Ki = 0.1)": (0.5, 0.1, 0),
                 "PD (Kp = 0.5, Kd = 0.5)": (0.5, 0, 0.5),
                 "PID (Kp = 0.4, Ki = 0.04, Kd = 0.6)": (0.4, 0.04, 0.6)}

fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True, sharey=True)
for ax, color, (name, gains) in zip(axes.flat, PALETTE, gain_settings.items()):
    run = simulate_pid(*gains)
    ax.plot(run.time, run.target, color="black", linestyle="--", linewidth=1.3, label="target")
    ax.plot(run.time, run.state, color=color, linewidth=2.5, label="state")
    ax.set_title(name, fontsize=13.5); ax.set_ylim(-0.2, 1.8)
    ax.legend(loc="upper left", fontsize=10.5)
for ax in axes[1]:
    ax.set_xlabel("time [s]")
for ax in axes[:, 0]:
    ax.set_ylabel("state")
fig.suptitle("PID response to a step in the target")
fig.tight_layout()
plt.show()

# %% [markdown]
# * **P only** settles below the target: the constant disturbance needs a constant control input, which a purely
#   proportional controller only produces with a non-zero error (steady-state error).
# * **I** removes the steady-state error but adds overshoot and oscillation.
# * **D** damps the motion (reacts to the rate of change).
# * The combination is fast, has little overshoot and no steady-state error. The heuristic used: increase $K_p$ until it
#   oscillates, add $K_d$ to damp, then a small $K_i$ for the offset.
#
# ## 3. The inverted pendulum on a cart
#
# A cart of mass $M$ slides without friction; a mass-less pole of length $l$ with a point mass $m$ on top is
# attached with a free hinge. A motor pushes the cart with force $F = k\,u$, $u\in[-1, 1]$.

# %%
def get_cartpole_model(m, M, l, g, k):
    xml = f"""
    <mujoco model='cartpole'>
      <compiler inertiafromgeom='true' coordinate='local'/>
      <option timestep='0.01' gravity='0 0 {-g}'/>
      <default>
        <joint damping='0.0' solreflimit='.08 1'/>
        <geom contype='0' friction='0. 0. 0.'/>
      </default>
      <worldbody>
        <camera name='fixed' pos='0 -2.5 0' quat='0.707 0.707 0 0'/>
        <light name="top" castshadow="false"/>
        <geom name='floor' pos='0 0 -1' size='4 4 4' type='plane' rgba='.9 .9 .9 1'/>
        <geom name='rail1' type='capsule' pos='0 .07 0' quat='0.707 0 0.707 0' size='0.02 1.2'/>
        <geom name='rail2' type='capsule' pos='0 -.07 0' quat='0.707 0 0.707 0' size='0.02 1.2'/>
        <body name='cart' pos='0 0 0'>
          <joint name='slider' type='slide' limited='true' pos='0 0 0' axis='1 0 0' range='-1 1'/>
          <geom name='cart' type='box' pos='0 0 0' mass='{M}' size='0.2 0.1 0.05' rgba='0.95 0.65 0 1'/>
          <body name='pole' pos='0 0 0'>
            <joint name='hinge' type='hinge' pos='0 0 0' axis='0 1 0'/>
            <geom name='cpole' type='capsule' fromto='0 0 0 0 0 {l}' mass='0' size='0.01 {l}' rgba='0.15 0.45 0.9 1'/>
            <geom type='sphere' size='.05' name='tip' mass='{m}' pos='.001 0 {l}' rgba='0.15 0.45 0.9 1'/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name='slide' joint='slider' gear='{k}' ctrllimited='true' ctrlrange='-1 1'/>
      </actuator>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


EARTH = dict(m=2, M=5, l=0.5, g=9.81, k=50)


def simulate_cartpole(gain, params=EARTH, duration=10.0, seed=None, render=False):
    """Closed loop u = -K (s - s_target). Returns trajectory (DataFrame), actions and frames."""
    model = get_cartpole_model(**params)
    data = mujoco.MjData(model)
    local_rng = np.random.default_rng(seed)
    data.qpos = 0.1 * local_rng.standard_normal(2)
    data.qvel = 0.1 * local_rng.standard_normal(2)
    gain = np.asarray(gain, dtype=float)
    use_integral = len(gain) == 6

    state = np.concatenate([data.qpos, data.qvel, np.zeros(2)]) if use_integral else np.concatenate([data.qpos, data.qvel])
    rows, frames, frame_times = [], [], []
    viewer = mujoco.Renderer(model, 200, 320) if render else None
    while data.time < duration:
        u = float(-np.clip(gain @ state, -1, 1))
        data.ctrl = u
        rows.append(dict(time=data.time, x=state[0], theta=state[1], x_dot=state[2], theta_dot=state[3], u=u))
        mujoco.mj_step(model, data)
        state[:4] = np.concatenate([data.qpos, data.qvel])
        if use_integral:
            state[4:] = 0.9 * (state[4:] + state[2:4])        # leaky integrator
        if render and len(frames) < data.time * 4:
            viewer.update_scene(data, camera="fixed")
            frames.append(viewer.render().copy()); frame_times.append(data.time)
        if abs(data.qpos[1]) > np.pi / 3:                     # the pole fell
            break
    return pd.DataFrame(rows), frames, frame_times


Q_COST = np.diag([1, 10, 0, 0])
R_COST = 0.1


def quadratic_cost(trajectory, Q=Q_COST, R=R_COST):
    states = trajectory[["x", "theta", "x_dot", "theta_dot"]].to_numpy()
    return float(np.einsum("ti,ij,tj->", states, Q, states) + R * np.sum(trajectory.u ** 2))


def plot_trajectory(trajectory, title, ax=None):
    ax = ax or plt.subplots(figsize=(10, 4.5))[1]
    names = {"x": r"$x$", "theta": r"$\theta$", "x_dot": r"$\dot x$", "theta_dot": r"$\dot\theta$", "u": "u"}
    for color, column in zip(PALETTE, names):
        ax.plot(trajectory.time, trajectory[column], color=color, linewidth=2 if column != "u" else 1.2,
                label=names[column], alpha=1 if column != "u" else 0.7)
    ax.axhline(0, color=GREY, linestyle="--", linewidth=1)
    ax.set_xlabel("time [s]"); ax.set_title(title); ax.legend(ncol=5, fontsize=10.5, loc="upper right")
    return ax

# %% [markdown]
# ### Hand-tuning the gain
#
# The gain is $K = (p_x, p_\theta, d_x, d_\theta, i_x, i_\theta)$ and the control is $u = -K s$.
# Following the hint (start with $\theta$, P before D before I) and judging each attempt by the cost
# $J = \sum_t s_t^\top Q s_t + R u_t^2$ averaged over 5 random initial conditions:

# %%
def evaluate_gain(gain, params=EARTH, seeds=range(5)):
    costs, survived = [], []
    for seed in seeds:
        trajectory, _, _ = simulate_cartpole(gain, params, seed=seed)
        survived.append(trajectory.time.iloc[-1] > 9.9)
        costs.append(quadratic_cost(trajectory))
    return np.mean(costs), np.mean(survived)


attempts = {
    "zero gain": [0, 0, 0, 0, 0, 0],
    "P on theta only": [0, -3, 0, 0, 0, 0],
    "+ D on theta": [0, -3, 0, -0.4, 0, 0],
    "+ P and D on x": [-0.3, -4, -0.5, -0.5, 0, 0],
    "+ small I on x": [-0.3, -4, -0.5, -0.5, -0.002, 0],
    "stronger P and D": [-1, -6, -1, -0.8, 0, 0],
}
attempt_rows = []
for name, gain in attempts.items():
    mean_cost, survival_rate = evaluate_gain(gain)
    attempt_rows.append(dict(controller=name, gain=str(gain), survival_rate=survival_rate, mean_cost_J=mean_cost))
show_table(pd.DataFrame(attempt_rows), caption="Hand tuning (5 random initial states each)", index=False)

hand_gain = np.array(attempts["stronger P and D"], dtype=float)
# %% [markdown]
# Controlling only the angle keeps the pole up for a moment, but nothing stops the cart from drifting into the end of
# the rail, after which the pole falls. Adding position and velocity feedback on $x$ fixes this; a small integral term
# did not help here (no constant disturbance on the cart), so the final hand-tuned gain is a pure PD controller.

# %%
hand_trajectory, frames, frame_times = simulate_cartpole(hand_gain, seed=1, render=True)
show_frames(frames, frame_times, "Hand-tuned controller keeps the pole upright")
plot_trajectory(hand_trajectory, f"Hand-tuned gain, J = {quadratic_cost(hand_trajectory):.0f}")
plt.show()

# %% [markdown]
# **The cost function.** $Q$ weights the squared deviation of each state from its target (here the position with 1 and
# the angle with 10, velocities are free), $R$ weights the squared control effort. A large $Q$ asks for fast,
# aggressive correction; a large $R$ asks for gentle, energy-saving inputs.
#
# ## 4. LQR
#
# ### Equations of motion
#
# With $\theta$ measured from the upright position (positive = tip to the right), the Lagrangian of cart + point mass gives
#
# $$(M + m)\ddot x + m l \cos\theta\, \ddot\theta - m l \sin\theta\, \dot\theta^2 = k u$$
# $$m l \cos\theta\, \ddot x + m l^2 \ddot\theta - m g l \sin\theta = 0$$
#
# Linearising at $x = \theta = \dot x = \dot\theta = 0$ ($\sin\theta\approx\theta$, $\cos\theta\approx 1$,
# $\dot\theta^2\approx 0$) and solving for the accelerations:
#
# $$\ddot x = -\frac{m g}{M}\theta + \frac{k}{M} u,\qquad
#   \ddot\theta = \frac{(M + m) g}{M l}\theta - \frac{k}{M l} u$$
#
# so with $s = (x, \theta, \dot x, \dot\theta)$:
#
# $$A = \begin{pmatrix}0&0&1&0\\0&0&0&1\\0&-\frac{mg}{M}&0&0\\0&\frac{(M+m)g}{Ml}&0&0\end{pmatrix},\qquad
#   B = \begin{pmatrix}0\\0\\ \frac{k}{M}\\ -\frac{k}{Ml}\end{pmatrix}$$

# %%
def linearised_cartpole(m, M, l, g, k):
    A = np.array([[0, 0, 1, 0],
                  [0, 0, 0, 1],
                  [0, -m * g / M, 0, 0],
                  [0, (M + m) * g / (M * l), 0, 0]])
    B = np.array([[0], [0], [k / M], [-k / (M * l)]])
    return A, B


A, B = linearised_cartpole(**EARTH)
eigenvalues = np.linalg.eigvals(A)
controllability_rank = np.linalg.matrix_rank(control.ctrb(A, B))
lqr_gain = control.lqr(A, B, Q_COST, R_COST)[0][0]

show_table(pd.DataFrame({"eigenvalue of A": np.round(eigenvalues.real, 3)}), caption="Open-loop eigenvalues", index=False)
print("rank of the controllability matrix:", controllability_rank, "(full rank = 4)")
show_table(pd.DataFrame([lqr_gain], columns=["k_x", "k_theta", "k_x_dot", "k_theta_dot"]), caption="LQR gain", index=False)

# %% [markdown]
# * The eigenvalues are $0, 0, \pm\sqrt{(M+m)g/(Ml)} = \pm 5.24$. One eigenvalue has a **positive real part**: the
#   open-loop system is unstable (the pole falls).
# * The controllability matrix $[B, AB, A^2B, A^3B]$ has **full rank 4**: every state can be steered, so a
#   stabilising state-feedback gain exists (and LQR finds the optimal one).

# %%
lqr_runs, hand_runs = [], []
for seed in range(20):
    lqr_runs.append(quadratic_cost(simulate_cartpole(lqr_gain, seed=seed)[0]))
    hand_runs.append(quadratic_cost(simulate_cartpole(hand_gain, seed=seed)[0]))
comparison = pd.DataFrame({"hand-tuned": hand_runs, "LQR": lqr_runs}).melt(var_name="controller", value_name="cost J")

lqr_trajectory = simulate_cartpole(lqr_gain, seed=1)[0]
fig, axes = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw=dict(width_ratios=[1.6, 1]))
plot_trajectory(lqr_trajectory, f"LQR, J = {quadratic_cost(lqr_trajectory):.0f} (same initial state as above)", ax=axes[0])
sns.boxplot(comparison, x="controller", y="cost J", hue="controller", ax=axes[1], width=0.5)
sns.stripplot(comparison, x="controller", y="cost J", color="white", size=6, ax=axes[1])
axes[1].set_title("Cost over 20 random initial states"); axes[1].set_xlabel("")
fig.tight_layout()
plt.show()
show_table(comparison.groupby("controller")["cost J"].describe()[["mean", "std", "min", "max"]],
           caption="LQR achieves a lower cost than the hand-tuned gain")

# %% [markdown]
# ## 5. Model misspecification
#
# "All models are wrong but some are useful." We keep the LQR gain computed for the nominal model and change the
# true physical parameters of the simulation.

# %%
grid_rows = []
for mass_factor, length_factor in itertools.product([0.5, 1, 1.5, 2, 3, 4], [0.5, 1, 1.5, 2, 3, 4]):
    params = dict(EARTH, m=EARTH["m"] * mass_factor, l=EARTH["l"] * length_factor)
    _, survival = evaluate_gain(lqr_gain, params, seeds=range(4))
    grid_rows.append(dict(pole_mass=f"{params['m']:g}", pole_length=f"{params['l']:g}", survival=100 * survival))
grid = pd.DataFrame(grid_rows).pivot(index="pole_mass", columns="pole_length", values="survival")
grid = grid.loc[sorted(grid.index, key=float), sorted(grid.columns, key=float)]

gravity_rows = []
for g in [9.81, 15, 20, 24.79, 30, 40]:
    for name, gain in [("nominal LQR gain", lqr_gain),
                       ("gain recomputed for this g", control.lqr(*linearised_cartpole(**dict(EARTH, g=g)), Q_COST, R_COST)[0][0])]:
        _, survival = evaluate_gain(gain, dict(EARTH, g=g), seeds=range(6))
        gravity_rows.append(dict(gravity=g, controller=name, survival=100 * survival))
gravity = pd.DataFrame(gravity_rows)

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
sns.heatmap(grid, annot=True, fmt=".0f", cmap="seq_blue", vmin=0, vmax=100, linewidths=1, linecolor="white",
            cbar_kws=dict(label="survival rate [%]"), ax=axes[0])
axes[0].set_xlabel("true pole length [m] (model: 0.5)"); axes[0].set_ylabel("true pole mass [kg] (model: 2)")
axes[0].set_title("Nominal LQR gain on misspecified systems")
axes[0].invert_yaxis()

sns.barplot(gravity, x="gravity", y="survival", hue="controller", ax=axes[1])
axes[1].set_xlabel(r"gravity [m/s$^2$]  (24.79 = Jupiter)"); axes[1].set_ylabel("survival rate [%]")
axes[1].set_title("Changing gravity: keep or recompute the gain?")
axes[1].legend(title="", loc="lower left", fontsize=10.5)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Answers**
# 1. The nominal gain is surprisingly robust to the **pole mass** (from 1 to 8 kg it keeps the pole up), but very
#    sensitive to the **pole length**: shorter poles are fine, but from twice the modelled length on it fails every
#    time. A longer pole falls more slowly but needs a different ratio between cart and angle feedback, which the
#    fixed gain gets wrong. Stronger gravity also degrades it gradually.
# 2. Recomputing the gain with the true parameters helps, but there are limits: controllability holds for all positive
#    masses and lengths, yet the actuator is **saturated** ($|u|\le 1$, so $|F| \le k = 50$ N). When gravity or the
#    pole mass grows, the force needed to catch the pole from the random initial tilt exceeds what the motor can
#    deliver, and no linear gain can stabilise it; the linearisation also becomes inaccurate for larger angles.
