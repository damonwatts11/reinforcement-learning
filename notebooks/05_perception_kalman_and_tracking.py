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
# # Perception I: Kalman Filters, Object Detection and Tracking
#
# *Machine Learning for Robotics (TU Dresden, LASR Lab), Exercise 5*
#
# 1. A **Kalman filter** from scratch: uncertainty propagation in 1-D and 2-D, and what happens when measurements stop
# 2. Classical **object detection** in a rendered MuJoCo scene: colour segmentation vs. background differencing
# 3. **Tracking** the detected object with a Kalman filter through occlusions

# %%
import os

import cv2
import mujoco
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from viz_style import set_style, show_table, PALETTE, BLUE, ORANGE, AQUA, YELLOW, GREEN, RED, GREY

set_style()
np.random.seed(0)

# %% [markdown]
# ## 1. The Kalman filter
#
# **Predict:** $\hat x \leftarrow F \hat x$, $\;P \leftarrow F P F^\top + Q$
#
# **Update:** innovation $y = z - H\hat x$, $\;S = HPH^\top + R$, gain $K = PH^\top S^{-1}$,
# $\;\hat x \leftarrow \hat x + K y$, $\;P \leftarrow (I - KH) P (I - KH)^\top + K R K^\top$ (Joseph form, numerically stable).

# %%
class KalmanFilter:
    def __init__(self, initial_state, initial_covariance, measurement_matrix, measurement_noise,
                 transition_matrix, process_noise):
        self.state = np.asarray(initial_state, dtype=float)
        self.covariance = np.asarray(initial_covariance, dtype=float)
        self.H = np.asarray(measurement_matrix, dtype=float)
        self.R = np.asarray(measurement_noise, dtype=float)
        self.F = np.asarray(transition_matrix, dtype=float)
        self.Q = np.asarray(process_noise, dtype=float)

    def predict(self):
        self.state = self.F @ self.state
        self.covariance = self.F @ self.covariance @ self.F.T + self.Q

    def update(self, measurement):
        innovation = measurement - self.H @ self.state
        innovation_covariance = self.H @ self.covariance @ self.H.T + self.R
        gain = self.covariance @ self.H.T @ np.linalg.inv(innovation_covariance)
        self.state = self.state + gain @ innovation
        identity_minus_KH = np.eye(len(self.state)) - gain @ self.H
        self.covariance = identity_minus_KH @ self.covariance @ identity_minus_KH.T + gain @ self.R @ gain.T


def covariance_ellipse(covariance, center, n_std=2.0, **kwargs):
    """Ellipse that contains ~95 % of a 2-D Gaussian (n_std = 2)."""
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    angle = np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1]))
    width, height = 2 * n_std * np.sqrt(eigenvalues[::-1])
    return Ellipse(center, width, height, angle=angle, **kwargs)

# %% [markdown]
# ### 1-D particle: estimating position *and* velocity from noisy positions
#
# State $(p, v)$, constant-velocity model $F = \begin{pmatrix}1&1\\0&1\end{pmatrix}$, we only measure $p$.

# %%
def run_1d_filter(measurement_noise=0.5, process_noise=(0.001, 0.01), steps=20, seed=0):
    rng = np.random.default_rng(seed)
    kf = KalmanFilter([0, 0], np.diag([2, 2]), [[1, 0]], [[measurement_noise]], [[1, 1], [0, 1]], np.diag(process_noise))
    true_positions = np.arange(1, steps + 1, dtype=float)                 # true velocity = 1
    measurements = true_positions + rng.normal(0, np.sqrt(measurement_noise), steps)
    states, covariances = [kf.state.copy()], [kf.covariance.copy()]
    for z in measurements:
        kf.predict(); kf.update(np.array([z]))
        states.append(kf.state.copy()); covariances.append(kf.covariance.copy())
    return np.array(states), np.array(covariances), measurements


states, covariances, measurements = run_1d_filter()

fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw=dict(width_ratios=[1.5, 1]))
colors = sns.color_palette("seq_blue", len(states) + 4)[4:]
for step, (state, covariance, color) in enumerate(zip(states, covariances, colors)):
    axes[0].add_patch(covariance_ellipse(covariance, state, facecolor=(*color, 0.25), edgecolor=color, linewidth=1))
axes[0].plot(states[:, 0], states[:, 1], color="black", linewidth=1.5, marker="o", markersize=5,
             markerfacecolor=BLUE, label="state estimate")
for z in measurements:
    axes[0].axvline(z, color=ORANGE, linewidth=0.8, alpha=0.6)
axes[0].plot([], [], color=ORANGE, label="noisy position measurements")
axes[0].axhline(1, color=GREY, linestyle="--", linewidth=1, label="true velocity")
axes[0].set_xlim(-3, 22); axes[0].set_ylim(-2.5, 3)
axes[0].set_xlabel("position"); axes[0].set_ylabel("velocity")
axes[0].set_title("Uncertainty (95 % ellipses) shrinks with every measurement")
axes[0].legend(loc="lower right")

uncertainty = pd.DataFrame({"step": range(len(states)), "position std": np.sqrt(covariances[:, 0, 0]),
                            "velocity std": np.sqrt(covariances[:, 1, 1])}).melt("step", var_name="", value_name="std")
sns.lineplot(uncertainty, x="step", y="std", hue="", marker="o", ax=axes[1])
axes[1].set_yscale("log"); axes[1].set_title("Standard deviation of the estimate")
fig.tight_layout()
plt.show()

# %% [markdown]
# Although velocity is never measured, the filter learns it from consecutive positions: the ellipse starts round and
# large, then becomes tilted (position and velocity errors are correlated) and small.
#
# ### Task: playing with the parameters
#
# The ratio between measurement noise $R$ and process noise $Q$ decides how much the filter trusts new measurements
# versus its model.

# %%
rows = []
for R in [0.05, 0.5, 5.0]:
    for Q_scale in [0.01, 1, 100]:
        states, covariances, measurements = run_1d_filter(measurement_noise=R, process_noise=(0.001 * Q_scale, 0.01 * Q_scale),
                                                          steps=40, seed=3)
        rows.append(dict(R=R, Q_scale=Q_scale, velocity_error=np.abs(states[10:, 1] - 1).mean(),
                         position_error=np.abs(states[1:, 0] - np.arange(1, 41)).mean()))
sensitivity = pd.DataFrame(rows)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, column, title in [(axes[0], "position_error", "mean |position error|"), (axes[1], "velocity_error", "mean |velocity error|")]:
    sns.heatmap(sensitivity.pivot(index="R", columns="Q_scale", values=column), annot=True, fmt=".2f", cmap="seq_blue",
                linewidths=1, linecolor="white", ax=ax, cbar=False)
    ax.set_xlabel("process noise scale (Q)"); ax.set_ylabel("measurement noise R"); ax.set_title(title)
fig.tight_layout()
plt.show()

# %% [markdown]
# * Large $Q$ (model distrusted): the estimate follows the noisy measurements closely, the velocity is noisy.
# * Large $R$ (measurements distrusted): the estimate is smooth but reacts slowly.
# * The best results come from values that match the true noise ($R = 0.5$ here).
#
# ### 2-D tracking and losing the signal
#
# **Assumption of the transition matrix:** constant velocity between steps; any acceleration is treated as process noise.
# **When measurements stop** (GPS outage) we can keep calling `predict()` without `update()`: the filter dead-reckons
# with the last estimated velocity and its covariance grows, honestly reporting the increasing uncertainty.

# %%
num_steps = 200
t = np.linspace(0, 2 * np.pi, num_steps)
ground_truth = np.column_stack([np.sin(t) + np.sin(2 * t), np.cos(t) - np.cos(2 * t)])
noisy = ground_truth + np.random.normal(0, 0.1, ground_truth.shape)
outage = (np.arange(num_steps) >= 120) & (np.arange(num_steps) < 140)          # no measurements here

kf = KalmanFilter(np.zeros(4), np.eye(4), [[1, 0, 0, 0], [0, 1, 0, 0]], np.eye(2) * 0.1 ** 2,
                  [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.diag([1e-5, 1e-5, 1e-4, 1e-4]))
estimates, position_std, position_covariances = [], [], []
for step in range(num_steps):
    kf.predict()
    if not outage[step]:
        kf.update(noisy[step])
    estimates.append(kf.state.copy()); position_std.append(np.sqrt(np.trace(kf.covariance[:2, :2])))
    position_covariances.append(kf.covariance[:2, :2].copy())
estimates = np.array(estimates)

fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw=dict(width_ratios=[1, 1.15]))
axes[0].plot(ground_truth[:, 0], ground_truth[:, 1], color=GREEN, linestyle="--", linewidth=2, label="ground truth")
axes[0].scatter(noisy[~outage, 0], noisy[~outage, 1], s=14, color=ORANGE, alpha=0.7, linewidth=0.3, label="measurements")
axes[0].plot(estimates[:, 0], estimates[:, 1], color=BLUE, linewidth=2, label="Kalman estimate")
axes[0].plot(estimates[outage, 0], estimates[outage, 1], color=RED, linewidth=3, label="prediction only (outage)")
for step in range(120, 140, 4):
    axes[0].add_patch(covariance_ellipse(position_covariances[step], estimates[step, :2],
                                         facecolor=(0.93, 0.27, 0.28, 0.12), edgecolor=RED, linewidth=0.8))
axes[0].set_aspect("equal"); axes[0].set_xlabel("x position"); axes[0].set_ylabel("y position")
axes[0].set_title("2-D tracking with a measurement outage"); axes[0].legend(fontsize=10.5, loc="lower left")

errors = pd.DataFrame({"step": range(num_steps),
                       "measurement error": np.linalg.norm(noisy - ground_truth, axis=1),
                       "Kalman error": np.linalg.norm(estimates[:, :2] - ground_truth, axis=1),
                       "Kalman std (reported)": position_std})
for color, column in zip([ORANGE, BLUE, GREY], ["measurement error", "Kalman error", "Kalman std (reported)"]):
    axes[1].plot(errors.step, errors[column], color=color, linewidth=1.8 if column != "measurement error" else 1,
                 linestyle="--" if "std" in column else "-", label=column)
axes[1].axvspan(120, 140, color=RED, alpha=0.12, label="no measurements")
axes[1].set_xlabel("step"); axes[1].set_ylabel("distance to ground truth"); axes[1].legend(fontsize=10.5)
axes[1].set_title("Filtering halves the error; uncertainty grows without data")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Object detection in a rendered scene
#
# A red cylinder moves behind three grey occluders. A small red cube is a static distractor. We render two variants:
#
# * `static_light`: constant light,
# * `dynamic_light`: the light moves (shadows change) and a green box is present that is **not** in the background image.

# %%
OCCLUDER_Y, OCCLUDER_Z, OCCLUDER_HALF = 0.05, 0.15, (0.030, 0.030, 0.10)
OCCLUDER_XS = (-0.18, 0.00, 0.18)
OBJECT_Z, OBJECT_RADIUS, OBJECT_HALF_HEIGHT = 0.05, 0.025, 0.060
TRACK_Y, X_LEFT, X_RIGHT = 0.17, -0.20, 0.50
BASE_LIGHT = np.array([0.0, -0.15, 2.10])


def moving_light(frame, num_frames):
    phase = 2 * np.pi * frame / max(1, 5 * (num_frames - 1))
    return BASE_LIGHT + np.array([0.90 * (np.cos(phase) - 1), 0.55 * np.sin(phase), 0.25 * np.sin(2 * phase)])


def scene_xml(red_object=True, green_object=False, light=BASE_LIGHT):
    occluders = "".join(
        f"<geom type='box' pos='{x} {OCCLUDER_Y} {OCCLUDER_Z}' size='{OCCLUDER_HALF[0]} {OCCLUDER_HALF[1]} {OCCLUDER_HALF[2]}' "
        f"rgba='0.55 0.55 0.55 1'/>" for x in OCCLUDER_XS)
    red = (f"<body name='red_obj' pos='{X_LEFT} {TRACK_Y} {OBJECT_Z}'><joint name='red_x' type='slide' axis='1 0 0'/>"
           f"<joint name='red_y' type='slide' axis='0 1 0'/><geom type='cylinder' size='{OBJECT_RADIUS} {OBJECT_HALF_HEIGHT}' "
           f"rgba='0.95 0.10 0.10 1'/></body>") if red_object else ""
    green = ("<geom type='box' pos='0.06 -0.13 0.03' size='0.03 0.03 0.03' rgba='0.10 0.85 0.15 1'/>" if green_object else "")
    return f"""<mujoco><option timestep='0.02'/><worldbody>
      <light name='scene_light' pos='{light[0]} {light[1]} {light[2]}' diffuse='0.75 0.75 0.75' castshadow='true'/>
      <camera name='cam' pos='0 -0.50 0.50' xyaxes='1 0 0 0 0.611 0.792' fovy='50'/>
      <geom type='plane' pos='0 0 0' size='1 1 0.1' rgba='0.95 0.95 0.95 1'/>{occluders}
      <geom type='box' pos='0.33 -0.08 0.015' size='0.01 0.01 0.01' rgba='0.90 0.12 0.12 1'/>{green}{red}
    </worldbody></mujoco>"""


def render_scene(num_frames=180, width=640, height=480, green_object=False, moving_light_on=False):
    background_model = mujoco.MjModel.from_xml_string(scene_xml(red_object=False))
    background_data = mujoco.MjData(background_model)
    mujoco.mj_forward(background_model, background_data)
    renderer = mujoco.Renderer(background_model, height, width)
    renderer.update_scene(background_data, camera="cam")
    background = renderer.render().copy()

    model = mujoco.MjModel.from_xml_string(scene_xml(green_object=green_object))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height, width)
    light_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "scene_light")
    x_address = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "red_x")]
    y_address = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "red_y")]
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_obj")

    smooth = lambda a: a * a * (3 - 2 * a)
    half = num_frames // 2
    frames, world_xy = [], []
    for i in range(num_frames):
        alpha = smooth(i / (half - 1)) if i < half else 1 - smooth((i - half) / (num_frames - half - 1))
        model.light_pos[light_id] = moving_light(i, num_frames) if moving_light_on else BASE_LIGHT
        data.qpos[x_address] = X_LEFT + alpha * (X_RIGHT - X_LEFT)
        data.qpos[y_address] = TRACK_Y
        mujoco.mj_forward(model, data)
        world_xy.append(data.xpos[body_id, :2].copy())
        renderer.update_scene(data, camera="cam")
        frames.append(renderer.render().copy())
    return dict(frames=frames, background=background, world_xy=np.array(world_xy), model=model, data=data)


scenes = {"static_light": render_scene(),
          "dynamic_light": render_scene(green_object=True, moving_light_on=True)}

fig, axes = plt.subplots(2, 4, figsize=(17, 6.5))
for row, (name, scene) in enumerate(scenes.items()):
    axes[row, 0].imshow(scene["background"]); axes[row, 0].set_title(f"{name}: background", fontsize=12)
    for col, frame_index in enumerate([20, 60, 120], start=1):
        axes[row, col].imshow(scene["frames"][frame_index]); axes[row, col].set_title(f"frame {frame_index}", fontsize=12)
for ax in axes.flat:
    ax.axis("off")
fig.tight_layout()
plt.show()

# %% [markdown]
# ### Colour segmentation vs. background differencing

# %%
RED_HSV_RANGE = ((0, 90, 60), (10, 255, 255))
KERNEL = np.ones((5, 5), np.uint8)


def color_mask(frame_rgb):
    hsv = cv2.cvtColor(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(RED_HSV_RANGE[0], np.uint8), np.array(RED_HSV_RANGE[1], np.uint8))


def background_difference_mask(frame_rgb, background_rgb, threshold=30):
    difference = cv2.cvtColor(cv2.absdiff(frame_rgb, background_rgb), cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(difference, threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)


frame_index = 60
fig, axes = plt.subplots(2, 3, figsize=(16, 7.5))
for row, (name, scene) in enumerate(scenes.items()):
    frame = scene["frames"][frame_index]
    axes[row, 0].imshow(frame); axes[row, 0].set_title(f"{name}: input", fontsize=12.5)
    axes[row, 1].imshow(color_mask(frame), cmap="gray"); axes[row, 1].set_title("colour mask (red)", fontsize=12.5)
    axes[row, 2].imshow(background_difference_mask(frame, scene["background"]), cmap="gray")
    axes[row, 2].set_title("background difference", fontsize=12.5)
for ax in axes.flat:
    ax.axis("off")
fig.tight_layout()
plt.show()

# %% [markdown]
# **Answer, task 1.**
# * **Colour segmentation** only assumes the target has a distinctive colour. It is robust to moving light and to new
#   objects of other colours, but it also fires on the small red cube (same colour) and fails if the colour changes
#   (lighting tint, similar-coloured objects).
# * **Background differencing** assumes a static camera and a static, identically lit background. In `static_light` it
#   works well and finds any moving object, but in `dynamic_light` the moving shadows and the new green box all differ
#   from the reference image and are detected as "objects".
# * Hence: background differencing is better in the static scene (colour-independent), colour segmentation is more
#   reliable in the dynamic scene.
#
# ### Task 2: choosing the minimum blob area
#
# Instead of guessing we measure the area of every red blob in every frame of the dynamic scene.

# %%
def red_blobs(frame):
    contours, _ = cv2.findContours(color_mask(frame), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [(cv2.contourArea(c), cv2.boundingRect(c)) for c in contours]


# the background image contains the cube but not the cylinder: that tells us where the cube is
(_, (cube_x, cube_y, cube_w, cube_h)), = red_blobs(scenes["dynamic_light"]["background"])
cube_center = np.array([cube_x + cube_w / 2, cube_y + cube_h / 2])

blob_rows = []
for i, frame in enumerate(scenes["dynamic_light"]["frames"]):
    for area, (x, y, w, h) in red_blobs(frame):
        is_cube = np.linalg.norm(np.array([x + w / 2, y + h / 2]) - cube_center) < 15
        blob_rows.append(dict(frame=i, area=area, blob="red cube (distractor)" if is_cube else "red cylinder (target)"))
blobs = pd.DataFrame(blob_rows)
cube_max = blobs[blobs.blob.str.contains("cube")].area.max()
MIN_AREA = int(cube_max * 2) + 1

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
sns.scatterplot(blobs, x="frame", y="area", hue="blob", palette=[RED, GREY], s=28, ax=axes[0])
axes[0].axhline(MIN_AREA, color="black", linestyle="--", linewidth=1.2)
axes[0].annotate(f"min_area = {MIN_AREA}", (88, MIN_AREA), xytext=(0, -16), textcoords="offset points", ha="center",
                 bbox=dict(facecolor="white", edgecolor="none", pad=1))
axes[0].set_yscale("log"); axes[0].set_ylabel("blob area [px] (log)"); axes[0].legend(title="", fontsize=10.5)
axes[0].set_title("Every red blob in the dynamic scene")
sns.histplot(blobs, x="area", hue="blob", palette=[RED, GREY], bins=40, log_scale=True, ax=axes[1], multiple="stack")
axes[1].axvline(MIN_AREA, color="black", linestyle="--", linewidth=1.2)
axes[1].set_xlabel("blob area [px] (log)"); axes[1].set_title("Area distribution")
fig.tight_layout()
plt.show()
print(f"largest distractor blob: {cube_max:.0f} px -> threshold {MIN_AREA} px")

# %% [markdown]
# A threshold just above the cube's area rejects the distractor in every frame while keeping the cylinder unless it
# is mostly hidden. **Limitations of a fixed threshold:** blob area depends on distance to the camera, resolution,
# partial occlusion and lighting, so a value tuned for one scene breaks in another. Counter-measures: normalise by the
# expected size at the object's depth, use shape features (aspect ratio, circularity), temporal consistency (the
# tracker's prediction gates which blob to accept) or a learned detector.
#
# ### Task 3: tracking with the Kalman filter

# %%
def detect(frame, min_area=MIN_AREA):
    blobs_in_frame = [b for b in red_blobs(frame) if b[0] >= min_area]
    if not blobs_in_frame:
        return None
    area, (x, y, w, h) = max(blobs_in_frame)
    return np.array([x + w / 2, y + h / 2])


def track(frames, measurement_noise=8.0):
    tracker, raw, filtered = None, [], []
    for frame in frames:
        detection = detect(frame)
        raw.append(detection if detection is not None else [np.nan, np.nan])
        if tracker is None and detection is not None:
            tracker = KalmanFilter([*detection, 0, 0], np.eye(4) * 2, [[1, 0, 0, 0], [0, 1, 0, 0]],
                                   np.eye(2) * measurement_noise, [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
                                   np.diag([1e-2, 1e-2, 1e-1, 1e-1]))
        if tracker is not None:
            tracker.predict()
            if detection is not None:
                tracker.update(detection)
            filtered.append(tracker.state[:2].copy())
        else:
            filtered.append([np.nan, np.nan])
    return np.array(raw), np.array(filtered)


def project_to_pixels(scene, world_xy, width=640, height=480):
    """Pinhole projection of the cylinder centre into the camera image (ground truth)."""
    model, data = scene["model"], scene["data"]
    camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam")
    position, rotation = data.cam_xpos[camera], data.cam_xmat[camera].reshape(3, 3)
    focal = 0.5 * height / np.tan(0.5 * np.deg2rad(model.cam_fovy[camera]))
    points = np.column_stack([world_xy, np.full(len(world_xy), OBJECT_Z)])
    in_camera = (rotation.T @ (points - position).T).T
    depth = -in_camera[:, 2]
    return np.column_stack([width / 2 + focal * in_camera[:, 0] / depth, height / 2 - focal * in_camera[:, 1] / depth])


dynamic = scenes["dynamic_light"]
raw_detections, kalman_estimates = track(dynamic["frames"])
truth = project_to_pixels(dynamic, dynamic["world_xy"])
occluded = np.isnan(raw_detections[:, 0])

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(truth[:, 0], color=GREY, linestyle="--", linewidth=2, label="ground truth")
ax.plot(raw_detections[:, 0], color=RED, linewidth=3.5, alpha=0.8, label="raw detection")
ax.plot(kalman_estimates[:, 0], color=BLUE, linewidth=1.8, label="Kalman estimate")
for start in np.where(np.diff(np.concatenate([[0], occluded.astype(int)])) == 1)[0]:
    end = start + np.argmin(occluded[start:]) if not occluded[start:].all() else len(occluded)
    ax.axvspan(start, end, color=YELLOW, alpha=0.25)
ax.fill_between([], [], color=YELLOW, alpha=0.25, label="no detection (occluded)")
ax.set_xlabel("frame"); ax.set_ylabel("x pixel coordinate"); ax.legend(fontsize=11, ncol=2)
ax.set_title("Tracking the red cylinder through occlusions (dynamic-light scene)")
plt.show()

valid = ~np.isnan(kalman_estimates[:, 0])
errors = pd.DataFrame([
    dict(signal="raw detection (visible frames)", mean_abs_error_px=np.nanmean(np.abs(raw_detections[:, 0] - truth[:, 0])),
         coverage_percent=100 * (~occluded).mean()),
    dict(signal="Kalman estimate (all frames)", mean_abs_error_px=np.mean(np.abs(kalman_estimates[valid, 0] - truth[valid, 0])),
         coverage_percent=100 * valid.mean()),
    dict(signal="Kalman estimate (occluded frames only)",
         mean_abs_error_px=np.mean(np.abs(kalman_estimates[valid & occluded, 0] - truth[valid & occluded, 0])),
         coverage_percent=100 * (valid & occluded).mean()),
])
show_table(errors, caption="Horizontal tracking error", index=False)

# %% [markdown]
# **Discussion.** The filter fills the gaps behind the occluders by extrapolating with the estimated velocity and
# smooths the jitter of the bounding-box centre (partial occlusion shifts the box). It struggles when the motion is not
# constant-velocity: at the turning point and during the smooth acceleration phases the prediction overshoots, and
# right after a long occlusion it needs a few frames to re-converge. Note also that the bounding-box centre is biased
# while the cylinder is half hidden, a systematic error that no filter can remove.
#
# *Optional task 4 (deep detectors such as YOLO / SAM) is not included here to keep the notebook CPU-friendly.*
