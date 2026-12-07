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
# # Perception II: a Minimal SLAM, Denoising Autoencoders and VAEs
#
# *Machine Learning for Robotics (TU Dresden, LASR Lab), Exercise 6*
#
# 1. **SLAM** (simultaneous localisation and mapping) with noisy landmarks and noisy odometry: nearest-neighbour data
#    association, landmark fusion and a Kalman pose correction
# 2. **Denoising autoencoders** on MNIST and their 2-D latent space
# 3. **Variational autoencoders**: a smooth latent space for generation, and what the KL term does

# %%
import time

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

from viz_style import set_style, show_table, PALETTE, BLUE, ORANGE, AQUA, GREEN, VIOLET, RED, GREY

set_style()
np.random.seed(0)
torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

# %% [markdown]
# ## 1. SLAM
#
# The robot drives a circle of radius 5. Landmarks ("cones") line both sides of the track. In every step it
#
# * observes the cones inside its triangular field of view, as **noisy positions relative to itself**,
# * gets a **noisy odometry** increment (how far it thinks it moved). Here the odometry noise accumulates (random walk),
#   so pure dead reckoning drifts away, which is the situation SLAM is made for.
#
# The algorithm per step:
# 1. **Predict** the pose with odometry and place the observed cones in the world.
# 2. **Data association**: for each observed cone find the nearest unused map cone within a threshold. No match -> new cone.
# 3. **Fuse** matched cones (80 %/20 % linear interpolation) and remember the positional shift.
# 4. **Update** the pose: the average shift says how wrong the predicted pose is; a 1-D Kalman filter per axis fuses
#    odometry and this landmark-based correction (the homework part).

# %%
def rotation(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def inside_triangle(point, a, b, c):
    def side(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = side(point, a, b), side(point, b, c), side(point, c, a)
    return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))


class SimpleSLAM:
    def __init__(self, start_pose, match_threshold=0.5, interpolation=0.8, odometry_std=0.05, perception_std=0.05):
        self.map = []                                   # list of fused landmark positions
        self.pose = np.array(start_pose, dtype=float)
        self.pose_variance = np.zeros(2)                # one variance per axis
        self.match_threshold, self.interpolation = match_threshold, interpolation
        self.odometry_std, self.perception_std = odometry_std, perception_std

    def nearest_neighbour(self, point, used):
        best_index, best_distance = None, self.match_threshold
        for index, landmark in enumerate(self.map):
            distance = np.linalg.norm(landmark - point)
            if index not in used and distance < best_distance:
                best_index, best_distance = index, distance
        return best_index

    def step(self, relative_observations, odometry):
        predicted_pose = self.pose + odometry
        shifts, used = [], set()
        for relative in relative_observations:
            observed = predicted_pose + relative                       # cone position in the world
            match = self.nearest_neighbour(observed, used)
            if match is None:
                self.map.append(observed)                              # a new cone
                continue
            used.add(match)
            shifts.append(observed - self.map[match])                  # how far off our pose seems to be
            self.map[match] = self.interpolation * observed + (1 - self.interpolation) * self.map[match]

        # Kalman update per axis: prediction from odometry, measurement from the landmark shift
        self.pose_variance = self.pose_variance + self.odometry_std ** 2
        if shifts:
            measured_pose = predicted_pose - 0.5 * np.mean(shifts, axis=0)
            measurement_variance = self.perception_std ** 2 / len(shifts)
            gain = self.pose_variance / (self.pose_variance + measurement_variance)
            self.pose = predicted_pose + gain * (measured_pose - predicted_pose)
            self.pose_variance = (1 - gain) * self.pose_variance
        else:
            self.pose = predicted_pose
        return self.pose.copy()


def run_slam(odometry_std=0.05, perception_std=0.05, laps=2, steps_per_lap=100, seed=0):
    rng = np.random.default_rng(seed)
    radius, offset, view_range = 5, 0.5, 10
    cone_angles = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    cones = np.concatenate([np.column_stack([(radius - offset) * np.cos(cone_angles), (radius - offset) * np.sin(cone_angles)]),
                            np.column_stack([(radius + offset) * np.cos(cone_angles), (radius + offset) * np.sin(cone_angles)])])
    angles = np.linspace(0, 2 * np.pi * laps, steps_per_lap * laps)
    true_path = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])

    slam = SimpleSLAM(true_path[0], odometry_std=odometry_std, perception_std=perception_std)
    odometry_path, slam_path = [true_path[0].copy()], [true_path[0].copy()]
    for i in range(1, len(angles)):
        odometry = true_path[i] - true_path[i - 1] + rng.normal(0, odometry_std, 2)
        corner_a = true_path[i] + rotation(np.pi / 4 + angles[i]) @ np.array([0, view_range])
        corner_b = true_path[i] + rotation(np.pi / 4 + angles[i]) @ np.array([view_range, 0])
        visible = [cone for cone in cones if inside_triangle(cone, true_path[i], corner_a, corner_b)]
        observations = [cone - true_path[i] + rng.normal(0, perception_std, 2) for cone in visible]
        odometry_path.append(odometry_path[-1] + odometry)
        slam_path.append(slam.step(observations, odometry))
    return dict(cones=cones, true_path=true_path, odometry_path=np.array(odometry_path),
                slam_path=np.array(slam_path), slam_map=np.array(slam.map))


slam_run = run_slam()

fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw=dict(width_ratios=[1, 1.1]))
ax = axes[0]
ax.scatter(*slam_run["cones"].T, s=110, color="white", edgecolor=GREY, linewidth=1.2, label="true cones")
ax.scatter(*slam_run["slam_map"].T, s=35, color=VIOLET, label=f"SLAM map ({len(slam_run['slam_map'])} cones)")
ax.plot(*slam_run["true_path"].T, color=GREEN, linestyle="--", linewidth=2, label="true path")
ax.plot(*slam_run["odometry_path"].T, color=RED, linewidth=1.5, label="odometry only")
ax.plot(*slam_run["slam_path"].T, color=BLUE, linewidth=2, label="SLAM estimate")
ax.set_aspect("equal"); ax.set_xlabel("x position"); ax.set_ylabel("y position")
ax.set_title("Two laps: map and trajectories"); ax.legend(fontsize=10.5, loc="center")

errors = pd.DataFrame({"step": range(len(slam_run["true_path"])),
                       "odometry only": np.linalg.norm(slam_run["odometry_path"] - slam_run["true_path"], axis=1),
                       "SLAM": np.linalg.norm(slam_run["slam_path"] - slam_run["true_path"], axis=1)})
sns.lineplot(errors.melt("step", var_name="estimate", value_name="position error"), x="step", y="position error",
             hue="estimate", palette=[RED, BLUE], ax=axes[1])
axes[1].axvline(100, color=GREY, linestyle=":", linewidth=1.2)
axes[1].text(102, axes[1].get_ylim()[1] * 0.9, "second lap: loop closure", fontsize=11)
axes[1].set_title("Localisation error over time"); axes[1].legend(title="")
fig.tight_layout()
plt.show()

# %% [markdown]
# Odometry alone drifts like a random walk (error close to 1 after two laps). SLAM roughly halves the error because the
# pose is continuously re-anchored to cones that are already in the map. It does not stop the drift completely: the
# map itself was built from drifting poses, so re-observing it in the second lap only keeps the estimate consistent
# with that slightly wrong map, and a few re-observed cones fail the association test and are added twice (75 mapped
# vs. 60 true cones). Removing this residual drift needs a real loop closure, i.e. a global correction of all past poses
# and landmarks (graph SLAM / bundle adjustment).
#
# ### How noise affects SLAM

# %%
rows = []
for odometry_std in [0.02, 0.05, 0.1, 0.2]:
    for perception_std in [0.02, 0.05, 0.1, 0.2]:
        run_errors, map_sizes = [], []
        for seed in range(3):
            run = run_slam(odometry_std, perception_std, seed=seed)
            run_errors.append(np.linalg.norm(run["slam_path"] - run["true_path"], axis=1).mean())
            map_sizes.append(len(run["slam_map"]))
        rows.append(dict(odometry_std=odometry_std, perception_std=perception_std,
                         error=np.mean(run_errors), map_size=np.mean(map_sizes)))
noise_study = pd.DataFrame(rows)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(noise_study.pivot(index="odometry_std", columns="perception_std", values="error"), annot=True, fmt=".2f",
            cmap="seq_blue", linewidths=1, linecolor="white", ax=axes[0], cbar_kws=dict(label="mean position error"))
axes[0].set_title("Localisation error"); axes[0].invert_yaxis()
sns.heatmap(noise_study.pivot(index="odometry_std", columns="perception_std", values="map_size"), annot=True, fmt=".0f",
            cmap="seq_blue", linewidths=1, linecolor="white", ax=axes[1], cbar_kws=dict(label="number of mapped cones"))
axes[1].set_title("Map size (true number of cones: 60)"); axes[1].invert_yaxis()
fig.tight_layout()
plt.show()

# %% [markdown]
# With larger noise, data association fails more often (a cone ends up farther than the 0.5 threshold from its map
# entry) and duplicates are added to the map, which in turn corrupts the pose correction: the classic failure mode of
# nearest-neighbour association. Real systems use the landmark covariance (Mahalanobis gating) or a separate Kalman
# filter per landmark (EKF-SLAM) instead of a fixed distance threshold.
#
# ## 2. Denoising autoencoders

# %%
train_dataset = MNIST("data", train=True, download=True, transform=ToTensor())
test_dataset = MNIST("data", train=False, download=True, transform=ToTensor())
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_images = torch.stack([test_dataset[i][0] for i in range(2000)])
test_labels = test_dataset.targets[:2000].numpy()


class Encoder(nn.Sequential):
    def __init__(self, output_dim):
        super().__init__(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),     # 1x28x28 -> 16x14x14
                         nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),    # -> 32x7x7
                         nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, output_dim))


class Decoder(nn.Sequential):
    def __init__(self, latent_dim):
        super().__init__(nn.Linear(latent_dim, 128), nn.ReLU(), nn.Linear(128, 32 * 7 * 7), nn.ReLU(),
                         nn.Unflatten(1, (32, 7, 7)),
                         nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
                         nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid())


class DenoisingAutoencoder(nn.Module):
    def __init__(self, latent_dim=2):
        super().__init__()
        self.encoder, self.decoder = Encoder(latent_dim), Decoder(latent_dim)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def train_denoiser(latent_dim, epochs, noise_level=0.2):
    model = DenoisingAutoencoder(latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for epoch in range(1, epochs + 1):
        total = 0.0
        for images, _ in train_loader:
            images = images.to(device)
            noisy = images + noise_level * torch.randn_like(images)
            loss = F.mse_loss(model(noisy), images)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item() * len(images)
        history.append(dict(latent_dim=latent_dim, epoch=epoch, loss=total / len(train_dataset)))
    return model, pd.DataFrame(history)


start = time.time()
denoiser, denoiser_history = train_denoiser(latent_dim=2, epochs=10)
print(f"trained in {time.time() - start:.0f} s, final loss {denoiser_history.loss.iloc[-1]:.4f}")

# %%
fig, axes = plt.subplots(3, 8, figsize=(15, 6))
with torch.no_grad():
    originals = test_images[:8]
    noisy = originals + 0.2 * torch.randn_like(originals)
    denoised = denoiser(noisy.to(device)).cpu()
for col in range(8):
    for row, (images, name) in enumerate([(originals, "original"), (noisy, "noisy input"), (denoised, "denoised")]):
        axes[row, col].imshow(images[col, 0], cmap="gray", vmin=0, vmax=1)
        axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
        if col == 0:
            axes[row, col].set_ylabel(name, fontsize=13)
fig.suptitle("Denoising autoencoder with a 2-D bottleneck")
fig.tight_layout()
plt.show()

# %% [markdown]
# ### The latent space

# %%
def latent_scatter(points, labels, ax, title):
    sns.scatterplot(x=points[:, 0], y=points[:, 1], hue=labels.astype(str), hue_order=[str(d) for d in range(10)],
                    palette=sns.color_palette("tab10"), s=16, linewidth=0.2, ax=ax)
    for digit in range(10):
        center = np.median(points[labels == digit], axis=0)
        ax.text(*center, str(digit), fontsize=17, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.2", facecolor="white", edgecolor="black", alpha=0.85))
    ax.set_xlabel("latent dimension 1"); ax.set_ylabel("latent dimension 2"); ax.set_title(title)
    ax.legend(title="digit", fontsize=9.5, ncol=2, markerscale=1.5, loc="upper left", bbox_to_anchor=(1, 1))


with torch.no_grad():
    ae_latents = denoiser.encoder(test_images.to(device)).cpu().numpy()

fig, ax = plt.subplots(figsize=(9, 7))
latent_scatter(ae_latents, test_labels, ax, "Denoising autoencoder: 2-D latent space of 2000 test digits")
plt.show()

# %% [markdown]
# **Task 1.** The digits 1 and 7 form two long, separate arms; most other digits are packed into a crowded region at
# the top, where 4/9 and 3/5/8 overlap because they share strokes, while 0, 2 and 6 keep their own (adjacent) areas.
# The space is unbounded and very unevenly filled: one axis spans about 40 units, the other about 70.
#
# **Task 2: generating images.** Decode chosen latent points: the origin, a point inside a single-class region, a point in
# an empty region, and a random point far away.

# %%
cluster_center = np.median(ae_latents[test_labels == 0], axis=0)
empty_point = ae_latents.max(axis=0) + 0.5 * ae_latents.std(axis=0)
probe_points = {"origin": np.zeros(2), "centre of the '0' cluster": cluster_center,
                "empty region (outside the data)": empty_point, "random N(0, I)": np.random.randn(2),
                "far away": ae_latents.mean(axis=0) + 8 * ae_latents.std(axis=0) * np.array([1.0, -1.0])}

fig, axes = plt.subplots(1, len(probe_points), figsize=(15, 3.6))
with torch.no_grad():
    for ax, (name, point) in zip(axes, probe_points.items()):
        image = denoiser.decoder(torch.tensor(point, dtype=torch.float32).unsqueeze(0).to(device)).cpu()[0, 0]
        ax.imshow(image, cmap="gray"); ax.set_title(f"{name}\n({point[0]:.1f}, {point[1]:.1f})", fontsize=11); ax.axis("off")
fig.suptitle("Decoding hand-picked latent points (autoencoder)", y=1.06)
fig.tight_layout()
plt.show()

# %% [markdown]
# Inside a class region we get a clean digit of that class (the centre of the '0' cluster). The origin and the random
# $\mathcal N(0, I)$ point lie in the crowded region and decode to blurry blends (a 6, a 2). Outside the data the decoder
# simply extrapolates: the "empty region" gives a sharp but malformed 2 with blob artefacts, and the point far away a
# saturated 1, because it lies in the direction of the long '1' arm. The decoder is confidently wrong there, it has
# never seen such codes.
#
# **Task 3: latent dimension vs. reconstruction quality.**

# %%
dimension_rows = []
for latent_dim in [2, 4, 8, 16, 32]:
    model, _ = train_denoiser(latent_dim, epochs=3)
    with torch.no_grad():
        clean = test_images.to(device)
        reconstruction = model(clean + 0.2 * torch.randn_like(clean))
        dimension_rows.append(dict(latent_dim=latent_dim, test_mse=F.mse_loss(reconstruction, clean).item()))
dimension_study = pd.DataFrame(dimension_rows)

fig, ax = plt.subplots(figsize=(8, 4.5))
sns.barplot(dimension_study, x="latent_dim", y="test_mse", color=BLUE, ax=ax)
ax.bar_label(ax.containers[0], fmt="%.4f", padding=3)
ax.set_xlabel("latent dimension"); ax.set_ylabel("test reconstruction MSE")
ax.set_title("Bigger bottleneck, better reconstruction (3 epochs each)")
plt.show()

# %% [markdown]
# The reconstruction error falls from 0.046 (2 dimensions) to 0.016 (16) and only to 0.013 with 32: the gains shrink
# quickly, so around 16 dimensions is a good trade-off between compactness and quality.
#
# ## 3. Variational autoencoders
#
# The encoder outputs a mean $\mu$ and log-variance $\log\sigma^2$; we sample $z = \mu + \sigma\,\varepsilon$ with
# $\varepsilon\sim\mathcal N(0, I)$ (reparameterisation trick) and minimise
# $\text{BCE}(x, \hat x) + \beta\, \text{KL}\big(\mathcal N(\mu, \sigma^2)\,\|\,\mathcal N(0, I)\big)$,
# with $\text{KL} = -\tfrac12\sum (1 + \log\sigma^2 - \mu^2 - \sigma^2)$.

# %%
class VAE(nn.Module):
    def __init__(self, latent_dim=2):
        super().__init__()
        self.encoder, self.decoder = Encoder(2 * latent_dim), Decoder(latent_dim)

    def encode(self, x):
        mu, log_var = self.encoder(x).chunk(2, dim=1)
        return mu, log_var

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)        # reparameterisation trick
        return self.decoder(z), mu, log_var


def vae_loss(x, x_hat, mu, log_var, beta=1.0):
    reconstruction = F.binary_cross_entropy(x_hat, x, reduction="sum")
    kl_divergence = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return reconstruction + beta * kl_divergence, reconstruction, kl_divergence


def train_vae(beta=1.0, epochs=10, latent_dim=2):
    model = VAE(latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for epoch in range(1, epochs + 1):
        totals = np.zeros(3)
        for images, _ in train_loader:
            images = images.to(device)
            x_hat, mu, log_var = model(images)
            loss, reconstruction, kl = vae_loss(images, x_hat, mu, log_var, beta)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            totals += [loss.item(), reconstruction.item(), kl.item()]
        totals /= len(train_dataset)
        history.append(dict(beta=beta, epoch=epoch, total=totals[0], reconstruction=totals[1], KL=totals[2]))
    return model, pd.DataFrame(history)


vae, vae_history = train_vae(beta=1.0, epochs=10)
vae_no_kl, no_kl_history = train_vae(beta=0.0, epochs=10)

fig, ax = plt.subplots(figsize=(9, 4.5))
curves = pd.concat([vae_history, no_kl_history]).melt(["beta", "epoch"], ["reconstruction", "KL"], var_name="term", value_name="per image")
curves["model"] = np.where(curves.beta == 1, "VAE", "VAE without KL") + " - " + curves.term
sns.lineplot(curves, x="epoch", y="per image", hue="model", marker="o", ax=ax)
ax.set_title("Loss terms per image"); ax.legend(title="", fontsize=10.5)
plt.show()

# %%
with torch.no_grad():
    vae_latents = vae.encode(test_images.to(device))[0].cpu().numpy()
    no_kl_latents = vae_no_kl.encode(test_images.to(device))[0].cpu().numpy()

fig, axes = plt.subplots(1, 3, figsize=(22, 6.5))
latent_scatter(ae_latents, test_labels, axes[0], "Denoising autoencoder")
latent_scatter(vae_latents, test_labels, axes[1], "VAE (with KL)")
latent_scatter(no_kl_latents, test_labels, axes[2], "VAE without the KL term")
for ax in axes[:2]:
    ax.get_legend().remove()
fig.tight_layout()
plt.show()

show_table(pd.DataFrame([
    dict(model="denoising AE", mean_z1=ae_latents[:, 0].mean(), mean_z2=ae_latents[:, 1].mean(),
         std_z1=ae_latents[:, 0].std(), std_z2=ae_latents[:, 1].std()),
    dict(model="VAE", mean_z1=vae_latents[:, 0].mean(), mean_z2=vae_latents[:, 1].mean(),
         std_z1=vae_latents[:, 0].std(), std_z2=vae_latents[:, 1].std()),
    dict(model="VAE without KL", mean_z1=no_kl_latents[:, 0].mean(), mean_z2=no_kl_latents[:, 1].mean(),
         std_z1=no_kl_latents[:, 0].std(), std_z2=no_kl_latents[:, 1].std()),
]), caption="Latent statistics: the KL term pulls the codes towards N(0, I)", index=False)

# %% [markdown]
# ### Generation: decoding a grid of latent points and random samples

# %%
def decode_grid(decoder, extent=2.0, n=15):
    canvas = np.zeros((28 * n, 28 * n))
    values = np.linspace(-extent, extent, n)
    with torch.no_grad():
        for i, y in enumerate(values[::-1]):
            for j, x in enumerate(values):
                z = torch.tensor([[x, y]], dtype=torch.float32).to(device)
                canvas[i * 28:(i + 1) * 28, j * 28:(j + 1) * 28] = decoder(z).cpu()[0, 0]
    return canvas


fig, axes = plt.subplots(1, 3, figsize=(18, 6.4))
for ax, (name, decoder) in zip(axes, [("Denoising autoencoder", denoiser.decoder), ("VAE", vae.decoder),
                                      ("VAE without KL", vae_no_kl.decoder)]):
    ax.imshow(decode_grid(decoder), cmap="gray")
    ax.set_title(f"{name}: grid over [-2, 2]$^2$"); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
plt.show()

fig, axes = plt.subplots(3, 10, figsize=(15, 5))
samples = torch.randn(10, 2).to(device)
with torch.no_grad():
    for row, (name, decoder) in enumerate([("AE", denoiser.decoder), ("VAE", vae.decoder), ("no KL", vae_no_kl.decoder)]):
        images = decoder(samples).cpu()
        for col in range(10):
            axes[row, col].imshow(images[col, 0], cmap="gray"); axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
        axes[row, 0].set_ylabel(name, fontsize=13)
fig.suptitle(r"The same 10 samples $z \sim \mathcal{N}(0, I)$ decoded by each model")
fig.tight_layout()
plt.show()

# %% [markdown]
# **Answers**
# 1. **Structure.** The autoencoder's codes are spread over an arbitrary range (standard deviations 6 and 16) with long
#    arms and empty gaps. The VAE packs all codes into a compact blob around the origin (mean about 0, standard
#    deviation about 1, as the prior demands), and the classes tile it without holes.
# 2. **Generation.** The $[-2, 2]^2$ grid shows it clearly: decoded by the VAE it contains every digit from 0 to 9 with
#    smooth transitions; for the autoencoder the same square covers only a small corner of its latent space (0, 6, 2,
#    3, 5, 8). Random samples $z\sim\mathcal N(0, I)$ decoded by the VAE are clean and varied digits (8, 0, 3, 9, 6,
#    7); the autoencoder's samples are blurrier and repeat a few classes: the VAE is the better generator.
# 3. **Without the KL term** the model behaves like a plain (noisy) autoencoder: the codes spread far beyond the unit
#    circle (KL about 87 instead of 5 per image) and the random samples are smudged 6s and 0s. Interestingly, the
#    reconstruction loss is practically the same with and without KL (about 145 per image): here the regularisation
#    costs almost nothing in reconstruction quality and buys a smooth, well-covered latent space.
# 4. As for the autoencoder, a larger latent dimension improves reconstruction (lower BCE), but with more dimensions it
#    becomes harder to fill the prior evenly; around 8-16 dimensions is a good compromise for MNIST.
