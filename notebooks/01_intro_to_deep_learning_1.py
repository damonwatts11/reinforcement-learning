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
# # Introduction to Deep Learning I: Tensors, Autograd and First Networks
#
# *Machine Learning for Robotics (TU Dresden, LASR Lab), Exercise 1*
#
# Contents
# 1. PyTorch tensors and broadcasting
# 2. Autograd
# 3. Linear regression by hand and with `nn.Module`
# 4. Feed-forward networks: over-/underfitting, train/validation/test split, checkpointing
# 5. Classification on MNIST

# %%
import os
import time

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from viz_style import set_style, show_table, PALETTE, BLUE, ORANGE, AQUA, GREEN, GREY

set_style()
torch.manual_seed(0)
np.random.seed(0)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("running on:", device)

# %% [markdown]
# ## 1. Tensors
#
# A tensor is a multi-dimensional array of one data type. Operations are element-wise; tensors of different
# shapes are **broadcast** (repeated along a dimension), which is convenient but can silently do something
# different from what we meant.

# %%
x = torch.tensor([1.0, 2.0])
y = torch.tensor([3.0, 2.0])
A = torch.tensor([[3.0, 4.0],
                  [0.0, 1.0]])

operations = {
    "x + y": x + y,
    "x * y": x * y,
    "A + x (broadcast: x added to every row)": A + x,
    "A * x (broadcast: every row times x)": A * x,
    "A @ x (matrix-vector product)": A @ x,
    "x @ y (dot product)": x @ y,
}
show_table(pd.DataFrame({"operation": list(operations), "result": [str(v.tolist()) for v in operations.values()]}),
           index=False)

# %% [markdown]
# **Task: the GPU cell.** Tensors on different devices cannot be combined. The fix is to move both tensors to the
# same device with `.to(device)` (and only use `'cuda'` if a GPU exists).

# %%
y_on_device = torch.tensor([3.0, 4.0], device=device)
print("x + y on", device, "->", x.to(device) + y_on_device)

# %% [markdown]
# **Task: a 2-D linear function without loops.** Stack all inputs as rows of a matrix $X$ and compute
# $y = X a + b$ in one matrix product.

# %%
grid_points = torch.tensor([[i, j] for i in range(20) for j in range(20)], dtype=torch.float32) / 20
weights = torch.tensor([1.0, 2.0])
bias = torch.tensor(1.0)
plane = grid_points @ weights + bias            # one line, no loop

fig = plt.figure(figsize=(7, 5.5))
ax = fig.add_subplot(projection="3d")
points = ax.scatter(grid_points[:, 0], grid_points[:, 1], plane, c=plane, cmap="seq_blue", s=18,
                    edgecolor="black", linewidth=0.2)
fig.colorbar(points, shrink=0.7, label="y")
ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$"); ax.set_zlabel("y")
ax.set_title(r"$y = x_1 + 2x_2 + 1$ computed in one matrix product")
plt.show()

# %% [markdown]
# ## 2. Autograd
#
# PyTorch records every operation on tensors with `requires_grad=True` and computes gradients with `.backward()`.

# %%
w = torch.tensor([3.0], requires_grad=True)     # task 1: also track gradients w.r.t. w
b = torch.tensor([2.0])
x_scalar = torch.tensor([1.0], requires_grad=True)

y_scalar = w * x_scalar + b
y_scalar.backward()
print(f"y = {y_scalar.item()},  dy/dx = {x_scalar.grad.item()} (= w),  dy/dw = {w.grad.item()} (= x)")

# %% [markdown]
# **Task: derivative of $\sin(x)$ with autograd.** Since `sin` is applied element-wise, the gradient of
# `sin(x).sum()` is exactly the vector of derivatives, so we do not even need a loop.

# %%
angles = torch.linspace(0, 2 * torch.pi, 200, requires_grad=True)
torch.sin(angles).sum().backward()

derivative = pd.DataFrame({"x": angles.detach(), "sin(x)": torch.sin(angles).detach(),
                           "autograd d/dx sin(x)": angles.grad, "cos(x) (analytic)": torch.cos(angles).detach()})

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(derivative["x"], derivative["sin(x)"], color=GREY, linewidth=2, label=r"$\sin(x)$")
ax.plot(derivative["x"], derivative["cos(x) (analytic)"], color=BLUE, linewidth=5, alpha=0.35, label=r"$\cos(x)$ (analytic)")
ax.plot(derivative["x"], derivative["autograd d/dx sin(x)"], color=ORANGE, linestyle="--", label="autograd gradient")
ax.set_xlabel("x"); ax.set_ylabel("value")
ax.set_title("Autograd recovers the derivative of sin(x)")
ax.legend()
plt.show()

# %% [markdown]
# ## 3. Linear regression with gradient descent
#
# Data: $y = 2x - 0.5 + \varepsilon$. We learn $w$ and $b$ by minimising the mean squared error.

# %%
x_data = torch.rand((100, 1))
y_data = 2 * x_data - 0.5 + 0.1 * torch.randn_like(x_data)


def fit_line(x_data, y_data, learning_rate, epochs=101, loss_name="mse"):
    """Plain gradient descent on w, b. Returns the history of w, b and loss."""
    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(1.0, requires_grad=True)
    history = []
    for epoch in range(epochs):
        prediction = w * x_data + b
        error = y_data - prediction
        loss = error.square().mean() if loss_name == "mse" else error.abs().mean()
        loss.backward()
        history.append(dict(epoch=epoch, w=w.item(), b=b.item(), loss=loss.item()))
        with torch.no_grad():
            w -= learning_rate * w.grad
            b -= learning_rate * b.grad
            w.grad.zero_(); b.grad.zero_()
    return pd.DataFrame(history)


def plot_regression(x_data, y_data, history, title, every=20):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].scatter(x_data, y_data, s=22, color=GREY, label="data")
    line_x = torch.linspace(x_data.min(), x_data.max(), 10)
    shown = history.iloc[::every]
    colors = sns.color_palette("seq_blue", len(shown) + 1)[1:]
    for color, (_, row) in zip(colors, shown.iterrows()):
        axes[0].plot(line_x, row.w * line_x + row.b, color=color, label=f"epoch {int(row.epoch)}")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("y"); axes[0].legend(fontsize=10)
    axes[0].set_title("fitted line over training")

    points = axes[1].scatter(history.w, history.b, c=history.epoch, cmap="seq_blue", s=18, linewidth=0.3)
    fig.colorbar(points, ax=axes[1], label="epoch")
    axes[1].set_xlabel("w"); axes[1].set_ylabel("b"); axes[1].set_title("path in parameter space")

    axes[2].plot(history.epoch, history.loss, color=ORANGE)
    axes[2].set_xlabel("epoch"); axes[2].set_ylabel("loss"); axes[2].set_title("training loss")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


plot_regression(x_data, y_data, fit_line(x_data, y_data, learning_rate=0.4), "Linear regression, learning rate 0.4")

# %% [markdown]
# **Task: learning rate and loss function.** Below we compare several learning rates (MSE) and the absolute
# error as loss.

# %%
runs = []
for lr in [0.01, 0.1, 0.4, 0.9, 1.05]:
    run = fit_line(x_data, y_data, lr, epochs=60)
    run["setting"] = f"MSE, lr = {lr}"
    runs.append(run)
run = fit_line(x_data, y_data, 0.4, epochs=60, loss_name="mae")
run["setting"] = "absolute error, lr = 0.4"
runs.append(run)
runs = pd.concat(runs)

fig, ax = plt.subplots(figsize=(10, 5))
sns.lineplot(runs, x="epoch", y="loss", hue="setting", ax=ax, palette=PALETTE[:6])
ax.set_yscale("log")
ax.set_ylim(top=1e3)
ax.set_title("Effect of the learning rate (log scale)")
ax.legend(title="", fontsize=10.5)
plt.show()

final = runs.groupby("setting", sort=False).tail(1)[["setting", "w", "b", "loss"]].copy()
diverged = final.loss > 1e3
final[["w", "b", "loss"]] = final[["w", "b", "loss"]].round(3).astype(object)
final.loc[diverged, ["w", "b", "loss"]] = "diverged"
show_table(final, caption="Parameters after 60 epochs (true values: w = 2, b = -0.5)", index=False)

# %% [markdown]
# * Small learning rates converge slowly (0.01 has barely moved the weights); 0.4 converges within a few dozen steps.
# * Above roughly $2/\lambda_{max}$ of the Hessian (here somewhere between 0.4 and 0.9) the steps overshoot and the loss **diverges**: yes,
#   the learning rate can be too high.
# * The absolute error gives constant-size gradients ($\pm 1$), so the parameters approach the optimum more slowly
#   and keep oscillating around it; it is more robust to outliers but less smooth to optimise.
#
# ## 3b. The same model with `nn.Module` on non-linear data
#
# **Task:** with $y = \sin(x) + \varepsilon$ on $[0, 2\pi]$ a linear model can only fit a straight line. Stacking more
# `nn.Linear` layers does **not** help: a composition of linear maps is still linear, so the loss stays the same.

# %%
x_sin = torch.rand((200, 1)) * 2 * torch.pi
y_sin = torch.sin(x_sin) + 0.2 * torch.randn_like(x_sin)


def train_regressor(model, x, y, lr=0.05, epochs=300):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        loss = F.mse_loss(model(x), y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        losses.append(loss.item())
    return losses


models = {
    "1 linear layer": nn.Linear(1, 1),
    "3 linear layers (no activation)": nn.Sequential(nn.Linear(1, 16), nn.Linear(16, 16), nn.Linear(16, 1)),
    "3 layers + ReLU": nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1)),
}
loss_curves = []
for name, model in models.items():
    for epoch, loss in enumerate(train_regressor(model, x_sin, y_sin, lr=0.01, epochs=1500)):
        loss_curves.append(dict(model=name, epoch=epoch, loss=loss))
loss_curves = pd.DataFrame(loss_curves)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].scatter(x_sin, y_sin, s=16, color=GREY, label="data")
x_plot = torch.linspace(0, 2 * torch.pi, 200).unsqueeze(1)
for color, (name, model) in zip(PALETTE, models.items()):
    axes[0].plot(x_plot, model(x_plot).detach(), color=color, linewidth=2.5, label=name)
axes[0].set_xlabel("x"); axes[0].set_ylabel("y"); axes[0].legend(fontsize=10.5)
axes[0].set_title(r"Fitting $\sin(x)$ + noise")
sns.lineplot(loss_curves, x="epoch", y="loss", hue="model", ax=axes[1])
axes[1].set_title("Training loss"); axes[1].legend(title="", fontsize=10.5)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Feed-forward networks: overfitting, validation and checkpoints

# %%
x_data = torch.rand((100, 1)) * 2 * torch.pi
y_data = torch.sin(x_data) + 0.2 * torch.randn_like(x_data)

shuffled = torch.randperm(len(x_data))
train_idx, val_idx, test_idx = shuffled[:50], shuffled[50:80], shuffled[80:]
x_train, y_train = x_data[train_idx], y_data[train_idx]
x_val, y_val = x_data[val_idx], y_data[val_idx]
x_test, y_test = x_data[test_idx], y_data[test_idx]


class FeedForwardNN(nn.Module):
    def __init__(self, hidden_dim=100):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(),
                                    nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                    nn.Linear(hidden_dim, 1))

    def forward(self, x):
        return self.layers(x)


checkpoint_dir = "checkpoints/e01_simple_nn"
os.makedirs(checkpoint_dir, exist_ok=True)

model = FeedForwardNN(1000)
optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
epochs = 8000
train_losses, val_losses = [], []
best_val_loss, best_epoch = np.inf, 0

start = time.time()
for epoch in range(epochs):
    loss = F.mse_loss(model(x_train), y_train)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    train_losses.append(loss.item())
    with torch.no_grad():
        val_losses.append(F.mse_loss(model(x_val), y_val).item())
    if val_losses[-1] < best_val_loss:                  # checkpoint the best model on the validation set
        best_val_loss, best_epoch = val_losses[-1], epoch
        torch.save(model.state_dict(), f"{checkpoint_dir}/best_model.pt")
torch.save(model.state_dict(), f"{checkpoint_dir}/final_model.pt")
print(f"training took {time.time() - start:.1f} s, best validation loss at epoch {best_epoch}")

best_model = FeedForwardNN(1000)
_ = best_model.load_state_dict(torch.load(f"{checkpoint_dir}/best_model.pt"))

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
curves = pd.DataFrame({"epoch": range(epochs), "training": train_losses, "validation": val_losses}).melt(
    "epoch", var_name="set", value_name="MSE")
sns.lineplot(curves, x="epoch", y="MSE", hue="set", ax=axes[0])
axes[0].axvline(best_epoch, color="black", linestyle="--", linewidth=1)
axes[0].annotate("best checkpoint", (best_epoch, 0.42), xytext=(-8, 0), textcoords="offset points", ha="right")
axes[0].set_ylim(0, 0.5); axes[0].set_title("Training loss keeps falling, validation loss rises"); axes[0].legend(title="")

axes[1].scatter(x_train, y_train, s=30, color=BLUE, label="train")
axes[1].scatter(x_val, y_val, s=30, color=ORANGE, label="validation")
axes[1].scatter(x_test, y_test, s=30, color=AQUA, label="test")
with torch.no_grad():
    axes[1].plot(x_plot, model(x_plot), color="black", linewidth=2, label="final model (overfit)")
    axes[1].plot(x_plot, best_model(x_plot), color=GREEN, linewidth=2.5, linestyle="--", label="best validation model")
axes[1].set_xlabel("x"); axes[1].set_ylabel("y"); axes[1].legend(fontsize=10.5)
axes[1].set_title("Fits of the final and the best model")
fig.tight_layout()
plt.show()

with torch.no_grad():
    test_scores = pd.DataFrame([
        dict(model="final model", train=F.mse_loss(model(x_train), y_train).item(),
             validation=F.mse_loss(model(x_val), y_val).item(), test=F.mse_loss(model(x_test), y_test).item()),
        dict(model="best validation model", train=F.mse_loss(best_model(x_train), y_train).item(),
             validation=F.mse_loss(best_model(x_val), y_val).item(), test=F.mse_loss(best_model(x_test), y_test).item()),
    ])
show_table(test_scores, caption="Mean squared error per split", index=False)

# %% [markdown]
# **Answers**
# 1. The **training set** is used to fit the weights, the **validation set** to choose hyper-parameters / the
#    checkpoint, the **test set** only once at the end to estimate performance on unseen data. Typically
#    train < validation <= test, because we optimise directly on the first and indirectly (by selection) on the second.
# 2. A 1000-unit network has far more parameters than the 50 training points, so it starts fitting the noise
#    (overfitting): the training loss falls while the validation loss rises. Bigger networks, fewer training points or
#    longer training make the effect stronger.
# 3. A single random split of only 100 points gives noisy estimates; with so little data **k-fold
#    cross-validation** (and a stratified / shuffled split) is the better choice.
# 4. On a GPU this tiny full-batch problem is barely faster: the overhead of launching kernels dominates.
#    GPUs pay off for large matrices and big batches.
# 5. The green dashed line marks the checkpoint with the lowest validation loss. Here it is *not* better on the test
#    set (test loss 0.113 vs. 0.101 for the final model): with only 30 validation and 20 test points both losses
#    are noisy, and picking the validation minimum partly fits that noise. Checkpointing by validation loss is still the
#    right procedure, but its benefit is only reliable with a reasonably large validation set.
#
# ## 5. Classification: MNIST

# %%
transform = torchvision.transforms.ToTensor()
train_dataset = torchvision.datasets.MNIST(root="data", train=True, transform=transform, download=True)
test_dataset = torchvision.datasets.MNIST(root="data", train=False, transform=transform, download=True)
print(f"train samples: {len(train_dataset)}, test samples: {len(test_dataset)}")

fig, axes = plt.subplots(2, 8, figsize=(14, 4))
for i, ax in enumerate(axes.flat):
    image, label = train_dataset[i]
    ax.imshow(image.squeeze(), cmap="Greys")
    ax.set_title(str(label))
    ax.axis("off")
fig.suptitle("A few MNIST training images")
plt.show()

batch_size = 256
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1024)


# %%
class FeedForwardClassifier(nn.Module):
    def __init__(self, hidden=1024, depth=2, activation=nn.Mish):
        super().__init__()
        layers, width_in = [nn.Flatten()], 28 * 28
        for _ in range(depth):
            layers += [nn.Linear(width_in, hidden), activation()]
            width_in = hidden
        layers.append(nn.Linear(width_in, 10))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


def accuracy_on(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            correct += (model(images.to(device)).argmax(1) == labels.to(device)).sum().item()
    model.train()
    return 100 * correct / len(loader.dataset)


def train_classifier(model, epochs=5, lr=3e-4, name="model"):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rows = []
    for epoch in range(1, epochs + 1):
        start, correct = time.time(), 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            correct += (logits.argmax(1) == labels).sum().item()
        rows.append(dict(model=name, epoch=epoch, train=100 * correct / len(train_dataset),
                         test=accuracy_on(model, test_loader), seconds=time.time() - start))
    return pd.DataFrame(rows)


# %% [markdown]
# **Task: reach 99 % training accuracy and compare activations.** We train the same 2-hidden-layer network with
# different activation functions (5 epochs each on CPU).

# %%
mnist_runs = []
for activation in [nn.ReLU, nn.Tanh, nn.Mish]:
    torch.manual_seed(0)
    classifier = FeedForwardClassifier(activation=activation)
    mnist_runs.append(train_classifier(classifier, epochs=5, name=activation.__name__))
mnist_runs = pd.concat(mnist_runs)

accuracy_long = mnist_runs.melt(["model", "epoch"], ["train", "test"], var_name="split", value_name="accuracy [%]")
fig, ax = plt.subplots(figsize=(10, 5))
sns.lineplot(accuracy_long, x="epoch", y="accuracy [%]", hue="model", style="split", markers=True, markersize=8, ax=ax)
ax.set_xticks(range(1, 6))
ax.set_title("MNIST: training and test accuracy per activation")
ax.legend(fontsize=10.5, ncol=2)
plt.show()

show_table(mnist_runs.groupby("model").tail(1).drop(columns="seconds"), caption="After 5 epochs", index=False)

# %%
fig, axes = plt.subplots(2, 6, figsize=(15, 5.5))
for i, ax in enumerate(axes.flat):
    image, true_label = test_dataset[i]
    with torch.no_grad():
        predicted = classifier(image.unsqueeze(0).to(device)).argmax().item()
    ax.imshow(image.squeeze(), cmap="Greys")
    ax.set_title(f"true {true_label} / pred {predicted}", color="black" if predicted == true_label else "#c0392b",
                 fontsize=12)
    ax.axis("off")
fig.suptitle("Predictions of the Mish network on test images")
plt.show()

# %% [markdown]
# **Answers**
# 1. After 5 epochs the ReLU network reaches 98.3 % training accuracy (99 % needs a few more epochs). ReLU and Mish
#    train faster than Tanh, whose units saturate (98.3 % and 97.3 % vs. 96.4 %); the test accuracy is close to the
#    training accuracy (97.9 % for ReLU), so the network does not overfit yet.
# 2. A GPU is not always faster: for small models / small batches data transfer and kernel launches dominate.
# 3. On **CIFAR-10** the same feed-forward network only reaches roughly 50 %: colour images of objects with
#    varying position and background need translation-invariant features, which convolutional networks provide
#    (see exercise 2).
