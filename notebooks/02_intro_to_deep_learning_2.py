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
# # Introduction to Deep Learning II: Hyperparameter Optimisation, CNNs and LSTMs
#
# *Machine Learning for Robotics (TU Dresden, LASR Lab), Exercise 2*
#
# 1. Bayesian optimisation with **Optuna**, first on a toy function, then to tune a network on CIFAR-10
# 2. **Convolutional networks** on CIFAR-10 (small CNN and a residual network), parameter counts, feature maps
# 3. An **LSTM** for time-series forecasting (Apple stock price)
#
# Everything runs on a CPU, so the budgets (epochs, trials) are smaller than in the original exercise.

# %%
import os
import time
import warnings

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import optuna
import torch
import torch.nn.functional as F
import torchvision
import yfinance
from torch import nn
from torchvision import transforms

from viz_style import set_style, show_table, label_bars, PALETTE, BLUE, ORANGE, AQUA, GREY

set_style()
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.manual_seed(0)
torch.set_num_threads(os.cpu_count())
device = "cuda" if torch.cuda.is_available() else "cpu"

# %% [markdown]
# ## 1. Bayesian optimisation of a toy function
#
# $f(x_1, x_2) = (x_1 + 2x_2 - 7)^2 + (2x_1 + x_2 - 5)^2$ has its minimum at $(1, 3)$.

# %%
def quadratic_function(x1, x2):
    return (x1 + 2 * x2 - 7) ** 2 + (2 * x1 + x2 - 5) ** 2


def objective(trial):
    x1 = trial.suggest_float("x1", -10, 10)
    x2 = trial.suggest_float("x2", -10, 10)
    return quadratic_function(x1, x2)


study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=100)
print("best parameters:", {k: round(v, 3) for k, v in study.best_params.items()}, "| best value:",
      round(study.best_value, 4))

# %%
trials = study.trials_dataframe()[["number", "params_x1", "params_x2", "value"]]
grid_x1, grid_x2 = np.meshgrid(np.linspace(-10, 10, 300), np.linspace(-10, 10, 300))

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
filled = axes[0].contourf(grid_x1, grid_x2, np.log10(quadratic_function(grid_x1, grid_x2) + 1e-2), levels=25,
                          cmap="seq_blue")
fig.colorbar(filled, ax=axes[0], label=r"$\log_{10} f$")
points = axes[0].scatter(trials.params_x1, trials.params_x2, c=trials.number, cmap="Oranges", s=45, linewidth=0.6)
fig.colorbar(points, ax=axes[0], label="trial number")
axes[0].scatter([1], [3], marker="*", s=400, color="white", edgecolor="black", linewidth=1.2, label="true minimum")
axes[0].set_xlabel(r"$x_1$"); axes[0].set_ylabel(r"$x_2$"); axes[0].legend(loc="lower left")
axes[0].set_title("Where Optuna samples: later trials concentrate near the valley")

trials["best so far"] = trials.value.cummin()
axes[1].scatter(trials.number, trials.value, s=30, color=GREY, label="trial value")
axes[1].plot(trials.number, trials["best so far"], color=ORANGE, linewidth=2.5, label="best so far")
axes[1].set_yscale("log"); axes[1].set_xlabel("trial"); axes[1].set_ylabel(r"$f(x_1, x_2)$ (log)")
axes[1].set_title("Convergence"); axes[1].legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# **Contour plot.** The background is the true function, the dots are the evaluated parameters. The TPE sampler first
# explores broadly, then models where good values are likely and samples densely along the narrow valley
# $x_1 + 2x_2 \approx 7,\ 2x_1 + x_2 \approx 5$ around the minimum $(1, 3)$.
#
# ## 2. Tuning a network on CIFAR-10 with Optuna
#
# Each Optuna trial trains and evaluates a full network. To keep it feasible on a CPU we tune on a 10 000-image
# subset of the training set, evaluate on a 5 000-image validation split and prune bad trials early.

# %%
normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
cifar_train = torchvision.datasets.CIFAR10("data", train=True, download=True,
                                           transform=transforms.Compose([transforms.ToTensor(), normalize]))
cifar_test = torchvision.datasets.CIFAR10("data", train=False, download=True,
                                          transform=transforms.Compose([transforms.ToTensor(), normalize]))
class_names = cifar_train.classes

generator = torch.Generator().manual_seed(0)
tuning_train, tuning_val, _ = torch.utils.data.random_split(cifar_train, [10_000, 5_000, 35_000], generator=generator)


def make_loader(dataset, batch_size, shuffle=True):
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def train_one_epoch(model, optimizer, loader, scheduler=None):
    model.train()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        loss = F.cross_entropy(model(images), labels)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if scheduler is not None:
            scheduler.step()


def evaluate(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            correct += (model(images.to(device)).argmax(1) == labels.to(device)).sum().item()
    return correct / len(loader.dataset)


class FeedForwardCifar(nn.Module):
    def __init__(self, hidden_size=100):
        super().__init__()
        self.layers = nn.Sequential(nn.Flatten(), nn.Linear(32 * 32 * 3, hidden_size), nn.Mish(),
                                    nn.Linear(hidden_size, 10))

    def forward(self, x):
        return self.layers(x)


def cifar_objective(trial):
    config = dict(hidden_size=trial.suggest_int("hidden_size", 10, 1000, log=True),
                  lr=trial.suggest_float("lr", 1e-5, 1e-1, log=True),
                  weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                  batch_size=trial.suggest_int("batch_size", 64, 512, log=True),
                  epochs=trial.suggest_int("epochs", 1, 4))
    train_loader = make_loader(tuning_train, config["batch_size"])
    val_loader = make_loader(tuning_val, 1000, shuffle=False)
    model = FeedForwardCifar(config["hidden_size"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    for epoch in range(config["epochs"]):
        train_one_epoch(model, optimizer, train_loader)
        accuracy = evaluate(model, val_loader)
        trial.report(accuracy, epoch)
        if trial.should_prune():                          # stop clearly bad trials early
            raise optuna.TrialPruned()
    return accuracy


start = time.time()
cifar_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1),
                                  pruner=optuna.pruners.MedianPruner(n_startup_trials=5))
cifar_study.optimize(cifar_objective, n_trials=30)
print(f"{len(cifar_study.trials)} trials in {time.time() - start:.0f} s")
show_table(pd.DataFrame([cifar_study.best_params | {"validation accuracy": cifar_study.best_value}]),
           caption="Best feed-forward configuration", index=False)

# %%
tuning_trials = cifar_study.trials_dataframe()
tuning_trials["state"] = tuning_trials["state"].str.lower()
importances = optuna.importance.get_param_importances(cifar_study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=0))
importance_table = pd.DataFrame({"hyperparameter": list(importances), "importance": list(importances.values())})

fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
sns.barplot(importance_table, y="hyperparameter", x="importance", color=BLUE, ax=axes[0])
axes[0].bar_label(axes[0].containers[0], fmt="%.2f", padding=3)
axes[0].set_title("Hyperparameter importance (fANOVA)"); axes[0].set_ylabel("")

complete = tuning_trials[tuning_trials.state == "complete"]
sns.scatterplot(tuning_trials, x="params_lr", y="params_batch_size", hue="state", size="value", sizes=(30, 300),
                palette={"complete": BLUE, "pruned": GREY}, ax=axes[1])
axes[1].set_xscale("log")
axes[1].set_xlabel("learning rate (log)"); axes[1].set_ylabel("batch size")
axes[1].set_title("Trials: marker size = validation accuracy")
axes[1].legend(fontsize=10, loc="upper left", bbox_to_anchor=(1, 1))
fig.tight_layout()
plt.show()

# %% [markdown]
# **Answers**
# 1. The **learning rate** and the **hidden size** are the most important hyperparameters (fANOVA importance about one
#    third each): too small a learning rate and the network barely learns in a few epochs, above about $10^{-2}$ Adam
#    becomes unstable, and wider layers help a feed-forward net on raw pixels. Batch size and the number of epochs
#    matter least in this range.
# 2. **Pruned** trials were stopped early by the median pruner because their intermediate validation accuracy was
#    below the median of previous trials at the same epoch; this saves compute for promising configurations.
# 3. Fewer epochs per trial means more trials in the same budget, and early stopping also acts as regularisation.
# 4. Hyperparameter search multiplies the cost of training by the number of trials. For very large models (LLMs) a
#    single training run can cost millions, so people tune on small proxy models and extrapolate with scaling laws.
#
# ## 3. Convolutional neural networks on CIFAR-10
#
# ### 3a. A small CNN

# %%
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5)           # 32x32x3 -> 28x28x32
        self.conv2 = nn.Conv2d(32, 10, kernel_size=5)          # 14x14x32 -> 10x10x10
        self.fc1 = nn.Linear(5 * 5 * 10, 100)
        self.fc2 = nn.Linear(100, 10)

    def forward(self, x):
        x = F.mish(F.max_pool2d(self.conv1(x), 2))             # -> 14x14x32
        x = F.mish(F.max_pool2d(self.conv2(x), 2))             # -> 5x5x10
        x = F.mish(self.fc1(x.flatten(1)))
        return self.fc2(x)


train_loader = make_loader(cifar_train, 256)
test_loader = make_loader(cifar_test, 1000, shuffle=False)

cnn_model = SmallCNN().to(device)
optimizer = torch.optim.Adam(cnn_model.parameters(), lr=1e-3)
cnn_history = []
for epoch in range(1, 9):
    start = time.time()
    train_one_epoch(cnn_model, optimizer, train_loader)
    cnn_history.append(dict(model="small CNN", epoch=epoch, test_accuracy=100 * evaluate(cnn_model, test_loader),
                            seconds=time.time() - start))
show_table(pd.DataFrame(cnn_history), caption="Small CNN", index=False)

# %% [markdown]
# ### 3b. A residual network with augmentation and a one-cycle learning-rate schedule
#
# Following the "tricks of the trade": batch normalisation, residual connections, data augmentation (random crops and
# flips) and a learning-rate schedule. Channel widths are halved compared to the classic ResNet-9 to fit a CPU budget.

# %%
def conv_block(in_channels, out_channels, pool=False):
    layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
              nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class ResNetCifar(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.prep = conv_block(3, width)
        self.layer1 = conv_block(width, 2 * width, pool=True)
        self.res1 = nn.Sequential(conv_block(2 * width, 2 * width), conv_block(2 * width, 2 * width))
        self.layer2 = conv_block(2 * width, 4 * width, pool=True)
        self.layer3 = conv_block(4 * width, 8 * width, pool=True)
        self.res2 = nn.Sequential(conv_block(8 * width, 8 * width), conv_block(8 * width, 8 * width))
        self.classifier = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(8 * width, 10))

    def forward(self, x):
        x = self.layer1(self.prep(x))
        x = x + self.res1(x)                                  # residual connection
        x = self.layer3(self.layer2(x))
        x = x + self.res2(x)
        return self.classifier(x)


augmented_train = torchvision.datasets.CIFAR10("data", train=True, transform=transforms.Compose([
    transforms.RandomCrop(32, padding=4, padding_mode="reflect"), transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), normalize]))
augmented_loader = make_loader(augmented_train, 256)

resnet = ResNetCifar(width=32).to(device)
resnet_epochs = 8
optimizer = torch.optim.Adam(resnet.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=5e-3, epochs=resnet_epochs,
                                                steps_per_epoch=len(augmented_loader))
resnet_history = []
for epoch in range(1, resnet_epochs + 1):
    start = time.time()
    train_one_epoch(resnet, optimizer, augmented_loader, scheduler)
    resnet_history.append(dict(model="ResNet + augmentation", epoch=epoch,
                               test_accuracy=100 * evaluate(resnet, test_loader), seconds=time.time() - start))
    print(f"epoch {epoch}: {resnet_history[-1]['test_accuracy']:.1f} % ({resnet_history[-1]['seconds']:.0f} s)")

# %%
best_ff_model = FeedForwardCifar(cifar_study.best_params["hidden_size"])
parameter_counts = pd.DataFrame([
    dict(model="feed-forward (best Optuna)", parameters=sum(p.numel() for p in best_ff_model.parameters()),
         test_accuracy=None),
    dict(model="small CNN", parameters=sum(p.numel() for p in cnn_model.parameters()),
         test_accuracy=cnn_history[-1]["test_accuracy"]),
    dict(model="ResNet + augmentation", parameters=sum(p.numel() for p in resnet.parameters()),
         test_accuracy=resnet_history[-1]["test_accuracy"]),
])

# the tuned feed-forward network: retrain it on the full training set for a fair test accuracy
best = cifar_study.best_params
ff_model = FeedForwardCifar(best["hidden_size"]).to(device)
ff_optimizer = torch.optim.Adam(ff_model.parameters(), lr=best["lr"], weight_decay=best["weight_decay"])
for _ in range(best["epochs"]):
    train_one_epoch(ff_model, ff_optimizer, make_loader(cifar_train, best["batch_size"]))
parameter_counts.loc[0, "test_accuracy"] = 100 * evaluate(ff_model, test_loader)
parameter_counts["test_accuracy"] = parameter_counts["test_accuracy"].astype(float)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
history = pd.DataFrame(cnn_history + resnet_history)
sns.lineplot(history, x="epoch", y="test_accuracy", hue="model", marker="o", markersize=8, ax=axes[0])
axes[0].axhline(parameter_counts.test_accuracy[0], color=GREY, linestyle="--", linewidth=1.5)
axes[0].annotate("tuned feed-forward net", (1, parameter_counts.test_accuracy[0]), xytext=(0, 6),
                 textcoords="offset points", color="#555555")
axes[0].set_ylabel("test accuracy [%]"); axes[0].set_title("CIFAR-10 test accuracy"); axes[0].legend(title="")

sns.barplot(parameter_counts, x="model", y="parameters", hue="model", ax=axes[1])
axes[1].set_yscale("log")
label_bars(axes[1], fmt="{:,.0f}")
axes[1].set_xlabel(""); axes[1].set_ylabel("trainable parameters (log)")
axes[1].set_title("Model size")
axes[1].tick_params(axis="x", labelsize=11)
fig.tight_layout()
plt.show()

show_table(parameter_counts, caption="Size vs. accuracy", index=False)

# %%
plain_test = torchvision.datasets.CIFAR10("data", train=False, transform=transforms.ToTensor())
fig, axes = plt.subplots(2, 6, figsize=(15, 5.5))
resnet.eval()
for i, ax in enumerate(axes.flat):
    image, true_label = plain_test[i]
    with torch.no_grad():
        predicted = resnet(normalize(image).unsqueeze(0).to(device)).argmax().item()
    ax.imshow(image.permute(1, 2, 0))
    ax.set_title(f"{class_names[true_label]}\npred: {class_names[predicted]}", fontsize=11.5,
                 color="black" if predicted == true_label else "#c0392b")
    ax.axis("off")
fig.suptitle("ResNet predictions on test images (red = wrong)")
plt.show()

# %% [markdown]
# ### What does the first convolution layer see?

# %%
image, _ = plain_test[3]
with torch.no_grad():
    feature_maps = cnn_model.conv1(normalize(image).unsqueeze(0).to(device))[0].cpu()
    filters = cnn_model.conv1.weight.detach().cpu()

fig, axes = plt.subplots(4, 9, figsize=(15, 7))
axes[0, 0].imshow(image.permute(1, 2, 0)); axes[0, 0].set_title("input", fontsize=11)
for i, ax in enumerate(axes.flat[1:]):
    if i < 32:
        ax.imshow(feature_maps[i], cmap="div_blue_orange")
    ax.axis("off")
axes[0, 0].axis("off")
fig.suptitle("Feature maps of the 32 filters in the first convolution (small CNN)")
plt.show()

fig, axes = plt.subplots(2, 16, figsize=(15, 2.4))
for ax, kernel in zip(axes.flat, filters):
    kernel = (kernel - kernel.min()) / (kernel.max() - kernel.min())
    ax.imshow(kernel.permute(1, 2, 0)); ax.axis("off")
fig.suptitle("The learned 5x5 RGB filters")
plt.show()

# %% [markdown]
# **Answers**
# 1. The tuned feed-forward network has about 1.3 million parameters because every pixel is connected to every hidden
#    unit; the small CNN has only about 37 000 (35 times fewer) because each filter is shared over all positions
#    (weight sharing) and only looks at a small neighbourhood. Despite that it is far more accurate (64 % vs. 50 %).
# 2. With batch norm, residual connections, augmentation and a one-cycle schedule the (half-width) ResNet reaches
#    89 % after 8 CPU epochs, with a similar number of parameters as the feed-forward net: the architecture, not
#    the size, makes the difference.
# 3. We selected models using the test set here (as in the exercise). The accuracy on a truly unseen test set would be
#    slightly lower, because selection itself overfits to the evaluation data.
# 4. The first layer learns colour blobs and oriented edge detectors (light/dark transitions in different
#    directions), similar to Gabor filters and to receptive fields in the visual cortex.
#
# ## 4. Recurrent networks: an LSTM on the Apple stock price
#
# **Disclaimer:** this only demonstrates sequence modelling, not a trading strategy.

# %%
prices = yfinance.download("AAPL", start="2000-01-01", end="2026-11-30", progress=False, auto_adjust=True)["Close"]
prices = prices.squeeze().rename("close").to_frame()
print(f"{len(prices)} trading days from {prices.index.min():%Y-%m-%d} to {prices.index.max():%Y-%m-%d}")

split_index = int(len(prices) * 0.8)                         # chronological split, no shuffling
train_prices, test_prices = prices.iloc[:split_index], prices.iloc[split_index:]

# Prices grow from 1 to over 300 USD, so a model trained on scaled prices would have to extrapolate far outside its
# training range. Daily log returns are (roughly) stationary, so we model those instead and rebuild prices from them.
log_returns = np.log(prices.close).diff().dropna()
train_returns, test_returns = log_returns.iloc[:split_index - 1], log_returns.iloc[split_index - 1:]
return_mean, return_std = train_returns.mean(), train_returns.std()     # fitted on the training period only
scaled_train = ((train_returns - return_mean) / return_std).to_numpy().reshape(-1, 1)
scaled_test = ((test_returns - return_mean) / return_std).to_numpy().reshape(-1, 1)

sequence_length = 50


def make_sequences(series):
    inputs = [series[i:i + sequence_length] for i in range(len(series) - sequence_length)]
    targets = [series[i + 1:i + sequence_length + 1] for i in range(len(series) - sequence_length)]
    return torch.tensor(np.array(inputs), dtype=torch.float32), torch.tensor(np.array(targets), dtype=torch.float32)


X_train, y_train = make_sequences(scaled_train)
X_test, y_test = make_sequences(scaled_test)


class LSTMModel(nn.Module):
    def __init__(self, hidden_size=32, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output)


lstm = LSTMModel().to(device)
optimizer = torch.optim.Adam(lstm.parameters(), lr=1e-3)
lstm_train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
loss_rows = []
for epoch in range(1, 31):
    lstm.train()
    epoch_losses = []
    for batch_x, batch_y in lstm_train_loader:
        loss = F.mse_loss(lstm(batch_x), batch_y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        epoch_losses.append(loss.item())
    lstm.eval()
    with torch.no_grad():
        loss_rows.append(dict(epoch=epoch, train=np.mean(epoch_losses), test=F.mse_loss(lstm(X_test), y_test).item()))
lstm_losses = pd.DataFrame(loss_rows)

# %%
# one-step-ahead predictions on the test period: predicted return applied to today's real price
with torch.no_grad():
    predicted_returns = lstm(X_test)[:, -1, 0].numpy() * return_std + return_mean
target_dates = test_returns.index[sequence_length:]                       # the day being predicted
today_prices = prices.close.shift(1).loc[target_dates].to_numpy()
one_step_prices = today_prices * np.exp(predicted_returns)
actual_prices = prices.close.loc[target_dates].to_numpy()
one_step_errors = pd.DataFrame([
    dict(model="LSTM", MAE=np.abs(one_step_prices - actual_prices).mean(),
         direction_correct=np.mean(np.sign(predicted_returns) == np.sign(test_returns.loc[target_dates]))),
    dict(model="naive: tomorrow = today", MAE=np.abs(today_prices - actual_prices).mean(), direction_correct=np.nan),
    dict(model="always predict 'up'", MAE=np.nan, direction_correct=np.mean(test_returns.loc[target_dates] > 0)),
])

# free-running forecast: start 30 days before the end and feed predicted returns back in
forecast_steps = 30
history_window = list(scaled_test[-(forecast_steps + sequence_length):-forecast_steps].ravel())
forecast_returns = []
with torch.no_grad():
    for _ in range(2 * forecast_steps):
        window = torch.tensor(history_window[-sequence_length:], dtype=torch.float32).view(1, -1, 1)
        next_value = lstm(window)[0, -1, 0].item()
        forecast_returns.append(next_value * return_std + return_mean)
        history_window.append(next_value)
start_price = prices.close.iloc[-forecast_steps - 1]
forecast_prices = start_price * np.exp(np.cumsum(forecast_returns))
forecast_dates = prices.index[-forecast_steps:].append(
    pd.bdate_range(prices.index[-1] + pd.Timedelta(days=1), periods=forecast_steps))
test_prices = prices.iloc[split_index:]

fig, axes = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw=dict(width_ratios=[0.8, 1.2, 1.2]))
sns.lineplot(lstm_losses.melt("epoch", var_name="set", value_name="MSE (scaled)"), x="epoch", y="MSE (scaled)",
             hue="set", ax=axes[0])
axes[0].set_yscale("log"); axes[0].set_title("LSTM training"); axes[0].legend(title="")

axes[1].plot(prices.index, prices.close, color=GREY, linewidth=1, label="actual")
axes[1].plot(target_dates, one_step_prices, color=ORANGE, linewidth=1, label="one-step prediction")
axes[1].axvline(test_prices.index[0], color="black", linestyle="--", linewidth=1)
axes[1].text(test_prices.index[0], prices.close.max() * 0.95, "  test period", fontsize=11)
axes[1].set_ylabel("close price [USD]"); axes[1].set_title("One day ahead"); axes[1].legend()

recent = test_prices.iloc[-150:]
axes[2].plot(recent.index, recent.close, color=BLUE, label="actual")
axes[2].plot(forecast_dates, forecast_prices, color=ORANGE, linewidth=2.5, label="free-running forecast")
axes[2].axvline(forecast_dates[forecast_steps], color="black", linestyle="--", linewidth=1, label="today")
axes[2].axvline(forecast_dates[0], color=GREY, linestyle="-.", linewidth=1, label="forecast start")
axes[2].set_title("60-day forecast from 30 days ago"); axes[2].legend(fontsize=10)
axes[2].tick_params(axis="x", rotation=30)
fig.tight_layout()
plt.show()
show_table(one_step_errors, caption="One-day-ahead predictions on the test period", index=False, precision=3)

# %% [markdown]
# **Answers**
# 1. The split is **chronological** (first 80 % train, last 20 % test) instead of random: for time series a random
#    split leaks future information into training. The scaler must also be fitted on the training period only.
# 2. The model works on **daily log returns** instead of prices: prices rose from about 1 to over 300 USD, so a model
#    trained on (scaled) prices would have to extrapolate far outside its training range in the test period (our
#    first attempt did exactly that and stayed far below the real price). Returns are roughly stationary.
# 3. The one-step-ahead curve *looks* excellent, but the table shows why that is misleading: the LSTM's error is no
#    better than the naive forecast "tomorrow = today", and it gets the direction right 52 % of the time, less than
#    simply always predicting "up". Daily returns are close to unpredictable from past prices alone, and the
#    free-running forecast only extrapolates the average drift. A larger hidden size or more layers lowers the
#    training loss (overfitting the noise) but does not change this limit.
# 4. Additional inputs (volume, other stocks, indices) can be added as extra input features (`input_size > 1`).
