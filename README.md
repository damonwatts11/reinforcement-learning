# Reinforcement Learning

### Machine Learning for Robotics

Solutions to the programming exercises of the course *Machine Learning for Robotics* (TU Dresden, LASR Lab), written
as self-contained Jupyter notebooks. The course builds up from deep-learning basics and classical control to model
predictive control, perception and finally reinforcement learning on MuJoCo robots.

| # | Notebook | Topics |
|---|----------|--------|
| 1 | [Intro to Deep Learning I](notebooks/01_intro_to_deep_learning_1.ipynb) | tensors, autograd, linear regression by gradient descent, overfitting and checkpoints, MLPs on MNIST |
| 2 | [Intro to Deep Learning II](notebooks/02_intro_to_deep_learning_2.ipynb) | hyperparameter search with Optuna (pruning), CNNs and a small ResNet on CIFAR-10, feature maps, LSTM forecasting |
| 3 | [Intro to Control](notebooks/03_intro_to_control.ipynb) | MuJoCo scenes, PID tuning, cart-pole linearisation, LQR, robustness to model errors |
| 4 | [Model Predictive Control](notebooks/04_model_predictive_control.ipynb) | batched forward model, random shooting, cross-entropy method, cart-pole swing-up |
| 5 | [Perception I](notebooks/05_perception_kalman_and_tracking.ipynb) | Kalman filter (1-D/2-D, sensor outages), colour vs. background-difference detection, tracking |
| 6 | [Perception II](notebooks/06_perception_slam_and_autoencoders.ipynb) | a minimal landmark SLAM, denoising autoencoders, variational autoencoders |
| 7 | [Intro to RL](notebooks/07_intro_to_reinforcement_learning.ipynb) | grid-world MDP, policy evaluation, value iteration, Monte Carlo control vs. Q-learning |
| 8 | [Deep Q-Learning](notebooks/08_deep_q_learning.ipynb) | tabular Q-learning on CartPole, DQN from scratch (replay, target network), Stable-Baselines3 DQN on LunarLander |
| 9 | [Policy Gradients](notebooks/09_policy_gradients.ipynb) | REINFORCE, actor-critic, PPO and SAC on Hopper and the inverted double pendulum |

Every notebook is executed, so all figures and tables can be read directly on GitHub. Each exercise question is
answered in the notebook, and the answers were written after looking at the actual results.

## Notes

* **Compute.** Everything was run on a laptop CPU, so training budgets are smaller than in the course (fewer epochs,
  fewer environment steps). Where this matters, the notebook says so.
* **Libraries.** The original exercises used Ray RLlib for the library parts; here
  [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) is used instead (same algorithms, lighter install).
* Datasets (MNIST, CIFAR-10, stock prices) are downloaded automatically into `notebooks/data/` (not tracked).

## Style

All plots share one style, defined in [`notebooks/viz_style.py`](notebooks/viz_style.py): seaborn with a fixed
colour palette, black outlines on bars and markers, readable font sizes, and the **Latin Modern Roman** font (the
LaTeX / R Markdown look, bundled in `notebooks/fonts/` under the GUST Font License). Changing the font is a one-line
edit of `FONT_PREFERENCE` in that file. Tables are rendered as pandas DataFrames with `display()`.

## Running

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/
```

The notebooks are also stored as plain Python files (`.py`, [jupytext](https://jupytext.readthedocs.io/) percent
format), which are easier to read in a diff.
