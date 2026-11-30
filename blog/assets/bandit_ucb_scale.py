"""Scale check for UCB1 in the multi-armed bandit post (section 5).

Same setting as bandit_figures.py: K=10 Gaussian arms, means ~ U(0,1), reward std sigma=0.1,
horizon T=1000, averaged over R=4000 independent runs, seed=2024. UCB1 pulls every arm once,
then plays argmax(Q + scale * sqrt(2 ln t / n)). scale=1 is textbook UCB1.

Run: python bandit_ucb_scale.py   (needs numpy). Prints total regret for each scale:
  bonus x1.0  total regret 130.6
  bonus x0.5  total regret 57.6
  bonus x0.2  total regret 16.2
"""
import numpy as np


def ucb1_regret(scale=1.0, R=4000, T=1000, K=10, sigma=0.1, seed=2024):
    rng = np.random.default_rng(seed)
    mu = rng.uniform(0.0, 1.0, size=(R, K)); best = mu.max(axis=1); rows = np.arange(R)
    Q = np.zeros((R, K)); N = np.zeros((R, K)); regret = np.zeros(R)
    for t in range(1, T + 1):
        if t <= K:
            a = np.full(R, t - 1)
        else:
            a = (Q + scale * np.sqrt(2.0 * np.log(t) / N)).argmax(1)
        r = rng.normal(mu[rows, a], sigma); N[rows, a] += 1; Q[rows, a] += (r - Q[rows, a]) / N[rows, a]
        regret += best - mu[rows, a]
    return regret.mean()


if __name__ == "__main__":
    for scale in (1.0, 0.5, 0.2):
        print("bonus x%.1f  total regret %.1f" % (scale, ucb1_regret(scale)))
