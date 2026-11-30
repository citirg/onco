"""Train the weights and biases of a small MLP classifier with ONCO.

The network is written in NumPy, the flattened weight vector is the
search variable, and the cross-entropy loss on the training data is the
objective. A synthetic 3-class dataset is used so that the example has
no dependency other than NumPy.
"""

import numpy as np

from onco import onco

rng = np.random.default_rng(0)

# ---------- synthetic 3-class data ----------
N_PER_CLASS, N_FEAT, N_CLASS, N_HIDDEN = 200, 4, 3, 8
centers = rng.normal(0.0, 2.0, size=(N_CLASS, N_FEAT))
X = np.vstack([c + rng.normal(0.0, 1.0, size=(N_PER_CLASS, N_FEAT)) for c in centers])
y = np.repeat(np.arange(N_CLASS), N_PER_CLASS)
X = (X - X.mean(0)) / X.std(0)
idx = rng.permutation(len(y))
X, y = X[idx], y[idx]
split = int(0.7 * len(y))
X_tr, y_tr, X_te, y_te = X[:split], y[:split], X[split:], y[split:]
Y_tr = np.eye(N_CLASS)[y_tr]

# ---------- MLP with one sigmoid hidden layer and softmax output ----------
shapes = [(N_FEAT, N_HIDDEN), (N_HIDDEN,), (N_HIDDEN, N_CLASS), (N_CLASS,)]
sizes = [int(np.prod(s)) for s in shapes]
DIM = sum(sizes)


def unpack(w):
    parts, k = [], 0
    for s, n in zip(shapes, sizes):
        parts.append(w[k:k + n].reshape(s))
        k += n
    return parts


def forward(w, X):
    W1, b1, W2, b2 = unpack(w)
    h = 1.0 / (1.0 + np.exp(-(X @ W1 + b1)))
    z = h @ W2 + b2
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def loss(w):
    P = forward(w, X_tr)
    return float(-np.mean(np.sum(Y_tr * np.log(P + 1e-12), axis=1)))


res = onco(loss, lb=-5.0, ub=5.0, dim=DIM, pop_size=30, max_iter=200, seed=1)
acc_tr = np.mean(forward(res.x, X_tr).argmax(1) == y_tr)
acc_te = np.mean(forward(res.x, X_te).argmax(1) == y_te)
print(f"weights: {DIM}, final loss: {res.fun:.4f}, evaluations: {res.nfev}")
print(f"train accuracy: {acc_tr:.4f}, test accuracy: {acc_te:.4f}")
