import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

m0 = np.array([1.5, 1.5])
c0 = np.array([[0.5, 0.0], [0.0, 0.5]])

m1 = np.array([5.0, 5.0])
c1 = np.array([[0.5, 0.0], [0.0, 0.5]])

n = 1000

x0 = np.random.multivariate_normal(m0, c0, n)
x1 = np.random.multivariate_normal(m1, c1, n)

y0 = -np.ones(n)
y1 = +np.ones(n)

X = np.vstack([x0, x1])
y = np.concatenate([y0, y1])

plt.figure(figsize=(5.5, 5))
plt.scatter(x0[:,0], x0[:,1], alpha=0.6, label="c0")
plt.scatter(x1[:,0], x1[:,1], alpha=0.6, label="c1")
plt.title("Ex1 — Data")
plt.legend()
plt.tight_layout()

class Perceptron:
    def __init__(self, lr=1e-2, ep=100, shuffle=True):
        self.lr = lr
        self.ep = ep
        self.shuffle = shuffle
        self.w = None
        self.b = None

    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0

        ep_hist = []
        acc_hist = []
        upd_hist = []

        idx = np.arange(n)
        for e in range(1, self.ep + 1):
            if self.shuffle:
                np.random.shuffle(idx)

            upd = 0
            for i in idx:
                xi, yi = X[i], y[i]
                s = np.dot(self.w, xi) + self.b
                yh = 1.0 if s >= 0.0 else -1.0
                if yh != yi:
                    self.w += self.lr * yi * xi
                    self.b += self.lr * yi
                    upd += 1

            p = self.predict(X)
            acc = (p == y).mean()

            ep_hist.append(e)
            acc_hist.append(acc)
            upd_hist.append(upd)

            if upd == 0:
                break

        return {"ep": ep_hist, "acc": acc_hist, "upd": upd_hist}

    def f(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return np.where(self.f(X) >= 0.0, 1.0, -1.0)

model = Perceptron(lr=1e-2, ep=100, shuffle=True)
hist = model.fit(X, y)

p = model.predict(X)
acc = (p == y).mean()

print("w:", model.w)
print("b:", model.b)
print(f"acc: {acc:.4f}")
print(f"ep: {len(hist['ep'])}; last upd: {hist['upd'][-1] if hist['upd'] else 'n/a'}")

plt.figure(figsize=(5.5, 5))
plt.scatter(X[y==-1,0], X[y==-1,1], alpha=0.6, label="c0")
plt.scatter(X[y== 1,0], X[y== 1,1], alpha=0.6, label="c1")

if model.w is not None and abs(model.w[1]) > 1e-12:
    x_min, x_max = X[:,0].min()-1, X[:,0].max()+1
    xs = np.linspace(x_min, x_max, 300)
    ys_line = (-model.b - model.w[0]*xs) / model.w[1]
    plt.plot(xs, ys_line, linewidth=2, label="line")

mis = p != y
if mis.any():
    plt.scatter(X[mis,0], X[mis,1], marker='x', s=60, label="err")

plt.title("Ex1 — Line")
plt.legend()
plt.tight_layout()

plt.figure(figsize=(6, 3.5))
plt.plot(hist["ep"], hist["acc"], marker='o')
plt.xlabel("ep")
plt.ylabel("acc")
plt.ylim(0.0, 1.05)
plt.title("Ex1 — Acc")
plt.tight_layout()

plt.show()