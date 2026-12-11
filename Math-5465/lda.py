""" LDA """

import numpy as np

class LDA:
    def __init__(self, X, y, k=None, gamma=1e-3):
        m, n = X.shape
        c = k if k is not None else y.shape[1]
        self.X = X
        self.y = y
        self.k = min(c-1, n)
        

        # compute S_X
        self.X_mean = np.mean(self.X, axis=0)
        self.S_X = (self.X - self.X_mean).T @ (self.X - self.X_mean)

        # compute S_w
        self.S_w = np.zeros((n, n))
        for i in range(c):
            C_i = self.y[:, i] == 1
            X_i = self.X[C_i]
            c_i = np.mean(X_i, axis=0)
            S_i = (X_i - c_i).T @ (X_i - c_i)
            self.S_w += S_i

        # compute S_b
        S_b = self.S_X - self.S_w

        # safely invert S_w without changing variance
        avg_var = np.trace(self.S_w) / n
        S_w_reg = (1-gamma) * self.S_w + (gamma) * (avg_var * np.eye(n))

        # solve general eigenvector prob using Cholesky Decomp
        L = np.linalg.cholesky(S_w_reg)

        A = np.linalg.solve(L, S_b)
        C = np.linalg.solve(L, A.T).T
        C = (C + C.T) / 2

        Lambda, W = np.linalg.eigh(C)

        # sort eigenstuff
        order = np.argsort(Lambda)[::-1]
        Lambda = Lambda[order]
        W = W[:, order]

        # recover original eigenvectors
        Q = np.linalg.solve(L.T, W)

        self.Q = Q[:, :self.k]
        self.Lambda = Lambda[:self.k]

        Z = (self.X - self.X_mean) @ self.Q
        self.Z_std = np.maximum(np.std(Z, axis=0), 1e-12)

    def transform(self, X):
        Z = (X - self.X_mean) @ self.Q
        return Z / self.Z_std
