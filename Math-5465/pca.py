""" Principal Component Analysis """

import numpy as np
import matplotlib.pyplot as plt

class PCA:
    def __init__(self, X, mu=0.95):
        # Create covariance
        self.X = X
        self.X_mean = np.mean(X, axis=0)
        X_centered = X - self.X_mean
        self.S_X = X_centered.T @ X_centered

        # find and sort Eigen-stuff of S_X
        Lambda, Q = np.linalg.eigh(self.S_X) # use eigh instead of eig because S_X is symmetric
        sorted_indices = np.argsort(Lambda)[::-1]
        self.Lambda = Lambda[sorted_indices]
        self.Q = Q[:, sorted_indices]

        # choose k principal vectors
        self.mu = mu
        self.d = self._choose_d(mu=self.mu)
         

    def _choose_d(self, mu):
            total_variance = np.trace(self.S_X)
            mu_total_variance = mu * total_variance
            d = np.searchsorted(np.cumsum(self.Lambda[:self.X.shape[1]]), mu_total_variance)+1
            self.d = d
            return self.d

    def transform(self, X):
        return (X - self.X_mean) @ self.Q[:, :self.d]
         