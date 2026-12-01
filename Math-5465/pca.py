""" Principal Component Analysis """

import numpy as np
import matplotlib.pyplot as plt

class PCA:
    def __init__(self, X, mu=0.95):
        # Create covariance
        self.X = X
        self.X_mean = X.mean(axis=0)
        X_centered = X - self.X_mean
        self.S_X = X_centered.T @ X_centered

        # find and sort Eigen-stuff of S_X
        Lambda, Q = np.linalg.eigh(self.S_X) # use eigh instead of eig because S_X is symmetric
        sorted_indices = np.argsort(Lambda)[::-1]
        self.Lambda = Lambda[sorted_indices]
        self.Q = Q[:, sorted_indices]

        # choose k principal vectors
        self.mu = mu
        self.k = self.choose_k(mu=self.mu)

    def choose_k(self, mu):
            total_variance = np.trace(self.S_X)
            mu_total_variance = mu * total_variance
            k = np.searchsorted(np.cumsum(self.Lambda[:self.X.shape[1]]), mu_total_variance)+1
            self.k = k
            return self.k

    def plot_eigendigits(self, num_vecs=24):
        # Plot the eigen-digits
        figure, axes = plt.subplots(4, 6, figsize=(6, 4))
        figure.suptitle("Eigen-digits")

        for idx, axis in enumerate(axes.flat):
            eigendigit = self.Q[:, idx].reshape(28, 28)
            axis.imshow(eigendigit, cmap="gray")
            axis.axis("off")

    def plot_mean_vectors(self, y):
        figure, axes = plt.subplots(2, 5, figsize=(5,2))
        figure.suptitle("Mean digits")

        for idx, axis in enumerate(axes.flat):
            mean_digit = self.X[np.argmax(y, axis=1)==idx, :].mean(axis=0).reshape(28,28)
            axis.imshow(mean_digit, cmap="gray")
            axis.axis("off")

    def to_principal_coordinates(self, X):
        return (X - self.X_mean) @ self.Q[:, :self.k]
         