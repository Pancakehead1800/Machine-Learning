""" K-Nearest Neighbors """

import numpy as np

class KNN:
    def __init__(self, k, X_train=None, y_train=None):
        self.k = k
        self.neighbors = X_train # (m,n)
        self.labels = y_train # (m,classes)

    def predict(self, X):
        if self.neighbors is None or self.labels is None:
            print("No training data given")
            return

        # compute distances to get (m, d) shape
        neighbors_squared = np.sum(self.neighbors ** 2, axis=1, keepdims=True) # (m,1)
        X_squared = np.sum(X ** 2, axis=1, keepdims=True) # (d,1)
        distances = np.maximum(neighbors_squared + X_squared.T - 2 * (self.neighbors @ X.T), 0).T

        indices = np.argpartition(distances, self.k, axis=1)[:, :self.k]
        near_distances = np.take_along_axis(distances, indices)
        weights = 1.0 / (np.sqrt(near_distances) + 1e-8) # (batch_size, k)

        encoded_preds = self.labels[indices]                # (batch_size, k, classes)
        weighted_preds = encoded_preds * weights[..., None] # (batch_size, k, classes)
        summed_preds = np.sum(weighted_preds, axis=1)       # (batch_size, classes)
        predictions = np.argmax(summed_preds, axis=1)       # (batch_size,)

        return predictions

    def fit(self, X, y):
        self.neighbors = X
        self.labels = y

    def evaluate(self, X, y):
        y_pred = self.predict(X)
        y_true = np.argmax(y, axis=1)
        correct = np.sum(y_pred == y_true)
        total = y.shape[0]
        accuracy = correct / total
        return float(accuracy)
