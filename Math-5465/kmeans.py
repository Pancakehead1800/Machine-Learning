""" k-Means Clustering Algorithm """

import numpy as np

class KMeans:
    def __init__(self, k):
        self.k = k
        self.centers = None # (10, 784)
        self.cluster_labels = None
        self.rng = np.random.default_rng(seed=50)

    def predict(self, X, return_loss=False):
        distances, labels, assignments = self._get_assignments(X)
        y_pred = self.cluster_labels[labels.ravel()]

        if return_loss:
            return y_pred, self._compute_loss(distances)
        else:
            return y_pred


    def _get_assignments(self, X):
        C = self.centers.T

        x_squares = np.sum(X**2, axis=1, keepdims=True) # (42000, 1)
        c_squares = np.sum(C**2, axis=0, keepdims=True) # (1, 10)
        distances = x_squares + c_squares - 2 * (X @ C) # (42000, 10)

        labels = np.argmin(distances, axis=1).reshape(-1, 1) # (42000, 1)
        assignments = (labels == np.arange(self.k)) # (42000, k)

        return distances, labels, assignments

    def fit(self, X_train, y_train=None, X_test=None, y_test=None, max_epochs=100, return_epochs=False, verbose=False):
        if self.centers is None:
            # randomly assign centers from training data
            self._initialize_centers(X_train) # C = centers (784, 10)
        
        epoch = 0
        history = {
            "train_loss": [],
            "test_loss": [],
            "train_accuracy": [],
            "test_accuracy": [],
        }

        while epoch < max_epochs:

            old_centers = self.centers.copy()
            self.update(X_train)
            epoch += 1

            if y_train is not None:
                self._label_clusters(X_train, y_train)

            if y_train is not None and X_test is not None and y_test is not None:
                train_loss, train_accuracy = self.evaluate(X_train, y_train)
                history["train_loss"].append(train_loss)
                history["train_accuracy"].append(train_accuracy)
                test_loss, test_accuracy = self.evaluate(X_test, y_test)
                history["test_loss"].append(test_loss)
                history["test_accuracy"].append(test_accuracy)
                if verbose: print(f"Epoch {epoch + 1:2d} | training accuracy = {train_accuracy:.5%} | testing accuracy = {test_accuracy:.5%}")

            if np.allclose(old_centers, self.centers):
                break

        if return_epochs == True:
            return history, epoch
        else:
            return history


    def _initialize_centers(self, X):
        random_indices = self.rng.choice(X.shape[0], size=self.k, replace=False)
        C = (X[random_indices]) # (10, 784) 
        self.centers = C

    def _label_clusters(self, X_train, y_train):
        _, _, assignments = self._get_assignments(X_train)

        counts = assignments.T @ y_train
        self.cluster_labels = np.argmax(counts, axis=1)

        # empty clusters get assigned most common class
        empty = counts.sum(axis=1) == 0
        self.cluster_labels[empty] = np.argmax(y_train.sum(axis=0))


    def update(self, X):
        # Update with Lloyd's Algorithm
        C = self.centers.T # turn (10, 784) to (784, 10)

        # compute distances (42000, 10)
        x_squares = np.sum(X**2, axis=1).reshape(-1,1)
        c_squares = np.sum(C**2, axis=0).reshape(1, -1)
        distances = (x_squares + c_squares) - 2 * (X @ C)

        # determine cluster labels (42000, 1)
        labels = np.argmin(distances, axis=1).reshape(-1,1)

        # compute cluster averages (42000, 10)
        assignments = (labels == np.arange(self.k))

        # compute value sums for each class (10, 784)
        sums = assignments.T @ X

        # count sizes of clusters (10, 1)
        counts = np.sum(assignments, axis=0).reshape(-1,1)

        # determine the averages for each cluster
        averages = np.divide(sums, counts, out=self.centers.copy(), where=counts>0)

        # revive clusters
        empty = np.flatnonzero(counts.ravel() == 0)
        if empty.size:
            nearest_distances = np.min(distances, axis=1)
            farthest = np.argsort(nearest_distances)[-empty.size:]
            averages[empty] = X[farthest]

        # create new clusters
        self.centers = averages


    def evaluate(self, X, y):
        y_pred, loss = self.predict(X, return_loss=True)
        y_true = np.argmax(y, axis=1)

        accuracy = np.mean(y_pred == y_true)
        return loss, accuracy

    def _compute_loss(self, distances):
        mse = np.mean(np.maximum(np.min(distances, axis=1), 0))
        return mse
