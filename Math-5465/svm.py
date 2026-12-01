""" Multiclass Support Vector Machine One-vs-Rest Classifier """

import numpy as np
import matplotlib.pyplot as plt

# Binary classifier
import binary_svm as BinarySVM


class SVM:
    def __init__(self, n_features, n_classes, lmbda=0.001, beta=5.0):

        self.n_classes = n_classes
        self.classifiers = [
            BinarySVM(
                n_features,
                lmbda=lmbda,
                beta=beta
            )
            for _ in range(n_classes)
        ]

    # turn X = (42000,784) into y_pred = (42000, 10)
    def forward(self, X):
        scores = [classifier.forward(X) for classifier in self.classifiers]
        stacked_scores = np.hstack(scores)
        max_scores = stacked_scores.max(axis=1, keepdims=True)
        predictions = np.where(stacked_scores == max_scores, 1, 0)
        return predictions

    def evaluate(self, X, y):
        predictions = self.forward(X)

        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(y, axis=1)

        accuracy = np.mean(predicted_classes == true_classes)
        return accuracy

    def train(self, X, y, epochs=50, batch_size=128, lr=0.01, X_test=None, y_test=None):
        
        # track histories for each binary classifier
        history = {}

        for k, classifier in enumerate(self.classifiers):
            print(f"Training classifier for digit {k}")

            y_k = np.where(np.argmax(y, axis=1) == k, 1, -1).astype(np.float32).reshape(-1, 1)
            y_test_k = np.where(np.argmax(y_test, axis=1) == k, 1, -1).astype(np.float32).reshape(-1,1)
            history[k] = classifier.train(
                X,
                y_k,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                X_test=X_test,
                y_test=y_test_k,
            )

        return history
            