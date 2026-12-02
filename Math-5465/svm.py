""" Binary Smooth-Margin SVM with Softplus """

import numpy as np
import matplotlib.pyplot as plt

class BinarySVM:
    def __init__(self, n_features, lmbda=0.01, beta=5.0):
        self.lmbda = lmbda # lambda
        self.beta = beta # beta

        # randomizer
        self.rng = np.random.default_rng(seed=50)
        self.w = self.rng.standard_normal((n_features, 1)).astype(np.float32) * 0.1
        self.bias = 0.0

    def forward(self, X):
        return X @ self.w - self.bias
        

    def loss(self, X, y):
        # X = (42000,784), y = (42000,1), w = (784,1), b in R
        m = X.shape[0]

        margins = self.beta * (1 - y * (X @ self.w - self.bias))

        regularizor = self.lmbda * np.sum(self.w * self.w)
        softplus = np.logaddexp(0, margins).sum() / (m * self.beta)

        return regularizor + softplus

    def loss_gradients(self, X_batch, y_batch):
        # X_batch = (batch_size, 784), y_batch = (batch_size, 1)
        m = X_batch.shape[0]

        margins = self.beta * (1 - y_batch * (X_batch @ self.w - self.bias))
        sigmoid = np.exp(-np.logaddexp(0, -margins))
        weighted_y = y_batch * sigmoid

        nabla_w = 2 * self.lmbda * self.w - (X_batch.T @ weighted_y) / m
        nabla_b = np.sum(weighted_y) / m

        return nabla_w, nabla_b

    def gradient_descent(self, X_batch, y_batch, lr):

        nabla_w, nabla_b = self.loss_gradients(X_batch, y_batch)

        self.w    -= lr * nabla_w
        self.bias -= lr * nabla_b

    
    def train(self, X, y, epochs=50, batch_size=128, lr=0.01, X_test=None, y_test=None):

        history = {
            "train_loss": [],
            "test_loss": [],
            "train_accuracy": [],
            "test_accuracy": [],
        }

        y = y.reshape(-1, 1)
        if y_test is not None: y_test = y_test.reshape(-1,1)

        # Log accuracy and loss before training
        if X_test is not None and y_test is not None:
            train_loss, train_accuracy = self.evaluate(X, y, batch_size)
            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_accuracy)

            test_loss, test_accuracy = self.evaluate(X_test, y_test, batch_size)
            history["test_loss"].append(test_loss)
            history["test_accuracy"].append(test_accuracy)

            print(f"Epoch 0| training accuracy = {train_accuracy:.5%} | testing accuracy = {None if test_accuracy is None else test_accuracy:.5%}")

        for epoch in range(epochs):
            # shuffle data matrix for stochastic gradient descent
            order = self.rng.permutation(X.shape[0])
            X, y = X[order], y[order]

            # train with data
            for i in range(0, X.shape[0], batch_size):
                # create batches
                X_batch = X[i:i+batch_size]
                y_batch = y[i:i+batch_size]

                # stochastic gradient descent
                self.gradient_descent(X_batch, y_batch, lr)

            if epoch < 10 or (epoch + 1) % 5 == 0:
                if X_test is not None and y_test is not None:
                    train_loss, train_accuracy = self.evaluate(X, y, batch_size)
                    history["train_loss"].append(train_loss)
                    history["train_accuracy"].append(train_accuracy)

                    test_loss, test_accuracy = self.evaluate(X_test, y_test, batch_size)
                    history["test_loss"].append(test_loss)
                    history["test_accuracy"].append(test_accuracy)

                    print(f"Epoch {epoch + 1:2d} | training accuracy = {train_accuracy:.5%} | testing accuracy = {None if test_accuracy is None else test_accuracy:.5%}")

        return history


    def evaluate(self, X, y, batch_size):
        total_loss = 0.0
        correct = 0.0

        for i in range(0, len(X), batch_size):
            X_batch = X[i:i+batch_size]
            y_batch = y[i:i+batch_size]

            total_loss += self.loss(X_batch, y_batch) * len(X_batch)

            y_pred = self.forward(X_batch)
            correct += np.sum((y_pred > 0) == (y_batch == 1))

        mean_loss = total_loss / len(X)
        accuracy  = correct / len(X)

        return mean_loss, accuracy




""" Multiclass Support Vector Machine One-vs-Rest Classifier """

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


# Alternate train() function for SVM to track histories directly
# def train(self, X, y, epochs=50, batch_size=128, lr=0.01,
#           X_test=None, y_test=None):

#     history = {
#         "train_loss": [],
#         "test_loss": [],
#         "train_accuracy": [],
#         "test_accuracy": [],
#     }

#     y = y.reshape(-1, 1)

#     if y_test is not None:
#         y_test = y_test.reshape(-1, 1)

#     for epoch in range(epochs):

#         # Train each binary classifier for one epoch
#         for k, classifier in enumerate(self.classifiers):
#             y_k = np.where(y == k, 1, -1)

#             classifier.train(
#                 X, y_k,
#                 epochs=1,
#                 batch_size=batch_size,
#                 lr=lr
#             )

#         # Evaluate overall multiclass model
#         train_loss, train_acc = self.evaluate(X, y)

#         history["train_loss"].append(train_loss)
#         history["train_accuracy"].append(train_acc)

#         if X_test is not None and y_test is not None:
#             test_loss, test_acc = self.evaluate(X_test, y_test)

#             history["test_loss"].append(test_loss)
#             history["test_accuracy"].append(test_acc)

#         print(
#             f"Epoch {epoch + 1:2d} | "
#             f"Train accuracy = {train_acc:.5%}"
#         )

#     return history