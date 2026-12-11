""" The Neural Network Class """

import numpy as np
import matplotlib.pyplot as plt

class NeuralNetwork:
    def __init__(self, layers, activator="relu", loss="mse", lr=0.01, add_noise=False, noise_level=0.01):
        # network dimensions
        self.layers  = layers
        self.biases  = []
        self.weights = []
        # randomizer
        self.rng     = np.random.default_rng(seed=50)
        # hyperparameters and methods
        self.lr          = lr
        self.activator   = activator
        self.loss        = loss
        self.add_noise   = add_noise
        self.noise_level = noise_level

        for L in range(len(layers)-1):
            in_dim  = layers[L]
            out_dim = layers[L+1]

            if self.activator in ["relu"]:
                initializer = 2
            elif self.activator in ["sigmoid", "tanh"]:
                initializer = 1

            W = self.rng.standard_normal((out_dim, in_dim)) * np.sqrt(initializer / in_dim)
            b = np.zeros((out_dim, 1))

            self.weights.append(W)
            self.biases.append(b)


    # Forward passes / predictions
    def predict(self, X_batch):
        A = np.atleast_2d(X_batch).T
        for layer, (W, b) in enumerate(zip(self.weights, self.biases)):
            Z = W @ A + b
            if layer < len(self.weights)-1:
                A = self._activation(Z, self.activator)
            else:
                A = self._softmax(Z)
        return A

    def _activation(self, Z, method):
        if method == "relu":
            return np.maximum(Z, 0)
        elif method == "sigmoid":
            return 1 / (1 + np.exp(-Z))

    def _softmax(self, Z):
        shifted = Z - np.max(Z, axis=0)
        exp_z = np.exp(shifted)
        return exp_z / np.sum(exp_z, axis=0)


    # Back propogation algorithm
    def back_prop(self, x, y):
        x = np.atleast_2d(x).T # x.shape = (k, batch_size)
        y = np.atleast_2d(y).T # columns are single observations
        batch_size = x.shape[1]

        # initialize gradients
        nabla_W = [np.zeros_like(W) for W in self.weights]
        nabla_b = [np.zeros_like(b) for b in self.biases]

        # compute the outputs and activated outputs for each layer
        a = [x] # a
        a_cur = x
        for L, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = np.dot(W, a_cur) + b

            if L == len(self.weights) - 1:
                a_cur = self._softmax(z)
            else:
                a_cur = self._activation(z, self.activator)

            a.append(a_cur)

        # use Softmax Jacobian to itialize delta
        g = self._nabla_loss(a_cur, y, self.loss)
        delta = a_cur * (g - np.sum(a_cur * g, axis=0, keepdims=True))

        # compute the gradients
        for L in range(len(self.layers)-2, -1, -1):
            # update bias gradient
            nabla_b[L] = delta.mean(axis=1, keepdims=True) # average the values in a row for each different digit

            # update weight gradient, averaging again
            nabla_W[L] = (delta @ a[L].T) / batch_size

            # update delta vector if needed
            if L > 0:
                delta = (self.weights[L].T @ delta) * (self._nabla_activation(a[L], self.activator))

        return nabla_W, nabla_b


    def _loss(self, y_pred, y, method):
        # Mean Squared Error
        if method == "mse":
            return np.mean((y_pred - y) ** 2)

        # Negative Log-Likelihood Cross Entropy
        elif method == "bce":
            eps = 1e-15
            y_pred = np.clip(y_pred, eps, 1-eps)
            return -np.mean(y * np.log(y_pred) + (1-y) * np.log(1 - y_pred))

    def _nabla_loss(self, y_pred, y_true, method):
        if method == "mse":
            return (2 / y_true.shape[0]) * (y_pred - y_true)

    def _nabla_activation(self, a, method):
        if method == "relu":
            return a > 0
        elif method == "sigmoid":
            return a * (1 - a)

    def _nabla_softmax(self, a):
        a = a.reshape(-1, 1)
        return np.diag(a.ravel()) - a @ a.T
    

    # Training with Gradient Descent
    def fit(self, X, y, epochs=100, batch_size=64, X_test=None, y_test=None, lr=None, add_noise=None, noise_level=None, verbose=False):

        if lr is None: lr = self.lr
        if add_noise is None: add_noise = self.add_noise
        if noise_level is None: noise_level = self.noise_level

        history = {
            "train_loss": [],
            "test_loss": [],
            "train_accuracy": [],
            "test_accuracy": [],
        }

        # shuffle data matrix for stochastic gradient descent
        order = self.rng.permutation(X.shape[0])
        X, y = X[order], y[order]

        for epoch in range(epochs):
            # train with data
            for i in range(0, X.shape[0], batch_size):
                # create batches
                X_batch = X[i:i+batch_size]
                y_batch = y[i:i+batch_size]

                # add noise if desired
                if add_noise:
                    X_batch = self._add_noise(X_batch, noise_level=noise_level)

                # stochastic gradient descent
                # TODO: we may change lr to not be constant
                self.gradient_descent(X_batch, y_batch, lr)

            # evaluate if desired at this epoch
            if X_test is not None and y_test is not None:
                train_loss, train_accuracy = self.evaluate(X, y)
                test_loss, test_accuracy = self.evaluate(X_test, y_test)

                history["train_loss"].append(train_loss)
                history["test_loss"].append(test_loss)
                history["train_accuracy"].append(train_accuracy)
                history["test_accuracy"].append(test_accuracy)

                if verbose: print(f"Epoch {epoch + 1:2d} | training accuracy = {train_accuracy:.5%} | testing accuracy = {test_accuracy:.5%}")

        return history

    def _add_noise(self, X, noise_level):
        noise = self.rng.normal(0, noise_level, X.shape)
        return X + noise

    
    def gradient_descent(self, X_batch, y_batch, lr):

        # apply back propagation to entire batch
        nabla_W, nabla_b = self.back_prop(X_batch, y_batch)

        # update parameters
        for L in range(len(self.weights)):
            self.weights[L] -= lr * nabla_W[L]
            self.biases[L]  -= lr * nabla_b[L]


    def evaluate(self, X, y, batch_size=64):
        total_loss = 0.0
        correct = 0

        for i in range(0, len(X), batch_size):
            X_batch = X[i:i+batch_size]
            y_batch = y[i:i+batch_size]
            probs = self.predict(X_batch)

            total_loss += len(y_batch) * self._loss(probs, y_batch.T, self.loss)
            correct += np.count_nonzero(probs.argmax(axis=0) == y_batch.argmax(axis=1))

        mean_loss = total_loss / len(X)
        accuracy  = correct / len(X)
        return mean_loss, accuracy

    def plot_training(self, history):

        fig, (axis_acc, axis_loss) = plt.subplots(1, 2, figsize=(12, 4))

        # accuracy
        axis_acc.plot(history["train_accuracy"], label="Training Accuracy")
        axis_acc.plot(history["test_accuracy"], label="Testing Accuracy")
        axis_acc.set_title("Accuracy")
        axis_acc.set_xlabel("Epochs")
        axis_acc.set_ylabel('Accuracy (%)')
        axis_acc.set_title('Training + Testing Accuracy')
        axis_acc.legend()
        axis_acc.grid(True)

        # Loss
        axis_loss.plot(history["train_loss"], label="Training Loss")
        axis_loss.plot(history["test_loss"], label="Testing Loss")
        axis_loss.set_title("Loss")
        axis_loss.set_xlabel('Epoch')
        axis_loss.set_ylabel(f'Loss ({self.loss})')
        axis_loss.set_title('Training + Testing Loss')
        axis_loss.legend()
        axis_loss.grid(True)

        plt.tight_layout()
        plt.show()

    