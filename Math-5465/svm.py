""" Binary Smooth-Margin SVM with Softplus """

import numpy as np

class BinarySVM:
    def __init__(self, n_features, lmbda=0.01, beta=5.0):
        self.lmbda = lmbda # lambda
        self.beta = beta # beta

        # randomizer
        self.rng = np.random.default_rng(seed=50)
        self.w = self.rng.standard_normal((n_features, 1)).astype(np.float32) * 0.1
        self.bias = 0.0

    def predict(self, X):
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

    
    def fit(self, X, y, epochs=50, batch_size=128, lr=0.01, X_test=None, y_test=None, verbose=False):

        history = {
            "train_loss": [],
            "test_loss": [],
            "train_accuracy": [],
            "test_accuracy": [],
            "train_scores": [],
            "test_scores": []
        }

        # Log accuracy and loss before training
        if X_test is not None and y_test is not None:
            train_loss, train_accuracy = self.evaluate(X, y, batch_size)
            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_accuracy)

            test_loss, test_accuracy = self.evaluate(X_test, y_test, batch_size)
            history["test_loss"].append(test_loss)
            history["test_accuracy"].append(test_accuracy)

            history["train_scores"].append(self.predict(X).ravel().copy())
            history["test_scores"].append(self.predict(X_test).ravel().copy())

            if verbose: print(f"Epoch 0| training accuracy = {train_accuracy:.5%} | testing accuracy = {None if test_accuracy is None else test_accuracy:.5%}")

        for epoch in range(epochs):
            # shuffle data matrix for stochastic gradient descent
            order = self.rng.permutation(X.shape[0])
            X_rand, y_rand = X[order], y[order]

            # train with data
            for i in range(0, X_rand.shape[0], batch_size):
                # create batches
                X_batch = X_rand[i:i+batch_size]
                y_batch = y_rand[i:i+batch_size]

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

                    history["train_scores"].append(self.predict(X).ravel().copy())
                    history["test_scores"].append(self.predict(X_test).ravel().copy())

                    if verbose: print(f"Epoch {epoch + 1:2d} | training accuracy = {train_accuracy:.5%} | testing accuracy = {None if test_accuracy is None else test_accuracy:.5%}")

        return history


    def evaluate(self, X, y, batch_size):
        total_loss = 0.0
        correct = 0.0

        for i in range(0, len(X), batch_size):
            X_batch = X[i:i+batch_size]
            y_batch = y[i:i+batch_size]

            total_loss += self.loss(X_batch, y_batch) * len(X_batch)

            y_pred = self.predict(X_batch)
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

    # turn X = (42000,784) into y_pred = (42000, 10) with one-hot
    def predict(self, X):
        scores = [classifier.predict(X) for classifier in self.classifiers]
        stacked_scores = np.hstack(scores)
        predicted_classes = np.argmax(stacked_scores, axis=1)
        predictions = np.eye(self.n_classes, dtype=np.int32)[predicted_classes]
        return predictions

    def evaluate(self, X, y):
        predictions = self.predict(X)

        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(y, axis=1)

        accuracy = np.mean(predicted_classes == true_classes)
        return accuracy

    def fit(self, X, y, epochs=50, batch_size=128, lr=0.01, X_test=None, y_test=None, return_digit_history=False, verbose=False):

        class_history = {}
        for k, classifier in enumerate(self.classifiers):
            if verbose: print(f"Training classifier for class {k}")

            y_k = np.where(np.argmax(y, axis=1) == k, 1, -1).astype(np.float32).reshape(-1, 1)
            y_test_k = np.where(np.argmax(y_test, axis=1) == k, 1, -1).astype(np.float32).reshape(-1,1)
            class_history[k] = classifier.fit(
                X,
                y_k,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                X_test=X_test,
                y_test=y_test_k,
                verbose=verbose
            )

        full_history = self.class_to_full_history(class_history, y, y_test)

        # return digit history as well if desired
        if return_digit_history:
            return full_history, class_history
        return full_history

    def class_to_full_history(self, class_history, y_train, y_test):
        full_history = {}

        # loss
        for metric in ["train_loss", "test_loss"]:
            histories = [class_history[k][metric] for k in class_history]
            full_history[metric] = np.mean(histories, axis=0).tolist()

        # accuracy
        for split, labels in [("train", y_train), ("test", y_test)]:
            true_classes = np.argmax(labels, axis=1)[:, None] # (samples, 1)
            scores = np.stack(
                [class_history[k][f"{split}_scores"] # (epochs, samples)
                for k in range(self.n_classes)]
            ) # (classes, epochs, samples)
            scores = np.transpose(scores, (2, 0, 1)) # (samples, classes, epochs)

            predicted_classes = np.argmax(scores, axis=1)

            accuracy = np.mean(predicted_classes == true_classes, axis=0)

            full_history[f"{split}_accuracy"] = accuracy.tolist()

        return full_history