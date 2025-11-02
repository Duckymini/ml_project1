import numpy as np


# ---- MSE and MAE ---- #
def compute_loss_MSE(y, tx, w):
    """Calculate the loss using MSE.

    Args:
        y: numpy array of shape=(N, )
        tx: numpy array of shape=(N,2)
        w: numpy array of shape=(2,). The vector of model parameters.

    Returns:
        the value of the MSE loss (a scalar), corresponding to the input parameters w.
    """
    e = y - np.dot(tx, w)
    return 1 / (2 * y.size) * (e @ e)


def compute_loss_MAE(y, tx, w):
    """Calculate the loss using MAE.

    Args:
        y: numpy array of shape=(N, )
        tx: numpy array of shape=(N,2)
        w: numpy array of shape=(2,). The vector of model parameters.

    Returns:
        the value of the MAE loss (a scalar), corresponding to the input parameters w.
    """
    return np.mean(np.abs(y - tx @ w))


# ---- Linear Regression ---- #


def compute_gradient(y, tx, w):
    """Computes the gradient at w.

    Args:
        y: numpy array of shape=(N, )
        tx: numpy array of shape=(N,2)
        w: numpy array of shape=(2, ). The vector of model parameters.

    Returns:
        An numpy array of shape (2, ) (same shape as w), containing the gradient of the loss at w.
    """
    return (-1 / y.size) * tx.T @ (y - tx @ w)


def mean_squared_error_gd(y, tx, initial_w, max_iters, gamma):
    """The Gradient Descent (GD) algorithm.

    Args:
        y: numpy array of shape=(N, )
        tx: numpy array of shape=(N,2)
        initial_w: numpy array of shape=(2, ). The initial guess (or the initialization) for the model parameters
        max_iters: a scalar denoting the total number of iterations of GD
        gamma: a scalar denoting the stepsize

    Returns:
        losses: a list of length max_iters containing the loss value (scalar) for each iteration of GD
        ws: a list of length max_iters + 1 containing the model parameters as numpy arrays of shape (2, ),
            for each iteration of GD (as well as the final weights)
    """
    w = initial_w
    for _ in range(max_iters):
        gradient = compute_gradient(y, tx, w)
        w -= gamma * gradient
    loss = compute_loss_MSE(y, tx, w)
    return w, loss


def mean_squared_error_sgd(y, tx, initial_w, max_iters, gamma):
    """The Stochastic Gradient Descent algorithm (SGD). With standard mini-batch size 1

    Args:
        y: numpy array of shape=(N, )
        tx: numpy array of shape=(N,2)
        initial_w: numpy array of shape=(2, ). The initial guess (or the initialization) for the model parameters
        max_iters: a scalar denoting the total number of iterations of SGD
        gamma: a scalar denoting the stepsize

    Returns:
        w: the last computed weights
        loss: the last computed loss

    """
    w = initial_w
    for n in range(max_iters):
        if n % 10000 == 0:
            print(n)
        for i in range(len(y)):
            xi = tx[i : i + 1]
            yi = y[i : i + 1]
            gradient = compute_gradient(yi, xi, w)
            w -= gamma * gradient
    loss = compute_loss_MSE(y, tx, w)
    return w, loss


def mean_squared_error_sgd_2(y, tx, initial_w, max_iters, gamma):
    """True Stochastic Gradient Descent algorithm (SGD).
    Randomly selects one sample at each iteration.

    Args:
        y: numpy array of shape=(N, )
        tx: numpy array of shape=(N,2)
        initial_w: numpy array of shape=(2, ). The initial guess (or the initialization) for the model parameters
        max_iters: a scalar denoting the total number of iterations of SGD
        gamma: a scalar denoting the stepsize

    Returns:
        w: the last computed weights
        loss: the last computed loss

    """
    w = initial_w.copy()
    n_samples = len(y)

    for n in range(max_iters):
        if n % 10000 == 0:
            print(f"Iteration {n}")

        # Randomly select one sample
        random_idx = np.random.randint(0, n_samples)
        xi = tx[random_idx : random_idx + 1]
        yi = y[random_idx : random_idx + 1]

        # Compute gradient for this single sample
        gradient = compute_gradient(yi, xi, w)

        # Update weights
        w -= gamma * gradient

    # Compute final loss on entire dataset
    loss = compute_loss_MSE(y, tx, w)
    return w, loss


# ---- Least Squares ---- #


def least_squares(y, tx):
    """Calculate the least squares solution.

    Args:
        y: numpy array of shape (N,), N is the number of samples.
        tx: numpy array of shape (N,D), D is the number of features.

    Returns:
        w: optimal weights, numpy array of shape(D,), D is the number of features.
        loss: mse loss scalar.
    """
    w = np.linalg.inv(tx.T @ tx) @ tx.T @ y
    loss = compute_loss_MSE(y, tx, w)
    return w, loss


# ---- Ridge Regression ---- #


def ridge_regression(y, tx, lambda_):
    """Implement ridge regression.

    Args:
        y: numpy array of shape (N,), N is the number of samples.
        tx: numpy array of shape (N,D), D is the number of features.
        lambda_: scalar.

    Returns:
        w: optimal weights, numpy array of shape(D,), D is the number of features.
        loss: scalar
    """
    N, D = tx.shape
    # Solve (X^T X + 2 N λ I) w = X^T y without forming explicit matrix inverse
    mat = tx.T @ tx + 2 * N * lambda_ * np.eye(D)
    w = np.linalg.solve(mat, tx.T @ y)
    loss = compute_loss_MSE(y, tx, w)
    return w, loss


# ---- Logistic Regression ---- #


def sigmoid(t):
    """apply sigmoid function on t.

    Args:
        t: scalar or numpy array

    Returns:
        scalar or numpy array
    """
    return (1.0 + np.exp(-t)) ** (-1)


def compute_log_loss(y, tx, w):
    """compute the cost by negative log likelihood.

    Args:
        y:  shape=(N, 1)
        tx: shape=(N, D)
        w:  shape=(D, 1)

    Returns:
        a non-negative loss
    """
    assert y.shape[0] == tx.shape[0]
    assert tx.shape[1] == w.shape[0]

    linear = tx @ w
    return np.mean(np.logaddexp(0.0, linear) - y * linear)


def compute_log_gradient(y, tx, w):
    """compute the gradient of logistic loss.

    Args:
        y:  shape=(N, 1)
        tx: shape=(N, D)
        w:  shape=(D, 1)

    Returns:
        a vector of shape (D, 1)
    """
    return 1 / y.shape[0] * tx.T @ (sigmoid(tx @ w) - y)


def logistic_regression(y, tx, initial_w, max_iters, gamma):
    """Logistic regression using gradient descent.

    Args:
        y: shape=(N,), binary labels.
        tx: shape=(N, D), design matrix.
        initial_w: shape=(D,), starting weights.
        max_iters: scalar, number of gradient steps.
        gamma: scalar, learning rate.

    Returns:
        w: shape=(D,), optimized weights.
        loss: scalar, data log-loss evaluated at w.
    """
    w = initial_w
    for _ in range(max_iters):
        gradient = compute_log_gradient(y, tx, w)
        w -= gamma * gradient
    loss = compute_log_loss(y, tx, w)
    return w, loss


def reg_logistic_regression(y, tx, lambda_, initial_w, max_iters, gamma):
    """Regularized logistic regression using gradient descent.

    Args:
        y: shape=(N,), binary labels.
        tx: shape=(N, D), design matrix.
        lambda_: scalar, strength of regularization.
        initial_w: shape=(D,), starting weights.
        max_iters: scalar, number of gradient steps.
        gamma: scalar, learning rate.
        reg_type: string, type of regularization ('l1' or 'l2', default='l2').

    Returns:
        w: shape=(D,), optimized weights.
        loss: scalar, data log-loss evaluated at w.
    """
    w = initial_w.copy()
    for n in range(max_iters):
        if (n + 1) % 10 == 0 or n == 0:
            print("Iteration {}/{}".format(n + 1, max_iters))
        gradient = compute_log_gradient(y, tx, w)
        gradient += 2 * lambda_ * w
        w -= gamma * gradient
    loss = compute_log_loss(y, tx, w)
    return w, loss


def reg_logistic_regression_lasso(y, tx, lambda_, initial_w, max_iters, gamma):
    """Regularized logistic regression using gradient descent.

    Args:
        y: shape=(N,), binary labels.
        tx: shape=(N, D), design matrix.
        lambda_: scalar, strength of regularization.
        initial_w: shape=(D,), starting weights.
        max_iters: scalar, number of gradient steps.
        gamma: scalar, learning rate.
        reg_type: string, type of regularization ('l1' or 'l2', default='l2').

    Returns:
        w: shape=(D,), optimized weights.
        loss: scalar, data log-loss evaluated at w.
    """
    w = initial_w.copy()
    for n in range(max_iters):
        if (n + 1) % 10 == 0 or n == 0:
            print("Iteration {}/{}".format(n + 1, max_iters))
        gradient = compute_log_gradient(y, tx, w)
        gradient += lambda_ * np.sign(w)
        w -= gamma * gradient
    loss = compute_log_loss(y, tx, w)
    return w, loss


# ---- Metrics ---- #


def compute_accuracy(y, y_pred):
    """Compute the accuracy of predictions.

    Args:
        y: numpy array of shape (N,), true binary labels.
        y_pred: numpy array of shape (N,), predicted binary labels.

    Returns:
        accuracy: scalar, the accuracy of predictions.
    """
    return np.mean(y == y_pred)


def compute_f1_score(y, y_pred):
    """Compute the F1 score of predictions.

    Args:
        y: numpy array of shape (N,), true binary labels.
        y_pred: numpy array of shape (N,), predicted binary labels.

    Returns:
        f1_score: scalar, the F1 score of predictions.
    """
    tp = np.sum((y == 1) & (y_pred == 1))
    fp = np.sum((y == -1) & (y_pred == 1))
    fn = np.sum((y == 1) & (y_pred == -1))

    if tp + fp == 0 or tp + fn == 0:
        return 0.0

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)

    if precision + recall == 0:
        return 0.0

    return 2 * (precision * recall) / (precision + recall)
