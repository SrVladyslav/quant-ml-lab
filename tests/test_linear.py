import numpy as np
import pytest

from src.models import BasicLinearModel, predict, train

TRUE_W = np.array([0.5, -1.5, 0.0])
TRUE_B = 0.3


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2_000, 3))
    y = TRUE_B + X @ TRUE_W + 0.1 * rng.standard_normal(2_000)
    return X, y


def exact_solution(X, y):
    """Closed-form OLS: the exact answer, computed in one step with no training."""
    design = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return beta[1:], beta[0]  # w, b


def test_loss_goes_down(data):
    X, y = data
    losses = train(BasicLinearModel(3), X, y, verbose=True)
    assert losses[-1] < losses[0]


def test_pytorch_matches_exact_solution(data):
    """If gradient descent doesn't reach the exact answer, the training loop is broken."""
    X, y = data
    model = BasicLinearModel(3)
    train(model, X, y)

    w_exact, b_exact = exact_solution(X, y)
    w = model.linear.weight.detach().numpy().ravel()
    b = model.linear.bias.item()

    np.testing.assert_allclose(w, w_exact, atol=1e-3)
    assert b == pytest.approx(b_exact, abs=1e-3)


def test_recovers_true_coefficients(data):
    X, y = data
    model = BasicLinearModel(3)
    train(model, X, y)
    w = model.linear.weight.detach().numpy().ravel()
    np.testing.assert_allclose(w, TRUE_W, atol=0.01)


def test_predict_shape(data):
    X, y = data
    model = BasicLinearModel(3)
    train(model, X, y, epochs=10)
    assert predict(model, X).shape == (len(X),)
