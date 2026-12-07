"""Basic linear model in PyTorch: y_hat = X @ w + b

The simplest model in the repo, and the baseline every deeper model
(MLP, LSTM...) has to beat on the same data.

Theory: notes/01-statistics/regression.md
"""

import numpy as np
import torch
from torch import nn


class BasicLinearModel(nn.Module):
    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_features, 1)  # Holds weights w and bias b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)  # (n, 1) -> (n, )


def train(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 1_000,
    lr: float = 0.05,
    verbose: bool = False,
) -> list[float]:
    """
    Train with mean squared error + Adam. Returns the loss per epoch.

    X and y must be the TRAINING slice only (split by date before calling this)
    """

    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    losses = []

    print("[TRAINING]")
    model.train()

    for idx in range(epochs):
        # 1) Reset the gradients from the previous step
        optimizer.zero_grad()
        # 2) Forward pass + error
        loss = loss_fn(model(X_t), y_t)
        # 3) Compute the gradients
        loss.backward()
        # 4) Update the weights and bias
        optimizer.step()
        loss_item = loss.item()
        losses.append(loss_item)
        if verbose:
            print(f"[EPOCH {idx}]: loss -> {loss_item}")

    print("[EVALUATION]")
    model.eval()
    return losses


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.tensor(X, dtype=torch.float32)).numpy()
