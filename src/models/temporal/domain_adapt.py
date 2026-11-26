"""Deep CORAL (Correlation Alignment) for Western -> Indian unsupervised domain adaptation."""

from __future__ import annotations

import torch


def coral_alignment_loss(source_repr: torch.Tensor, target_repr: torch.Tensor) -> torch.Tensor:
    """Align mean and second-order covariance between source and unlabeled target embeddings."""
    n_s, dim = source_repr.shape
    n_t, _ = target_repr.shape
    if n_s < 2 or n_t < 2:
        return torch.tensor(0.0, device=source_repr.device)

    mean_s = source_repr.mean(dim=0, keepdim=True)
    mean_t = target_repr.mean(dim=0, keepdim=True)
    mean_diff = torch.mean((mean_s - mean_t) ** 2)

    cent_s = source_repr - mean_s
    cent_t = target_repr - mean_t
    cov_s = (cent_s.T @ cent_s) / (n_s - 1)
    cov_t = (cent_t.T @ cent_t) / (n_t - 1)

    cov_diff = torch.sum((cov_s - cov_t) ** 2) / (4.0 * dim * dim)
    return mean_diff + cov_diff
