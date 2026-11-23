r"""Option C (Quantum Ablation): Shallow Data-Reuploading VQC with Local Pauli-Z Observables.

Grounded in Thanasilp, Wang, Cerezo & Holmes (Nature Communications, 2024):
- Restricts qubit count to trainable regime (`n_qubits` in {4, 8, 12})
- Uses scaled angle + pairwise ZZ entangling feature map (`ZZFeatureMap`-style)
- Measures strictly LOCAL single-qubit `<Z_i>` observables rather than global `<Z^{\otimes n}>`
  to avoid exponential concentration and measurement-induced barren plateaus.
- Uses PennyLane's native vectorized PyTorch backpropagation over `(Batch, n_qubits)` tensors.
"""

from __future__ import annotations

from typing import Tuple
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalObservableVQCFusion(nn.Module):
    """Hybrid Variational Quantum Circuit multimodal fusion module."""

    def __init__(
        self,
        token_dim: int = 32,
        num_modalities: int = 5,
        n_qubits: int = 8,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.num_modalities = num_modalities
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Compress multimodal tokens into bounded [-pi/2, pi/2] angles to prevent kernel wrap-around
        self.pre_net = nn.Sequential(
            nn.Linear(token_dim * num_modalities + num_modalities, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Linear(48, n_qubits),
            nn.Tanh(),
        )

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def _vqc_qnode(inputs: torch.Tensor, weights: torch.Tensor):
            # ZZFeatureMap-style encoding (Hadamard + RZ + nearest-neighbor ZZ interaction)
            for q in range(n_qubits):
                qml.Hadamard(wires=q)
                qml.RZ(np.pi * inputs[..., q], wires=q)
            for q in range(n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
                qml.RZ(0.5 * np.pi * inputs[..., q] * inputs[..., q + 1], wires=q + 1)
                qml.CNOT(wires=[q, q + 1])

            # Shallow hardware-efficient variational ansatz
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))

            # Strictly local Pauli-Z expectation values <Z_q> in [-1, 1]
            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

        self._qnode = _vqc_qnode
        weight_shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)
        # Small initialization around identity avoids initial barren plateau trap
        self.q_weights = nn.Parameter(0.05 * torch.randn(weight_shape))

        self.post_net = nn.Linear(n_qubits, token_dim)
        self.res_proj = nn.Linear(token_dim, token_dim)
        self.norm = nn.LayerNorm(token_dim)

    def forward(
        self,
        tokens: torch.Tensor,
        mod_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse `(B, T, M, D)` tokens via VQC into `(B, T, D)` + `(B, T, M)` salience weights."""
        bsz, max_t, num_m, dim = tokens.shape
        flat_tok = tokens.reshape(bsz * max_t, num_m, dim)
        flat_mask = mod_mask.reshape(bsz * max_t, num_m)

        flat_concat = torch.cat([flat_tok.reshape(bsz * max_t, num_m * dim), flat_mask], dim=-1)
        angles = self.pre_net(flat_concat)  # (B*T, n_qubits) in [-1, 1]

        q_expvals = self._qnode(angles, self.q_weights)
        q_tensor = torch.stack(q_expvals, dim=-1).to(dtype=tokens.dtype)  # (B*T, n_qubits)

        denom = flat_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_tok = (flat_tok * flat_mask.unsqueeze(-1)).sum(dim=1) / denom
        fused = self.norm(self.post_net(q_tensor) + self.res_proj(mean_tok))

        tok_norms = flat_tok.norm(dim=-1) + 0.25 * flat_mask
        salience = F.softmax(tok_norms, dim=-1)
        return fused.reshape(bsz, max_t, dim), salience.reshape(bsz, max_t, num_m)
