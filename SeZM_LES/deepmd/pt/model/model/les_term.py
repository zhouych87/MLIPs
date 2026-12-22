# SPDX-License-Identifier: LGPL-3.0-or-later
"""LES (Latent Ewald Summation) long-range augmentation for the DPA4/SeZM model.

This module implements the "Plan A" end-to-end integration of LES
(https://github.com/ChengUCB/les, Cheng et al., npj Comput. Mater. 11, 80
(2025)) into the DeePMD-kit DPA4/SeZM energy model:

    E_total = E_SR(descriptor) + E_lr(q(descriptor), positions, cell)

The latent charges q are predicted from the per-atom invariant descriptor
(the l=0 readout that also feeds the fitting net) by a small MLP built here.
The Ewald summation itself is delegated to the ``les`` library's
``Ewald_vectorized`` module through the ``Les`` wrapper, which is parameter
free when ``use_atomwise=False`` and ``latent_charges`` are passed explicitly.

Design notes
------------
* The charge MLP is built eagerly in ``__init__`` (the ``les`` library's own
  ``Atomwise`` head builds its parameters lazily inside ``forward``, which
  would make them appear only after the optimizer is constructed).
* Phantom atoms (mixed-nloc rectangular padding, ``atype < 0``) are masked
  out of the charges, so they contribute neither energy nor force.
* The Ewald sum runs in float64 for numerical robustness; the charge MLP
  runs in the descriptor dtype (float32) and the charges are cast afterwards.
* ``E_lr`` is a per-frame energy; it is added to the reduced energy in
  ``SeZMModel.core_compute`` and differentiated with respect to both the
  ``edge_vec`` leaf (charge-mediated contribution, flows through the standard
  edge-force scatter) and a dedicated ``coord`` leaf (direct Ewald position
  contribution).
* Virial of the LES term is not implemented; keep the virial loss weight at
  zero when training with LES enabled.
"""

from typing import Any

import torch
from torch import nn


class LESTerm(nn.Module):
    """Long-range electrostatic energy term based on latent Ewald summation.

    Parameters
    ----------
    desc_dim
        Dimension of the per-atom invariant descriptor (charge MLP input).
    config
        LES configuration dictionary. Recognized keys:
        ``sigma`` (Gaussian width / Ewald splitting, default 1.0),
        ``dl`` (reciprocal-space resolution, default 2.0),
        ``N_max`` (integer k-grid extent, default 10; must satisfy
        ``N_max >= max_i |a_i| / dl`` for every cell seen at runtime),
        ``is_periodic`` (default True; all structures in one batch must
        share the same boundary condition),
        ``remove_self_interaction`` (default True),
        ``n_layers`` / ``n_hidden`` / ``add_linear_nn`` /
        ``output_scaling_factor`` (charge-MLP options, defaults follow the
        ``les`` library: 3, [32, 16], True, 0.1).
    """

    def __init__(self, desc_dim: int, config: dict[str, Any] | None = None):
        super().__init__()
        try:
            from les import Les
            from les.module.blocks import Dense, build_mlp
        except ImportError as e:
            raise ImportError(
                "The `les` package is required for the DPA4/SeZM LES "
                "long-range term. Install it with "
                "`pip install -e git+https://github.com/ChengUCB/les.git#egg=les`."
            ) from e

        cfg = dict(config or {})
        self.sigma = float(cfg.get("sigma", 1.0))
        self.dl = float(cfg.get("dl", 2.0))
        self.n_max = int(cfg.get("N_max", 10))
        self.is_periodic = bool(cfg.get("is_periodic", True))
        self.remove_self_interaction = bool(cfg.get("remove_self_interaction", True))
        n_layers = int(cfg.get("n_layers", 3))
        n_hidden = cfg.get("n_hidden", [32, 16])
        add_linear_nn = bool(cfg.get("add_linear_nn", True))
        self.output_scaling_factor = float(cfg.get("output_scaling_factor", 0.1))
        if isinstance(n_hidden, int):
            n_hidden = [n_hidden] * (n_layers - 1)
        else:
            n_hidden = [int(h) for h in n_hidden]

        if not self.is_periodic:
            raise NotImplementedError(
                "DPA4+LES currently supports the periodic (is_periodic=True) "
                "Ewald implementation only."
            )

        # Eagerly built charge MLP: desc (n, desc_dim) -> q (n, 1).
        # Mirrors the `les` library's Atomwise head (same defaults) so the
        # initial charge scale matches published LES fits.
        self.charge_mlp: nn.Module = build_mlp(
            n_in=desc_dim,
            n_out=1,
            n_hidden=n_hidden,
            n_layers=n_layers,
            bias=True,
        )
        if add_linear_nn:
            self.charge_linear: nn.Module | None = Dense(desc_dim, 1, bias=True)
        else:
            self.charge_linear = None

        # Parameter-free Ewald engine. Charges are passed explicitly, so
        # `use_atomwise` stays off and no lazy module is created.
        self.les = Les(
            les_arguments={
                "sigma": self.sigma,
                "dl": self.dl,
                "N_max": self.n_max,
                "is_periodic": self.is_periodic,
                "remove_self_interaction": self.remove_self_interaction,
                "use_atomwise": False,
            }
        )

    def predict_charges(
        self,
        descriptor: torch.Tensor,
        real_atom: torch.Tensor,
    ) -> torch.Tensor:
        """Predict masked latent charges.

        Parameters
        ----------
        descriptor
            Per-atom invariant descriptor with shape ``(nf, nloc, C)``.
        real_atom
            Boolean physical-atom mask with shape ``(nf, nloc)``.

        Returns
        -------
        torch.Tensor
            Latent charges with shape ``(nf, nloc)`` in float64; phantom
            atoms carry exactly zero charge.
        """
        # Cast the (float64) descriptor to the charge MLP's weight dtype so
        # the matmul runs in the model precision (float32) by default.
        mlp_dtype = next(self.charge_mlp.parameters()).dtype
        descriptor = descriptor.to(mlp_dtype)
        q = self.charge_mlp(descriptor)
        if self.charge_linear is not None:
            q = q + self.charge_linear(descriptor)
        q = q * self.output_scaling_factor
        q = q.squeeze(-1) * real_atom.to(q.dtype)
        return q.to(torch.float64)

    def forward(
        self,
        descriptor: torch.Tensor,
        coord: torch.Tensor,
        box: torch.Tensor,
        real_atom: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the per-frame long-range energy.

        Parameters
        ----------
        descriptor
            Per-atom invariant descriptor with shape ``(nf, nloc, C)``,
            differentiable through the descriptor graph (``edge_vec`` leaf).
        coord
            Local-atom coordinates with shape ``(nf, nloc, 3)``; must be an
            autograd leaf so the direct Ewald force can be obtained.
        box
            Simulation cell with shape ``(nf, 9)`` or ``(nf, 3, 3)``.
        real_atom
            Boolean physical-atom mask with shape ``(nf, nloc)``.

        Returns
        -------
        torch.Tensor
            ``E_lr`` with shape ``(nf,)`` in float64.
        """
        nf, nloc = coord.shape[:2]
        if box.dim() == 2 and box.shape[-1] == 9:
            box = box.view(nf, 3, 3)
        q = self.predict_charges(descriptor, real_atom)
        positions = coord.to(torch.float64).reshape(nf * nloc, 3)
        batch = torch.repeat_interleave(
            torch.arange(nf, device=coord.device), nloc
        )
        cell = box.to(torch.float64)
        out = self.les(
            positions=positions,
            cell=cell,
            latent_charges=q.reshape(-1),
            batch=batch,
            compute_energy=True,
        )
        e_lr = out["E_lr"]
        if e_lr.dim() == 2:  # (nf, 1) -> (nf,)
            e_lr = e_lr.squeeze(-1)
        return e_lr
