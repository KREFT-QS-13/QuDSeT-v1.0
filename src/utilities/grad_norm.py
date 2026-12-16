"""GradNorm: adaptive multitask loss balancing (Chen et al., 2018)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# Raw value whose softplus equals 1.0, so weights start uniform at 1.0.
_SOFTPLUS_UNIT = math.log(math.e - 1.0)


# Shared layers used for the "lite" GradNorm signal: the set-aggregation stack
# (branch fusion + set encoder + PMA) that feeds every task decoder. Excludes the
# heavy CNN image encoder so the per-task second-order gradients stay cheap.
_SHARED_LITE_PREFIXES = ('branch_fusion.', 'encoder_blocks.', 'pma.')


def grad_norm_config(train_config: dict | None) -> dict:
    """Parse GradNorm settings from train.loss.grad_norm."""
    loss_cfg = (train_config or {}).get('loss', {})
    gn = loss_cfg.get('grad_norm', {})
    return {
        'enabled': bool(gn.get('enabled', False)),
        'alpha': float(gn.get('alpha', 1.5)),
        'weight_lr': float(gn.get('weight_lr', 0.025)),
        'update_interval': max(1, int(gn.get('update_interval', 1))),
        'shared_parameters': str(gn.get('shared_parameters', gn.get('shared_params', 'all'))),
        'meta_grad_clip': float(gn.get('meta_grad_clip', 1.0)),
        'freeze_warmup': bool(gn.get('freeze_warmup', True)),
    }


def iter_shared_parameters(model: nn.Module, mode: str = 'all'):
    """Parameters used to measure per-task gradient norms.

    mode='all'  -> every trainable parameter except the per-task decoders.
    mode='lite' -> only the set-aggregation layers that feed all decoders
                   (branch_fusion + set encoder + PMA), skipping the CNN encoder.
    """
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if mode == 'all':
            if name.startswith('decoders.'):
                continue
            yield param
        elif mode == 'lite':
            if any(name.startswith(prefix) for prefix in _SHARED_LITE_PREFIXES):
                yield param
        else:
            raise ValueError(f"Unknown grad_norm shared_parameters mode: {mode!r}")


def shared_parameters(model: nn.Module, mode: str = 'all') -> list[nn.Parameter]:
    return list(iter_shared_parameters(model, mode))


class GradNormBalancer:
    """
    Learn per-task loss weights so gradient norms on shared weights stay balanced.

    On an update step:
      1. Update task weights to match target grad-norm ratios (GradNorm meta-loss).
      2. Backprop the weighted task sum through the model with the updated weights.
    On non-update steps (update_interval > 1) the expensive meta-loss is skipped and
    the most recent task weights are reused, so the step costs the same as plain
    multitask training.
    """

    def __init__(
        self,
        task_names: list[str],
        alpha: float = 1.5,
        weight_lr: float = 0.025,
        device: torch.device | None = None,
        update_interval: int = 1,
        shared_parameters_mode: str = 'all',
        meta_grad_clip: float = 1.0,
        freeze_epochs: int = 0,
        renorm_eps: float = 1e-2,
    ):
        if len(task_names) < 2:
            raise ValueError('GradNorm requires at least two tasks')
        self.task_names = list(task_names)
        self.alpha = float(alpha)
        self.device = device or torch.device('cpu')
        self.num_tasks = len(self.task_names)
        self.update_interval = max(1, int(update_interval))
        self.shared_parameters_mode = shared_parameters_mode
        self.meta_grad_clip = float(meta_grad_clip)
        self.freeze_epochs = max(0, int(freeze_epochs))
        self.renorm_eps = float(renorm_eps)

        # Optimize an unconstrained raw parameter; the effective task weights are
        # softplus(raw) so they can never go negative (a negative weight would tell
        # the model to *maximize* that task's loss, which caused past divergences).
        self._raw_weights = nn.Parameter(
            torch.full(
                (self.num_tasks,), _SOFTPLUS_UNIT, device=self.device, dtype=torch.float32
            )
        )
        self.weight_optimizer = optim.Adam([self._raw_weights], lr=weight_lr)

        self._initial_losses: torch.Tensor | None = None
        self._step = 0
        self._epoch = 0
        self._shared_params: list[nn.Parameter] | None = None

    @property
    def initial_losses_set(self) -> bool:
        return self._initial_losses is not None

    def bind_model(self, model: nn.Module) -> None:
        """Cache the shared-parameter list once so we don't rebuild it every batch."""
        self._shared_params = shared_parameters(model, self.shared_parameters_mode)
        if not self._shared_params:
            raise RuntimeError(
                f'GradNorm: no shared parameters found for mode={self.shared_parameters_mode!r}'
            )

    def _shared_params_for(self, model: nn.Module) -> list[nn.Parameter]:
        if self._shared_params is None:
            self.bind_model(model)
        return self._shared_params

    def set_epoch(self, epoch: int) -> None:
        """Track the current epoch so weight updates can be frozen during LR warmup."""
        self._epoch = int(epoch)

    @property
    def _frozen(self) -> bool:
        return self._epoch < self.freeze_epochs

    def _current_weights(self) -> torch.Tensor:
        """Positive task weights (softplus), renormalized to sum to ``num_tasks``.

        The renormalization denominator is clamped to ``renorm_eps`` so the scaling
        factor can never blow up by dividing by a near-zero sum.
        """
        weights = F.softplus(self._raw_weights)
        denom = weights.sum().clamp_min(self.renorm_eps)
        return weights * (self.num_tasks / denom)

    def weight_dict(self) -> dict[str, float]:
        with torch.no_grad():
            weights = self._current_weights()
            return {
                name: float(weights[i].item())
                for i, name in enumerate(self.task_names)
            }

    def _grad_norm_meta_loss(
        self,
        task_losses: list[torch.Tensor],
        shared_params: list[nn.Parameter],
    ) -> torch.Tensor:
        weights = self._current_weights()
        grad_norms = []
        for i, loss_i in enumerate(task_losses):
            weighted = weights[i] * loss_i
            grads = torch.autograd.grad(
                weighted,
                shared_params,
                retain_graph=True,
                create_graph=True,
                allow_unused=True,
            )
            flat = [g.reshape(-1) for g in grads if g is not None]
            if flat:
                grad_norms.append(torch.norm(torch.cat(flat)))
            else:
                grad_norms.append(torch.zeros((), device=loss_i.device, dtype=loss_i.dtype))

        grad_norms = torch.stack(grad_norms)
        avg_grad_norm = grad_norms.detach().mean()

        loss_values = torch.stack([loss_i.detach() for loss_i in task_losses])
        if self._initial_losses is None:
            self._initial_losses = loss_values.clone()

        loss_ratios = loss_values / self._initial_losses.clamp_min(1e-8)
        rel_rates = loss_ratios / loss_ratios.mean().clamp_min(1e-8)
        target_norms = avg_grad_norm * (rel_rates ** self.alpha)
        return torch.abs(grad_norms - target_norms).sum()

    def _update_task_weights(
        self,
        ordered_losses: list[torch.Tensor],
        shared_params: list[nn.Parameter],
    ) -> None:
        self.weight_optimizer.zero_grad(set_to_none=True)
        meta_loss = self._grad_norm_meta_loss(ordered_losses, shared_params)
        # retain_graph so the shared forward graph survives for the model backward
        # that the training loop runs on the returned weighted loss.
        meta_loss.backward(retain_graph=True)
        if self.meta_grad_clip > 0:
            torch.nn.utils.clip_grad_norm_([self._raw_weights], self.meta_grad_clip)
        self.weight_optimizer.step()

    def compute_weighted_loss(
        self,
        model: nn.Module,
        task_losses: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Optionally run the GradNorm weight update, then return the model loss to backprop.

        task_losses: scalar loss tensor per task name (with computation graph).
        The weight update runs every ``update_interval`` calls (and only after the
        warmup-freeze window); in between, the last task weights are reused.
        """
        shared_params = self._shared_params_for(model)
        ordered_losses = [task_losses[name] for name in self.task_names]

        if not self._frozen and self._step % self.update_interval == 0:
            self._update_task_weights(ordered_losses, shared_params)
        self._step += 1

        with torch.no_grad():
            weights = self._current_weights()
        weighted_loss = sum(weights[i] * ordered_losses[i] for i in range(self.num_tasks))
        float_losses = {name: float(task_losses[name].item()) for name in self.task_names}
        return weighted_loss, float_losses
