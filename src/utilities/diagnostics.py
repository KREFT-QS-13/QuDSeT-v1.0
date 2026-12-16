"""Optional QDST training diagnostics (activation stats, grad norms, attention entropy)."""

from __future__ import annotations

import math
from collections import defaultdict

import torch
import torch.nn as nn

from src.models.QDST import MAB

# Finer-grained labels aligned with _QDST_COMPONENT_PREFIXES in model_utils.py.
_PARAM_PREFIXES = (
    ('encoder', ('encoder.',)),
    ('context_encoder', ('context_encoder.',)),
    ('branch_fusion', ('branch_fusion.',)),
    ('pma', ('pma.',)),
    ('decoder', ('decoders.', 'pos_enc.')),
)


def _param_label(param_name: str) -> str:
    if param_name.startswith('encoder_blocks.'):
        parts = param_name.split('.')
        if len(parts) > 1 and parts[1].isdigit():
            return f'set_encoder.{parts[1]}'
        return 'set_encoder'
    for label, prefixes in _PARAM_PREFIXES:
        if param_name.startswith(prefixes):
            return label
    return 'other'


def _tensor_stats(x: torch.Tensor) -> dict[str, float]:
    with torch.no_grad():
        xf = x.detach().float()
        return {
            'mean': xf.mean().item(),
            'std': xf.std(unbiased=False).item(),
            'abs_mean': xf.abs().mean().item(),
            'norm': xf.norm().item(),
        }


def _attention_entropy(attn: torch.Tensor) -> float:
    """Mean entropy over batch/heads/queries. attn: (B, H, Q, K)."""
    with torch.no_grad():
        p = attn.detach().float().clamp_min(1e-12)
        ent = -(p * p.log()).sum(dim=-1)  # (B, H, Q)
        return ent.mean().item()


def _iter_activation_modules(model: nn.Module):
    yield 'encoder', model.encoder
    yield 'context_encoder', model.context_encoder
    yield 'branch_fusion', model.branch_fusion
    for i, blk in enumerate(model.encoder_blocks):
        yield f'set_encoder.{i}', blk
    yield 'pma', model.pma
    if hasattr(model, 'decoders'):
        for task_name, decoder in model.decoders.items():
            for attr in ('node_mlp', 'edge_mlp', 'node_cross', 'edge_cross'):
                if hasattr(decoder, attr):
                    yield f'decoder.{task_name}.{attr}', getattr(decoder, attr)


class QDSTDiagnostics:
    """Collect per-epoch activation, gradient, and attention-entropy statistics."""

    def __init__(self, model: nn.Module):
        self._handles: list = []
        self._act_acc: dict[str, list[dict[str, float]]] = defaultdict(list)
        self._attn_acc: dict[str, list[float]] = defaultdict(list)
        self.register(model)

    def register(self, model: nn.Module) -> None:
        self.remove()

        def _act_hook(name: str):
            def hook(_module, _inputs, output):
                tensor = output[0] if isinstance(output, tuple) else output
                if isinstance(tensor, torch.Tensor):
                    self._act_acc[name].append(_tensor_stats(tensor))
            return hook

        for name, module in _iter_activation_modules(model):
            self._handles.append(module.register_forward_hook(_act_hook(name)))

        for name, module in model.named_modules():
            if isinstance(module, MAB):
                self._handles.append(module.register_forward_hook(self._mab_hook(name)))

    def _mab_hook(self, name: str):
        def hook(_module, _inputs, output):
            if not isinstance(output, tuple) or len(output) < 2:
                return
            attn = output[1]
            if isinstance(attn, torch.Tensor) and attn.dim() == 4:
                self._attn_acc[name].append(_attention_entropy(attn))
        return hook

    def collect_grad_norms(self, model: nn.Module) -> None:
        """Call once per training step, after loss.backward()."""
        sq_norms: dict[str, float] = defaultdict(float)
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            label = _param_label(name)
            sq_norms[label] += param.grad.detach().float().pow(2).sum().item()
        if not hasattr(self, '_grad_sq_acc'):
            self._grad_sq_acc: dict[str, list[float]] = defaultdict(list)
        for label, sq in sq_norms.items():
            self._grad_sq_acc[label].append(sq)

    def epoch_summary(self) -> dict:
        def _mean_stats(rows: list[dict[str, float]]) -> dict[str, float]:
            if not rows:
                return {}
            keys = rows[0].keys()
            return {k: sum(r[k] for r in rows) / len(rows) for k in keys}

        grad_norms = {}
        if hasattr(self, '_grad_sq_acc'):
            for label, sq_list in self._grad_sq_acc.items():
                grad_norms[label] = math.sqrt(sum(sq_list) / len(sq_list))

        summary = {
            'activation': {k: _mean_stats(v) for k, v in self._act_acc.items()},
            'grad_norm': grad_norms,
            'attention_entropy': {
                k: sum(v) / len(v) for k, v in self._attn_acc.items() if v
            },
        }
        self.reset_epoch()
        return summary

    def reset_epoch(self) -> None:
        self._act_acc.clear()
        self._attn_acc.clear()
        if hasattr(self, '_grad_sq_acc'):
            self._grad_sq_acc.clear()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def diagnostics_enabled(train_config: dict | None) -> bool:
    return bool((train_config or {}).get('diagnostics', {}).get('enabled', False))
