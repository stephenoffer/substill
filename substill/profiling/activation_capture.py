"""Branchwise hook engine.

Captures activations at every :class:`~substill.autodetect.BranchSpec` and
either (a) accumulates them into per-branch covariances for profiling,
or (b) exposes them through a dict-like context manager for use during
training.

Covariance accumulation is delegated to
:class:`asd.profiling.activation_capture.CovarianceAccumulator` — no
reimplementation. The new logic here is branch-aware hooking: for a
fused linear like GPT-2 ``c_attn``, the same module is hooked once and
its output is split into Q/K/V slices for three separate accumulators.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
import torch.nn as nn
from torch import Tensor

from ..autodetect import BranchSpec
from ..util.batches import run, to_device

VALID_SOURCES = ("output", "delta", "branch")


class CovarianceAccumulator:
    """Accumulate channel-wise covariance in ``O(C^2)`` memory.

    Two aggregation modes control how spatial activations are reduced
    before the outer product:

    ``mode="per_pixel"`` (default):
        Treat each spatial position as a sample in the C-dim channel
        space. Adjacent pixels share large receptive fields and are
        not i.i.d., so the raw ``B * H * W`` sample count overstates
        the effective sample size and biases the top eigenvalues
        upward. Sub-sampling spatial positions with
        ``spatial_subsample`` keeps every k-th pixel per image.

    ``mode="gap"``:
        Average over ``(H, W)`` first, then accumulate outer
        products. Measures covariance of spatial means rather than
        of the channel distribution at a pixel.

    Accumulation device defaults to the input activation's device.
    Pass ``device="cpu"`` to force CPU if GPU memory is tight.

    ``source`` is a metadata tag (``"output"``, ``"delta"``,
    ``"branch"``) describing what the accumulator is being fed. The
    math is source-agnostic; the tag travels with the profile so the
    loss side can refuse to mix a delta profile with an output-basis
    loss.
    """

    def __init__(
        self,
        num_channels: int,
        device: str | None = None,
        mode: str = "per_pixel",
        spatial_subsample: int = 1,
        source: str = "output",
    ):
        if mode not in ("per_pixel", "gap"):
            raise ValueError(f"mode must be 'per_pixel' or 'gap', got {mode!r}")
        if spatial_subsample < 1:
            raise ValueError(
                f"spatial_subsample must be >= 1, got {spatial_subsample}"
            )
        if source not in VALID_SOURCES:
            raise ValueError(f"source must be one of {VALID_SOURCES}, got {source!r}")
        self.num_channels = num_channels
        self.device = device
        self.mode = mode
        self.spatial_subsample = spatial_subsample
        self.source = source
        self.n = 0
        self.sum_x: Tensor | None = None
        self.sum_xx: Tensor | None = None

    def _ensure_buffers(self, act: Tensor) -> None:
        if self.sum_x is not None:
            return
        dev = self.device if self.device is not None else act.device
        self.device = dev
        self.sum_x = torch.zeros(self.num_channels, device=dev, dtype=torch.float64)
        self.sum_xx = torch.zeros(
            self.num_channels, self.num_channels, device=dev, dtype=torch.float64,
        )

    def update(self, activation: Tensor) -> None:
        """Update the accumulator with a batch of activations.

        Accepts shape ``(B, C, H, W)``, ``(B, T, C)``, or ``(B, C)``.
        """
        act = activation.detach().float()

        if act.dim() == 4:
            if self.mode == "gap":
                act = act.mean(dim=(2, 3))
            else:
                if self.spatial_subsample > 1:
                    act = act[:, :, :: self.spatial_subsample, :: self.spatial_subsample]
                act = act.permute(0, 2, 3, 1).reshape(-1, act.shape[1])
        elif act.dim() == 3:
            act = act.reshape(-1, act.shape[-1])

        self._ensure_buffers(act)
        act = act.to(dtype=torch.float64, device=self.device)
        batch_size = act.shape[0]

        self.n += batch_size
        self.sum_x += act.sum(dim=0)
        self.sum_xx += act.T @ act

    def finalize(self) -> Tensor:
        """Return the ``(C, C)`` covariance matrix."""
        if self.sum_x is None or self.n == 0:
            return torch.zeros(self.num_channels, self.num_channels)
        mean = self.sum_x / self.n
        cov = self.sum_xx / self.n - mean.unsqueeze(1) * mean.unsqueeze(0)
        # Symmetrize: float64 accumulation drifts by a few ULPs and
        # torch.linalg.eigh complains on non-Hermitian inputs.
        cov = 0.5 * (cov + cov.T)
        return cov.float().cpu()

    @property
    def mean(self) -> Tensor:
        if self.sum_x is None or self.n == 0:
            return torch.zeros(self.num_channels)
        return (self.sum_x / self.n).float().cpu()



def _residual_shortcut(module: nn.Module) -> Callable[[Tensor], Tensor]:
    """Return a callable applying the block's residual shortcut.

    Handles:

    - torchvision ``BasicBlock`` / ``Bottleneck``: ``module.downsample``
      is either ``None`` (identity) or a ``Sequential``. Stride or
      channel mismatch on the first block of stages 2-4 needs the
      downsample applied before subtracting.
    - SlimNet ``BasicBlock`` / ``Bottleneck``: ``module.shortcut`` is
      always a ``Sequential``, empty for identity or populated for
      stride/channel change. ``shortcut(x)`` works for both.
    - Anything else (GPT-2 block, generic residual module): identity
      fallback. Delta subtraction is then ``output - input``, which
      assumes the block's shortcut is identity in the residual stream
      (true for standard transformer blocks).
    """
    if hasattr(module, "downsample"):
        ds = module.downsample
        if ds is None:
            return lambda x: x
        return ds
    if hasattr(module, "shortcut"):
        return module.shortcut
    return lambda x: x


class ActivationCaptureEngine:
    """Register forward hooks on specified layers to accumulate covariance.

    ``source`` controls what the hook accumulates:

    ``"output"`` (default):
        The module's forward output.
    ``"delta"``:
        ``output - shortcut(input)``, the residual update the block
        actually computes, stripped of the identity path. For
        transformer blocks (identity residual) this is
        ``output - input``. For ResNet blocks with a downsample, the
        downsample is applied first so shape and stride match.
    ``"branch"``:
        Same tensor as ``"output"``. The tag is intended for hooks
        attached to a branch sub-module (for example ``block.attn``
        or ``block.mlp``). The engine does not rewire
        ``layer_names``; the caller passes the branch module names
        directly.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_names: list[str],
        covariance_mode: str = "per_pixel",
        spatial_subsample: int = 1,
        accumulator_device: str | None = None,
        source: str = "output",
    ):
        if source not in VALID_SOURCES:
            raise ValueError(f"source must be one of {VALID_SOURCES}, got {source!r}")
        self.model = model
        self.layer_names = layer_names
        self.covariance_mode = covariance_mode
        self.spatial_subsample = spatial_subsample
        self.accumulator_device = accumulator_device
        self.source = source
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._accumulators: dict[str, CovarianceAccumulator] = {}
        self._initialized: set[str] = set()
        self._shortcuts: dict[str, Callable[[Tensor], Tensor]] = {}

    def accumulator(self, name: str) -> CovarianceAccumulator | None:
        """Return the accumulator for ``name``, or ``None`` if none fired."""
        return self._accumulators.get(name)

    def _make_hook(self, name: str):
        source = self.source

        def hook_fn(module, input, output):
            if source == "delta":
                x_in = input[0] if isinstance(input, tuple) else input
                shortcut = self._shortcuts.get(name)
                if shortcut is None:
                    shortcut = _residual_shortcut(module)
                    self._shortcuts[name] = shortcut
                with torch.no_grad():
                    act = output - shortcut(x_in)
            else:
                act = output

            if name not in self._initialized:
                num_channels = act.shape[1] if act.dim() == 4 else act.shape[-1]
                self._accumulators[name] = CovarianceAccumulator(
                    num_channels,
                    device=self.accumulator_device,
                    mode=self.covariance_mode,
                    spatial_subsample=self.spatial_subsample,
                    source=source,
                )
                self._initialized.add(name)
            self._accumulators[name].update(act)

        return hook_fn

    def register_hooks(self) -> None:
        for name in self.layer_names:
            module = self.model.get_submodule(name)
            if self.source == "delta":
                self._shortcuts[name] = _residual_shortcut(module)
            hook = module.register_forward_hook(self._make_hook(name))
            self._hooks.append(hook)

    def run(self, dataloader: Iterable, device: str = "cpu") -> dict[str, CovarianceAccumulator]:
        """Run the model on ``dataloader`` (images, or ``(images, labels)`` pairs)."""
        self.model.eval()
        self.model.to(device)
        self.register_hooks()
        try:
            with torch.no_grad():
                for batch in dataloader:
                    x = batch[0] if isinstance(batch, (tuple, list)) else batch
                    self.model(x.to(device))
        finally:
            self.cleanup()
        return self._accumulators

    def cleanup(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()



def _get_module(root: nn.Module, path: str) -> nn.Module:
    cur = root
    for p in path.split("."):
        if not hasattr(cur, p):
            raise KeyError(f"module path not found on {type(root).__name__}: {path!r}")
        cur = getattr(cur, p)
    return cur


def _as_output_tensor(out) -> Tensor:
    """Pull the activation tensor out of a module's forward output.

    Transformer block outputs are often tuples ``(hidden, *attn_stuff)``.
    """
    if isinstance(out, Tensor):
        return out
    if isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], Tensor):
        return out[0]
    raise TypeError(f"hook received unexpected output type: {type(out).__name__}")


def _slice_last(x: Tensor, sl: tuple[int, int] | None) -> Tensor:
    if sl is None:
        return x
    a, b = sl
    return x[..., a:b]


def _channel_count(x: Tensor) -> int:
    return int(x.shape[-1])


# -- Profiling engine ---------------------------------------------------


class BranchCaptureEngine:
    """Drive a calibration dataloader and accumulate per-branch covariances.

    Usage::

        engine = BranchCaptureEngine(model, branches)
        accumulators = engine.run(dataloader, device="cuda")
        # accumulators[branch.name] -> CovarianceAccumulator
    """

    def __init__(
        self,
        model: nn.Module,
        branches: Iterable[BranchSpec],
        *,
        accumulator_device: str | None = None,
    ) -> None:
        self.model = model
        self.branches: list[BranchSpec] = list(branches)
        self._device = accumulator_device
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._accumulators: dict[str, CovarianceAccumulator] = {}

        # Group branches by module_path so each module is hooked once.
        self._by_module: dict[str, list[BranchSpec]] = {}
        for b in self.branches:
            self._by_module.setdefault(b.module_path, []).append(b)

    def register_hooks(self) -> None:
        self._handles.clear()
        for module_path, specs in self._by_module.items():
            module = _get_module(self.model, module_path)
            hook = self._make_hook(module, specs)
            self._handles.append(module.register_forward_hook(hook))

    def _make_hook(
        self, module: nn.Module, specs: list[BranchSpec]
    ) -> Callable:
        def hook(mod, inputs, output):
            for spec in specs:
                if spec.hook_point == "input":
                    if not inputs:
                        continue
                    x = inputs[0]
                    if not isinstance(x, Tensor):
                        continue
                elif spec.kind == "block.residual":
                    x = _as_output_tensor(output)
                else:
                    x = _as_output_tensor(output)
                sliced = _slice_last(x, spec.slice)
                acc = self._accumulators.get(spec.name)
                if acc is None:
                    acc = CovarianceAccumulator(
                        num_channels=_channel_count(sliced),
                        device=self._device,
                        source="branch" if spec.kind != "block.residual" else "output",
                    )
                    self._accumulators[spec.name] = acc
                acc.update(sliced.detach())

        return hook

    def cleanup(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def run(
        self,
        dataloader,
        *,
        device: str | torch.device = "cpu",
    ) -> dict[str, CovarianceAccumulator]:
        self.register_hooks()
        try:
            self.model.eval()
            self.model.to(device)
            with torch.no_grad():
                for batch in dataloader:
                    run(self.model, to_device(batch, device))
        finally:
            self.cleanup()
        return dict(self._accumulators)

    def accumulator(self, name: str) -> CovarianceAccumulator:
        return self._accumulators[name]


# -- Capture context manager (training-time hidden collection) ----------


class BranchHiddenCapture:
    """Context manager that collects branch activations during a forward pass.

    After the forward pass, ``self[branch_name]`` holds the captured
    tensor (possibly sliced). Intended for use inside the training loop
    where both teacher and student are run once per batch.
    """

    def __init__(
        self,
        model: nn.Module,
        branches: Iterable[BranchSpec],
        *,
        detach: bool = False,
    ) -> None:
        self.model = model
        self.branches: list[BranchSpec] = list(branches)
        self.detach = detach
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._state: dict[str, Tensor] = {}
        self._by_module: dict[str, list[BranchSpec]] = {}
        for b in self.branches:
            self._by_module.setdefault(b.module_path, []).append(b)

    def __enter__(self) -> BranchHiddenCapture:
        self._state.clear()
        for module_path, specs in self._by_module.items():
            module = _get_module(self.model, module_path)
            hook = self._make_hook(specs)
            self._handles.append(module.register_forward_hook(hook))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _make_hook(self, specs: list[BranchSpec]) -> Callable:
        def hook(mod, inputs, output):
            for spec in specs:
                if spec.hook_point == "input":
                    if not inputs:
                        continue
                    x = inputs[0]
                    if not isinstance(x, Tensor):
                        continue
                else:
                    x = _as_output_tensor(output)
                sliced = _slice_last(x, spec.slice)
                if self.detach:
                    sliced = sliced.detach()
                self._state[spec.name] = sliced

        return hook

    def __getitem__(self, name: str) -> Tensor:
        return self._state[name]

    def __contains__(self, name: str) -> bool:
        return name in self._state

    def keys(self):
        return self._state.keys()

    def values(self):
        return [self._state[b.name] for b in self.branches if b.name in self._state]

    def items(self):
        return self._state.items()


__all__ = [
    "BranchCaptureEngine",
    "BranchHiddenCapture",
    "CovarianceAccumulator",
]
