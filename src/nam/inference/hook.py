from __future__ import annotations

import contextlib
import logging
import threading
import weakref
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from nam.project import Project

from .device import Device, patch_tensor_to, patch_cuda_is_available, patch_cuda_set_device, patch_cuda_random, backend_for

logger = logging.getLogger("nam.inference.hook")

_HOOK_INSTALLED = False
_ORIGINAL_EVAL = None
_ORIGINAL_CALL = None
_ORIGINAL_TO = None

_STATES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_STATES_LOCK = threading.Lock()


class _ModuleState:
    def __init__(self):
        self.device_model = None
        self.requested_device = None


def _state_for(module: "nn.Module") -> _ModuleState:
    with _STATES_LOCK:
        state = _STATES.get(module)
        if state is None:
            state = _ModuleState()
            _STATES[module] = state
        return state


def _build_device_model(module: "nn.Module", state: _ModuleState) -> None:
    if state.device_model is None:
        device = state.requested_device if state.requested_device is not None else Device.auto()
        backend = backend_for(device.torch_device)
        module_device = backend.move_module(module, device.torch_device, _ORIGINAL_TO) if backend is not None \
            else _ORIGINAL_TO(module, device.torch_device)
        _ORIGINAL_EVAL(module_device)
        state.device_model = device


def _move_to_device(value: Any, target_device: "torch.device") -> Any:
    """
    Recurses into the containers HF modules actually pass as call
    arguments/kwargs (lists/tuples of tensors, and one level of dict -
    e.g. a `past_key_values` legacy cache is a tuple-of-tuples-of-
    tensors, `cache_position`/`attention_mask`/`position_ids` are plain
    tensors) so nothing reaches _ORIGINAL_CALL still sitting on its
    original device. Any object this doesn't recognize (ints, None,
    strings, arbitrary cache/config objects) is returned unchanged -
    this only ever moves actual Tensors.
    """
    if isinstance(value, torch.Tensor):
        return value.to(target_device)
    if isinstance(value, tuple):
        return tuple(_move_to_device(v, target_device) for v in value)
    if isinstance(value, list):
        return [_move_to_device(v, target_device) for v in value]
    if isinstance(value, dict):
        return {k: _move_to_device(v, target_device) for k, v in value.items()}
    return value


def _run_on_device(module: "nn.Module", state: _ModuleState, inputs: tuple, kwargs: dict) -> Any:
    """
    Moves BOTH positional inputs and keyword arguments onto the
    module's resolved device before calling through. Modern torch/HF
    code calls submodules almost entirely by keyword (attention_mask=,
    position_ids=, cache_position=, past_key_values=, ...) - leaving
    kwargs unmoved means those tensors stay on their original device/
    dtype while the module itself lives on the DirectML/CUDA device,
    which torch's own ops often tolerate (broadcasting against a CPU
    scalar, etc.) but DirectML's kernel dispatcher does not: it
    surfaces as opaque, misleading errors (e.g. a causal-mask fill
    "cannot be converted... without overflow") that look like a dtype
    bug in the model rather than the real cause, an unmoved kwarg
    tensor. Positional inputs alone are not enough to cover this.

    Respects the CALLER's ambient grad mode rather than forcing
    torch.no_grad() unconditionally. This hook patches nn.Module.__call__
    globally - every module call in the process goes through here,
    not just inference call sites - so unconditionally disabling grad
    silently broke autograd for every training step (a real bug found
    the hard way: forward passes "succeeded" under no_grad, `loss` came
    back with no grad_fn at all, and loss.backward() failed with
    "element 0 of tensors does not require grad and does not have a
    grad_fn" - not because of anything downstream, but because nothing
    in the whole forward pass had built a graph in the first place).
    A caller that wants no_grad (e.g. nam.inference.Model.infer, or any
    inference code already wrapped in torch.no_grad()) still gets it,
    because torch.is_grad_enabled() reflects that ambient context - this
    only stops ADDING no_grad on top of a caller (like
    transformers.Trainer) that is deliberately running with grad enabled.
    """
    target_device = state.device_model.torch_device
    backend = backend_for(target_device)

    moved_inputs = [_move_to_device(t, target_device) for t in inputs]
    moved_kwargs = {k: _move_to_device(v, target_device) for k, v in kwargs.items()}

    grad_context = contextlib.nullcontext() if torch.is_grad_enabled() else torch.no_grad()

    if backend is not None:
        with backend.lock():
            with grad_context:
                try:
                    return _ORIGINAL_CALL(module, *moved_inputs, **moved_kwargs)
                except RuntimeError as e:
                    raise backend.wrap_call_error(module, moved_inputs, target_device, e) from e

    with grad_context:
        return _ORIGINAL_CALL(module, *moved_inputs, **moved_kwargs)


def _patched_to(self, *args, **kwargs):
    device_spec = args[0] if args else kwargs.get("device")
    if device_spec is None:
        return _ORIGINAL_TO(self, *args, **kwargs)

    try:
        resolved = Device.requested(device_spec)
    except (TypeError, RuntimeError):
        return _ORIGINAL_TO(self, *args, **kwargs)

    state = _state_for(self)
    state.requested_device = resolved
    state.device_model = None

    remaining_args = args[1:] if args else ()
    remaining_kwargs = {k: v for k, v in kwargs.items() if k != "device"}
    backend = backend_for(resolved.torch_device)
    if backend is not None:
        return backend.move_module(self, resolved.torch_device, _ORIGINAL_TO, *remaining_args, **remaining_kwargs)
    return _ORIGINAL_TO(self, resolved.torch_device, *remaining_args, **remaining_kwargs)


def _patched_eval(self, *args, **kwargs):
    result = _ORIGINAL_EVAL(self, *args, **kwargs)
    state = _state_for(self)
    _build_device_model(self, state)
    return result


def _patched_call(self, *inputs, **kwargs):
    state = _state_for(self)
    _build_device_model(self, state)
    return _run_on_device(self, state, inputs, kwargs)


def install(project: Project) -> None:
    global _HOOK_INSTALLED, _ORIGINAL_EVAL, _ORIGINAL_CALL, _ORIGINAL_TO

    if _HOOK_INSTALLED:
        return
    _HOOK_INSTALLED = True

    _ORIGINAL_EVAL = nn.Module.eval
    _ORIGINAL_CALL = nn.Module.__call__
    _ORIGINAL_TO = nn.Module.to

    nn.Module.eval = _patched_eval
    nn.Module.__call__ = _patched_call
    nn.Module.to = _patched_to

    patch_tensor_to()
    patch_cuda_is_available()
    patch_cuda_set_device()
    patch_cuda_random()

    logger.info("[nam.inference.hook] Installed.")
