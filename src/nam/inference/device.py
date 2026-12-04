from __future__ import annotations

import logging
from typing import Any, Optional

import torch

from .backend import Backend, CudaBackend, DirectMLBackend

logger = logging.getLogger("nam.inference.device")

_TENSOR_TO_PATCHED = False
_RESOLVED_CUDA_SUBSTITUTE: Optional["torch.device"] = None
_ORIGINAL_CUDA_IS_AVAILABLE = torch.cuda.is_available
_ORIGINAL_CUDA_GET_RNG_STATE = torch.cuda.random.get_rng_state
_ORIGINAL_CUDA_GET_RNG_STATE_ALL = torch.cuda.random.get_rng_state_all
_ORIGINAL_CUDA_SET_RNG_STATE = torch.cuda.random.set_rng_state
_ORIGINAL_CUDA_SET_RNG_STATE_ALL = torch.cuda.random.set_rng_state_all


def real_cuda_is_available() -> bool:
    """
    The true, unpatched answer to "does this machine have real CUDA" -
    captured once at import time, before patch_cuda_is_available() ever
    has a chance to replace torch.cuda.is_available() with a version
    that also reports True for a DirectML substitute.

    nam's OWN device-resolution code (CudaBackend.is_available, and
    anything that needs to distinguish "real CUDA" from "CUDA-shaped
    but actually DirectML") must call this, never torch.cuda.is_available()
    directly, once patch_cuda_is_available() has run - otherwise
    Device.auto() sees its own patched answer, believes real CUDA
    exists, and tries to build/move tensors onto an actual torch.device
    ("cuda") that was never really compiled in, crashing in
    torch.cuda._lazy_init with "Torch not compiled with CUDA enabled".
    This was a real bug found the hard way: patch_cuda_is_available
    fixed external callers like accelerate correctly, but nam's own
    internal CUDA_BACKEND.is_available() call was reading the same
    patched function and self-deceiving.
    """
    return _ORIGINAL_CUDA_IS_AVAILABLE()

CUDA_BACKEND = CudaBackend()
DIRECTML_BACKEND = DirectMLBackend()

_BACKENDS: tuple = (CUDA_BACKEND, DIRECTML_BACKEND)


def backend_for(torch_device: "torch.device") -> Optional[Backend]:
    for backend in _BACKENDS:
        if backend.targets_this_backend(torch_device):
            return backend
    return None


class Device:
    def __init__(self, torch_device: "torch.device", backend: str):
        self.torch_device = torch_device
        self.backend = backend

    def __repr__(self) -> str:
        return f"Device(backend={self.backend!r}, torch_device={self.torch_device})"

    @property
    def is_gpu(self) -> bool:
        return self.backend in ("cuda", "directml")

    @staticmethod
    def auto() -> "Device":
        if CUDA_BACKEND.is_available():
            logger.info("[nam.inference.device] Using CUDA device.")
            return Device(CUDA_BACKEND.resolve_device(), "cuda")

        torch_device = _resolve_cuda_substitute()
        if torch_device.type == "cpu":
            logger.info("[nam.inference.device] No GPU backend available, using CPU.")
            return Device(torch_device, "cpu")

        logger.info("[nam.inference.device] Using torch-directml device.")
        return Device(torch_device, "directml")

    @staticmethod
    def cpu() -> "Device":
        return Device(torch.device("cpu"), "cpu")

    @staticmethod
    def requested(spec: Any) -> "Device":
        """
        Resolve a device the way a user explicitly asked for it via
        `.to(device)`, honoring that request rather than always deferring
        to auto():

        - "cpu": explicit opt-out. Always real CPU, no DirectML
          substitution.
        - "xpu": treated as "give me a GPU", substituted with DirectML
          (the practical non-CUDA GPU path).
        - "cuda": honored if available. If CUDA isn't actually available,
          falls back to auto()'s cascade with a visible warning rather
          than raising.
        - anything else: passed through to torch.device() as-is, not
          eligible for DirectML substitution.
        """
        device_type = _device_type_of(spec)

        if device_type == "cpu":
            return Device(torch.device("cpu"), "cpu")

        if device_type == "xpu":
            torch_device = _resolve_cuda_substitute()
            if torch_device.type != "cpu":
                logger.info("[nam.inference.device] xpu requested, using torch-directml device.")
                return Device(torch_device, "directml")
            logger.warning(
                "[nam.inference.device] xpu requested but no DirectML backend available; falling back to CPU."
            )
            return Device(torch.device("cpu"), "cpu")

        if device_type == "cuda":
            if CUDA_BACKEND.is_available():
                return Device(CUDA_BACKEND.resolve_device(), "cuda")
            logger.warning(
                "[nam.inference.device] cuda requested but not available; falling back to auto()."
            )
            return Device.auto()

        return Device(torch.device(spec), device_type)


def _device_type_of(spec: Any) -> str:
    if isinstance(spec, torch.device):
        return spec.type
    if isinstance(spec, torch.Tensor):
        return spec.device.type
    return torch.device(spec).type


def _directml_device_lock():
    return DIRECTML_BACKEND.lock()


def _targets_directml(target_device: Any) -> bool:
    return DIRECTML_BACKEND.targets_this_backend(target_device)


def invalidate_directml_device() -> None:
    """
    Clears the process-wide resolved DirectML device cache. The next call to
    _resolve_cuda_substitute() will request a fresh device context from the
    backend, which is required to recover from a TDR (device removal).
    """
    global _RESOLVED_CUDA_SUBSTITUTE
    _RESOLVED_CUDA_SUBSTITUTE = None
    DIRECTML_BACKEND.invalidate()
    _resolve_cuda_substitute()


def _resolve_cuda_substitute() -> "torch.device":
    """
    Process-wide answer to "what does 'cuda' actually mean here, given
    this machine doesn't have real CUDA": computed once via the DirectML
    backend, then reused for every unpatched call site (torch.Tensor.to,
    torch.from_numpy(...).to, etc.) so a module that only ever says
    "cuda"/"cpu" and has no DirectML awareness still ends up with every
    tensor and every parameter on the same real device.
    """
    global _RESOLVED_CUDA_SUBSTITUTE
    if _RESOLVED_CUDA_SUBSTITUTE is None:
        _RESOLVED_CUDA_SUBSTITUTE = DIRECTML_BACKEND.resolve_device() if DIRECTML_BACKEND.is_available() else torch.device("cpu")
    return _RESOLVED_CUDA_SUBSTITUTE


def patch_cuda_is_available() -> None:
    """
    Patches torch.cuda.is_available() to report True whenever a
    DirectML substitute device is what "cuda" actually resolves to on
    this machine (see _resolve_cuda_substitute above) - not real CUDA,
    but the thing every "cuda"-shaped code path in this process ends
    up running on regardless, via patch_tensor_to's redirected_to and
    Device.requested's "cuda" branch.

    Needed because a growing set of libraries (accelerate's device
    resolution, which transformers.TrainingArguments.device delegates
    to; some third-party device-dispatch code) branch directly on
    torch.cuda.is_available() rather than ever calling .to("cuda") -
    so they never pass through any of the .to/.__call__ interception
    points above, and see the real, unmodified answer: False. On a
    DirectML-only machine that makes them default to "cpu" while the
    model's own parameters silently ended up on the DirectML device
    (moved there via Module.to's interception) - a device mismatch
    that plain torch tolerates in places but that HF's own Trainer
    explicitly guards against (raising "Calculated loss must be on
    the original device" the first time the mismatch produces two
    tensors on different devices).

    Only reports True when there is actually a DirectML device to
    substitute with - if _resolve_cuda_substitute() itself falls back
    to real cpu (no DirectML backend available either), this correctly
    still reports False, matching the honest state of the machine.
    """
    original_is_available = torch.cuda.is_available

    def redirected_is_available() -> bool:
        if original_is_available():
            return True
        return _resolve_cuda_substitute().type != "cpu"

    torch.cuda.is_available = redirected_is_available


def patch_cuda_set_device() -> None:
    """
    torch.cuda.set_device ultimately calls torch._C._cuda_setDevice, a
    C-extension binding that plain doesn't exist on a build of torch
    that was never compiled with CUDA support - unlike
    torch.cuda.is_available() (a pure-Python check that fails soft) or
    torch.cuda._lazy_init (which raises a catchable AssertionError),
    this is a hard AttributeError with no fallback path in torch itself.

    Once patch_cuda_is_available() makes torch.cuda.is_available()
    report True for a DirectML substitute, code that used to skip CUDA
    entirely (correctly, on this machine) now legitimately tries to
    call torch.cuda.set_device(...) as part of ordinary CUDA setup
    (accelerate/transformers' TrainingArguments._setup_devices calls it
    unconditionally once it believes CUDA is in play) - and that call
    was never going to succeed here regardless of any patch, because
    the C binding it needs isn't compiled in.

    DirectML has no equivalent concept: torch-directml has no global
    "current device" the way CUDA does, since torch_directml.device(i)
    is used explicitly per .to() call rather than set as an ambient
    default (see Microsoft's own docs - there is no torch_directml.set_device).
    So the correct behavior is a no-op whenever the requested device
    is the CUDA-shaped one that's actually a DirectML substitute,
    exactly mirroring _patch_pin_memory's shape below - and to call
    through to the real, original set_device for a genuine CUDA
    device, in case this ever runs on a machine that actually has one
    (real_cuda_is_available() distinguishes the two, never the patched
    torch.cuda.is_available()).
    """
    original_set_device = torch.cuda.set_device

    def guarded_set_device(device=None) -> None:
        if not real_cuda_is_available():
            return
        original_set_device(device)

    torch.cuda.set_device = guarded_set_device


def patch_cuda_random() -> None:
    """
    torch.cuda.random.get_rng_state()/get_rng_state_all() (and their
    set_* counterparts) call _lazy_init() just like set_device does -
    same hard failure as patch_cuda_set_device documents above, for
    the same underlying reason (patch_cuda_is_available made
    is_available() report True, so Trainer._save_rng_state's own
    `if torch.cuda.is_available():` guard now legitimately runs code
    that assumes real CUDA).

    There is no DirectML equivalent of a CUDA generator's internal
    state to actually snapshot - torch_directml exposes no RNG-state
    API the way torch.cuda.random does, so this can't forward to a
    real substitute the way patch_tensor_to substitutes a DirectML
    device for a "cuda" tensor request. The honest behavior is a
    placeholder: get_rng_state()/get_rng_state_all() return an empty
    ByteTensor (or a one-element list of one, for the *_all() variant)
    rather than None, since _save_rng_state stores the result directly
    into a dict it torch.save()'s to disk, and any later
    resume-from-checkpoint code expects a real tensor object there,
    not None - set_rng_state()/set_rng_state_all() correspondingly
    become no-ops. Net effect: CUDA-RNG reproducibility across a
    resumed checkpoint isn't meaningful on this machine regardless of
    what this patch does (there is no real CUDA generator running),
    but the CPU/Python/NumPy RNG state saved alongside it (untouched
    by this patch) still is - so resume is not fully deterministic for
    the DirectML compute path specifically, same class of limitation
    as _patch_untyped_storage's tied-weights note above, not a new one
    introduced here.
    """
    def guarded_get_rng_state(device="cuda"):
        if not real_cuda_is_available():
            return torch.ByteTensor()
        return _ORIGINAL_CUDA_GET_RNG_STATE(device)

    def guarded_get_rng_state_all():
        if not real_cuda_is_available():
            return [torch.ByteTensor()]
        return _ORIGINAL_CUDA_GET_RNG_STATE_ALL()

    def guarded_set_rng_state(new_state, device="cuda"):
        if not real_cuda_is_available():
            return
        _ORIGINAL_CUDA_SET_RNG_STATE(new_state, device)

    def guarded_set_rng_state_all(new_states):
        if not real_cuda_is_available():
            return
        _ORIGINAL_CUDA_SET_RNG_STATE_ALL(new_states)

    torch.cuda.random.get_rng_state = guarded_get_rng_state
    torch.cuda.random.get_rng_state_all = guarded_get_rng_state_all
    torch.cuda.random.set_rng_state = guarded_set_rng_state
    torch.cuda.random.set_rng_state_all = guarded_set_rng_state_all
    torch.cuda.get_rng_state = guarded_get_rng_state
    torch.cuda.get_rng_state_all = guarded_get_rng_state_all
    torch.cuda.set_rng_state = guarded_set_rng_state
    torch.cuda.set_rng_state_all = guarded_set_rng_state_all


def patch_tensor_to() -> None:
    """
    Patches torch.Tensor.to so that any code asking for "cuda" (as a
    string, a torch.device, or a dtype-carrying device kwarg) when CUDA
    isn't actually available gets silently redirected to the same
    resolved substitute device (DirectML or CPU) that Device.auto() and
    Device.requested() already use for modules - so a plain
    tensor.to(device="cuda") call in module code that never mentions
    DirectML still ends up consistent with wherever that module's
    parameters actually live.
    """
    global _TENSOR_TO_PATCHED
    if _TENSOR_TO_PATCHED:
        return
    _TENSOR_TO_PATCHED = True

    original_to = torch.Tensor.to

    def redirected_to(self, *args, **kwargs):
        new_args = list(args)
        if new_args and _is_cuda_request(new_args[0]) and not CUDA_BACKEND.is_available():
            new_args[0] = _resolve_cuda_substitute()
        elif "device" in kwargs and _is_cuda_request(kwargs["device"]) and not CUDA_BACKEND.is_available():
            kwargs["device"] = _resolve_cuda_substitute()

        target_device = new_args[0] if new_args else kwargs.get("device")
        backend = backend_for(target_device) if target_device is not None else None
        if backend is not None:
            remaining_args = new_args[1:]
            # target_device is about to be forwarded POSITIONALLY as
            # move_tensor's own torch_device parameter - if it came from
            # kwargs["device"] rather than args[0] (i.e. this was a
            # kwargs-only call like tensor.to(device=..., dtype=...),
            # which is how transformers.Trainer._prepare_input calls it),
            # kwargs still has that same device sitting in it and would
            # get passed a SECOND time as the device= keyword, producing
            # "got (torch.device, device=torch.device)" - a duplicate
            # argument TypeError from the real Tensor.to underneath.
            # Popping it here whenever it wasn't already consumed out of
            # args (new_args stays non-empty and unchanged when the
            # device came in positionally) keeps both call shapes correct.
            remaining_kwargs = dict(kwargs)
            if not new_args:
                remaining_kwargs.pop("device", None)
            return backend.move_tensor(self, target_device, original_to, *remaining_args, **remaining_kwargs)

        return original_to(self, *new_args, **kwargs)

    torch.Tensor.to = redirected_to


def _is_cuda_request(spec: Any) -> bool:
    if spec is None:
        return False
    if isinstance(spec, (torch.dtype, int, float, bool)):
        return False
    try:
        return _device_type_of(spec) == "cuda"
    except (TypeError, RuntimeError):
        return False
