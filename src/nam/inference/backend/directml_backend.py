from __future__ import annotations

import contextlib
import importlib.util
import logging
import threading
import time
from typing import Callable, Optional

import torch

from ._base import Backend

logger = logging.getLogger("nam.inference.backend.directml")

_DIRECTML_UNSUPPORTED_DTYPES = {
    torch.float64: torch.float32,
    torch.int64: torch.int32,
    torch.bool: torch.uint8,
}


class DirectMLBackend(Backend):
    """
    torch-directml is not safe for concurrent submission from multiple
    threads, has several unsupported dtypes/layouts, and its errors are
    frequently opaque ("unknown error", "resource deadlock would occur").
    This backend centralizes every DirectML-specific workaround nam
    applies so hook.py and device.py can stay backend-agnostic.
    """

    name = "directml"

    def __init__(self):
        self._device_lock: Optional[threading.RLock] = None
        self._resolved_device: Optional["torch.device"] = None

    def is_available(self) -> bool:
        return self._try_directml() is not None

    def resolve_device(self) -> "torch.device":
        if self._resolved_device is None:
            device = self._try_directml()
            if device is None:
                raise RuntimeError("[nam.inference.backend.directml] torch-directml is not available")
            self._resolved_device = device
        return self._resolved_device

    def invalidate(self) -> None:
        """
        Clears the resolved device cache. The next resolve_device() call
        requests a fresh device context from the backend, required to
        recover from a TDR (device removal).
        """
        self._resolved_device = None
        self.resolve_device()

    def targets_this_backend(self, torch_device: "torch.device") -> bool:
        return getattr(torch_device, "type", None) == "privateuseone"

    def lock(self):
        """
        torch-directml's device context is not safe for concurrent
        submission from multiple threads: nam's background threads (e.g.
        an export/probe thread) and the orchestrator's batch-processing
        threads can both move tensors/modules onto the DirectML device
        at the same moment, and the driver surfaces that race as an
        opaque "resource deadlock would occur" RuntimeError rather than
        serializing internally. Route every DirectML-bound device
        transfer through one process-wide lock so only one thread ever
        talks to the device at a time. Reentrant because nn.Module.to()
        recurses into per-parameter Tensor.to() calls on the same thread.
        """
        if self._device_lock is None:
            self._device_lock = threading.RLock()
        return self._device_lock

    def move_module(self, module: "torch.nn.Module", torch_device: "torch.device", original_to: Callable, *args, **kwargs) -> "torch.nn.Module":
        with self.lock():
            return original_to(module, torch_device, *args, **kwargs)

    def move_tensor(self, tensor: "torch.Tensor", torch_device: "torch.device", original_to: Callable, *args, **kwargs) -> "torch.Tensor":
        with self.lock():
            try:
                return original_to(tensor, torch_device, *args, **kwargs)
            except RuntimeError:
                return self._to_directml_via_cpu_roundtrip(tensor, torch_device, original_to)

    def wrap_call_error(self, module: "torch.nn.Module", inputs: tuple, target_device: "torch.device", error: Exception) -> Exception:
        shapes = [
            f"Tensor(shape={tuple(t.shape)}, dtype={t.dtype})" if isinstance(t, torch.Tensor) else repr(t)
            for t in inputs
        ]
        return RuntimeError(
            f"[nam.inference.backend.directml] DirectML call failed in {module.__class__.__name__}: "
            f"inputs={shapes}. {self.memory_report(target_device)}. Original error: {error}"
        )

    def memory_report(self, target_device: "torch.device") -> str:
        try:
            import torch_directml
            idx = target_device.index if target_device.index is not None else 0
            return f"torch_directml.gpu_memory(device={idx})={torch_directml.gpu_memory(idx)}"
        except Exception as e:
            return f"<gpu_memory unavailable: {e!r}>"

    def patch_process_wide_gaps(self) -> None:
        _patch_directml_gaps()

    # -- internals -----------------------------------------------------

    def _directml_installed(self) -> bool:
        return importlib.util.find_spec("torch_directml") is not None

    def _try_directml(self) -> Optional["torch.device"]:
        if not self._directml_installed():
            return None

        try:
            import torch_directml
        except Exception as e:
            logger.warning(f"[nam.inference.backend.directml] torch-directml is installed but failed to import: {e}")
            return None

        try:
            if not torch_directml.is_available():
                return None
        except Exception:
            pass

        try:
            device = torch_directml.device()
        except Exception as e:
            logger.warning(f"[nam.inference.backend.directml] torch-directml present but device() failed: {e}")
            return None

        self.patch_process_wide_gaps()
        return device

    def _to_directml_via_cpu_roundtrip(self, tensor: "torch.Tensor", target_device: "torch.device", original_to: Callable) -> "torch.Tensor":
        """
        Some tensor dtypes (float64, int64, bool) and non-contiguous
        layouts are not accepted directly by torch-directml's
        copy/allocate path and fail with an opaque "unknown error"
        instead of a clear dtype error. Route around it: bring the
        tensor to CPU and to a DirectML-friendly dtype first, then
        perform the device move as a second, simpler step.
        """
        cpu_tensor = tensor.detach().cpu().contiguous()

        substitute_dtype = _DIRECTML_UNSUPPORTED_DTYPES.get(cpu_tensor.dtype)
        if substitute_dtype is not None:
            logger.warning(
                f"[nam.inference.backend.directml] dtype {cpu_tensor.dtype} unsupported on DirectML; "
                f"using {substitute_dtype} instead for this tensor."
            )
            cpu_tensor = cpu_tensor.to(substitute_dtype)

        try:
            moved = original_to(cpu_tensor, target_device)
        except RuntimeError as first_error:
            moved = None
            for attempt in range(2):
                time.sleep(0.05 * (attempt + 1))
                try:
                    moved = original_to(cpu_tensor, target_device)
                    logger.warning(
                        f"[nam.inference.backend.directml] DirectML copy succeeded on retry {attempt + 1} "
                        f"for Tensor(shape={tuple(cpu_tensor.shape)}, dtype={cpu_tensor.dtype}) "
                        f"after an initial failure - likely a transient driver fault."
                    )
                    break
                except RuntimeError:
                    continue

            if moved is None:
                numel = cpu_tensor.numel()
                nbytes = cpu_tensor.element_size() * numel
                raise RuntimeError(
                    f"[nam.inference.backend.directml] DirectML copy failed even after dtype/contiguity "
                    f"roundtrip and retries: Tensor(shape={tuple(cpu_tensor.shape)}, dtype={cpu_tensor.dtype}, "
                    f"numel={numel}, approx_bytes={nbytes}, requires_grad={tensor.requires_grad}). "
                    f"This is likely a DirectML device-level fault (VRAM exhaustion or driver fault) "
                    f"rather than a dtype/layout issue. Original error: {first_error}"
                ) from first_error

        if tensor.requires_grad:
            moved.requires_grad_(True)
        return moved


def _patch_sdp_backends() -> None:
    """
    Force PyTorch to disable memory-efficient and flash attention backends globally,
    preventing DirectML's C++ kernel dispatcher from calling buggy MemEffAttention paths.
    """
    with contextlib.suppress(Exception):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def patch_sdpa() -> None:
    """
    torch-directml has no fused scaled_dot_product_attention kernel; the
    call reaches DirectML's op dispatcher anyway and fails with an opaque
    "unknown error" or MemEffAttention crash. Replace SDPA with the standard
    unfused softmax(QK^T/sqrt(d) + mask)V computation, with device alignment
    and CPU fallbacks for heavy allocations.
    """
    import math
    import torch.nn.functional as F

    original_sdpa = F.scaled_dot_product_attention

    def manual_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
        target_device = query.device
        key = _align_to_device(key, target_device)
        value = _align_to_device(value, target_device)
        if attn_mask is not None:
            attn_mask = _align_to_device(attn_mask, target_device)

        head_dim = query.shape[-1]
        softmax_scale = scale if scale is not None else 1.0 / math.sqrt(head_dim)

        scores = torch.matmul(query, key.transpose(-2, -1)) * softmax_scale

        if is_causal:
            Tq, Tk = query.shape[-2], key.shape[-2]
            causal_mask = torch.triu(torch.ones(Tq, Tk, dtype=torch.uint8, device=target_device), diagonal=1)
            scores = scores.masked_fill(causal_mask != 0, float("-inf"))

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask

        probs = F.softmax(scores, dim=-1)
        if dropout_p > 0.0:
            probs = F.dropout(probs, p=dropout_p)

        return torch.matmul(probs, value)

    def guarded_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
        on_directml = any(
            isinstance(t, torch.Tensor) and t.device.type == "privateuseone" for t in (query, key, value)
        )
        if not on_directml:
            return original_sdpa(
                query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
            )
        try:
            return manual_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale)
        except RuntimeError as e:
            logger.warning(
                f"[nam.inference.backend.directml] DirectML SDPA computation failed ({e}). "
                f"Falling back to CPU for this attention layer."
            )
            target_dev = query.device if isinstance(query, torch.Tensor) else torch.device("cpu")
            q_cpu = query.cpu() if isinstance(query, torch.Tensor) else query
            k_cpu = key.cpu() if isinstance(key, torch.Tensor) else key
            v_cpu = value.cpu() if isinstance(value, torch.Tensor) else value
            mask_cpu = attn_mask.cpu() if isinstance(attn_mask, torch.Tensor) else attn_mask

            res_cpu = manual_sdpa(q_cpu, k_cpu, v_cpu, attn_mask=mask_cpu, dropout_p=dropout_p, is_causal=is_causal, scale=scale)
            return res_cpu.to(target_dev)

    F.scaled_dot_product_attention = guarded_sdpa
    torch.nn.functional.scaled_dot_product_attention = guarded_sdpa


def patch_dropout() -> None:
    """
    torch-directml's native dropout kernel is flaky - same class of
    intermittent, unexplained failures as SDPA and raw tensor.to(). Swap
    in the standard inverted-dropout formula (rand_like, compare, mul,
    div - all ops DirectML handles reliably) whenever the input tensor is
    on the DirectML device, for both the functional call and nn.Dropout's
    module form. CPU/CUDA calls pass through to the native kernel
    untouched.
    """
    import torch.nn.functional as F

    original_functional_dropout = F.dropout

    def manual_dropout(x: "torch.Tensor", p: float = 0.5) -> "torch.Tensor":
        if p <= 0.0:
            return x
        keep_prob = 1.0 - p
        mask = (torch.rand_like(x) < keep_prob).to(x.dtype)
        return x * mask / keep_prob

    def guarded_functional_dropout(input, p=0.5, training=True, inplace=False):
        if not training or p == 0.0:
            return input
        if isinstance(input, torch.Tensor) and input.device.type == "privateuseone":
            return manual_dropout(input, p)
        return original_functional_dropout(input, p=p, training=training, inplace=inplace)

    F.dropout = guarded_functional_dropout
    torch.nn.functional.dropout = guarded_functional_dropout

    original_module_forward = torch.nn.Dropout.forward

    def guarded_module_forward(self, input: "torch.Tensor") -> "torch.Tensor":
        if not self.training or self.p == 0.0:
            return input
        if isinstance(input, torch.Tensor) and input.device.type == "privateuseone":
            return manual_dropout(input, self.p)
        return original_module_forward(self, input)

    torch.nn.Dropout.forward = guarded_module_forward


_DIRECTML_PATCHED = False


def patch_masked_fill() -> None:
    """
    torch-directml's masked_fill kernel cannot reliably write a
    torch.finfo(dtype).min fill value (e.g. ~-3.4e38 for float32)
    against a bool mask on-device - it surfaces as an opaque
    "value cannot be converted to type uint8_t without overflow",
    which looks like a dtype-substitution gap (see
    _DIRECTML_UNSUPPORTED_DTYPES above) but isn't: this fires even when
    every input tensor already arrived on-device with the correct
    dtype (e.g. HF's _prepare_4d_causal_attention_mask_with_cache_position
    building a causal mask via torch.full(..., device=cache_position.device)
    - a direct constructor call nam's Tensor.to patch never sees, so
    there is no dtype-substitution point to intervene at before the
    op itself runs).

    Same shape as patch_sdpa's guarded_sdpa: try the native DirectML
    kernel first (cheap, and correct whenever it happens to work), fall
    back to a CPU roundtrip on RuntimeError. The fallback runs through
    a custom autograd.Function (_MaskedFillCPUFallback below) rather
    than a plain .detach().cpu() roundtrip - detaching would silently
    sever the autograd graph at this op, which is invisible during the
    forward pass itself but breaks loss.backward() for anything
    downstream (exactly the failure this masked-fill call sits inside
    during training: causal_mask feeds attention scores feeds the
    loss). The Function's backward routes the incoming gradient back
    through the masked positions (zeroed, matching masked_fill's real
    gradient w.r.t. its input) and back onto the original device, so
    training through a DirectML-triggered fallback works the same as
    a call that happened to succeed natively.
    """
    original_masked_fill = torch.Tensor.masked_fill
    original_masked_fill_ = torch.Tensor.masked_fill_

    class _MaskedFillCPUFallback(torch.autograd.Function):
        @staticmethod
        def forward(ctx, self_tensor, mask, value):
            target_device = self_tensor.device
            self_cpu = self_tensor.detach().cpu()
            mask_is_tensor = isinstance(mask, torch.Tensor)
            mask_cpu = mask.detach().cpu() if mask_is_tensor else mask
            value_cpu = value.detach().cpu() if isinstance(value, torch.Tensor) else value

            result_cpu = original_masked_fill(self_cpu, mask_cpu, value_cpu)

            ctx.target_device = target_device
            ctx.mask_is_tensor = mask_is_tensor
            if mask_is_tensor:
                ctx.save_for_backward(mask_cpu)
            return result_cpu.to(target_device)

        @staticmethod
        def backward(ctx, grad_output):
            grad_cpu = grad_output.detach().cpu()
            if ctx.mask_is_tensor:
                # masked_fill's gradient w.r.t. its input is the incoming
                # gradient with the filled positions zeroed - the fill
                # value is a constant, so no gradient flows through it.
                (mask_cpu,) = ctx.saved_tensors
                grad_cpu = grad_cpu.masked_fill(mask_cpu, 0.0)
            grad_self = grad_cpu.to(ctx.target_device)
            return grad_self, None, None

    def _cpu_fallback_masked_fill(self, mask, value):
        if torch.is_grad_enabled() and self.requires_grad:
            return _MaskedFillCPUFallback.apply(self, mask, value)

        self_cpu = self.detach().cpu()
        mask_cpu = mask.detach().cpu() if isinstance(mask, torch.Tensor) else mask
        value_cpu = value.detach().cpu() if isinstance(value, torch.Tensor) else value
        result_cpu = original_masked_fill(self_cpu, mask_cpu, value_cpu)
        return result_cpu.to(self.device)

    def guarded_masked_fill(self, mask, value):
        if self.device.type != "privateuseone":
            return original_masked_fill(self, mask, value)
        try:
            return original_masked_fill(self, mask, value)
        except RuntimeError as e:
            logger.warning(
                f"[nam.inference.backend.directml] native masked_fill failed on-device "
                f"(Tensor(shape={tuple(self.shape)}, dtype={self.dtype})); falling back to a "
                f"CPU roundtrip. Original error: {e}"
            )
            return _cpu_fallback_masked_fill(self, mask, value)

    def guarded_masked_fill_(self, mask, value):
        if self.device.type != "privateuseone":
            return original_masked_fill_(self, mask, value)
        try:
            return original_masked_fill_(self, mask, value)
        except RuntimeError as e:
            logger.warning(
                f"[nam.inference.backend.directml] native masked_fill_ failed on-device "
                f"(Tensor(shape={tuple(self.shape)}, dtype={self.dtype})); falling back to a "
                f"CPU roundtrip. Original error: {e}"
            )
            fallback_result = _cpu_fallback_masked_fill(self, mask, value)
            return self.copy_(fallback_result)

    torch.Tensor.masked_fill = guarded_masked_fill
    torch.Tensor.masked_fill_ = guarded_masked_fill_


def _patch_directml_gaps() -> None:
    global _DIRECTML_PATCHED
    if _DIRECTML_PATCHED:
        return
    _DIRECTML_PATCHED = True

    _patch_sdp_backends()
    _patch_pin_memory()
    _patch_missing_aten_ops()
    _patch_autocast()
    patch_tensor_cat()
    patch_tensor_arithmetic()
    patch_sdpa()
    patch_dropout()
    patch_masked_fill()


def _patch_pin_memory() -> None:
    """
    Guards BOTH directions: a tensor already living on the DirectML
    device (self.device.type == "privateuseone") never needs pinning,
    which is the case this originally covered. But DataLoader's own
    pin_memory worker thread calls tensor.pin_memory(device) on a
    freshly-collated CPU batch tensor, passing self._pin_memory_device
    (torch.utils.data._utils.pin_memory.pin_memory's device argument)
    explicitly - and once _pin_memory_device is a CUDA-shaped device
    (this project's args.device, a real torch.device("cuda", 0) object
    that patch_cuda_set_device's docstring already notes is harmless
    as data everywhere .to() substitutes it, but pin_memory's C++
    dispatch keys on the device ARGUMENT, not self, and looks for a
    literal CUDA _pin_memory kernel that doesn't exist on a CUDA-less
    build - raising NotImplementedError: Could not run 'aten::_pin_memory'
    with arguments from the 'CUDA' backend.

    So the target device passed as an argument needs the same
    "CUDA-shaped but not really" substitution check patch_tensor_to
    already applies elsewhere, not just self's own device.
    """
    original_pin_memory = torch.Tensor.pin_memory

    def _requested_pin_device(args: tuple, kwargs: dict):
        if args:
            return args[0]
        return kwargs.get("device")

    def _wants_default_cuda_device(target_device) -> bool:
        """
        torch.utils.data._utils.pin_memory.pin_memory(data, device) is
        called by DataLoader with self._pin_memory_device, which
        DEFAULTS TO "" (empty string), not "cuda" - DataLoader's own
        convention for "no device given, use whatever the current
        accelerator is". torch.Tensor.pin_memory's C++ implementation
        then resolves that missing/empty device to CUDA specifically
        (see torch docs: "the current accelerator" - which on a build
        with no other accelerator registered as default just means
        CUDA), so an empty string or None here is CUDA-shaped in
        effect even though _is_cuda_request("")/(None) both correctly
        return False (torch.device("") raises, and None is an explicit
        "no request" elsewhere in this file, like patch_tensor_to's
        target_device resolution - so _is_cuda_request can't be
        widened to treat None/"" as a cuda request everywhere without
        breaking that other, correct meaning).
        """
        return target_device is None or target_device == ""

    def safe_pin_memory(self, *args, **kwargs):
        if self.device.type == "privateuseone":
            return self

        from ..device import CUDA_BACKEND, _is_cuda_request

        target_device = _requested_pin_device(args, kwargs)
        wants_cuda = _is_cuda_request(target_device) or _wants_default_cuda_device(target_device)
        if wants_cuda and not CUDA_BACKEND.is_available():
            return self

        return original_pin_memory(self, *args, **kwargs)

    torch.Tensor.pin_memory = safe_pin_memory

    original_is_pinned = torch.Tensor.is_pinned

    def safe_is_pinned(self, *args, **kwargs):
        if self.device.type == "privateuseone":
            return False
        return original_is_pinned(self, *args, **kwargs)

    torch.Tensor.is_pinned = safe_is_pinned


def _patch_missing_aten_ops() -> None:
    _cpu_fallback_wrap(torch.Tensor, "__mod__")
    _cpu_fallback_wrap(torch, "linalg", "svd")
    _cpu_fallback_wrap(torch, "linalg", "eigh")
    _patch_untyped_storage()
    _patch_data_ptr()


def _patch_data_ptr() -> None:
    """
    torch_directml does not implement Tensor.data_ptr() at all (a
    known, filed upstream limitation - see microsoft/DirectML#425:
    "torch_directml does not implement data_ptr() method to access
    the tensor data pointer"), consistent with OpaqueTensorImpl having
    no data()/pointer arithmetic support in the first place (see
    _patch_untyped_storage above, which covers the sibling
    untyped_storage()/storage() calls). Calling it raises RuntimeError:
    "Cannot access data pointer of Tensor that doesn't have storage".

    transformers' own _find_disjoint (called from save_pretrained,
    right after the untyped_storage()-based bookkeeping this module
    already patches) calls tensor.data_ptr() directly, bypassing
    untyped_storage() entirely, specifically to detect tied/aliased
    weights before a safetensors save - its own docstring: "safetensors
    does not allow tensor aliasing - so we're going to remove aliases
    before saving" - by comparing raw pointer ranges across tensors.

    Same fix shape and same honest limitation as _patch_untyped_storage:
    hand back a CPU copy's real data_ptr() rather than trying to make
    the opaque DirectML pointer itself observable (impossible - there
    is no pointer to observe). This does NOT restore true aliasing
    detection between distinct DirectML tensor objects sharing
    storage, for the same reason given there: a fresh CPU copy has its
    own fresh address, and there is no stable identity to cache on
    safely. A model with tied weights may still be saved with the tied
    tensor duplicated on disk under DirectML - strictly better than
    the unconditional crash this replaces, not a full restoration of
    the dedup behavior CPU/CUDA tensors get for free.
    """
    original_data_ptr = torch.Tensor.data_ptr

    def safe_data_ptr(self):
        if self.device.type == "privateuseone":
            return self.detach().cpu().data_ptr()
        return original_data_ptr(self)

    torch.Tensor.data_ptr = safe_data_ptr


def _patch_untyped_storage() -> None:
    """
    A DirectML tensor's actual bytes live inside an OpaqueTensorImpl -
    an opaque DirectML resource handle. Per its own upstream C++
    definition, OpaqueTensorImpl has no strides and does not support
    data()/pointer arithmetic at all - and torch-directml specifically
    does not implement data_ptr() (see microsoft/DirectML#425): there
    is no accessible identity/address for a DirectML tensor's storage
    from Python, by any means. tensor.untyped_storage() (and the
    legacy tensor.storage()) raise NotImplementedError against it:
    "Cannot access storage of OpaqueTensorImpl".

    HF's own save_pretrained calls this purely for bookkeeping before
    a safetensors save - id_tensor_storage/storage_size use the
    returned storage's identity (its data pointer) to detect when
    multiple state_dict entries alias the same underlying buffer (e.g.
    tied input/output embeddings), specifically so a shared tensor
    isn't written to disk twice.

    This always returns a FRESH CPU copy's storage rather than trying
    to cache/dedupe across calls. A cache keyed on the tensor object
    itself was considered and deliberately rejected: torch.Tensor
    can't be used directly as a dict/WeakKeyDictionary key because its
    overridden __eq__ raises on hash collisions ("bool value of Tensor
    with more than one value is ambiguous" - see PyTorch's own
    meta_utils.py, which has to wrap tensors in a dedicated
    id()-based key class to work around exactly this). Building a
    correct weak-keyed identity wrapper untested, against a torch
    version we can't run here, risked trading one crash for another.

    Net effect: two DISTINCT tensor objects that happen to alias the
    same DirectML storage will not be detected as aliased (each gets
    its own fresh CPU allocation, hence a different pointer) - that
    aliasing information is genuinely unobservable from Python for a
    DirectML tensor regardless of caching, since there is no real
    identity to key on in the first place. A model with tied weights
    saved through this path may write the tied tensor twice under
    DirectML. This is a real, narrower limitation than the CUDA/CPU
    path has, but strictly better than the unpatched behavior (a hard
    crash on every save), and safer than an unverified caching scheme.
    """
    original_untyped_storage = torch.Tensor.untyped_storage
    original_storage = torch.Tensor.storage

    def safe_untyped_storage(self):
        if self.device.type == "privateuseone":
            return self.detach().cpu().untyped_storage()
        return original_untyped_storage(self)

    def safe_storage(self):
        if self.device.type == "privateuseone":
            return self.detach().cpu().storage()
        return original_storage(self)

    torch.Tensor.untyped_storage = safe_untyped_storage
    torch.Tensor.storage = safe_storage


def _cpu_fallback_wrap(namespace, attr_name: str, sub_attr: Optional[str] = None) -> None:
    import functools

    target_obj = namespace if sub_attr is None else getattr(namespace, attr_name)
    target_name = sub_attr or attr_name
    original_fn = getattr(target_obj, target_name)

    @functools.wraps(original_fn)
    def wrapped(*args, **kwargs):
        try:
            return original_fn(*args, **kwargs)
        except NotImplementedError:
            return _run_on_cpu_and_restore(original_fn, args, kwargs)

    try:
        setattr(target_obj, target_name, wrapped)
    except (AttributeError, TypeError):
        logger.debug(f"[nam.inference.backend.directml] Could not patch {attr_name}.{sub_attr}; skipping.")


def _run_on_cpu_and_restore(fn: Callable, args: tuple, kwargs: dict):
    orig_device = None
    cpu_args = []
    for a in args:
        if isinstance(a, torch.Tensor) and a.device.type == "privateuseone":
            orig_device = a.device
            cpu_args.append(a.cpu())
        else:
            cpu_args.append(a)

    result = fn(*cpu_args, **kwargs)

    if orig_device is None:
        return result
    if isinstance(result, torch.Tensor):
        return result.to(orig_device)
    if isinstance(result, tuple):
        return tuple(r.to(orig_device) if isinstance(r, torch.Tensor) else r for r in result)
    return result


def _patch_autocast() -> None:
    original_autocast = torch.autocast

    class _SafeAutocast:
        def __init__(self, device_type, *args, **kwargs):
            if device_type == "privateuseone":
                self._cm = contextlib.nullcontext()
            else:
                self._cm = original_autocast(device_type, *args, **kwargs)

        def __enter__(self):
            return self._cm.__enter__()

        def __exit__(self, *exc):
            return self._cm.__exit__(*exc)

    torch.autocast = _SafeAutocast


def _privateuseone_device_among(candidates: tuple) -> Optional["torch.device"]:
    for c in candidates:
        if isinstance(c, torch.Tensor) and c.device.type == "privateuseone":
            return c.device
    return None


def _align_to_device(value, target_device: "torch.device"):
    if isinstance(value, torch.Tensor) and value.device != target_device:
        return value.to(target_device)
    return value


def patch_tensor_cat() -> None:
    """
    Guards torch.cat against silently mixing a DirectML ("privateuseone")
    tensor with a CPU/CUDA tensor.
    """
    original_cat = torch.cat

    def guarded_cat(tensors, *args, **kwargs):
        target_device = _privateuseone_device_among(tuple(tensors))
        if target_device is None:
            return original_cat(tensors, *args, **kwargs)
        aligned = [_align_to_device(t, target_device) for t in tensors]
        return original_cat(aligned, *args, **kwargs)

    torch.cat = guarded_cat


def patch_tensor_arithmetic() -> None:
    """
    Guards elementwise binary ops (+, -, *, /, matmul) against DirectML device mismatches.
    """
    binary_ops = ("__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__", "__matmul__")

    for op_name in binary_ops:
        original_op = getattr(torch.Tensor, op_name)

        def make_guarded(original_op, op_name):
            def guarded_op(self, other):
                target_device = _privateuseone_device_among((self, other))
                if target_device is None:
                    return original_op(self, other)

                aligned_self = _align_to_device(self, target_device)
                aligned_other = _align_to_device(other, target_device)
                try:
                    return original_op(aligned_self, aligned_other)
                except RuntimeError as e:
                    other_desc = (
                        f"Tensor(shape={tuple(aligned_other.shape)}, dtype={aligned_other.dtype})"
                        if isinstance(aligned_other, torch.Tensor)
                        else repr(aligned_other)
                    )
                    raise RuntimeError(
                        f"[nam.inference.backend.directml] DirectML op {op_name} failed: "
                        f"self=Tensor(shape={tuple(aligned_self.shape)}, dtype={aligned_self.dtype}), "
                        f"other={other_desc}. Original error: {e}"
                    ) from e

            return guarded_op

        setattr(torch.Tensor, op_name, make_guarded(original_op, op_name))
