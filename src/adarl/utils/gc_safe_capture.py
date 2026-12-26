"""Keeps Python's garbage collector out of CUDA graph captures, Warp's and torch's.

The collector can run on any allocation, also while a graph is being captured, and the destructors it calls can
do CUDA calls that are not allowed during a capture. The capture then fails, or just ends up invalidated and
fails at some unrelated later operation.
 - Warp: Warp CUDA error 901 at a later launch, see https://github.com/NVIDIA/warp/issues/2053. Warp fixed this
   in 1.19 for its own objects, while mujoco-mjx pins an older version. Captures do not happen just at startup:
   the Warp ffi captures a new graph whenever the jax buffers it gets are at new addresses.
 - torch: Inductor's max-autotune leaves discarded kernels in reference cycles, whose cuModuleUnload invalidates
   the capture they are collected in ("Invalid stream capture status", "operation failed due to a previous error
   during capture"), see https://github.com/pytorch/pytorch/issues/199117. Open in torch 2.16.

Warp and torch captures share one count, as they can overlap in different threads: the collector is turned back
on when the last one ends.
"""
from __future__ import annotations
import collections
import gc
import threading
import adarl.utils.dbg.ggLog as ggLog

_lock = threading.Lock()
_active_captures = 0
_gc_was_enabled = False
_captures_count = 0
_postponed_collections = 0
MAX_REPORTED_COLLECTIONS = 10
LOG_EVERY_CAPTURES = 1000


def _gc_off():
    global _active_captures, _gc_was_enabled, _captures_count
    with _lock:
        if _active_captures == 0:
            _gc_was_enabled = gc.isenabled()
            gc.disable()
        _active_captures += 1
        _captures_count += 1
        if _captures_count % LOG_EVERY_CAPTURES == 0:
            ggLog.info(f"CUDA graph captures so far: {_captures_count}, with {_postponed_collections} postponed garbage collections")


def _report_garbage(collection : int):
    """Logs what the postponed collection would have destroyed during the capture, and destroys it."""
    gc.set_debug(gc.DEBUG_SAVEALL)
    try:
        gc.collect()
        types = collections.Counter(f"{type(o).__module__}.{type(o).__qualname__}" for o in gc.garbage)
    finally:
        gc.set_debug(0)
        gc.garbage.clear()
    ggLog.info(f"CUDA graph capture #{_captures_count}: postponed garbage collection #{collection}, "
               f"it would have collected: {types.most_common(12)}")
    gc.collect()


def _gc_on():
    global _active_captures, _postponed_collections
    with _lock:
        _active_captures -= 1
        if _active_captures > 0 or not _gc_was_enabled:
            return
        gc.enable()
        postponed = gc.get_count()[0] >= gc.get_threshold()[0]
        if postponed:
            _postponed_collections += 1
        collection = _postponed_collections
    if postponed and collection <= MAX_REPORTED_COLLECTIONS:
        _report_garbage(collection)


def captures_count() -> int:
    """The number of captures made with the collector off, Warp's and torch's."""
    return _captures_count


def _gc_safe_subclass(capture_cls : type, name : str) -> type:
    """A subclass of the capture context manager capture_cls that keeps the collector off from before its
    __enter__ to after its __exit__, also if either raises."""
    def __enter__(self):
        _gc_off()
        try:
            return capture_cls.__enter__(self)
        except BaseException:
            _gc_on()
            raise

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return capture_cls.__exit__(self, exc_type, exc_value, traceback)
        finally:
            _gc_on()

    return type(name, (capture_cls,), {"_adarl_gc_safe" : True,
                                       "__enter__" : __enter__,
                                       "__exit__" : __exit__,
                                       "__module__" : __name__,
                                       "__doc__" : capture_cls.__doc__})


def install_gc_safe_warp_capture():
    """Make every wp.ScopedCapture of this process, the ones of Warp's jax ffi included, run with the collector off."""
    import warp as wp
    if getattr(wp.ScopedCapture, "_adarl_gc_safe", False):
        return
    wp.ScopedCapture = _gc_safe_subclass(wp.ScopedCapture, "GcSafeScopedCapture")


def install_gc_safe_torch_capture():
    """Make every torch.cuda.graph capture of this process run with the collector off. Inductor's cudagraph trees
    and torch.cuda.make_graphed_callables look torch.cuda.graph up at each capture, so their captures are covered."""
    import torch
    import torch.cuda.graphs
    if getattr(torch.cuda.graph, "_adarl_gc_safe", False):
        return
    gc_safe_graph = _gc_safe_subclass(torch.cuda.graph, "GcSafeGraph")
    torch.cuda.graph = gc_safe_graph
    torch.cuda.graphs.graph = gc_safe_graph
