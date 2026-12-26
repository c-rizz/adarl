"""A garbage collection during a Warp or torch CUDA graph capture must not invalidate it, see adarl.utils.gc_safe_capture."""
import gc
import multiprocessing
import os
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _warp_capture_with_collection(result):
    import warp as wp
    from adarl.utils.gc_safe_capture import install_gc_safe_warp_capture
    wp.init()
    install_gc_safe_warp_capture()
    gc.collect()
    out = wp.zeros(1, dtype=float, device="cuda:0")
    holder = {"held" : wp.zeros(64, dtype=float, device="cpu", pinned=True)}
    holder["self"] = holder # only the cyclic collector can free it
    del holder
    gc.set_threshold(50) # a collection is due soon after the capture starts
    was_enabled = gc.isenabled()
    try:
        with wp.ScopedCapture(device="cuda:0") as capture:
            garbage_triggers = [[] for _ in range(1000)]
            out.fill_(2.0)
        wp.capture_launch(capture.graph)
        wp.synchronize_device("cuda:0")
        result.put(("ok", float(out.numpy()[0]), was_enabled == gc.isenabled()))
    except Exception as e:
        result.put(("failed", str(e), was_enabled == gc.isenabled()))


def _torch_capture_with_collection(result, inductor_cache_dir : str, protected : bool = True):
    """The setting of https://github.com/pytorch/pytorch/issues/199117: max-autotune leaves discarded kernels in
    reference cycles, and an automatic collection during the capture unloads them. Without the protection the
    capture fails, on torch 2.14 with "operation failed due to a previous error during capture". Also records each
    collection that starts while the stream is capturing."""
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_cache_dir # empty: the kernels are autotuned, not loaded
    import torch
    from adarl.utils.gc_safe_capture import install_gc_safe_torch_capture
    if protected:
        install_gc_safe_torch_capture()

    @torch.compile(options={"max_autotune": True, "coordinate_descent_tuning": True})
    def f(x, w):
        return torch.nn.functional.gelu(x @ w).sum(dim=-1)

    x = torch.randn(512, 1024, device="cuda")
    w = torch.randn(1024, 1024, device="cuda")
    gc.disable() # the discarded kernels stay uncollected until the capture
    expected = f(x, w)
    torch.cuda.synchronize()
    collections_in_capture = []
    def on_gc(phase, info):
        if phase == "start" and torch.cuda.is_current_stream_capturing():
            collections_in_capture.append(info["generation"])
    gc.callbacks.append(on_gc)
    graph = torch.cuda.CUDAGraph()
    # A collection is due after 1000 more allocations: not within torch.cuda.graph.__enter__, before the capture
    # begins, but at the garbage built during the capture.
    gc.set_threshold(gc.get_count()[0] + 1000, 1, 1)
    gc.enable()
    try:
        with torch.cuda.graph(graph):
            garbage_triggers = [[] for _ in range(3000)]
            out = f(x, w)
        graph.replay()
        torch.cuda.synchronize()
        result.put(("ok", bool(torch.allclose(out, expected, rtol=1e-3, atol=1e-3)), len(collections_in_capture), gc.isenabled()))
    except Exception as e:
        result.put(("failed", str(e), len(collections_in_capture), gc.isenabled()))
    finally:
        gc.callbacks.remove(on_gc)


def _inductor_cudagraphs_capture(result, inductor_cache_dir : str):
    """Inductor's cudagraph trees capture through the patched torch.cuda.graph."""
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_cache_dir
    import torch
    from adarl.utils.gc_safe_capture import install_gc_safe_torch_capture, captures_count
    install_gc_safe_torch_capture()

    @torch.compile(mode="reduce-overhead")
    def f(x):
        return (x * 2).sin() + 1

    x = torch.randn(1024, device="cuda")
    before = captures_count()
    try:
        for _ in range(4):
            out = f(x)
        torch.cuda.synchronize()
        result.put(("ok", bool(torch.allclose(out, (x * 2).sin() + 1)), captures_count() - before, gc.isenabled()))
    except Exception as e:
        result.put(("failed", str(e), captures_count() - before, gc.isenabled()))


def _run(target, *args):
    ctx = multiprocessing.get_context("spawn") # a failed capture leaves the process' cuda context unusable
    result = ctx.Queue()
    process = ctx.Process(target=target, args=(result, *args))
    process.start()
    outcome = result.get(timeout=600)
    process.join(timeout=60)
    return outcome


def test_collection_during_warp_capture_is_postponed():
    pytest.importorskip("warp")
    status, value, gc_state_restored = _run(_warp_capture_with_collection)
    assert status == "ok", value
    assert value == 2.0
    assert gc_state_restored


def test_collection_during_torch_capture_is_postponed(tmp_path):
    status, value, collections_in_capture, gc_enabled = _run(_torch_capture_with_collection, str(tmp_path))
    assert status == "ok", value
    assert value
    assert collections_in_capture == 0
    assert gc_enabled


def test_inductor_cudagraphs_capture_with_gc_off(tmp_path):
    status, value, captures, gc_enabled = _run(_inductor_cudagraphs_capture, str(tmp_path))
    assert status == "ok", value
    assert value
    assert captures >= 1
    assert gc_enabled
