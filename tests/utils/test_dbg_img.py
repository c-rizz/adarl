"""dbg_img publishes each stream as a simple_robot_streams camera, added at its first image."""
import time

import numpy as np
import pytest
import torch as th

pytest.importorskip("simple_robot_streams")
from simple_robot_streams.cameras import CameraSubscriber

from adarl.utils.dbg.dbg_img import DbgImg


def _wait_frame(helper, sub, stream, img):
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        helper.publishDbgImg(stream, img_callback=lambda: img)
        if stream in sub.cameras:
            received = sub.latest(stream, timeout_s=0.05)
            if received is not None:
                return received.frame
        else:
            time.sleep(0.02)
    pytest.fail(f"no frame of {stream}")


def test_streams_published_as_cameras():
    helper = DbgImg()
    helper.publishDbgImg("off", img_callback=lambda: pytest.fail("called while publishing is disabled"))
    assert helper.num_subscribers("off") == 0
    helper.enable_web_dbg(True, endpoint="tcp://127.0.0.1:*")
    assert helper.num_subscribers("any") == 1
    hwc = np.zeros((6, 8, 3), dtype=np.uint8)
    hwc[..., 0] = 200 # red
    chw_gray = th.full((1, 4, 10), 1.0) # float in [-1, 1], one channel
    helper.publishDbgImg("render", img_callback=lambda: hwc) # creates the publisher
    with CameraSubscriber(helper._publisher.metadata_endpoint, refresh_s=0.05) as sub:
        frame = _wait_frame(helper, sub, "render", hwc)
        assert frame.rgb.shape == (6, 8, 3) and frame.depth is None
        np.testing.assert_array_equal(frame.rgb, hwc) # the colors arrive in RGB order
        frame = _wait_frame(helper, sub, "gray", chw_gray)
        assert frame.rgb.shape == (4, 10, 3) and (frame.rgb == 255).all()
        # a stream keeps the size of its first image
        bigger = np.full((12, 16, 3), 50, dtype=np.uint8)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            helper.publishDbgImg("render", img_callback=lambda: bigger)
            frame = sub.latest("render", timeout_s=0.05).frame
            if (frame.rgb == 50).all():
                break
        assert frame.rgb.shape == (6, 8, 3) and (frame.rgb == 50).all()
    helper._publisher.close()


def test_port_in_use_falls_back_to_a_free_one():
    first, second = DbgImg(), DbgImg()
    first.enable_web_dbg(True, endpoint="tcp://127.0.0.1:*")
    first.publishDbgImg("a", img_callback=lambda: np.zeros((2, 2, 3), dtype=np.uint8))
    taken = first._publisher.metadata_endpoint
    second.enable_web_dbg(True, endpoint=taken)
    second.publishDbgImg("a", img_callback=lambda: np.zeros((2, 2, 3), dtype=np.uint8))
    assert second._publisher is not None and second._publisher.metadata_endpoint != taken
    first._publisher.close()
    second._publisher.close()
