"""Debug images: named streams of images, published when enabled (enable_web_dbg) as simple_robot_streams cameras, one
per stream, to watch with srs-camera-gui, e.g. srs-camera-gui --connect tcp://127.0.0.1:5720."""
from __future__ import annotations

import threading
import time
import traceback
from typing import Callable

import numpy as np

import adarl.utils.dbg.ggLog as ggLog
import adarl.utils.utils

DEFAULT_ENDPOINT = "tcp://127.0.0.1:5720"
_PLACEHOLDER_FOVY_DEG = 90.0 # debug images are not from a real camera: their published intrinsics are a placeholder


class DbgImg:
    def __init__(self):
        self._web_dbg = False
        self._endpoint = DEFAULT_ENDPOINT
        self._publisher = None
        self._lock = threading.Lock()
        self._sizes_hw : dict[str, tuple[int, int]] = {}
        """The size each stream is published at: that of its first image."""
        self._resize_warned : set[str] = set()

    def enable_web_dbg(self, enable : bool, endpoint : str | None = None):
        """Publish the debug images, as simple_robot_streams cameras with their metadata on endpoint (default
        tcp://127.0.0.1:5720). If that port is taken, e.g. by another process publishing debug images, a free one is
        used: the endpoint to watch is logged when the first image is published."""
        self._web_dbg = enable
        if endpoint is not None:
            self._endpoint = endpoint

    def num_subscribers(self, streamName : str) -> int:
        # The publisher cannot tell whether anyone watches: with publishing enabled, always assume someone does
        return 1 if self._web_dbg else 0

    def _get_publisher(self):
        if self._publisher is None:
            try:
                from simple_robot_streams.cameras import CameraPublisher
            except ImportError as e:
                raise ImportError("publishing debug images needs the simple_robot_streams package "
                                  "(uv pip install git+https://github.com/c-rizz/simple_robot_streams)") from e
            import zmq
            try:
                self._publisher = CameraPublisher.for_cameras({}, metadata_endpoint=self._endpoint)
            except zmq.ZMQError as e:
                if e.errno != zmq.EADDRINUSE:
                    raise
                ggLog.warn(f"dbg_img: {self._endpoint} is in use, publishing the debug images on a free port")
                self._publisher = CameraPublisher.for_cameras({}, metadata_endpoint=self._free_port(self._endpoint))
            ggLog.info(f"dbg_img: debug images published as cameras, watch them with "
                       f"srs-camera-gui --connect {self._publisher.metadata_endpoint}")
        return self._publisher

    @staticmethod
    def _free_port(endpoint : str) -> str:
        return endpoint.rsplit(":", 1)[0] + ":*"

    def _publish(self, stream_name : str, img_hwc_rgb : np.ndarray):
        from simple_robot_streams.cameras import Intrinsics, PublishConfig, SourceCamera, SourceFrame, imageops
        publisher = self._get_publisher()
        size_hw = self._sizes_hw.get(stream_name)
        if size_hw is None:
            size_hw = img_hwc_rgb.shape[:2]
            camera = SourceCamera(height=size_hw[0], width=size_hw[1],
                                  intrinsics=Intrinsics.from_fovy(size_hw[0], size_hw[1], _PLACEHOLDER_FOVY_DEG),
                                  has_rgb=True, has_depth=False)
            publisher.add_camera(stream_name, camera,
                                 PublishConfig(endpoint=self._free_port(publisher.metadata_endpoint), depth=False))
            self._sizes_hw[stream_name] = size_hw
        elif img_hwc_rgb.shape[:2] != size_hw:
            # A published camera has a fixed size
            if stream_name not in self._resize_warned:
                ggLog.warn(f"dbg_img: stream '{stream_name}' changed size from {size_hw} to {img_hwc_rgb.shape[:2]}, "
                           f"its images are resized to {size_hw}")
                self._resize_warned.add(stream_name)
            downsampling = size_hw[0] <= img_hwc_rgb.shape[0] and size_hw[1] <= img_hwc_rgb.shape[1]
            img_hwc_rgb = (imageops.resize_area(img_hwc_rgb, size_hw) if downsampling
                           else imageops.resize_nearest(img_hwc_rgb, size_hw))
        publisher.publish(SourceFrame(stream_name, t_wall_capture=time.time(), rgb=img_hwc_rgb, depth=None))

    def publishDbgImg(self, streamName : str,
                            encoding : str = "rgb8",
                            force_publish : bool =False,
                            img_callback : Callable[[], np.ndarray] = None):
        try:
            if not self._web_dbg:
                return
            img = img_callback()
            if img is None:
                ggLog.info("dbg_img.publishDbgImg(): No image provided, will not publish")
                return
            img_hwc_bgr = adarl.utils.utils.imgToCvIntRgb(img_chw_rgb=img) # (H, W, 3) uint8, in OpenCV's BGR order
            img_hwc_rgb = np.ascontiguousarray(img_hwc_bgr[..., ::-1])
            with self._lock:
                self._publish(streamName, img_hwc_rgb)
        except Exception as e:
            ggLog.error("Ignored exception "+str(e)+"\n"+traceback.format_exc())

helper = DbgImg()
