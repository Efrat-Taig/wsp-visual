"""The one way we write videos: H.264 (libx264), yuv420p, +faststart. (MPEG-4 Part 2 shows as solid green in QuickTime.)"""
import subprocess

import numpy as np

FFMPEG_OUT = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"]


def write_h264(frames, path, fps=16):
    """frames: list/array of HxWx3, float in [0,1] or uint8."""
    arr = np.asarray(frames)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8)
    n, h, w, _ = arr.shape
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                          "-i", "-", *FFMPEG_OUT, path], stdin=subprocess.PIPE)
    p.communicate(arr.tobytes())
    if p.returncode:
        raise RuntimeError(f"ffmpeg failed for {path}")
