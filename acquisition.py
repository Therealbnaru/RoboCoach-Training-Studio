"""Acquire one catalog clip, keeping incomplete files out of the importer."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import cv2
from dataset_view import ROOT


def validate(path, duration):
    cap = cv2.VideoCapture(str(path))
    try:
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        seconds = frames / fps if fps else 0
        if not 10 <= seconds <= 600 or (duration and abs(seconds-duration) > 10):
            raise ValueError("Unexpected clip length. Check the replay or import a local clip.")
        for fraction in (0, .5, .98):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames * fraction))
            if not cap.read()[0]:
                raise ValueError("Incomplete video. Try another replay or import a local clip.")
    finally:
        cap.release()


def run(args, folder):
    try:
        result = subprocess.run(args, cwd=folder, capture_output=True, timeout=480,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise RuntimeError("Download or conversion timed out. Retry or import a local clip.")
    if result.returncode:
        error = result.stderr.lower()
        if any(s in error for s in (b"getaddrinfo", b"resolve", b"no such host", b"name resolution")):
            raise RuntimeError("DNS lookup failed. Check network access or import a local clip.")
        if b"sign in" in error or b"403" in error:
            raise RuntimeError("YouTube restricted access. Import an authorized local copy.")
        raise RuntimeError(Path(args[0]).stem + " failed. Check the replay or import a local clip.")


def clip_path(row, root=ROOT / "recordings"):
    video, start, end = row["video"], row["start"], row["end"]
    if not re.fullmatch("[a-zA-Z0-9_-]{11}", video) or type(start) is not int or start < 0:
        raise ValueError("Invalid catalog entry.")
    if end is None and start == 0 and row["status"] == "direct":
        options = ["--match-filter", "!is_live & duration <= 600"]
    elif type(end) is int and 10 <= end-start <= 600:
        options = ["--download-sections", f"*{start}-{end}"]
    else:
        raise ValueError("Missing or invalid match window.")
    duration = end-start if end else None
    return root / f"{video.encode().hex()}-{start}-{end}.mp4", duration, options


def download(row, root=ROOT / "recordings"):
    target, duration, options = clip_path(row, root)
    video = row["video"]
    root.mkdir(parents=True, exist_ok=True)
    if target.exists():
        validate(target, duration)
        return target
    downloader, ffmpeg = shutil.which("yt-dlp"), shutil.which("ffmpeg")
    if not downloader or not ffmpeg:
        raise RuntimeError("Install yt-dlp and FFmpeg or import a local clip.")
    with tempfile.TemporaryDirectory(dir=root) as folder:
        run([downloader, "--ignore-config", "--no-playlist", "--no-progress",
             "--socket-timeout", "12", "--retries", "2", "--extractor-retries", "1",
             "-f", "bv[height<=1080]", "-o", "source.%(ext)s", *options,
             "https://www.youtube.com/watch?v=" + video], folder)
        sources = [p for p in Path(folder).glob("source.*") if p.suffix in (".mp4", ".webm", ".mkv")]
        if len(sources) != 1:
            raise RuntimeError("No supported match clip found. Import a local copy.")
        clip = Path(folder) / "clip.mp4"
        run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(sources[0]),
             "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "17", "-pix_fmt", "yuv420p", str(clip)], folder)
        validate(clip, duration)
        clip.rename(target)
    return target
