"""Local microphone recording utilities (Push-to-Talk & Hands-Free VAD)."""

from __future__ import annotations

import os
import queue
import select
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import numpy as np
import sounddevice as sd


class AudioRecordingError(RuntimeError):
    """Raised when microphone recording fails or no input device is available."""


@dataclass(frozen=True)
class RecordingResult:
    """Captured mono float32 microphone audio."""

    audio: np.ndarray
    sample_rate: int
    duration_seconds: float
    cancelled: bool = False


@contextmanager
def _cbreak_stdin() -> Iterator[int | None]:
    """Temporarily switch a POSIX TTY stdin into cbreak mode, restoring on exit."""
    if os.name == "nt" or sys.stdin is None:
        yield None
        return
    try:
        if not sys.stdin.isatty():
            yield None
            return
        fd = sys.stdin.fileno()
        import termios
        import tty

        old_attrs = termios.tcgetattr(fd)
    except Exception:  # noqa: BLE001
        yield None
        return

    try:
        tty.setcbreak(fd)
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)


def _poll_stop_key(
    stdin_fd: int | None,
    timeout: float = 0.05,
) -> Literal["stop", "cancel"] | None:
    """Non-blocking poll for Space/Enter (stop) or Esc/Ctrl+C/c (cancel)."""
    wait = max(0.0, timeout)

    if os.name == "nt":
        try:
            import msvcrt  # type: ignore[import-not-found]

            deadline = time.monotonic() + wait
            while True:
                if msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key in {" ", "\r", "\n"}:
                        return "stop"
                    if key in {"\x1b", "\x03", "c", "C"}:
                        return "cancel"
                    if key in {"\x00", "\xe0"} and msvcrt.kbhit():
                        msvcrt.getwch()  # Ignore extended arrow/function keys
                if time.monotonic() >= deadline:
                    return None
                time.sleep(0.01)
        except Exception:  # noqa: BLE001
            time.sleep(wait)
            return None

    if stdin_fd is None:
        time.sleep(wait)
        return None

    ready, _, _ = select.select([stdin_fd], [], [], wait)
    if not ready:
        return None

    raw = os.read(stdin_fd, 1)
    if not raw:
        return "cancel"
    if raw in {b" ", b"\r", b"\n"}:
        return "stop"
    if raw in {b"\x03", b"c", b"C"}:
        return "cancel"
    if raw == b"\x1b":
        # Drain multi-byte escape sequences (e.g. arrow keys) without cancelling
        seq_ready, _, _ = select.select([stdin_fd], [], [], 0.02)
        if seq_ready:
            while True:
                os.read(stdin_fd, 1)
                more, _, _ = select.select([stdin_fd], [], [], 0.005)
                if not more:
                    break
            return None
        return "cancel"
    return None


def record_push_to_talk(
    *,
    sample_rate: int = 16000,
    max_seconds: float = 45.0,
    device: int | str | None = None,
) -> RecordingResult:
    """Record microphone audio until the user presses Space/Enter (or Esc to cancel).

    Polls stdin on the calling thread with bounded timeouts so hitting `max_seconds`
    never leaks a blocked key-reader thread or steals subsequent CLI input.
    """
    chunks: list[np.ndarray] = []
    stop_event = threading.Event()
    cancelled = False

    def _callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        if not stop_event.is_set():
            chunks.append(indata[:, 0].copy())

    try:
        with _cbreak_stdin() as stdin_fd:
            with sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                device=device,
                callback=_callback,
            ):
                deadline = time.monotonic() + max_seconds
                while not stop_event.is_set():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        stop_event.set()
                        break
                    action = _poll_stop_key(stdin_fd, timeout=min(0.05, remaining))
                    if action == "stop":
                        stop_event.set()
                        break
                    if action == "cancel":
                        cancelled = True
                        stop_event.set()
                        break
    except KeyboardInterrupt:
        stop_event.set()
        cancelled = True
    except Exception as exc:  # noqa: BLE001
        stop_event.set()
        raise AudioRecordingError(f"Microphone recording failed: {exc}") from exc

    if cancelled or not chunks:
        return RecordingResult(
            audio=np.empty(0, dtype=np.float32),
            sample_rate=sample_rate,
            duration_seconds=0.0,
            cancelled=cancelled,
        )

    waveform = np.concatenate(chunks).astype(np.float32, copy=False)
    duration = len(waveform) / float(sample_rate)
    return RecordingResult(
        audio=waveform,
        sample_rate=sample_rate,
        duration_seconds=duration,
        cancelled=False,
    )


def record_until_silence(
    *,
    sample_rate: int = 16000,
    silence_threshold: float = 0.015,
    silence_duration: float = 1.2,
    min_speech_seconds: float = 0.3,
    pre_roll_seconds: float = 0.35,
    max_seconds: float = 45.0,
    calibration_seconds: float = 0.25,
    device: int | str | None = None,
) -> RecordingResult:
    """Hands-free recording: waits for voice energy and stops after trailing silence."""
    block_duration = 0.05  # 50 ms frames
    block_size = max(1, int(sample_rate * block_duration))
    pre_roll_blocks = max(1, int(pre_roll_seconds / block_duration))
    silence_blocks_needed = max(1, int(silence_duration / block_duration))
    min_speech_blocks = max(1, int(min_speech_seconds / block_duration))
    calibration_blocks = max(0, int(calibration_seconds / block_duration))

    frame_queue: queue.Queue[np.ndarray] = queue.Queue()

    def _callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        frame_queue.put(indata[:, 0].copy())

    pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_blocks)
    quiet_rms_window: deque[float] = deque(maxlen=max(10, calibration_blocks * 2))
    recorded: list[np.ndarray] = []
    ambient_rms: list[float] = []
    threshold = silence_threshold
    early_speech_threshold = silence_threshold * 3.0
    speech_started = False
    speech_blocks = 0
    silent_blocks = 0

    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=block_size,
            device=device,
            callback=_callback,
        ):
            start_time = time.monotonic()
            while True:
                if speech_started and (time.monotonic() - start_time) >= max_seconds:
                    break
                try:
                    frame = frame_queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                rms = float(np.sqrt(np.mean(frame * frame)))

                # Briefly measure ambient room noise floor without deafening the mic
                # if the user begins speaking immediately during calibration.
                if (
                    not speech_started
                    and calibration_blocks > 0
                    and len(ambient_rms) < calibration_blocks
                ):
                    pre_roll.append(frame)
                    if rms >= early_speech_threshold:
                        speech_started = True
                        start_time = time.monotonic()
                        recorded.extend(pre_roll)
                        speech_blocks = 1
                        silent_blocks = 0
                        continue
                    ambient_rms.append(rms)
                    if len(ambient_rms) == calibration_blocks:
                        noise_floor = float(np.percentile(ambient_rms, 25))
                        threshold = max(silence_threshold, noise_floor * 2.5)
                        quiet_rms_window.extend(ambient_rms)
                    continue

                if not speech_started:
                    pre_roll.append(frame)
                    if rms >= threshold:
                        speech_started = True
                        start_time = time.monotonic()
                        recorded.extend(pre_roll)
                        speech_blocks = 1
                        silent_blocks = 0
                    else:
                        quiet_rms_window.append(rms)
                        if len(quiet_rms_window) >= max(5, calibration_blocks):
                            recent_floor = float(np.percentile(quiet_rms_window, 25))
                            threshold = min(
                                threshold,
                                max(silence_threshold, recent_floor * 2.5),
                            )
                else:
                    recorded.append(frame)
                    if rms >= threshold:
                        speech_blocks += 1
                        silent_blocks = 0
                    else:
                        silent_blocks += 1
                        if (
                            silent_blocks >= silence_blocks_needed
                            and speech_blocks >= min_speech_blocks
                        ):
                            break
    except KeyboardInterrupt:
        return RecordingResult(
            audio=np.empty(0, dtype=np.float32),
            sample_rate=sample_rate,
            duration_seconds=0.0,
            cancelled=True,
        )
    except Exception as exc:  # noqa: BLE001
        raise AudioRecordingError(f"Hands-free microphone capture failed: {exc}") from exc

    if not recorded:
        return RecordingResult(
            audio=np.empty(0, dtype=np.float32),
            sample_rate=sample_rate,
            duration_seconds=0.0,
            cancelled=False,
        )

    waveform = np.concatenate(recorded).astype(np.float32, copy=False)
    return RecordingResult(
        audio=waveform,
        sample_rate=sample_rate,
        duration_seconds=len(waveform) / float(sample_rate),
        cancelled=False,
    )
