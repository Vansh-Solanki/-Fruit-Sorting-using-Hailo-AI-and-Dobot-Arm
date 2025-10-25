#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Robot + Hailo detections + Conversational Voice control (Offline Vosk)
INTEGRATED VERSION (base: voice_command_vosk_3)

What this integrates:
- Uses voice_command_vosk_3 as the base and preserves its custom per-label drop zones
  and tray-style pick_and_place_tray_loc path.
- Adds safety & flexibility from the merged file:
    * Fallback single-drop (FALLBACK_DROP_X/Y) if a label has no custom drop.
    * Toggle to use tray paths when per-label drop exists (USE_TRAY_PATHS_IF_AVAILABLE).
    * Draw overlay toggle for UI hints (DRAW_OVERLAY).
    * Filter detections near the label's drop zone; if absent, uses fallback zone.
- Keeps the constrained-grammar Vosk voice pipeline (fruit names only).

Run:
  python voice_command_vosk_integrated.py

Prereqs (as in your setup): hailo, hailo_updated_classes, DoBotArm, Vosk model
folder at VOSK_MODEL_PATH, homography H at H_FILE.
"""

from pathlib import Path
import os
import sys
import time
import threading
import queue
import json

# --- Audio / Voice
import pyaudio
from vosk import Model, KaldiRecognizer
import pyttsx3

# --- Vision / Math / GStreamer
import numpy as np
import cv2
import gi

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

# --- Hailo app imports (provided by your environment)
import hailo
from hailo_apps.hailo_app_python.core.common.buffer_utils import (
    get_caps_from_pad, get_numpy_from_buffer
)
# Assuming these classes exist and are correct in your environment
# from hailo_updated_classes import app_callback_class, GStreamerDetectionApp

from hailo_updated_classes import app_callback_class, GStreamerDetectionApp

# --- Robot
try:
    import DoBotArm as Dbt
    ROBOT_AVAILABLE = True
except ImportError:
    print("Warning: DoBotArm module not found. Robot functionality disabled.")
    ROBOT_AVAILABLE = False

# ======================================================================
# Feature toggles
# ======================================================================
USE_TRAY_PATHS_IF_AVAILABLE = True   # prefer tray path when label has a custom drop
DRAW_OVERLAY = True                  # draw target + drop hints on frames
ENABLE_GST_MON = False               # optional mic level monitor via GStreamer

# ======================================================================
# TTS helper (thread-safe queue)
# ======================================================================

class TTSWorker:
    def __init__(self, rate=155, volume=1.0, voice_selector=("en", "english")):
        self._q = queue.Queue()
        self._stop = threading.Event()
        self._eng = None
        try:
            eng = pyttsx3.init()
            eng.setProperty("rate", rate)
            eng.setProperty("volume", volume)
            # pick an English-ish voice if available
            try:
                for v in eng.getProperty("voices") or []:
                    name = (getattr(v, "name", "") or "").lower()
                    lang = "".join(getattr(v, "languages", []) or []).lower()
                    if any(k in name for k in voice_selector) or any(k in lang for k in voice_selector):
                        eng.setProperty("voice", v.id)
                        break
            except Exception:
                pass
            self._eng = eng
        except Exception as e:
            print("TTS init failed:", e)
            self._eng = None

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        if self._eng is None:
            # drain queue so .say() won't block forever
            while not self._stop.is_set():
                try:
                    _ = self._q.get(timeout=0.2)
                except queue.Empty:
                    pass
            return

        while not self._stop.is_set():
            try:
                text = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if not text:
                continue
            try:
                print("[TTS]", text)
                self._eng.say(text)
                self._eng.runAndWait()
            except Exception as e:
                print("TTS error:", e)
                time.sleep(0.2)

    def say(self, text: str):
        try:
            self._q.put_nowait(str(text))
        except Exception:
            pass

    def stop(self):
        self._stop.set()
        try:
            self._q.put_nowait("")
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

# single global TTS worker
tts = TTSWorker()

# ======================================================================
# Configuration (camera, calibration, robot)
# ======================================================================

H_FILE                  = "pixel_to_table_H.npy"
CALIB_FRAME_W           = 640
CALIB_FRAME_H           = 480
MIRROR_X                = False
UNDISTORT_BEFORE_H      = True

MIC_ALSA_DEVICE  = "hw:2,0"

# Camera intrinsics (from your setup)
K_MATRIX = np.array([[9.0518e3, 0.0,      353.7677],
                     [0.0,      3.6651e4, 257.2904],
                     [0.0,      0.0,      1.0     ]], dtype=np.float64)
DIST_COEFFS = np.array([9.7265, -1.0076e4, 0.0, 0.0], dtype=np.float64)

# Robot parameters
HOME_POSE        = [231.9, -8.7, 153.8, 0]
camera_offset_X  = 0.0
camera_offset_Y  = 0.0

# Fallback single-drop (used if a label has no custom drop position)
FALLBACK_DROP_X  = 198.3
FALLBACK_DROP_Y  = 216.6

Z_PICK_DEFAULT   = -22.5
Z_DROP_DEFAULT   = 35.0    # tray surface Z for dropping
DROP_FILTER_MM   = 20.0    # ignore detections too close to the drop zone

# Per-label custom drop positions (x, y, z_drop)
drop_positions = {
    "red apple":   (116.1,  -231.4,  Z_DROP_DEFAULT),
    "green apple": ( 56.5,  -232.8,  Z_DROP_DEFAULT),
    "pumpkin":     (  -1,  -236.3,  Z_DROP_DEFAULT),
    "red grape":   ( -3.9,  -292.6,  Z_DROP_DEFAULT),
    "black grape": ( 55.2,  -289.7,  Z_DROP_DEFAULT),
    "olive":       (115.5,  -291.8,  Z_DROP_DEFAULT),
    "strawberry":  (109.9,  -353.5,  Z_DROP_DEFAULT),
    "pomegranate": ( 57.6,  -351,  Z_DROP_DEFAULT),
    "carrot":      (  -4.7,  -353.4,  Z_DROP_DEFAULT),
}

# Allowed detection labels (kept broad to match model classes)
ALLOWED_LABELS = [
    "black grape", "carrot", "corn", "eggplant", "green apple",
    "olive", "pomegranate", "pumpkin", "red apple", "red grape",
    "strawberry", "white radish",
]

# Per-label Z offsets (mm) for pick height tuning
Z_PICK_DICT = {
    "black grape":   -22.5,
    "carrot":        Z_PICK_DEFAULT,
    "corn":          Z_PICK_DEFAULT,
    "eggplant":      Z_PICK_DEFAULT,
    "green apple":   -11.0,
    "olive":         -18.5,
    "pomegranate":   -18.5,
    "pumpkin":       -19.0,
    "red apple":     -11.0,
    "red grape":     -22.5,
    "strawberry":    -18.5,
    "white radish":  Z_PICK_DEFAULT,
}

# Vosk ASR
VOSK_MODEL_PATH = "vosk-model-small-en-us-0.15"
VOSK_SAMPLE_RATE = 16000
VOSK_BLOCKSIZE   = 8000
VOSK_MAX_WORDS   = 3

# Talkback helpers

def _plural(label: str) -> str:
    if label.endswith("s"):
        return label
    if label.endswith("y"):
        return label[:-1] + "ies"
    if label in ("red apple", "green apple", "red grape", "black grape"):
        return label + "s"
    return label + "s"

# ======================================================================
# Helpers / VoiceListener
# ======================================================================

def undistort_point_like_undistort_image(u, v, K, dist):
    pts = np.array([[[u, v]]], dtype=np.float64)
    uvn = cv2.undistortPoints(pts, K, dist, P=K)
    return float(uvn[0, 0, 0]), float(uvn[0, 0, 1])

# Only fruit phrases (no stop, no pick-everything)
FRUIT_LABEL_MAP = {
    "black grape": ["black grape"],
    "black grapes": ["black grape"],
    "carrot": ["carrot"],
    "corn": ["corn"],
    "eggplant": ["eggplant"],
    "green apple": ["green apple"],
    "green apples": ["green apple"],
    "olive": ["olive"],
    "pomegranate": ["pomegranate"],
    "pumpkin": ["pumpkin"],
    "red apple": ["red apple"],
    "red apples": ["red apple"],
    "red grape": ["red grape"],
    "red grapes": ["red grape"],
    "strawberry": ["strawberry"],
    "strawberries": ["strawberry"],
    "white radish": ["white radish"],
}


def _build_grammar_phrases():
    phrases = set(FRUIT_LABEL_MAP.keys())
    return sorted(phrases)


VOSK_PHRASES = _build_grammar_phrases()


def pick_working_mic_index(prefer=("usb", "mic", "microphone")) -> int:
    pa = pyaudio.PyAudio()
    candidates = []
    try:
        for i in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(i)
            name = (info.get("name") or "").lower()
            max_in = int(info.get("maxInputChannels") or 0)
            if max_in > 0:
                score = 1
                if any(k in name for k in prefer):
                    score = 0
                candidates.append((score, i, info))
        if not candidates:
            raise RuntimeError("No input-capable audio devices found.")
        for _, idx, info in sorted(candidates):
            try:
                stream = pa.open(format=pyaudio.paInt16,
                                 channels=1, rate=VOSK_SAMPLE_RATE,
                                 input=True, input_device_index=idx,
                                 frames_per_buffer=1024)
                stream.close()
                print(f"[AUDIO] Selected input {idx}: {info['name']}")
                return idx
            except Exception as e:
                print(f"[AUDIO] Skipping {idx} ({info['name']}): {e}")
        idx = sorted(candidates)[0][1]
        print(f"[AUDIO] Falling back to {idx}")
        return idx
    finally:
        pa.terminate()


class VoiceListener:
    def __init__(self, device_index=None, on_label=None):
        self.device_index = device_index
        self.on_label = on_label or (lambda label, all_targets=None: None)
        self._stop = False
        self._thread = None

        try:
            if not os.path.isdir(VOSK_MODEL_PATH):
                raise RuntimeError(
                    f"Vosk model folder not found at '{VOSK_MODEL_PATH}'. "
                    "Download & unzip a model, then update VOSK_MODEL_PATH."
                )
            self._vosk_model = Model(VOSK_MODEL_PATH)
        except Exception as e:
            print(f"[VOSK] Failed to load model: {e}")
            self._vosk_model = None

    @staticmethod
    def find_input_device_index(prefer_keywords=("usb", "mic", "microphone")):
        pa = pyaudio.PyAudio()
        chosen = None
        try:
            for i in range(pa.get_device_count()):
                info = pa.get_device_info_by_index(i)
                if int(info.get("maxInputChannels", 0)) > 0:
                    name = (info.get("name") or "").lower()
                    if any(k in name for k in prefer_keywords):
                        chosen = i
                        break
            if chosen is None:
                chosen = pa.get_default_input_device_info()["index"]
        finally:
            pa.terminate()
        return chosen

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        if self.device_index is None:
            self.device_index = self.find_input_device_index()
        if self._vosk_model is None:
            print("[VOSK] No model loaded; voice control disabled.")
            return
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        print("[Voice] Say a fruit name. ")
        tts.say("Voice control is ready. Say a fruit name. ")

    def stop(self):
        self._stop = True
        if self._thread:
            self._thread.join()
        print("\n[Voice] Listener stopped.")

    def _run(self):
        pa = pyaudio.PyAudio()
        stream = None
        try:
            stream = pa.open(format=pyaudio.paInt16,
                             channels=1,
                             rate=VOSK_SAMPLE_RATE,
                             input=True,
                             input_device_index=self.device_index,
                             frames_per_buffer=VOSK_BLOCKSIZE)

            grammar_json = json.dumps(VOSK_PHRASES)
            recognizer = KaldiRecognizer(self._vosk_model, VOSK_SAMPLE_RATE, grammar_json)

            print("Listening (Vosk, offline, constrained grammar)...")
            while not self._stop:
                data = stream.read(VOSK_BLOCKSIZE, exception_on_overflow=False)
                if not data:
                    continue

                if recognizer.AcceptWaveform(data):
                    result = recognizer.Result()
                    try:
                        parsed = json.loads(result)
                    except Exception:
                        parsed = {}
                    self._handle_final(parsed)
                else:
                    pass

        except Exception as e:
            print(f"[Fatal Voice Error] {e}")
        finally:
            try:
                if stream is not None:
                    stream.stop_stream()
                    stream.close()
            except Exception:
                pass
            pa.terminate()

    def _handle_final(self, parsed):
        text = (parsed.get("text") or "").strip().lower()
        if not text:
            return

        # Keep short phrases only
        words = text.split()
        if VOSK_MAX_WORDS and len(words) > VOSK_MAX_WORDS:
            return

        # Fruits (via map) only
        if text in FRUIT_LABEL_MAP:
            canon = FRUIT_LABEL_MAP[text][0]
            print(f"[YOU SAID] {text} → {canon}")
            tts.say(f"Okay. I will pick {_plural(canon)}.")
            self.on_label(canon)
            return

        # Otherwise ignore silently
        return


class MicGst:
    def __init__(self, alsa_device=MIC_ALSA_DEVICE, log_levels=True, level_interval_ms=200):
        self.alsa_device = alsa_device
        self.log_levels = log_levels
        self.level_interval_ns = int(level_interval_ms * 1e6)
        self.pipeline = None
        self.bus = None

        Gst.init(None)
        if self.log_levels:
            desc = (
                f'alsasrc device={self.alsa_device} ! tee name=t '
                't. ! queue ! audioconvert ! audioresample ! volume name=micvol volume=1.0 ! autoaudiosink '
                f't. ! queue ! level name=miclevel interval={self.level_interval_ns} message=true ! fakesink'
            )
        else:
            desc = (
                f'alsasrc device={self.alsa_device} ! '
                'queue ! audioconvert ! audioresample ! volume name=micvol volume=1.0 ! autoaudiosink '
            )
        self.pipeline = Gst.parse_launch(desc)
        self.bus = self.pipeline.get_bus()
        self.bus.add_signal_watch()
        self.bus.connect("message", self._on_bus_message)

    def _on_bus_message(self, bus, message):
        t = message.type
        if t == Gst.MessageType.ELEMENT and self.log_levels:
            s = message.get_structure()
            if s and s.get_name() == "level":
                peaks = s.get_value("peak")
                rms = s.get_value("rms")
                if peaks and len(peaks) > 0 and rms and len(rms) > 0:
                    print(f"[MIC] peak: {peaks[0]:.1f} dB | rms: {rms[0]:.1f} dB", end="\r")
        elif t == Gst.MessageType.ERROR:
            err, dbg = message.parse_error()
            print(f"\n[MicGst] ERROR: {err} | debug: {dbg}")
        elif t == Gst.MessageType.WARNING:
            wrn, dbg = message.parse_warning()
            print(f"\n[MicGst] WARNING: {wrn} | debug: {dbg}")

    def set_volume(self, gain_linear: float):
        vol = self.pipeline.get_by_name("micvol")
        if vol:
            vol.set_property("volume", float(gain_linear))

    def start(self):
        if not self.pipeline:
            return False
        ret = self.pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            print("[MicGst] Failed to start microphone pipeline.")
            return False
        print(f"[MicGst] Mic monitor PLAYING on '{self.alsa_device}'.")
        return True

    def stop(self):
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
            print("\n[MicGst] Mic monitor stopped.")

# ======================================================================
# User-defined app callback (robot + detections + voice bridge)
# ======================================================================

class user_app_callback_class(app_callback_class):
    def __init__(self):
        super().__init__()

        # Robot
        self.robot = None
        self.robot_lock = threading.Lock()
        self.robot_thread = None
        self.is_robot_moving = False

        # Detections cache: list of (u_cal, v_cal, label, track_id)
        self.last_detections = []

        # Homography / camera
        self.H = None
        self.H_INV = None
        self.K = K_MATRIX
        self.dist = DIST_COEFFS

        # Params
        self.home_pose = HOME_POSE
        self.camera_offset_x = camera_offset_X
        self.camera_offset_y = camera_offset_Y

        # Fallback single-drop
        self.fallback_drop_x = FALLBACK_DROP_X
        self.fallback_drop_y = FALLBACK_DROP_Y

        # Per-label drops
        self.drop_positions = drop_positions

        self.z_pick_default = Z_PICK_DEFAULT
        self.z_drop_default = Z_DROP_DEFAULT
        self.z_pick_dict = Z_PICK_DICT
        self.drop_filter_mm = DROP_FILTER_MM

        # Conversational state
        self.active_label = None        # currently selected fruit label
        self.pick_mode_active = False   # True if robot should actively look for targets
        self.active_done_miss = 0       # "no targets seen" streak counter
        self.active_done_patience = 45  # frames with no target before declaring done
        self._picked_ids = set()        # track_ids already attempted

        # Init robot + homography if available
        if ROBOT_AVAILABLE:
            self.init_robot()
            self.load_homography()
            self.start_prompt()

    # --- Robot / Homography ---

    def load_homography(self):
        try:
            self.H = np.load(H_FILE)
            self.H_INV = np.linalg.inv(self.H)
            print(f"Loaded homography from '{H_FILE}'")
            print("H =\n", self.H)
            print(f"Calib: {CALIB_FRAME_W}x{CALIB_FRAME_H} | MirrorX={MIRROR_X} | Undistort={UNDISTORT_BEFORE_H}")
            return True
        except Exception as e:
            print(f"Failed to load homography file: {e}")
            return False

    def init_robot(self):
        try:
            with self.robot_lock:
                self.robot = Dbt.DoBotArm(*self.home_pose[:3])
                self.robot.moveHome()
                print("Dobot connected and homed.")
            return True
        except Exception as e:
            print(f"Failed to connect to Dobot: {e}")
            self.robot = None
            return False

    def start_prompt(self):
        print("Voice control:")
        print("  - Say a fruit (e.g., 'red apples', 'strawberries', 'white radish').")

    # --- Geometry ---

    def pixel_to_xy(self, u_pix: float, v_pix: float):
        if self.H is None:
            return u_pix, v_pix
        uv1 = np.array([u_pix, v_pix, 1.0], dtype=np.float64)
        xyw = self.H @ uv1
        return xyw[0] / xyw[2], xyw[1] / xyw[2]

    # --- Drop helpers ---

    def get_drop_xyz(self, label: str):
        """
        Returns (drop_x, drop_y, drop_z) for a given fruit label,
        falling back to the single-drop if not found.
        """
        pos = self.drop_positions.get(label)
        if pos is not None:
            return float(pos[0]), float(pos[1]), float(pos[2])
        # Fallback to v1 single drop with default Z for tray
        return float(self.fallback_drop_x), float(self.fallback_drop_y), float(self.z_drop_default)

    def filter_detection_by_drop_zone(self, X_mm, Y_mm, label: str):
        """
        Ignore detections that are too close to THAT LABEL'S drop zone if available,
        else apply the fallback single-drop region.
        """
        pos = self.drop_positions.get(label)
        if pos:
            drop_x, drop_y = pos[0], pos[1]
        else:
            drop_x, drop_y = self.fallback_drop_x, self.fallback_drop_y
        return (abs(X_mm - drop_x) < self.drop_filter_mm and
                abs(Y_mm - drop_y) < self.drop_filter_mm)

    # --- Conversational flow ---

    def start_category_run(self, label: str):
        """Begin picking only this category until none remain."""
        self.active_label = label
        self._picked_ids.clear()
        self.active_done_miss = 0
        self.pick_mode_active = True

    def finish_category_run(self):
        """Called when that category appears cleared."""
        lbl = self.active_label or ""
        self.pick_mode_active = False
        self.active_label = None
        self.active_done_miss = 0
        self._picked_ids.clear()
        tts.say(f"Done with {lbl}. Say another fruit.")

    # --- Detection handling / robot execution ---

    def process_detections_for_robot(self, detections, frame_width, frame_height):
        """Fill self.last_detections with calibrated pixels/labels/IDs."""
        self.last_detections.clear()

        for det in detections:
            label = det.get_label().strip().lower() if isinstance(det.get_label(), str) else None
            if label not in Z_PICK_DICT:
                continue

            bbox = det.get_bbox()
            track_id = 0
            track = det.get_objects_typed(hailo.HAILO_UNIQUE_ID)
            if len(track) == 1:
                track_id = track[0].get_id()

            cx = bbox.xmin() + (bbox.width() / 2.0)
            cy = bbox.ymin() + (bbox.height() / 2.0)
            u = cx * frame_width if cx <= 1.0 else cx
            v = cy * frame_height if cy <= 1.0 else cy

            if MIRROR_X and frame_width is not None:
                u = (frame_width - u)
            if UNDISTORT_BEFORE_H:
                u, v = undistort_point_like_undistort_image(u, v, self.K, self.dist)

            if self.H is not None:
                X_mm, Y_mm = self.pixel_to_xy(u, v)
                if self.filter_detection_by_drop_zone(X_mm, Y_mm, label):
                    continue

            self.last_detections.append((u, v, label, track_id))

        return len(self.last_detections)

    def pick_all_step(self):
        # Only run when voice mode has armed the picker
        if not self.pick_mode_active or not self.active_label:
            return

        # If the robot is already moving, do nothing this frame
        if self.is_robot_moving:
            return

        # Only consider detections matching the active label
        candidates = []
        for (u_cal, v_cal, label, track_id) in self.last_detections:
            if label != self.active_label:
                continue
            if track_id and track_id in self._picked_ids:
                continue
            candidates.append((u_cal, v_cal, label, track_id))

        if not candidates:
            self.active_done_miss += 1
            if self.active_done_miss >= self.active_done_patience:
                self.finish_category_run()
            return

        self.active_done_miss = 0
        cx0, cy0 = CALIB_FRAME_W / 2, CALIB_FRAME_H / 2
        target = min(candidates, key=lambda d: (d[0] - cx0) ** 2 + (d[1] - cy0) ** 2)

        if ROBOT_AVAILABLE and self.robot is not None:
            with self.robot_lock:
                # if not self.is_robot_moving:
                #     try:
                #         tts.say("Moving to pick.")
                #     except Exception:
                #         pass
                    self.is_robot_moving = True
                    self.robot_thread = threading.Thread(
                        target=self.robot_worker, args=target, daemon=True
                    )
                    self.robot_thread.start()
                    if target[3] != 0:
                        self._picked_ids.add(target[3])

    def robot_worker(self, u_cal, v_cal, label, track_id):
        """Convert cal-pixels → XY and perform pick-and-place with smart drop selection."""
        print(f"⬇ Pick → {label} (ID:{track_id}) pix_cal=({u_cal:.1f},{v_cal:.1f})")

        try:
            if not ROBOT_AVAILABLE or self.robot is None:
                print("Robot not available.")
                tts.say("Robot is not available.")
                return

            X, Y = self.pixel_to_xy(u_cal, v_cal)
            Z_pick = self.z_pick_dict.get(label, self.z_pick_default)

            drop_x, drop_y, drop_z = self.get_drop_xyz(label)

            print(f"  → XY(mm)=({X:.1f},{Y:.1f},{Z_pick})  | drop=({drop_x:.1f},{drop_y:.1f},{drop_z:.1f})")

            with self.robot_lock:
                if not self.pick_mode_active or label != (self.active_label or ""):
                    print("Pick cancelled (state changed).")
                    return

                # Prefer tray paths if available and a per-label drop exists
                use_tray = (
                    USE_TRAY_PATHS_IF_AVAILABLE and
                    label in self.drop_positions and
                    hasattr(self.robot, "pick_and_place_tray_loc")
                )

                if use_tray:
                    # reasonable defaults; adjust for your rig
                    staging       = (257.7,   6.5, 66.3)
                    tray_approach = ( 91.2, -239.5, 77.9)
                    self.robot.pick_and_place_tray_loc(
                        X + self.camera_offset_x,
                        Y + self.camera_offset_y,
                        Z_pick,
                        drop_x,
                        drop_y,
                        drop_z,
                        staging=staging,
                        tray_approach=tray_approach
                    )
                else:
                    # fall back to classic single-segment drop
                    if hasattr(self.robot, "pick_and_place"):
                        self.robot.pick_and_place(
                            X + self.camera_offset_x,
                            Y + self.camera_offset_y,
                            Z_pick,
                            drop_x,
                            drop_y,
                            self.z_drop_default
                        )
                    else:
                        # If classic method is missing, use tray_loc with defaults anyway
                        staging       = (257.7,   6.5, 66.3)
                        tray_approach = ( 91.2, -239.5, 77.9)
                        self.robot.pick_and_place_tray_loc(
                            X + self.camera_offset_x,
                            Y + self.camera_offset_y,
                            Z_pick,
                            drop_x,
                            drop_y,
                            drop_z,
                            staging=staging,
                            tray_approach=tray_approach
                        )

                self.robot.moveHome()
                print("Pick complete.")
                tts.say(f"Successfully picked.")

        except Exception as e:
            print(f"Robot move failed: {e}")
            tts.say(f"Sorry, I could not complete the pick for {label}.")
        finally:
            with self.robot_lock:
                self.is_robot_moving = False

    # --- UI overlay / per-frame processing ---

    def annotate_frame_with_robot_info(self, frame, detection_count, width, height):
        if frame is None:
            return

        is_moving_status = "ACTIVE" if self.is_robot_moving else "IDLE"

        cv2.putText(frame, f"Detections: {detection_count}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        status = (f"Robot:{'ON' if self.robot is not None else 'DISABLED'} "
                  f"| Mode:{'RUN' if self.pick_mode_active else 'IDLE'} "
                  f"| Active:{self.active_label or '-'}")
        cv2.putText(frame, status, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        cv2.putText(frame, f"Robot Motion: {is_moving_status}", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

        if DRAW_OVERLAY and self.active_label:
            dx, dy, _ = self.get_drop_xyz(self.active_label)
            cv2.putText(frame, f"Drop: {self.active_label} → ({dx:.1f}, {dy:.1f})",
                        (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

    def process_callback_detections(self, detections, format_info, frame=None):
        width, height = format_info[1], format_info[2]

        detection_count = self.process_detections_for_robot(detections, width, height)

        self.pick_all_step()

        if self.use_frame and frame is not None and DRAW_OVERLAY:
            try:
                if self.last_detections and not self.is_robot_moving and self.active_label:
                    cx0, cy0 = CALIB_FRAME_W / 2, CALIB_FRAME_H / 2
                    filtered = [d for d in self.last_detections if d[2] == self.active_label]
                    if filtered:
                        target = min(filtered, key=lambda d: (d[0] - cx0) ** 2 + (d[1] - cy0) ** 2)
                        u_cal, v_cal, _, _ = target
                        sx = (width / CALIB_FRAME_W) if CALIB_FRAME_W else 1.0
                        sy = (height / CALIB_FRAME_H) if CALIB_FRAME_H else 1.0
                        u_show = width - (u_cal * sx) if MIRROR_X else (u_cal * sx)
                        v_show = v_cal * sy
                        cv2.circle(frame, (int(u_show), int(v_show)), 6, (255, 0, 0), -1)
            except Exception:
                pass

            self.annotate_frame_with_robot_info(frame, len(self.last_detections), width, height)
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            self.set_frame(frame)

        return ""

# ======================================================================
# Pad probe callback for Hailo GStreamer app
# ======================================================================

def app_callback(pad, info, user_data):
    buffer = info.get_buffer()
    if buffer is None:
        return Gst.PadProbeReturn.OK

    user_data.increment()
    format, width, height = get_caps_from_pad(pad)
    format_info = (format, width, height)

    frame = None
    if user_data.use_frame and format is not None and width is not None and height is not None:
        frame = get_numpy_from_buffer(buffer, format, width, height)

    roi = hailo.get_roi_from_buffer(buffer)
    detections = roi.get_objects_typed(hailo.HAILO_DETECTION)

    msg = user_data.process_callback_detections(detections, format_info, frame)
    if msg:
        print(msg, end="")
    return Gst.PadProbeReturn.OK

# ======================================================================
# Voice callback (only fruit names)
# ======================================================================

def on_voice_label(label, all_targets=None):
    cmd = (label or "").strip().lower()
    user_data.start_category_run(cmd)

# ======================================================================
# Main
# ======================================================================

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    env_file     = project_root / ".env"
    os.environ["HAILO_ENV_FILE"] = str(env_file)

    user_data = user_app_callback_class()

    mic_mon = None
    # if ENABLE_GST_MON:
    #     mic_mon = MicGst(alsa_device=MIC_ALSA_DEVICE, log_levels=True, level_interval_ms=200)
    #     mic_mon.start()

    MIC_DEVICE_INDEX = pick_working_mic_index()
    voice = VoiceListener(device_index=MIC_DEVICE_INDEX, on_label=on_voice_label)
    voice.start()

    app = GStreamerDetectionApp(app_callback, user_data)

    print("Robot Integration Active!")
    if ROBOT_AVAILABLE and user_data.robot is not None:
        print("  - Voice: say a fruit (e.g., 'red apples', 'strawberry', 'white radish').")

    try:
        app.run()
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        try:
            tts.stop()
        except Exception:
            pass
        if mic_mon:
            mic_mon.stop()
        if ROBOT_AVAILABLE and user_data.robot:
            print("Attempting to home robot before exit.")
            with user_data.robot_lock:
                try:
                    user_data.robot.moveHome()
                except Exception:
                    pass