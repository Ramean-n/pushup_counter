from __future__ import annotations
import math
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
OUTPUT_PATH = ROOT / "output.mp4"
OUTPUT_FPS = 30.0
UP_ANGLE = 155.0
DOWN_ANGLE = 100.0
HYSTERESIS = 5.0
MIN_DOWN_FRAMES = 3
MIN_UP_FRAMES = 3
VISIBILITY_THRESHOLD = 0.5
GOOD_FORM_THRESHOLD = 75.0
PoseLandmark = vision.PoseLandmark
POSE_CONNECTIONS = vision.PoseLandmarksConnections.POSE_LANDMARKS
@dataclass
class RepRecord:
    number: int
    timestamp: str
    form: str
    minimum_angle: float
    form_score: float
@dataclass
class Workout:
    source: str
    capture: cv2.VideoCapture
    landmarker: Any
    writer: cv2.VideoWriter
    fps: float
    frame_count: int
    source_path: Path | None = None
    frame_index: int = 0
    reps: list[RepRecord] = field(default_factory=list)
    phase: str = "WAITING"
    rep_min_angle: float = 180.0
    rep_bad_form: bool = False
    rep_form_score_sum: float = 0.0
    rep_form_frame_count: int = 0
    minimum_angles: list[float] = field(default_factory=list)
    elbow_angle: float | None = None
    left_elbow_angle: float | None = None
    right_elbow_angle: float | None = None
    elbow_side: str = "RIGHT"
    current_form_score: float = 100.0
    down_frames: int = 0
    up_frames: int = 0
    incomplete_feedback_frames: int = 0
    feedback: str = "Position yourself side-on to the camera"
    progress: float = 0.0
    video_progress: float = 0.0
    last_frame: np.ndarray | None = None
    done: bool = False
    error: str | None = None
def _xy(point: Any) -> np.ndarray:
    if hasattr(point, "x") and hasattr(point, "y"):
        return np.array([float(point.x), float(point.y)], dtype=np.float64)
    return np.asarray(point, dtype=np.float64)[:2]
def calculate_angle(first: Any, middle: Any, last: Any) -> float | None:
    """Return the angle at middle in degrees, or None for degenerate points."""
    first_vector = _xy(first) - _xy(middle)
    last_vector = _xy(last) - _xy(middle)
    denominator = float(np.linalg.norm(first_vector) * np.linalg.norm(last_vector))
    if denominator < 1e-8:
        return None
    cosine = float(np.dot(first_vector, last_vector) / denominator)
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))
def _landmark_confidence(landmark: Any) -> float:
    visibility = float(getattr(landmark, "visibility", 0.0))
    presence = getattr(landmark, "presence", None)
    if presence is None:
        return visibility
    return min(visibility, float(presence))
def _visible(landmark: Any) -> bool:
    return _landmark_confidence(landmark) >= VISIBILITY_THRESHOLD
def _angle_for(landmarks: list[Any], first: int, middle: int,
               last: int) -> tuple[float | None, float]:
    points = (landmarks[int(first)], landmarks[int(middle)], landmarks[int(last)])
    confidence = min(_landmark_confidence(point) for point in points)
    if confidence < VISIBILITY_THRESHOLD:
        return None, confidence
    return calculate_angle(*points), confidence
def _arm_analysis(landmarks: list) -> tuple[
    float | None, float | None, float, float, str
]:
    left_angle, left_confidence = _angle_for(
        landmarks, PoseLandmark.LEFT_SHOULDER,
        PoseLandmark.LEFT_ELBOW, PoseLandmark.LEFT_WRIST,
    )
    right_angle, right_confidence = _angle_for(
        landmarks, PoseLandmark.RIGHT_SHOULDER,
        PoseLandmark.RIGHT_ELBOW, PoseLandmark.RIGHT_WRIST,
    )
    if left_angle is None and right_angle is None:
        return None, None, left_confidence, right_confidence, "RIGHT"
    if right_angle is not None and (
        left_angle is None or right_confidence >= left_confidence
    ):
        return left_angle, right_angle, left_confidence, right_confidence, "RIGHT"
    return left_angle, right_angle, left_confidence, right_confidence, "LEFT"

def _side_posture(landmarks: list, side: str) -> tuple[
    str, bool, float, float
] | None:
    prefix = "LEFT" if side == "LEFT" else "RIGHT"
    shoulder = landmarks[int(getattr(PoseLandmark, f"{prefix}_SHOULDER"))]
    hip = landmarks[int(getattr(PoseLandmark, f"{prefix}_HIP"))]
    knee = landmarks[int(getattr(PoseLandmark, f"{prefix}_KNEE"))]
    ankle = landmarks[int(getattr(PoseLandmark, f"{prefix}_ANKLE"))]
    points = (shoulder, hip, knee, ankle)
    confidence = min(_landmark_confidence(point) for point in points)
    if confidence < VISIBILITY_THRESHOLD:
        return None

    body_angle = calculate_angle(shoulder, hip, ankle)
    knee_angle = calculate_angle(hip, knee, ankle)
    if body_angle is None:
        return None

    shoulder_y = float(shoulder.y)
    ankle_y = float(ankle.y)
    body_length = max(
        0.001,
        math.hypot(float(ankle.x) - float(shoulder.x), ankle_y - shoulder_y),
    )
    expected_hip_y = shoulder_y + (ankle_y - shoulder_y) * 0.5
    hip_offset = (float(hip.y) - expected_hip_y) / body_length

    body_score = float(np.clip(100.0 - max(0.0, 160.0 - body_angle) * 2.5,
                               40.0, 100.0))
    knee_score = 100.0
    if knee_angle is not None:
        knee_score = float(np.clip(
            100.0 - max(0.0, 160.0 - knee_angle) * 2.5, 40.0, 100.0
        ))
    score = min(body_score, knee_score)

    if hip_offset > 0.055:
        return "Raise Your Hips", False, score * 0.65, confidence
    if hip_offset < -0.055:
        return "Lower Your Hips", False, score * 0.75, confidence
    if body_angle < 160.0:
        return "Keep Your Back Straight", False, score * 0.75, confidence
    if knee_angle is not None and knee_angle < 160.0:
        return "Straighten Your Legs", False, score * 0.80, confidence
    return "Good Form", True, score, confidence


def check_posture(landmarks: list, preferred_side: str = "RIGHT") -> tuple[
    str, bool, float
]:
    """Evaluate side-view body alignment using the most reliable body side."""
    candidates = {
        side: result
        for side in ("LEFT", "RIGHT")
        if (result := _side_posture(landmarks, side)) is not None
    }
    if not candidates:
        return "Position yourself side-on", False, 50.0
    selected_side = max(candidates, key=lambda side: candidates[side][3])
    if (
        preferred_side in candidates
        and candidates[preferred_side][3] >= candidates[selected_side][3] - 0.05
    ):
        selected_side = preferred_side
    selected = candidates[selected_side]
    return selected[0], selected[1], selected[2]


def count_pushup(angle: float | None, workout: Workout, form_score: float) -> None:
    """Count only a complete, hysteresis-confirmed UP -> DOWN -> UP repetition."""
    if angle is None:
        workout.down_frames = 0
        workout.up_frames = 0
        return
    workout.elbow_angle = angle
    workout.current_form_score = form_score

    if workout.phase in ("DESCENDING", "DOWN", "ASCENDING"):
        workout.rep_form_score_sum += form_score
        workout.rep_form_frame_count += 1

    if workout.phase == "WAITING":
        if angle >= UP_ANGLE:
            workout.phase = "UP"
        return

    if workout.phase == "UP" and angle <= UP_ANGLE - HYSTERESIS:
        workout.phase = "DESCENDING"
        workout.rep_min_angle = angle
        workout.rep_bad_form = form_score < GOOD_FORM_THRESHOLD
        workout.rep_form_score_sum = form_score
        workout.rep_form_frame_count = 1
        workout.down_frames = 0
        workout.up_frames = 0
    elif workout.phase == "DESCENDING":
        workout.rep_min_angle = min(workout.rep_min_angle, angle)
        workout.rep_bad_form = (
            workout.rep_bad_form or form_score < GOOD_FORM_THRESHOLD
        )
        if angle <= DOWN_ANGLE:
            workout.down_frames += 1
            if workout.down_frames >= MIN_DOWN_FRAMES:
                workout.phase = "DOWN"
        else:
            workout.down_frames = 0
        if angle >= UP_ANGLE:
            workout.phase = "UP"
            workout.rep_min_angle = 180.0
            workout.rep_bad_form = False
            workout.rep_form_score_sum = 0.0
            workout.rep_form_frame_count = 0
            workout.down_frames = 0
            workout.up_frames = 0
            workout.incomplete_feedback_frames = 15
            workout.progress = 0.0
    elif workout.phase == "DOWN":
        workout.rep_min_angle = min(workout.rep_min_angle, angle)
        workout.rep_bad_form = (
            workout.rep_bad_form or form_score < GOOD_FORM_THRESHOLD
        )
        if angle > DOWN_ANGLE + HYSTERESIS:
            workout.phase = "ASCENDING"
            workout.down_frames = 0
            workout.up_frames = 0
    elif workout.phase == "ASCENDING":
        workout.rep_min_angle = min(workout.rep_min_angle, angle)
        workout.rep_bad_form = (
            workout.rep_bad_form or form_score < GOOD_FORM_THRESHOLD
        )
        if angle <= DOWN_ANGLE:
            workout.phase = "DOWN"
            workout.up_frames = 0
        elif angle >= UP_ANGLE:
            workout.up_frames += 1
            if workout.up_frames >= MIN_UP_FRAMES:
                rep_score = (
                    workout.rep_form_score_sum / workout.rep_form_frame_count
                    if workout.rep_form_frame_count else form_score
                )
                is_good = rep_score >= GOOD_FORM_THRESHOLD
                workout.reps.append(RepRecord(
                    number=len(workout.reps) + 1,
                    timestamp=time.strftime(
                        "%H:%M:%S",
                        time.gmtime(workout.frame_index / max(workout.fps, 1.0)),
                    ),
                    form="Good" if is_good else "Bad",
                    minimum_angle=workout.rep_min_angle,
                    form_score=rep_score,
                ))
                workout.minimum_angles.append(workout.rep_min_angle)
                workout.phase = "UP"
                workout.rep_min_angle = 180.0
                workout.rep_bad_form = False
                workout.rep_form_score_sum = 0.0
                workout.rep_form_frame_count = 0
                workout.down_frames = 0
                workout.up_frames = 0
                workout.progress = 0.0
        else:
            workout.up_frames = 0

    if workout.phase in ("DESCENDING", "DOWN"):
        workout.progress = float(np.clip(
            (UP_ANGLE - angle) / (UP_ANGLE - DOWN_ANGLE) * 100.0, 0.0, 100.0
        ))
    elif workout.phase == "ASCENDING":
        workout.progress = float(np.clip(
            (UP_ANGLE - angle) / (UP_ANGLE - DOWN_ANGLE) * 100.0, 0.0, 100.0
        ))


def ensure_model() -> Path:
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size:
        return MODEL_PATH
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="pose_landmarker_", suffix=".download",
            dir=ROOT, delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            with temporary_path.open("wb") as model_file:
                while chunk := response.read(1024 * 1024):
                    model_file.write(chunk)
        if temporary_path.stat().st_size < 100_000:
            raise OSError("The downloaded Pose Landmarker model is incomplete.")
        temporary_path.replace(MODEL_PATH)
        return MODEL_PATH
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _draw_overlay(frame: np.ndarray, workout: Workout, feedback: str) -> None:
    height, width = frame.shape[:2]
    panel_height = max(180, min(225, height // 3))
    shade = frame.copy()
    cv2.rectangle(shade, (0, 0), (min(width, 630), panel_height), (13, 23, 38), -1)
    cv2.addWeighted(shade, 0.82, frame, 0.18, 0, frame)
    scale = min(1.2, max(0.8, width / 1200))
    font = cv2.FONT_HERSHEY_SIMPLEX
    stage = {
        "WAITING": "WAITING FOR UP",
        "UP": "UP",
        "DESCENDING": "MOVING",
        "DOWN": "DOWN",
        "ASCENDING": "MOVING",
    }[workout.phase]
    lines = [
        (f"Push-Ups: {len(workout.reps)}", (80, 235, 145), 0.9),
        (f"Stage: {stage}", (245, 245, 245), 0.62),
        (f"Left elbow: {workout.left_elbow_angle:.1f} deg"
         if workout.left_elbow_angle is not None else "Left elbow: unavailable",
         (245, 245, 245), 0.62),
        (f"Right elbow: {workout.right_elbow_angle:.1f} deg"
         if workout.right_elbow_angle is not None else "Right elbow: unavailable",
         (245, 245, 245), 0.62),
        (feedback, (75, 235, 110) if feedback == "Good Form" else (55, 70, 255), 0.62),
    ]
    y = int(32 * scale)
    for text, color, size in lines:
        cv2.putText(frame, text, (int(18 * scale), y), font, size * scale,
                    color, max(1, int(2 * scale)), cv2.LINE_AA)
        y += int(34 * scale)
    bar_left, bar_top = int(18 * scale), panel_height - int(22 * scale)
    bar_width = min(int(300 * scale), max(1, width - bar_left * 2))
    cv2.rectangle(frame, (bar_left, bar_top), (bar_left + bar_width, panel_height - 8),
                  (90, 100, 115), 1)
    filled = int(bar_width * workout.progress / 100)
    if filled:
        cv2.rectangle(frame, (bar_left, bar_top),
                      (bar_left + filled, panel_height - 8), (70, 220, 135), -1)
    cv2.putText(frame, f"Rep depth {workout.progress:.0f}%",
                (bar_left + bar_width + 12, panel_height - 12),
                font, 0.5 * scale, (235, 235, 235), 1, cv2.LINE_AA)


def _choose_feedback(
    workout: Workout, posture_feedback: str, active_angle: float | None,
) -> str:
    if active_angle is None:
        return "Arm landmarks unavailable"
    if posture_feedback != "Good Form":
        return posture_feedback
    if workout.incomplete_feedback_frames > 0:
        return "Go Lower"
    if workout.phase == "WAITING":
        return "Position yourself side-on"
    if workout.phase == "UP" and active_angle < UP_ANGLE:
        return "Extend Your Arms"
    if workout.phase == "DESCENDING" and active_angle > DOWN_ANGLE + 10.0:
        return "Go Lower"
    if workout.phase == "ASCENDING" and active_angle < UP_ANGLE:
        return "Extend Your Arms"
    return "Good Form"


def _process_frame(workout: Workout, frame: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp_ms = int(workout.frame_index * 1000 / max(workout.fps, 1.0))
    result = workout.landmarker.detect_for_video(image, timestamp_ms)
    feedback = "Pose not detected - check visibility"
    if result.pose_landmarks:
        landmarks = result.pose_landmarks[0]
        height, width = frame.shape[:2]
        points = {
            index: (
                min(width - 1, max(0, int(point.x * width))),
                min(height - 1, max(0, int(point.y * height))),
            )
            for index, point in enumerate(landmarks)
            if _visible(point)
        }
        for connection in POSE_CONNECTIONS:
            if connection.start in points and connection.end in points:
                cv2.line(
                    frame, points[connection.start], points[connection.end],
                    (70, 220, 135), max(2, width // 700), cv2.LINE_AA,
                )
        for point in points.values():
            cv2.circle(frame, point, max(3, width // 300),
                       (0, 220, 255), cv2.FILLED, cv2.LINE_AA)
        left_angle, right_angle, _, _, active_side = _arm_analysis(landmarks)
        workout.left_elbow_angle = left_angle
        workout.right_elbow_angle = right_angle
        workout.elbow_side = active_side
        active_angle = (
            right_angle if active_side == "RIGHT" else left_angle
        )
        workout.elbow_angle = active_angle
        posture_feedback, _, form_score = check_posture(
            landmarks, preferred_side=active_side
        )
        count_pushup(active_angle, workout, form_score)
        feedback = _choose_feedback(workout, posture_feedback, active_angle)
        workout.feedback = feedback
        if workout.incomplete_feedback_frames > 0:
            workout.incomplete_feedback_frames -= 1
    else:
        workout.elbow_angle = None
        workout.left_elbow_angle = None
        workout.right_elbow_angle = None
        workout.feedback = feedback
    _draw_overlay(frame, workout, feedback)
    workout.writer.write(frame)
    workout.frame_index += 1
    workout.video_progress = (
        min(100.0, 100.0 * workout.frame_index / workout.frame_count)
        if workout.frame_count > 0 else 0.0
    )
    workout.last_frame = frame
    return frame


def _close_workout(workout: Workout) -> None:
    workout.capture.release()
    workout.writer.release()
    workout.landmarker.close()
    if workout.source_path is not None:
        workout.source_path.unlink(missing_ok=True)
    workout.done = True


def _start_workout(source: str, uploaded_file: Any, camera_index: int) -> Workout:
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(ensure_model())),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)
    if source == "Uploaded video":
        suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            source_path = Path(temp_file.name)
        capture = cv2.VideoCapture(str(source_path))
    else:
        source_path = None
        capture = cv2.VideoCapture(camera_index)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not capture.isOpened():
        capture.release()
        landmarker.close()
        if source_path is not None:
            source_path.unlink(missing_ok=True)
        raise OSError("Could not open the selected video or webcam.")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        capture.release()
        landmarker.close()
        if source_path is not None:
            source_path.unlink(missing_ok=True)
        raise ValueError("The video source returned invalid frame dimensions.")
    if fps <= 0 or not math.isfinite(fps):
        fps = OUTPUT_FPS
    if source != "Uploaded video" or frame_count <= 0:
        frame_count = 0

    writer = cv2.VideoWriter(
        str(OUTPUT_PATH), cv2.VideoWriter_fourcc(*"mp4v"),
        OUTPUT_FPS, (width, height),
    )
    if not writer.isOpened():
        capture.release()
        writer.release()
        landmarker.close()
        if source_path is not None:
            source_path.unlink(missing_ok=True)
        raise OSError(f"Could not create the processed video at {OUTPUT_PATH}.")
    return Workout(
        source=source,
        capture=capture,
        landmarker=landmarker,
        writer=writer,
        fps=fps,
        frame_count=frame_count,
        source_path=source_path,
    )


def _summary(workout: Workout) -> None:
    total = len(workout.reps)
    good = sum(rep.form == "Good" for rep in workout.reps)
    bad = total - good
    average_form_score = (
        float(np.mean([rep.form_score for rep in workout.reps]))
        if workout.reps else 0.0
    )
    average_depth = (
        float(np.mean([180.0 - angle for angle in workout.minimum_angles]))
        if workout.minimum_angles else 0.0
    )
    st.subheader("Workout summary")
    columns = st.columns(5)
    for column, (label, value) in zip(columns, (
        ("Total Reps", str(total)),
        ("Correct Reps", str(good)),
        ("Incorrect Reps", str(bad)),
        ("Average Form Score", f"{average_form_score:.1f}%"),
        ("Average Depth", f"{average_depth:.1f}° flexion"),
    )):
        column.metric(label, value)
    if workout.reps:
        st.subheader("Rep history")
        st.dataframe(pd.DataFrame([
            {
                "Rep": rep.number,
                "Timestamp": rep.timestamp,
                "Form quality": rep.form,
                "Form score": f"{rep.form_score:.1f}%",
                "Bottom elbow angle": f"{rep.minimum_angle:.1f}°",
            }
            for rep in workout.reps
        ]), use_container_width=True, hide_index=True)
    if OUTPUT_PATH.is_file() and OUTPUT_PATH.stat().st_size:
        st.download_button(
            "Download output.mp4", data=OUTPUT_PATH.read_bytes(),
            file_name="output.mp4", mime="video/mp4",
            type="primary", key="download_output",
        )
        st.video(OUTPUT_PATH)


@st.fragment(run_every="0.1s")
def _workout_panel() -> None:
    workout: Workout | None = st.session_state.get("workout")
    if workout is None:
        return
    if workout.done:
        if workout.error:
            st.error(f"Video processing failed: {workout.error}")
        else:
            _summary(workout)
        return
    if not st.session_state.get("paused", True):
        try:
            for _ in range(3):
                success, frame = workout.capture.read()
                if not success:
                    _close_workout(workout)
                    break
                _process_frame(workout, frame)
                if workout.source != "Uploaded video":
                    break
        except Exception as error:
            _close_workout(workout)
            workout.error = str(error)
    processing_section = st.container(key="processing_video_section")
    processing_section.markdown("### Processing Video")
    preview_placeholder = processing_section.empty()
    if workout.last_frame is not None:
        preview = cv2.cvtColor(workout.last_frame, cv2.COLOR_BGR2RGB)
        encoded, preview_bytes = cv2.imencode(".jpg", preview)
        if not encoded:
            raise OSError("Could not encode the processed video frame.")
        preview_placeholder.image(
            preview_bytes.tobytes(),
            output_format="JPEG",
            use_container_width=True,
        )
    else:
        preview_placeholder.caption("Waiting for the first processed frame...")
    st.progress(workout.progress / 100.0,
                text=f"Current rep depth: {workout.progress:.0f}%")
    if workout.frame_count:
        st.progress(workout.video_progress / 100.0,
                    text=f"Video processed: {workout.video_progress:.1f}%")
    stage = {
        "WAITING": "WAITING FOR UP",
        "UP": "UP",
        "DESCENDING": "MOVING",
        "DOWN": "DOWN",
        "ASCENDING": "MOVING",
    }[workout.phase]
    metrics = st.columns(5)
    metrics[0].metric("Push-up count", len(workout.reps))
    metrics[1].metric("Current stage", stage)
    metrics[2].metric(
        "Left elbow",
        f"{workout.left_elbow_angle:.1f}°"
        if workout.left_elbow_angle is not None else "N/A",
    )
    metrics[3].metric(
        "Right elbow",
        f"{workout.right_elbow_angle:.1f}°"
        if workout.right_elbow_angle is not None else "N/A",
    )
    metrics[4].metric("Current rep depth", f"{workout.progress:.0f}%")
    st.info(workout.feedback)
    if workout.reps:
        st.dataframe(pd.DataFrame([
            {
                "Rep": rep.number,
                "Timestamp": rep.timestamp,
                "Form quality": rep.form,
            }
            for rep in workout.reps[-10:]
        ]), use_container_width=True, hide_index=True)
    if workout.done:
        st.session_state.paused = True
        if workout.error:
            st.error(f"Video processing failed: {workout.error}")
        else:
            _summary(workout)


def main() -> None:
    st.set_page_config(page_title="Push-Up Counter", page_icon="⚡", layout="wide")
    st.markdown("""
        <style>
        div.st-key-pause_button button:not(:disabled) {
            background-color: #f59e0b !important;
            border-color: #f59e0b !important;
            color: #ffffff !important;
        }
        div.st-key-reset_button button:not(:disabled) {
            background-color: #dc2626 !important;
            border-color: #dc2626 !important;
            color: #ffffff !important;
        }
        div.st-key-download_output button:not(:disabled) {
            background-color: #2563eb !important;
            border-color: #2563eb !important;
            color: #ffffff !important;
        }
        </style>
    """, unsafe_allow_html=True)
    st.title("Real-Time Push-Up Counter & Posture Detection")
    st.caption(
        "For best pose visibility, position the camera side-on with your full body in view. "
        "The webcam option uses a camera attached to the computer running Streamlit."
    )
    source = st.radio("Input source", ("Uploaded video", "Live webcam"), horizontal=True)
    uploaded_file = None
    camera_index = 0
    if source == "Uploaded video":
        uploaded_file = st.file_uploader(
            "Choose a video", type=("mp4", "avi", "mov", "m4v")
        )
    else:
        camera_index = st.number_input(
            "Webcam device index", min_value=0, max_value=10, value=0, step=1
        )

    controls = st.columns(3)
    current_workout = st.session_state.get("workout")
    if controls[0].button("Start / Resume", type="primary", disabled=(
        source == "Uploaded video" and uploaded_file is None
        and (current_workout is None or current_workout.done)
    )):
        current = st.session_state.get("workout")
        if current is None or current.done:
            try:
                st.session_state.workout = _start_workout(
                    source, uploaded_file, int(camera_index)
                )
            except Exception as error:
                st.error(f"Could not start the push-up analyzer: {error}")
                return
        st.session_state.paused = False
    if controls[1].button("Pause", key="pause_button", disabled=(
        st.session_state.get("workout") is None
        or st.session_state.workout.done
    )):
        st.session_state.paused = True
    if controls[2].button("Reset", key="reset_button"):
        current = st.session_state.get("workout")
        if current is not None and not current.done:
            _close_workout(current)
        st.session_state.workout = None
        st.session_state.paused = True

    _workout_panel()
    st.caption(
        "A repetition counts only after the elbow passes below 90° and returns above 160°. "
        "The annotated recording is saved as output.mp4."
    )


if __name__ == "__main__":
    main()
