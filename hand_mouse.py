import sys
import os
import time
import urllib.request
import collections
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from pynput.mouse import Button, Controller
import subprocess

# ── model ─────────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# ── hand skeleton connections ─────────────────────────────────────────────────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]

# ── constants ─────────────────────────────────────────────────────────────────
# Scroll: displacement from anchor (px) that equals 1 tick/frame
SCROLL_PX_PER_TICK = 20
# Dead-zone around scroll anchor before scrolling starts (px)
SCROLL_DEAD_ZONE   = 12
SMOOTH_LEN         = 5

FINGERTIPS = [8, 12, 16, 20]
PIPS       = [6, 10, 14, 18]


# ── screen size ───────────────────────────────────────────────────────────────
def _get_screen_size():
    try:
        from Quartz import CGDisplayBounds, CGMainDisplayID
        b = CGDisplayBounds(CGMainDisplayID())
        return int(b.size.width), int(b.size.height)
    except Exception:
        import subprocess, re
        out = subprocess.check_output(["system_profiler", "SPDisplaysDataType"]).decode()
        m = re.search(r"Resolution: (\d+) x (\d+)", out)
        return (int(m.group(1)), int(m.group(2))) if m else (1920, 1080)

SCREEN_W, SCREEN_H = _get_screen_size()


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand_landmarker.task (~6 MB) …", flush=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")


def make_detector():
    base = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
    opts = mp_vision.HandLandmarkerOptions(
        base_options=base,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        running_mode=mp_vision.RunningMode.VIDEO,
    )
    return mp_vision.HandLandmarker.create_from_options(opts)


# ── gesture detection ─────────────────────────────────────────────────────────
def get_finger_states(lm):
    """(thumb, index, middle, ring, pinky) — True = extended."""
    states = [lm[tip].y < lm[pip].y for tip, pip in zip(FINGERTIPS, PIPS)]
    thumb  = lm[4].x < lm[3].x
    return (thumb, *states)


def classify_gesture(thumb, index, middle, ring, pinky):
    """
    MOVE   : thumb + index up, rest curled
    SCROLL : index + middle up, rest curled (thumb ignored)
    CLICK  : all fingers curled (fist)
    ACTION : all five fingers open → Mission Control
    """
    if not any([thumb, index, middle, ring, pinky]):
        return "CLICK"
    if all([thumb, index, middle, ring, pinky]):
        return "ACTION"
    if index and middle and not ring and not pinky:
        return "SCROLL"
    if thumb and index and not middle and not ring and not pinky:
        return "MOVE"
    return "IDLE"


def draw_landmarks(frame, lm, w, h):
    pts = [(int(l.x * w), int(l.y * h)) for l in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (200, 200, 200), 1)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (0, 180, 255), -1)


# ── gesture guide panel ───────────────────────────────────────────────────────
#   Each entry: (label, color_bgr, fingers=(thumb,idx,mid,ring,pinky), pinch)
GESTURE_DEFS = [
    ("MOVE",   (0, 220,   0), (True,  True,  False, False, False), False),
    ("CLICK",  (0, 140, 255), (False, False, False, False, False), False),
    ("SCROLL", (0, 210, 255), (False, True,  True,  False, False), False),
    ("ACTION", (255, 180,   0), (True,  True,  True,  True,  True),  False),
]

_THUMB_W   = 68    # thumbnail box width
_THUMB_H   = 82    # thumbnail box height
_GUIDE_PAD = 6     # padding between thumbnails
_GUIDE_X0  = 8     # left margin (placed top-right via offset from right edge)


def _draw_one_thumb(canvas, ox, oy, label, color, fingers, pinch, active):
    """Draw a single gesture thumbnail at (ox, oy)."""
    W, H = _THUMB_W, _THUMB_H

    # semi-transparent background
    bg = canvas[oy:oy+H, ox:ox+W].copy()
    bg_fill = np.full_like(bg, 30)
    cv2.addWeighted(bg_fill, 0.65, bg, 0.35, 0, canvas[oy:oy+H, ox:ox+W])

    # border — brighter & thicker when active
    bord_col   = color if active else (70, 70, 70)
    bord_thick = 2     if active else 1
    cv2.rectangle(canvas, (ox, oy), (ox+W-1, oy+H-1), bord_col, bord_thick)

    # ── schematic hand ──────────────────────────────────────────────────
    palm_y  = oy + H - 22
    palm_x0 = ox + 14
    palm_x1 = ox + W - 8
    cv2.line(canvas, (palm_x0, palm_y), (palm_x1, palm_y), (140, 140, 140), 2)

    # four fingers: index, middle, ring, pinky
    finger_xs = [ox + 20, ox + 31, ox + 42, ox + 53]
    ext_h, curl_h = H - 32, 7
    thumb_ext, idx_ext, mid_ext, ring_ext, pinky_ext = fingers

    tips = []
    for fx, ext in zip(finger_xs, [idx_ext, mid_ext, ring_ext, pinky_ext]):
        fh  = ext_h if ext else curl_h
        fc  = (230, 230, 230) if ext else (60, 60, 60)
        cv2.line(canvas, (fx, palm_y), (fx, palm_y - fh), fc, 3)
        tip = (fx, palm_y - fh)
        cv2.circle(canvas, tip, 3, fc, -1)
        tips.append(tip)

    # thumb (diagonal from palm-left)
    t0 = (palm_x0, palm_y - 6)
    t1 = (palm_x0 - 10, palm_y - 18) if thumb_ext else (palm_x0 - 4, palm_y - 9)
    tc = (230, 230, 230) if thumb_ext else (60, 60, 60)
    cv2.line(canvas, t0, t1, tc, 3)
    cv2.circle(canvas, t1, 3, tc, -1)

    # pinch arc between thumb tip and index tip
    if pinch and thumb_ext and idx_ext:
        cv2.line(canvas, t1, tips[0], (0, 200, 255), 1)
        cv2.circle(canvas, (
            (t1[0] + tips[0][0]) // 2,
            (t1[1] + tips[0][1]) // 2,
        ), 4, (0, 200, 255), -1)

    # label
    lbl_col = color if active else (100, 100, 100)
    cv2.putText(canvas, label, (ox + 3, oy + H - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, lbl_col, 1, cv2.LINE_AA)

    # active glow dot top-right
    if active:
        cv2.circle(canvas, (ox + W - 6, oy + 6), 4, color, -1)


def draw_gesture_guide(frame, active_gesture):
    h, w = frame.shape[:2]
    n    = len(GESTURE_DEFS)
    total_h = n * _THUMB_H + (n - 1) * _GUIDE_PAD + 2 * _GUIDE_PAD

    ox0 = w - _THUMB_W - _GUIDE_X0
    oy0 = (h - total_h) // 2     # vertically centred

    for i, (label, color, fingers, pinch) in enumerate(GESTURE_DEFS):
        active = label in active_gesture
        oy = oy0 + i * (_THUMB_H + _GUIDE_PAD) + _GUIDE_PAD
        _draw_one_thumb(frame, ox0, oy, label, color, fingers, pinch, active)


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ensure_model()

    mouse = Controller()
    try:
        _ = mouse.position
    except Exception as e:
        print(
            "[WARNING] pynput cannot read mouse position.\n"
            "Add your Terminal/IDE to System Settings → Privacy & Security "
            f"→ Accessibility.\nError: {e}"
        )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("[ERROR] Cannot open webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cam_x0, cam_x1 = frame_w * 0.2, frame_w * 0.8
    cam_y0, cam_y1 = frame_h * 0.2, frame_h * 0.8

    smooth_buf      = collections.deque(maxlen=SMOOTH_LEN)
    mouse_down      = False
    last_move_pos   = None   # last cursor position set during MOVE
    scroll_anchor_y = None   # lm8 Y at the moment scroll gesture was first detected
    action_fired    = False  # debounce: fire Mission Control only once per gesture entry
    start_ms        = int(time.time() * 1000)

    print(f"Screen: {SCREEN_W}×{SCREEN_H} | Camera: {frame_w}×{frame_h}")
    print("Gestures:")
    print("  MOVE   — thumb + index up, rest curled")
    print("  CLICK  — closed fist (cursor stays at last MOVE position)")
    print("  SCROLL — index + middle up  (anchor set on entry; distance = speed)")
    print("  ACTION — all five fingers open → Mission Control")
    print("Press  q  to quit.")

    with make_detector() as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame  = cv2.flip(frame, 1)
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts_ms  = int(time.time() * 1000) - start_ms
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(mp_img, ts_ms)

            gesture = "NO HAND"

            if result.hand_landmarks:
                lm = result.hand_landmarks[0]

                draw_landmarks(frame, lm, frame_w, frame_h)

                raw_x = lm[8].x * frame_w
                raw_y = lm[8].y * frame_h
                smooth_buf.append((raw_x, raw_y))
                sm_x, sm_y = np.mean(smooth_buf, axis=0)

                sx = float(np.clip(
                    np.interp(sm_x, [cam_x0, cam_x1], [0, SCREEN_W]), 0, SCREEN_W
                ))
                sy = float(np.clip(
                    np.interp(sm_y, [cam_y0, cam_y1], [0, SCREEN_H]), 0, SCREEN_H
                ))

                thumb, index, middle, ring, pinky = get_finger_states(lm)
                gesture = classify_gesture(thumb, index, middle, ring, pinky)

                if gesture == "ACTION":
                    scroll_anchor_y = None
                    if mouse_down:
                        mouse.release(Button.left)
                        mouse_down = False
                    if not action_fired:
                        # osascript key code 160 = Mission Control (F3)
                        subprocess.Popen([
                            'osascript', '-e',
                            'tell application "System Events" to key code 160'
                        ])
                        action_fired = True

                elif gesture == "CLICK":
                    # fist — hold mouse down, cursor stays at last MOVE position
                    scroll_anchor_y = None
                    action_fired    = False
                    if last_move_pos and not mouse_down:
                        mouse.position = last_move_pos
                        mouse.press(Button.left)
                        mouse_down = True
                    elif last_move_pos and mouse_down:
                        mouse.position = last_move_pos   # keep frozen

                elif gesture == "SCROLL":
                    action_fired = False
                    if mouse_down:
                        mouse.release(Button.left)
                        mouse_down = False
                    # anchor is set once on scroll-gesture entry
                    if scroll_anchor_y is None:
                        scroll_anchor_y = sm_y
                    dy = sm_y - scroll_anchor_y          # + = hand moved down
                    if abs(dy) > SCROLL_DEAD_ZONE:
                        # linear: distance beyond dead-zone → ticks per frame
                        effective = dy - np.sign(dy) * SCROLL_DEAD_ZONE
                        ticks = -int(effective / SCROLL_PX_PER_TICK)
                        if ticks:
                            mouse.scroll(0, ticks)
                    # draw anchor line on frame
                    anchor_frame_y = int(scroll_anchor_y)
                    cv2.line(frame,
                             (0, anchor_frame_y), (frame_w, anchor_frame_y),
                             (0, 210, 255), 1)

                elif gesture == "MOVE":
                    scroll_anchor_y = None
                    action_fired    = False
                    if mouse_down:
                        mouse.release(Button.left)
                        mouse_down = False
                    mouse.position = (sx, sy)
                    last_move_pos  = (sx, sy)

                else:   # IDLE — release, no movement
                    scroll_anchor_y = None
                    action_fired    = False
                    if mouse_down:
                        mouse.release(Button.left)
                        mouse_down = False

                # lm8 target circle
                cv2.circle(frame, (int(sm_x), int(sm_y)), 10, (0, 255, 80), 2)

            else:
                if mouse_down:
                    mouse.release(Button.left)
                    mouse_down = False
                smooth_buf.clear()
                scroll_anchor_y = None

            # ── HUD ──────────────────────────────────────────────────────────
            color = {
                "MOVE":    (0,   220,   0),
                "CLICK":   (0,   140, 255),
                "SCROLL":  (0,   210, 255),
                "ACTION":  (0,   180, 255),
                "IDLE":    (160, 160, 160),
                "NO HAND": (120, 120, 120),
            }.get(gesture, (255, 255, 255))

            cv2.putText(frame, gesture, (16, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)

            draw_gesture_guide(frame, gesture)

            cv2.imshow("Hand Mouse — q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if mouse_down:
        mouse.release(Button.left)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
