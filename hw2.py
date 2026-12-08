import platform, subprocess, shutil
import cv2
import mediapipe as mp
import numpy as np

SYSTEM = platform.system()
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
THUMB = mp_hands.HandLandmark.THUMB_TIP
INDEX = mp_hands.HandLandmark.INDEX_FINGER_TIP
WRIST = mp_hands.HandLandmark.WRIST
MID_MCP = mp_hands.HandLandmark.MIDDLE_FINGER_MCP

RATIO_MIN, RATIO_MAX = 0.25, 1.5
SMOOTH = 0.25


def make_volume_setter():
    if SYSTEM == "Windows":
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
        from comtypes import CLSCTX_ALL
        dev = AudioUtilities.GetSpeakers()
        if hasattr(dev, "EndpointVolume"):
            vol = dev.EndpointVolume
        else:
            iface = dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            vol = iface.QueryInterface(IAudioEndpointVolume)
        return lambda p: vol.SetMasterVolumeLevelScalar(p / 100, None)
    if SYSTEM == "Darwin":
        return lambda p: subprocess.run(
            ["osascript", "-e", f"set volume output volume {p}"], check=False)
    raise RuntimeError(f"Volume control not supported on {SYSTEM}")


def make_brightness_setter():
    if SYSTEM == "Windows":
        import screen_brightness_control as sbc
        return lambda p: sbc.set_brightness(p)
    if SYSTEM == "Darwin" and shutil.which("brightness"):
        return lambda p: subprocess.run(["brightness", str(p / 100)], check=False)
    raise RuntimeError("Brightness control not available (macOS: brew install brightness)")


def draw_bar(img, x1, x2, pct, color, label):
    top, bottom = 150, 400
    y = int(np.interp(pct, [0, 100], [bottom, top]))
    cv2.rectangle(img, (x1, top), (x2, bottom), color, 2)
    cv2.rectangle(img, (x1, y), (x2, bottom), color, cv2.FILLED)
    cv2.putText(img, f"{pct}%", (x1 - 15, bottom + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(img, label, (x1 - 15, top - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    try:
        set_volume = make_volume_setter()
    except Exception as e:
        print(f"Volume disabled: {e}")
        set_volume = None
    try:
        set_brightness = make_brightness_setter()
    except Exception as e:
        print(f"Brightness disabled: {e}")
        set_brightness = None

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open camera")
        return

    win = "Hand gesture control"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    smooth = {"Left": 0.0, "Right": 0.0}
    last_sent = {"Left": -1, "Right": -1}

    with mp_hands.Hands(max_num_hands=2,
                        min_detection_confidence=0.7,
                        min_tracking_confidence=0.5) as hands:
        while True:
            ok, img = cap.read()
            if not ok:
                print("Camera read failed")
                break

            img = cv2.flip(img, 1)
            h, w = img.shape[:2]
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

            if res.multi_hand_landmarks and res.multi_handedness:
                for hand, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
                    label = handed.classification[0].label
                    mp_draw.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)
                    lm = hand.landmark

                    tp = (int(lm[THUMB].x * w), int(lm[THUMB].y * h))
                    ip = (int(lm[INDEX].x * w), int(lm[INDEX].y * h))
                    cv2.circle(img, tp, 10, (255, 0, 0), cv2.FILLED)
                    cv2.circle(img, ip, 10, (0, 255, 0), cv2.FILLED)
                    cv2.line(img, tp, ip, (0, 0, 255), 3)

                    palm = np.hypot((lm[WRIST].x - lm[MID_MCP].x) * w,
                                    (lm[WRIST].y - lm[MID_MCP].y) * h) or 1.0
                    ratio = np.hypot(ip[0] - tp[0], ip[1] - tp[1]) / palm
                    target = float(np.interp(ratio, [RATIO_MIN, RATIO_MAX], [0, 100]))

                    smooth[label] += (target - smooth[label]) * SMOOTH
                    pct = int(round(smooth[label]))

                    changed = abs(pct - last_sent[label]) >= 2
                    if label == "Left":
                        if set_volume and changed:
                            try:
                                set_volume(pct); last_sent[label] = pct
                            except Exception as e:
                                print(f"Volume error: {e}")
                        draw_bar(img, 50, 85, pct, (255, 0, 0), "VOL")
                    else:
                        if set_brightness and changed:
                            try:
                                set_brightness(pct); last_sent[label] = pct
                            except Exception as e:
                                print(f"Brightness error: {e}")
                        draw_bar(img, w - 85, w - 50, pct, (0, 255, 0), "BRI")

            cv2.imshow(win, img)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
            try:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()