import cv2
import numpy as np


def apply_filter(image, ftype, edge_thresh=100):
    img = image.copy()

    if ftype == "red_tint":
        img[:, :, 0] = img[:, :, 1] = 0
    elif ftype == "green_tint":
        img[:, :, 0] = img[:, :, 2] = 0
    elif ftype == "blue_tint":
        img[:, :, 1] = img[:, :, 2] = 0

    elif ftype == "sobel":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        mag = cv2.convertScaleAbs(cv2.magnitude(sx, sy))
        _, mag = cv2.threshold(mag, edge_thresh, 255, cv2.THRESH_TOZERO)
        img = cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR)

    elif ftype == "canny":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, edge_thresh, edge_thresh * 2)
        img = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    elif ftype == "cartoon":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 9, 9)
        color = cv2.bilateralFilter(img, 9, 300, 300)
        img = cv2.bitwise_and(color, color, mask=edges)

    return img


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera doesn't open")
        return

    ftype = "original"
    brightness = 0
    contrast = 1.0
    edge_thresh = 100

    print("Filters:  r/g/b = tints, s = sobel, c = canny, t = cartoon, o = original")
    print("Adjust:   = / -  brightness    ] / [  contrast    . / ,  edge threshold")
    print("Other:    z = reset adjustments, q = quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        adjusted = cv2.convertScaleAbs(frame, alpha=contrast, beta=brightness)
        out = apply_filter(adjusted, ftype, edge_thresh)

        status = f"{ftype} | bright {brightness} | contrast {contrast:.1f} | edge {edge_thresh}"
        cv2.putText(out, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)
        cv2.imshow("filter", out)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            ftype = "red_tint"
        elif key == ord('g'):
            ftype = "green_tint"
        elif key == ord('b'):
            ftype = "blue_tint"
        elif key == ord('s'):
            ftype = "sobel"
        elif key == ord('c'):
            ftype = "canny"
        elif key == ord('t'):
            ftype = "cartoon"
        elif key == ord('o'):
            ftype = "original"
        elif key == ord('='):
            brightness = min(brightness + 10, 100)
        elif key == ord('-'):
            brightness = max(brightness - 10, -100)
        elif key == ord(']'):
            contrast = min(contrast + 0.1, 3.0)
        elif key == ord('['):
            contrast = max(contrast - 0.1, 0.5)
        elif key == ord('.'):
            edge_thresh = min(edge_thresh + 10, 250)
        elif key == ord(','):
            edge_thresh = max(edge_thresh - 10, 10)
        elif key == ord('z'):
            brightness, contrast, edge_thresh = 0, 1.0, 100
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()