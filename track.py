"""영상에서 공의 위치를 프레임마다 추출해 tracks.csv(미터 단위)로 저장한다.

사용법:
    python track.py sample.mp4                          # 첫 프레임에서 10 cm 기준자를 마우스로 드래그
    python track.py sample.mp4 --ruler 1050 80 1130 80  # 기준자 양 끝 좌표를 직접 지정
"""
import argparse
import csv

import cv2
import numpy as np

RULER_M = 0.10  # 기준자 길이 [m]


def pick_ruler(frame):
    """첫 프레임에서 기준자 양 끝을 드래그로 지정한다. Enter로 확정."""
    pts, view = [], frame.copy()

    def on_mouse(ev, x, y, *_):
        nonlocal view
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts[:] = [(x, y)]
        elif ev == cv2.EVENT_LBUTTONUP and pts:
            pts.append((x, y))
            view = frame.copy()
            cv2.line(view, pts[0], pts[1], (0, 255, 0), 2)

    cv2.namedWindow("drag along the 10 cm ruler, then Enter")
    cv2.setMouseCallback("drag along the 10 cm ruler, then Enter", on_mouse)
    while not (len(pts) == 2 and cv2.waitKey(20) == 13):
        cv2.imshow("drag along the 10 cm ruler, then Enter", view)
        cv2.waitKey(20)
    cv2.destroyAllWindows()
    return pts


def ball_center(frame, lo, hi):
    """HSV 마스크 → 가장 큰 윤곽선 → 컨벡스 헐의 무게중심(서브픽셀)."""
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), lo, hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    x, y, w, h = cv2.boundingRect(hull)
    if x == 0 or y == 0 or x + w == mask.shape[1] or y + h == mask.shape[0]:
        return None  # 화면 가장자리에 걸려 잘린 공은 중심이 틀어지므로 버린다
    m = cv2.moments(hull)
    if m["m00"] == 0:
        return None
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--ruler", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--hsv", type=int, nargs=6, default=[5, 120, 120, 25, 255, 255],
                    help="HSV 하한 3개, 상한 3개 (기본: 주황색 탁구공)")
    ap.add_argument("-o", "--out", default="tracks.csv")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ok, frame = cap.read()
    x1, y1, x2, y2 = args.ruler or [c for p in pick_ruler(frame) for c in p]
    m_per_px = RULER_M / np.hypot(x2 - x1, y2 - y1)
    h = frame.shape[0]
    lo, hi = np.array(args.hsv[:3]), np.array(args.hsv[3:])

    rows, n = [], 0
    while ok:
        c = ball_center(frame, lo, hi)
        if c is not None:  # y축은 위쪽을 +로 뒤집는다
            rows.append((n / fps, c[0] * m_per_px, (h - c[1]) * m_per_px))
        ok, frame = cap.read()
        n += 1

    with open(args.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t", "x_m", "y_m"])
        wr.writerows([f"{v:.6f}" for v in r] for r in rows)
    print(f"{args.out}: {len(rows)}/{n} frames tracked, fps={fps:g}, {1 / m_per_px:.1f} px/m")


if __name__ == "__main__":
    main()
