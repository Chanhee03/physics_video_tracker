"""정답(g, 감쇠 계수)을 알고 있는 합성 '스마트폰 영상'을 만든다.

공을 비스듬히 던지는 장면을 120 fps로 렌더링한다. 셔터가 열려 있는 동안의
서브프레임을 평균해 모션 블러를 넣고, 손떨림과 센서 잡음도 더한다.
출력: sample.mp4 (영상), truth.csv (프레임별 실제 위치), preview.png (스트로보 사진)
"""
import csv

import cv2
import numpy as np

G, B = 9.81, 0.5               # 중력가속도 [m/s²], 선형 감쇠 계수 c/m [1/s]
FPS, SHUTTER = 120, 1 / 240    # 프레임레이트, 노출 시간 [s]
W, H, PX_PER_M = 1280, 720, 800
X0, Y0, VX0, VY0 = 0.20, 0.35, 1.4, 2.6   # 초기 위치 [m], 초기 속도 [m/s] (y는 위쪽이 +)
BALL_R = 0.02                  # 공 반지름 [m] (탁구공)
DURATION, SUBFRAMES, NOISE = 0.60, 8, 6.0
SHAKE = 0.5                    # 손떨림: 프레임마다 화면 전체가 흔들리는 정도 [px, 표준편차]
ORANGE = (0, 140, 255)         # BGR
RULER = ((1050, 80), (1050 + int(0.10 * PX_PER_M), 80))  # 10 cm 기준자 양 끝 [px]


def position(t):
    """dv/dt = -g - b·v (y), dv/dt = -b·v (x)의 해석해."""
    e = np.exp(-B * t)
    x = X0 + VX0 / B * (1 - e)
    y = Y0 - G / B * t + (VY0 + G / B) / B * (1 - e)
    return x, y


def to_px(x, y):
    return x * PX_PER_M, H - y * PX_PER_M


def background():
    img = np.full((H, W, 3), 70, np.uint8)
    (x1, y1), (x2, _) = RULER
    cv2.rectangle(img, (x1, y1 - 6), (x2, y1 + 6), (235, 235, 235), -1)
    for i in range(11):
        xi = x1 + round(i * (x2 - x1) / 10)
        cv2.line(img, (xi, y1 - 6), (xi, y1 - (14 if i % 5 == 0 else 10)), (235, 235, 235), 1)
    cv2.putText(img, "10 cm", (x1 + 20, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1)
    return img.astype(np.float32)


def main():
    rng = np.random.default_rng(0)
    bg = background()
    out = cv2.VideoWriter("sample.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    n_frames = int(DURATION * FPS)
    strobe = None
    with open("truth.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t", "x_m", "y_m"])
        for n in range(n_frames):
            t0 = n / FPS
            frame = np.zeros_like(bg)
            for k in range(SUBFRAMES):     # 셔터가 열린 동안 평균 → 모션 블러
                img = bg.copy()
                cx, cy = to_px(*position(t0 + SHUTTER * (k + 0.5) / SUBFRAMES))
                cv2.circle(img, (int(cx * 16), int(cy * 16)), int(BALL_R * PX_PER_M * 16),
                           ORANGE, -1, cv2.LINE_AA, shift=4)
                frame += img
            shift = np.float32([[1, 0, rng.normal(0, SHAKE)], [0, 1, rng.normal(0, SHAKE)]])
            frame = cv2.warpAffine(frame / SUBFRAMES, shift, (W, H), borderMode=cv2.BORDER_REPLICATE)
            frame += rng.normal(0, NOISE, frame.shape)
            frame = np.clip(frame, 0, 255).astype(np.uint8)
            out.write(frame)
            if n % 6 == 0:  # 20 Hz 스트로보 합성
                strobe = frame if strobe is None else np.maximum(strobe, frame)
            wr.writerow([f"{t0 + SHUTTER / 2:.6f}", *(f"{v:.6f}" for v in position(t0 + SHUTTER / 2))])
    out.release()
    cv2.imwrite("preview.png", strobe)
    print(f"sample.mp4: {n_frames} frames @ {FPS} fps, ruler {RULER[0]}–{RULER[1]} px")


if __name__ == "__main__":
    main()
