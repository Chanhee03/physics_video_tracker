"""tracks.csv에서 중력가속도 g와 감쇠 계수 b(= c/m)를 세 가지 방법으로 추정하고 비교한다.

  1. 단순 수치 미분: 위치를 두 번 차분해 가속도를 구함
  2. 칼만 필터: 상태 [y, v, a]의 등가속도 모델로 가속도를 통계적으로 추정
  3. 심플렉틱 피팅: 운동방정식을 심플렉틱 오일러로 적분한 궤적을 측정 위치에 최소제곱 피팅

1, 2는 추정한 (v, a)에 a = -g - b·v를 직선 회귀해 g, b를 얻는다.
truth.csv가 있으면(합성 영상) 정답과 비교한다. 결과 그림: result.png
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

POS_SIGMA = 0.7e-3  # 위치 측정 잡음 [m] (칼만 필터 R)
JERK_SIGMA = 100.0  # 칼만 필터 공정 잡음: 저크의 표준편차 [m/s³]


def load(path):
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return d[:, 0], d[:, 1], d[:, 2]


def regress_g_b(v, a):
    """a = -g - b·v 직선 회귀."""
    slope, icpt = np.polyfit(v, a, 1)
    return -icpt, -slope


def finite_diff(t, y):
    dt = t[1] - t[0]
    v = np.gradient(y, dt)
    a = np.full_like(y, np.nan)
    a[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / dt**2
    return v, a


def kalman(t, y):
    dt = t[1] - t[0]
    F = np.array([[1, dt, dt**2 / 2], [0, 1, dt], [0, 0, 1]])
    Gj = np.array([[dt**3 / 6], [dt**2 / 2], [dt]])
    Q = Gj @ Gj.T * JERK_SIGMA**2
    H, R = np.array([[1.0, 0, 0]]), POS_SIGMA**2
    x, P = np.array([y[0], 0, 0]), np.diag([R, 10.0, 100.0])
    out = []
    for z in y:
        x, P = F @ x, F @ P @ F.T + Q                 # 예측
        K = P @ H.T / (H @ P @ H.T + R)               # 칼만 이득
        x, P = x + (K * (z - H @ x)).ravel(), (np.eye(3) - K @ H) @ P  # 갱신
        out.append(x)
    out = np.array(out)
    return out[:, 1], out[:, 2]


def symplectic(params, n, dt):
    """심플렉틱 오일러: 운동량(속도)을 먼저 갱신하고, 새 속도로 위치를 갱신한다.

    속도 갱신(kick)은 dv/dt = -g - b·v 를 한 스텝 동안 정확히 푼 지수식을 쓴다.
    (1/(1+b·dt) 같은 근사를 쓰면 g가 g·b·dt/2 만큼 편향된다.)
    반환하는 속도는 위치와 같은 시각의 값(앞뒤 반 스텝 속도의 평균)이다.
    """
    x0, vx0, y0, vy0, g, b = params
    decay = np.exp(-b * dt)
    gain = -np.expm1(-b * dt) / b if abs(b) > 1e-9 else dt  # (1 - e^{-b·dt}) / b
    vx, vy = np.empty(n + 1), np.empty(n + 1)
    vx[0], vy[0] = vx0, vy0
    for k in range(n):
        vx[k + 1] = vx[k] * decay
        vy[k + 1] = vy[k] * decay - g * gain
    x = x0 + np.concatenate([[0], np.cumsum(vx[1:n]) * dt])
    y = y0 + np.concatenate([[0], np.cumsum(vy[1:n]) * dt])
    return x, y, (vx[:-1] + vx[1:]) / 2, (vy[:-1] + vy[1:]) / 2


def fit_symplectic(t, x, y):
    dt, n = t[1] - t[0], len(t)

    def resid(p):
        mx, my, _, _ = symplectic(p, n, dt)
        return np.concatenate([mx - x, my - y])

    p0 = [x[0], (x[1] - x[0]) / dt, y[0], (y[1] - y[0]) / dt, 9.0, 0.0]
    r = least_squares(resid, p0)
    s2 = r.fun @ r.fun / (len(r.fun) - len(p0))      # 잔차 분산
    se = np.sqrt(np.diag(np.linalg.inv(r.jac.T @ r.jac)) * s2)
    return r.x, se, *symplectic(r.x, n, dt)


def energy(vx, vy, y, g):
    """단위 질량당 역학적 에너지 E = v²/2 + g·y [J/kg]."""
    return (vx**2 + vy**2) / 2 + g * y


def main():
    t, x, y = load("tracks.csv")
    truth = load("truth.csv") if os.path.exists("truth.csv") else None

    fd_v, fd_a = finite_diff(t, y)
    fd_vx, _ = finite_diff(t, x)
    ok = ~np.isnan(fd_a)
    kf_v, kf_a = kalman(t, y)
    kf_vx, _ = kalman(t, x)
    settle = slice(20, None)  # 칼만 필터 초기 수렴 구간(1/6초) 제외
    p, se, mx, my, vx, vy = fit_symplectic(t, x, y)

    results = [
        ("Finite difference", *regress_g_b(fd_v[ok], fd_a[ok]), None),
        ("Kalman filter", *regress_g_b(kf_v[settle], kf_a[settle]), None),
        ("Symplectic fit", p[4], p[5], se[4:]),
    ]
    print(f"{len(t)} frames, dt = {1000 * (t[1] - t[0]):.2f} ms")
    for name, g, b, s in results:
        pm = f" ± {s[0]:.3f}" if s is not None else ""
        print(f"  {name:18s} g = {g:7.3f}{pm} m/s²   b = {b:6.3f} 1/s")
    if truth is not None:
        print("  (정답: g = 9.810, b = 0.500 — make_video.py)")

    # ---------- 그림 ----------
    INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e8e7e2"
    FD, KF, FIT = "#b8b6ae", "#eb6834", "#2a78d6"
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    g_fd = results[0][1]

    a = ax[0, 0]
    a.plot(x, y, "o", ms=4, mfc="none", color=MUTED, label="tracked (video)")
    a.plot(mx, my, color=FIT, lw=1.8, label="symplectic fit")
    a.set(xlabel="x (m)", ylabel="y (m)", title="Trajectory", aspect="equal")
    a.legend(frameon=False)

    a = ax[0, 1]
    a.plot(fd_v, y, ".", color=FD, label="finite difference")
    a.plot(kf_v[settle], y[settle], color=KF, lw=1.4, label="Kalman filter")
    a.plot(vy, my, color=FIT, lw=1.8, label="symplectic fit")
    a.set(xlabel="$v_y$ (m/s)", ylabel="y (m)", title="Phase space (y, $v_y$)")
    a.legend(frameon=False, loc="lower center")

    a = ax[1, 0]
    a.plot(t[ok], fd_a[ok], color=FD, lw=1, label="finite difference")
    a.plot(t[settle], kf_a[settle], color=KF, lw=1.4, label="Kalman filter")
    a.plot(t, -p[4] - p[5] * vy, color=FIT, lw=1.8, label="symplectic fit: −g − b·v")
    a.set(xlabel="t (s)", ylabel="$a_y$ (m/s²)", title="Vertical acceleration", ylim=(-40, 20))
    a.legend(frameon=False, loc="upper right", ncol=1)

    a = ax[1, 1]
    # 모든 방법을 같은 g(피팅값)와 같은 기준 E₀(피팅 궤적의 t=0)로 나눠 속도 잡음만 비교
    e_fit = energy(vx, vy, my, p[4])
    pct = lambda e: 100 * e / e_fit[0]
    drag_loss = np.concatenate([[0], np.cumsum(p[5] * (vx[1:]**2 + vy[1:]**2)) * (t[1] - t[0])])
    a.plot(t, pct(energy(fd_vx, fd_v, y, p[4])), ".", color=FD, label="finite difference")
    a.plot(t[settle], pct(energy(kf_vx, kf_v, y, p[4]))[settle], color=KF, lw=1.4,
           label="Kalman filter")
    a.plot(t, pct(e_fit), color=FIT, lw=1.8, label="symplectic fit")
    a.plot(t, pct(e_fit + drag_loss), "--", color=FIT, lw=1.2, label="fit + drag loss ∫b·v² dt")
    a.set(xlabel="t (s)", ylabel="E / E₀ (%)", title="Mechanical energy conservation")
    a.legend(frameon=False)

    for a in ax.flat:
        a.grid(color=GRID, lw=0.8)
    fig.suptitle(f"g = {p[4]:.3f} ± {se[4]:.3f} m/s²,  b = {p[5]:.3f} ± {se[5]:.3f} 1/s"
                 f"   (finite difference: g = {g_fd:.2f})", fontsize=12)
    fig.tight_layout()
    fig.savefig("result.png", dpi=150)
    print("result.png saved")


if __name__ == "__main__":
    main()
