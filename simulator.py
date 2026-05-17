"""
pendulum.py — Simulation, visualisation, and entry point.
==========================================================
Orchestrates the plant (plant.py) and controller (controller.py) to model
the gap between simulation and real hardware:

  1. Sensor noise     — IMU (theta, theta_dot) and encoder (x, x_dot) are noisy
  2. Model uncertainty — the TRUE plant has different M, m, l, I to what the
                         controller was designed for (±25% random perturbation)
  3. External disturbances — random Gaussian torque disturbances applied to the
                              true plant throughout the simulation

The controller only ever sees the NOISY sensor readings, filtered through a
Kalman filter, and was designed on the NOMINAL (wrong) model.

State vector: [theta, theta_dot, x_pos, x_dot]

Usage:
    pip install numpy scipy matplotlib
    python pendulum.py
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation

from plant import (
    M_nom, m_nom, l_nom, b_nom, I_nom,
    WHEEL_R, BODY_W, BODY_H,
    DISTURBANCE_STD,
    sample_true_params, DisturbanceProcess, linearise, robot_dynamics,
)
from controller import (
    add_sensor_noise, KalmanFilter, design_lqr,
    Q_PROC, R_MEAS,
)


# ──────────────────────────────────────────────────────────────────────────────
# Simulation  (discrete-time loop so we can inject noise each step)
# ──────────────────────────────────────────────────────────────────────────────
def simulate(K, u_max, x_ref=0.5, theta0_deg=2.0, t_end=8.0, dt=0.02,
             true_params=None, noise_seed=1, disturbance_seed=2):
    """
    Simulate using a fixed-step Euler-on-RK45 approach:
    each control step the controller reads noisy sensors, computes u,
    then the true plant integrates forward by dt with that u and a disturbance.
    """
    if true_params is None:
        true_params = {k: v for k, v in zip(
            ["M","m","l","I","b"], [M_nom, m_nom, l_nom, I_nom, b_nom])}

    noise_rng        = np.random.default_rng(noise_seed)
    disturbance_proc = DisturbanceProcess(DISTURBANCE_STD, tau=0.3, seed=disturbance_seed)

    A_nom, B_nom = linearise(M_nom, m_nom, l_nom, I_nom, b_nom)
    kf = KalmanFilter(A_nom, B_nom, dt, Q_PROC, R_MEAS)

    # Store the current disturbance value so the ODE can access it
    current_disturbance = [0.0]
    def disturbance_func(t):
        return current_disturbance[0]

    state = np.array([np.radians(theta0_deg), 0.0, 0.0, 0.0])

    t_hist      = []
    state_hist  = []
    noisy_hist  = []
    kf_hist     = []
    torque_hist = []
    dist_hist   = []

    u_prev = 0.0
    t = 0.0
    while t < t_end:
        # 1. Step disturbance process
        d = disturbance_proc.step(dt)
        current_disturbance[0] = d

        # 2. Controller reads NOISY sensor
        noisy_state = add_sensor_noise(state, noise_rng)

        # 3. Kalman filter: propagate model forward, then correct with measurement
        kf.predict(u_prev)
        kf.update(noisy_state)
        kf_state = kf.estimate

        # 4. LQR computes torque from smoothed KF estimate (not raw noisy reading)
        error = kf_state.copy()
        error[2] -= x_ref
        u = float(np.clip((-K @ error).item(), -u_max, u_max))

        # 5. True plant integrates one step with true params + disturbance
        sol = solve_ivp(
            robot_dynamics,
            (t, t + dt),
            state,
            args=(lambda t, s: u, true_params, disturbance_func),
            method="RK45",
            rtol=1e-7, atol=1e-9,
            dense_output=False,
        )
        state = sol.y[:, -1]

        # 6. Record
        t_hist.append(t)
        state_hist.append(state.copy())
        noisy_hist.append(noisy_state)
        kf_hist.append(kf_state)
        torque_hist.append(u)
        dist_hist.append(d)

        u_prev = u
        t += dt

        # Stop if fallen over
        if abs(state[0]) > np.pi / 2:
            print(f"Robot fell over at t={t:.2f}s!")
            break

    return (np.array(t_hist), np.array(state_hist),
            np.array(noisy_hist), np.array(kf_hist),
            np.array(torque_hist), np.array(dist_hist))


# ──────────────────────────────────────────────────────────────────────────────
# Plot summary
# ──────────────────────────────────────────────────────────────────────────────
def plot_results(t, states, noisy, kf_est, torques, disturbances, x_ref):
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    fig.suptitle("LQR + Kalman Filter — Noise, Model Uncertainty & Disturbances", fontsize=13)

    # Tilt
    axes[0].plot(t, np.degrees(states[:, 0]), color="tab:blue",  label="True θ", lw=1.5)
    axes[0].plot(t, np.degrees(noisy[:, 0]),  color="tab:blue",  label="Measured θ",
                 lw=0.6, alpha=0.4)
    axes[0].plot(t, np.degrees(kf_est[:, 0]), color="tab:cyan",  label="KF θ",
                 lw=1.2, ls="--")
    axes[0].axhline(0, color="k", lw=0.7, ls="--")
    axes[0].set_ylabel("θ (deg)"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    # Position
    axes[1].plot(t, states[:, 2], color="tab:green", label="True x",     lw=1.5)
    axes[1].plot(t, noisy[:, 2],  color="tab:green", label="Measured x", lw=0.6, alpha=0.4)
    axes[1].plot(t, kf_est[:, 2], color="tab:cyan",  label="KF x",       lw=1.2, ls="--")
    axes[1].axhline(x_ref, color="gold", lw=1, ls="--", label=f"x_ref={x_ref}m")
    axes[1].set_ylabel("x (m)"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    # Torque
    axes[2].plot(t, torques,      color="tab:orange", lw=1.2, label="Motor torque")
    axes[2].plot(t, disturbances, color="tab:red",    lw=0.8, alpha=0.6, label="Disturbance")
    axes[2].axhline(0, color="k", lw=0.7, ls="--")
    axes[2].set_ylabel("N·m"); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)

    # Velocity
    axes[3].plot(t, states[:, 3], color="tab:purple", lw=1.2)
    axes[3].axhline(0, color="k", lw=0.7, ls="--")
    axes[3].set_ylabel("ẋ (m/s)"); axes[3].set_xlabel("Time (s)"); axes[3].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("balance_robot_results.png", dpi=150)
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# Animation
# ──────────────────────────────────────────────────────────────────────────────
def animate(t, states, noisy, kf_est, torques, disturbances, x_ref, speedup=1.0):
    x_all        = states[:, 2]
    theta_all    = states[:, 0]
    kf_x_all     = kf_est[:, 2]
    kf_theta_all = kf_est[:, 0]
    u_scale      = 5.0

    fig = plt.figure(figsize=(12, 6))
    fig.patch.set_facecolor("#1a1a2e")

    ax = fig.add_axes([0.0, 0.1, 0.65, 0.85])
    ax.set_facecolor("#16213e")
    ax.set_aspect("equal")
    ax.set_ylim(-0.15, 0.55)
    ax.set_title("LQR + KF — Noise + Model Error + Disturbances", color="white", fontsize=11)
    ax.tick_params(colors="white")
    for sp in ax.spines.values(): sp.set_edgecolor("#444")

    ax2 = fig.add_axes([0.70, 0.55, 0.12, 0.40])
    ax2.set_facecolor("#16213e")
    ax2.set_title("Torque", color="white", fontsize=9)
    ax2.set_xlim(-1, 1); ax2.set_ylim(-u_scale, u_scale)
    ax2.set_xticks([]); ax2.tick_params(colors="white")
    ax2.axhline(0, color="#555", lw=1)
    for sp in ax2.spines.values(): sp.set_edgecolor("#444")
    torque_bar = ax2.bar([0], [0], width=0.8, color="#4fc3f7")[0]

    ax3 = fig.add_axes([0.85, 0.55, 0.12, 0.40])
    ax3.set_facecolor("#16213e")
    ax3.set_title("Disturb.", color="white", fontsize=9)
    ax3.set_xlim(-1, 1); ax3.set_ylim(-u_scale, u_scale)
    ax3.set_xticks([]); ax3.tick_params(colors="white")
    ax3.axhline(0, color="#555", lw=1)
    for sp in ax3.spines.values(): sp.set_edgecolor("#444")
    dist_bar = ax3.bar([0], [0], width=0.8, color="#ff6b6b")[0]

    ax.axhline(0, color="#555", lw=1.5, zorder=1)
    ax.axvline(x_ref, color="#ffd54f", lw=1, ls="--", alpha=0.5, zorder=2)

    wheel = plt.Circle((0, WHEEL_R), WHEEL_R, color="#e0e0e0", zorder=3)
    ax.add_patch(wheel)

    body = patches.Rectangle(
        (-BODY_W, 0), 2*BODY_W, BODY_H,
        facecolor="#4fc3f7", edgecolor="#81d4fa", lw=1.5, zorder=4
    )
    ax.add_patch(body)

    # Faint noisy "ghost" — raw sensor reading
    ghost = patches.Rectangle(
        (-BODY_W, 0), 2*BODY_W, BODY_H,
        facecolor="none", edgecolor="#ffffff33", lw=1, ls=":", zorder=3
    )
    ax.add_patch(ghost)

    # Cyan KF ghost — what the Kalman filter estimates
    kf_ghost = patches.Rectangle(
        (-BODY_W, 0), 2*BODY_W, BODY_H,
        facecolor="none", edgecolor="#00e5ffaa", lw=1.5, ls="--", zorder=3
    )
    ax.add_patch(kf_ghost)

    com_dot, = ax.plot([], [], "o", color="#ff6b6b", ms=6, zorder=5)

    time_text  = ax.text(0.02, 0.97, "", transform=ax.transAxes, color="white",   fontsize=9, va="top")
    angle_text = ax.text(0.02, 0.89, "", transform=ax.transAxes, color="#ffd54f", fontsize=9, va="top")
    pos_text   = ax.text(0.02, 0.81, "", transform=ax.transAxes, color="#a5d6a7", fontsize=9, va="top")
    noise_text = ax.text(0.02, 0.73, "", transform=ax.transAxes, color="#ff8a65", fontsize=9, va="top")

    trail_x, trail_y = [], []
    trail_line, = ax.plot([], [], color="#ffffff22", lw=1, zorder=2)

    def make_transform(xw, th):
        return (
            plt.matplotlib.transforms.Affine2D()
            .rotate_around(0, 0, -th)
            .translate(xw, WHEEL_R)
            + ax.transData
        )

    def update(frame):
        xw       = x_all[frame]
        th       = theta_all[frame]
        th_noisy = noisy[frame, 0]
        xw_noisy = noisy[frame, 2]
        th_kf    = kf_theta_all[frame]
        xw_kf    = kf_x_all[frame]
        u        = torques[frame]
        d        = disturbances[frame]

        ax.set_xlim(xw - 0.5, xw + 0.5)
        wheel.center = (xw, WHEEL_R)
        body.set_transform(make_transform(xw, th))
        ghost.set_transform(make_transform(xw_noisy, th_noisy))
        kf_ghost.set_transform(make_transform(xw_kf, th_kf))

        com_dot.set_data([xw + l_nom*np.sin(th)], [WHEEL_R + l_nom*np.cos(th)])

        trail_x.append(xw); trail_y.append(WHEEL_R)
        if len(trail_x) > 200: trail_x.pop(0); trail_y.pop(0)
        trail_line.set_data(trail_x, trail_y)

        time_text.set_text(f"t = {t[frame]:.2f} s")
        angle_text.set_text(f"θ = {np.degrees(th):.1f}°  KF: {np.degrees(th_kf):.1f}°  meas: {np.degrees(th_noisy):.1f}°")
        pos_text.set_text(f"x = {xw:.3f} m  (ref={x_ref:.2f})")
        noise_text.set_text(f"disturbance = {d:+.2f} N·m")

        torque_bar.set_height(u); torque_bar.set_y(min(u, 0))
        torque_bar.set_color("#4fc3f7" if u >= 0 else "#ff8a65")

        dist_bar.set_height(d); dist_bar.set_y(min(d, 0))
        dist_bar.set_color("#ff6b6b" if d >= 0 else "#81d4fa")

    dt_ms = (t[1] - t[0]) * 1000 / speedup
    anim = FuncAnimation(fig, update, frames=len(t), interval=dt_ms, blit=False)
    plt.show()
    return anim


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    np.random.seed(0)

    # Design controller on nominal (wrong) model
    K, u_max = design_lqr()

    # Sample the true plant (controller never sees these values)
    true_params = sample_true_params(seed=42)

    x_ref = 0.5   # target position (m)

    print(f"\nSimulating with noise, model error, and disturbances...")
    t, states, noisy, kf_est, torques, disturbances = simulate(
        K, u_max,
        x_ref=x_ref,
        theta0_deg=2.0,
        t_end=8.0,
        dt=0.02,
        true_params=true_params,
        noise_seed=1,
        disturbance_seed=2,
    )

    print(f"\nFinal state at t={t[-1]:.2f}s:")
    print(f"  true theta = {np.degrees(states[-1,0]):.3f}°")
    print(f"  true x_pos = {states[-1,2]:.4f} m  (ref={x_ref} m)")
    print(f"  steady-state position error = {abs(states[-1,2]-x_ref)*100:.1f} cm")

    plot_results(t, states, noisy, kf_est, torques, disturbances, x_ref)
    animate(t, states, noisy, kf_est, torques, disturbances, x_ref, speedup=1.0)
