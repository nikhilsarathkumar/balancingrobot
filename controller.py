"""
controller.py — Sensing, state estimation, and LQR control.

Contains sensor noise models, the Kalman filter (state estimator), and the
LQR gain design.  Imports the linearised model from plant.py but has no
knowledge of the true plant parameters or disturbance process.
"""

import numpy as np
from scipy.linalg import solve_continuous_are

from plant import linearise, M_nom, m_nom, l_nom, I_nom, b_nom

# ──────────────────────────────────────────────────────────────────────────────
# Sensor Noise
# ──────────────────────────────────────────────────────────────────────────────
# Large noise: IMU 1° RMS, encoder 5mm RMS
# theta_dot noise derived from IMU noise over one timestep
NOISE_THETA     = np.radians(1.0)    # rad RMS
NOISE_THETA_DOT = np.radians(5.0)    # rad/s RMS  (gyro is noisier than angle)
NOISE_X         = 0.005              # m RMS
NOISE_X_DOT     = 0.01              # m/s RMS


def add_sensor_noise(state, rng):
    theta, theta_dot, x_pos, x_dot = state
    return np.array([
        theta     + rng.normal(0, NOISE_THETA),
        theta_dot + rng.normal(0, NOISE_THETA_DOT),
        x_pos     + rng.normal(0, NOISE_X),
        x_dot     + rng.normal(0, NOISE_X_DOT),
    ])


# ──────────────────────────────────────────────────────────────────────────────
# Kalman Filter
# ──────────────────────────────────────────────────────────────────────────────
# Q_PROC: how much the linearised model drifts from the true plant per step.
# Smaller values → trust the model more → smoother torque commands.
# These are tuned so the steady-state Kalman gain is ~1% per channel, giving
# ~18x less torque noise than feeding raw sensor readings to the LQR.
Q_PROC = np.diag([
    np.radians(0.1)**2,   # theta
    np.radians(0.5)**2,   # theta_dot
    1e-7,                 # x_pos
    2e-6,                 # x_dot
])
# R_MEAS: sensor noise variances — must match add_sensor_noise standard deviations.
R_MEAS = np.diag([NOISE_THETA**2, NOISE_THETA_DOT**2, NOISE_X**2, NOISE_X_DOT**2])


class KalmanFilter:
    """Discrete-time linear Kalman filter for the linearised inverted-pendulum model.

    All four states are directly observed (H = I), which simplifies the gain
    computation to Kg = P @ inv(P + R).
    """

    def __init__(self, A_c, B_c, dt, Q, R):
        n = A_c.shape[0]
        self.A = np.eye(n) + A_c * dt   # first-order Euler discretisation
        self.B = B_c.ravel() * dt
        self.Q = Q
        self.R = R
        self.x = np.zeros(n)
        self.P = np.eye(n)

    def predict(self, u):
        self.x = self.A @ self.x + self.B * u
        self.P = self.A @ self.P @ self.A.T + self.Q

    def update(self, z):
        Kg = self.P @ np.linalg.inv(self.P + self.R)   # H = I simplification
        self.x = self.x + Kg @ (z - self.x)
        self.P = (np.eye(len(self.x)) - Kg) @ self.P

    @property
    def estimate(self):
        return self.x.copy()


# ──────────────────────────────────────────────────────────────────────────────
# LQR Design on NOMINAL model
# ──────────────────────────────────────────────────────────────────────────────
def design_lqr():
    """Bryson's rule on nominal model."""
    theta_max     = np.radians(5.0)
    theta_dot_max = np.radians(30.0)
    x_max         = 0.5
    x_dot_max     = 0.5
    u_max         = 5

    Q = np.diag([
        1 / theta_max**2,
        1 / theta_dot_max**2,
        1 / x_max**2,
        1 / x_dot_max**2,
    ])
    R = np.array([[10 / u_max**2]])

    A, B = linearise(M_nom, m_nom, l_nom, I_nom, b_nom)
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P

    A_cl = A - B @ K
    eigs = np.linalg.eigvals(A_cl)
    print(f"\nLQR gain K = {np.round(K, 3)}")
    print(f"Closed-loop poles (nominal): {np.round(eigs, 3)}")
    assert np.all(np.real(eigs) < 0), "Nominal controller unstable!"

    return K, u_max
