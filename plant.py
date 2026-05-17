"""
plant.py — Physical model of the self-balancing robot.

Contains nominal parameters, true-plant sampling, disturbance process,
linearisation, and the nonlinear equations of motion.  Nothing here knows
about sensors, estimation, or control.

State vector: [theta, theta_dot, x_pos, x_dot]
"""

import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Nominal Physical Parameters  (what the controller thinks the robot is)
# ──────────────────────────────────────────────────────────────────────────────
M_nom = 0.5    # wheel + chassis mass (kg)
m_nom = 1.5    # body mass (kg)
l_nom = 0.15   # wheel axle to body CoM (m)
I_nom = 0.03   # body moment of inertia (kg·m²)
g     = 9.81
b_nom = 0.05   # rolling friction (N·s/m)

# Display dimensions (animation only)
WHEEL_R = 0.06
BODY_W  = 0.06
BODY_H  = 0.25


# ──────────────────────────────────────────────────────────────────────────────
# Model Uncertainty  (±25% on each parameter — this is the TRUE plant)
# ──────────────────────────────────────────────────────────────────────────────
def sample_true_params(seed=42):
    """
    Draw true plant parameters from ±25% uniform uncertainty around nominal.
    The controller never sees these — it always uses the nominal values.
    """
    rng = np.random.default_rng(seed)
    scale = 0.25

    def perturb(val):
        return val * (1.0 + rng.uniform(-scale, scale))

    params = {
        "M": perturb(M_nom),
        "m": perturb(m_nom),
        "l": perturb(l_nom),
        "I": perturb(I_nom),
        "b": perturb(b_nom),
    }
    print("True plant parameters (controller doesn't know these):")
    for k, v in params.items():
        nom = {"M": M_nom, "m": m_nom, "l": l_nom, "I": I_nom, "b": b_nom}[k]
        print(f"  {k}: {v:.4f}  (nominal={nom:.4f}, error={100*(v-nom)/nom:+.1f}%)")
    return params


# ──────────────────────────────────────────────────────────────────────────────
# External Disturbance
# ──────────────────────────────────────────────────────────────────────────────
DISTURBANCE_STD = 2.0    # N·m RMS

class DisturbanceProcess:
    """
    First-order coloured noise disturbance (Ornstein-Uhlenbeck process).
    Smoother than pure white noise — more physically realistic.
    tau controls how long each bump lasts (~0.3s).
    """
    def __init__(self, std, tau=0.3, seed=0):
        self.std   = std
        self.tau   = tau
        self.rng   = np.random.default_rng(seed)
        self.value = 0.0

    def step(self, dt):
        # OU update: drift back to zero + random kick
        self.value += (-self.value / self.tau) * dt + \
                      self.std * np.sqrt(2 * dt / self.tau) * self.rng.normal()
        return self.value


# ──────────────────────────────────────────────────────────────────────────────
# Linearised Model  (used by both LQR design and Kalman filter)
# ──────────────────────────────────────────────────────────────────────────────
def linearise(M, m, l, I, b):
    D0 = (M + m) * (I + m * l**2) - (m * l)**2

    a_x_xdot   = -b * (I + m * l**2) / D0
    a_x_theta  = -(m**2 * g * l**2) / D0
    a_th_xdot  =  b * m * l / D0
    a_th_theta =  (M + m) * m * g * l / D0

    b_x  =  (I + m * l**2) / D0
    b_th = -(m * l) / D0

    A = np.array([
        [0,          1, 0, 0         ],
        [a_th_theta, 0, 0, a_th_xdot ],
        [0,          0, 0, 1         ],
        [a_x_theta,  0, 0, a_x_xdot  ],
    ])
    B = np.array([[0], [b_th], [0], [b_x]])
    return A, B


# ──────────────────────────────────────────────────────────────────────────────
# Equations of Motion  (uses TRUE parameters)
# ──────────────────────────────────────────────────────────────────────────────
def robot_dynamics(t, state, u_func, true_params, disturbance):
    theta, theta_dot, x_pos, x_dot = state
    M = true_params["M"]
    m = true_params["m"]
    l = true_params["l"]
    I = true_params["I"]
    b = true_params["b"]

    u = u_func(t, state)
    d = disturbance(t)   # external torque disturbance

    D    = (M + m) * (I + m * l**2) - (m * l * np.cos(theta))**2
    rhs1 = (u + d) - b * x_dot + m * l * theta_dot**2 * np.sin(theta)
    rhs2 = m * g * l * np.sin(theta)

    x_ddot     = ((I + m * l**2) * rhs1 - m * l * np.cos(theta) * rhs2) / D
    theta_ddot = ((M + m)        * rhs2 - m * l * np.cos(theta) * rhs1) / D

    return [theta_dot, theta_ddot, x_dot, x_ddot]
