"""Robot state and kinematic models.

Two models, chosen in the scenario file (or with --model):

- "single_integrator": u = (vx, vy)    p' = u,                 |u| <= v_max
- "unicycle":          u = (v, omega)  p' = v (cos θ, sin θ),  θ' = omega
"""

from dataclasses import dataclass

import numpy as np

SINGLE_INTEGRATOR = "single_integrator"
UNICYCLE = "unicycle"
MODELS = (SINGLE_INTEGRATOR, UNICYCLE)


@dataclass
class RobotSpec:
    """Physical characteristics of a robot."""
    radius: float = 0.25   # [m]
    v_max: float = 1.0     # [m/s]
    w_max: float = 2.0     # [rad/s], unicycle only
    model: str = SINGLE_INTEGRATOR

    def __post_init__(self):
        if self.model not in MODELS:
            raise ValueError(f"unknown model {self.model!r}, expected one of {MODELS}")


class Robot:
    def __init__(self, id, spec, start, goal):
        self.id = id
        self.spec = spec
        self.start = np.array(start, dtype=float)
        self.goal = np.array(goal, dtype=float)
        self.p = self.start.copy()   # position
        self.v = np.zeros(2)         # velocity in the world frame
        self.theta = 0.0             # heading (direction of motion for the single integrator)
        self.arrived = False
        self.arrival_time = None

    def clip_control(self, u):
        """Limit a control to what the robot can do."""
        u = np.array(u, dtype=float)
        if self.spec.model == SINGLE_INTEGRATOR:
            speed = np.linalg.norm(u)
            if speed > self.spec.v_max:
                u = u * (self.spec.v_max / speed)
            return u
        v = np.clip(u[0], -self.spec.v_max, self.spec.v_max)
        w = np.clip(u[1], -self.spec.w_max, self.spec.w_max)
        return np.array([v, w])

    def step(self, u, dt):
        """Apply control u for dt seconds. Returns the control after clipping."""
        u = self.clip_control(u)
        if self.spec.model == SINGLE_INTEGRATOR:
            self.v = u.copy()
            if np.linalg.norm(u) > 1e-6:
                self.theta = float(np.arctan2(u[1], u[0]))
        else:
            v, w = u
            theta = self.theta + w * dt
            self.theta = float(np.arctan2(np.sin(theta), np.cos(theta)))   # kept in [-pi, pi]
            self.v = v * np.array([np.cos(self.theta), np.sin(self.theta)])
        self.p = self.p + self.v * dt
        return u
