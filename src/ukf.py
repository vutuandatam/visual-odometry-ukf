import numpy as np


class UKF:
    """
    Unscented Kalman Filter for pose estimation.

    State vector (10-dim):
        x = [px, py, pz,        # position      (0:3)
             vx, vy, vz,        # velocity       (3:6)
             qw, qx, qy, qz]    # orientation    (6:10)

    Prediction: IMU (accelerometer + gyroscope) as process input.
    Update:     VO pose (position + quaternion) as measurement.
    """

    def __init__(
        self,
        Q: np.ndarray = None,
        R: np.ndarray = None,
        alpha: float = 1e-3,
        beta: float = 2.0,
        kappa: float = 0.0,
    ):
        self.n = 10  # state dimension

        # Tuning parameters for sigma point spread
        self.alpha = alpha
        self.beta = beta
        self.kappa = kappa
        lam = alpha**2 * (self.n + kappa) - self.n
        self.lam = lam

        # Sigma point weights
        n, l = self.n, lam
        self.Wm = np.full(2 * n + 1, 1.0 / (2 * (n + l)))
        self.Wm[0] = l / (n + l)
        self.Wc = self.Wm.copy()
        self.Wc[0] += (1 - alpha**2 + beta)

        # Process noise Q (10x10) — tunable
        self.Q = Q if Q is not None else _default_Q()

        # Measurement noise R (7x7: position 3 + quaternion 4) — tunable
        self.R = R if R is not None else _default_R()

        # State and covariance — initialised on first VO measurement
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def initialize(self, pose_T: np.ndarray):
        """
        Seed the filter from a 4x4 world-frame transform (e.g. first VO pose).
        """
        pos = pose_T[:3, 3]
        q = _rot_to_quat(pose_T[:3, :3])
        self.x = np.concatenate([pos, np.zeros(3), q])
        self.P = np.eye(self.n) * 0.1

    def predict(self, accel: np.ndarray, gyro: np.ndarray, dt: float):
        """
        Prediction step driven by IMU measurements.

        accel : (3,) accelerometer reading in body frame (m/s²), gravity-compensated
        gyro  : (3,) gyroscope reading in body frame (rad/s)
        dt    : time step (s)
        """
        if self.x is None:
            return

        sigma = self._sigma_points(self.x, self.P)

        # Propagate each sigma point through IMU process model
        sigma_pred = np.array([
            _imu_process(s, accel, gyro, dt) for s in sigma
        ])

        self.x, self.P = self._unscented_mean_cov(sigma_pred)
        self.P += self.Q

        # Ensure quaternion is normalised
        self.x[6:10] = _normalize_quat(self.x[6:10])

    def update(self, T_vo: np.ndarray):
        """
        Update step using a VO pose.

        T_vo : (4,4) homogeneous transform — position + orientation measurement
        """
        if self.x is None:
            self.initialize(T_vo)
            return

        pos_meas = T_vo[:3, 3]
        q_meas = _rot_to_quat(T_vo[:3, :3])
        # Flip quaternion sign to match current state hemisphere
        if np.dot(q_meas, self.x[6:10]) < 0:
            q_meas = -q_meas
        z = np.concatenate([pos_meas, q_meas])   # (7,)

        sigma = self._sigma_points(self.x, self.P)

        # Map sigma points through measurement model h(x) = [px,py,pz, qw,qx,qy,qz]
        Z_sigma = sigma[:, [0, 1, 2, 6, 7, 8, 9]]

        z_mean = Z_sigma.T @ self.Wm                          # (7,)
        z_mean[3:7] = _normalize_quat(z_mean[3:7])

        # Innovation covariance Pzz and cross-covariance Pxz
        dz = Z_sigma - z_mean                                 # (2n+1, 7)
        dx = sigma - self.x                                   # (2n+1, 10)

        Pzz = (self.Wc[:, None] * dz).T @ dz + self.R        # (7,7)
        Pxz = (self.Wc[:, None] * dx).T @ dz                 # (10,7)

        K = Pxz @ np.linalg.inv(Pzz)                         # (10,7)

        innovation = z - z_mean
        # Quaternion innovation — keep in same hemisphere
        if np.dot(innovation[3:7] + z_mean[3:7], self.x[6:10]) < 0:
            innovation[3:7] = -innovation[3:7]

        self.x = self.x + K @ innovation
        self.P = self.P - K @ Pzz @ K.T
        self.P = _symmetrize(self.P)

        self.x[6:10] = _normalize_quat(self.x[6:10])

    @property
    def position(self) -> np.ndarray:
        """Current XYZ position, shape (3,)."""
        return self.x[:3].copy() if self.x is not None else np.zeros(3)

    @property
    def orientation_quat(self) -> np.ndarray:
        """Current orientation as [qw, qx, qy, qz]."""
        return self.x[6:10].copy() if self.x is not None else np.array([1, 0, 0, 0])

    @property
    def covariance(self) -> np.ndarray:
        return self.P.copy() if self.P is not None else np.eye(self.n)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sigma_points(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        n, lam = self.n, self.lam
        sigma = np.zeros((2 * n + 1, n))
        sigma[0] = x
        sqrt_P = np.linalg.cholesky((n + lam) * _nearest_spd(P))
        for i in range(n):
            sigma[i + 1] = x + sqrt_P[i]
            sigma[n + i + 1] = x - sqrt_P[i]
        return sigma

    def _unscented_mean_cov(
        self, sigma: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        x_mean = sigma.T @ self.Wm
        d = sigma - x_mean
        P = (self.Wc[:, None] * d).T @ d
        return x_mean, P


# ------------------------------------------------------------------
# Process model
# ------------------------------------------------------------------

def _imu_process(x: np.ndarray, accel: np.ndarray, gyro: np.ndarray, dt: float) -> np.ndarray:
    """
    Propagate a single state vector x forward by dt using IMU inputs.
    Quaternion kinematics: q_{t+1} = q_t ⊗ exp(0.5 * gyro * dt)
    """
    px, py, pz = x[0:3]
    vx, vy, vz = x[3:6]
    q = x[6:10].copy()

    R_body_to_world = _quat_to_rot(q)
    accel_world = R_body_to_world @ accel

    # Position and velocity integration (simple Euler)
    new_v = np.array([vx, vy, vz]) + accel_world * dt
    new_p = np.array([px, py, pz]) + np.array([vx, vy, vz]) * dt + 0.5 * accel_world * dt**2

    # Quaternion integration via small-angle exponential map
    angle = np.linalg.norm(gyro) * dt
    if angle > 1e-10:
        axis = gyro / np.linalg.norm(gyro)
        dq = np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])
    else:
        dq = np.array([1.0, 0.0, 0.0, 0.0])
    new_q = _quat_mult(q, dq)
    new_q = _normalize_quat(new_q)

    return np.concatenate([new_p, new_v, new_q])


# ------------------------------------------------------------------
# Quaternion utilities
# ------------------------------------------------------------------

def _quat_mult(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Hamilton product q ⊗ r, both [w, x, y, z]."""
    w0, x0, y0, z0 = q
    w1, x1, y1, z1 = r
    return np.array([
        w0*w1 - x0*x1 - y0*y1 - z0*z1,
        w0*x1 + x0*w1 + y0*z1 - z0*y1,
        w0*y1 - x0*z1 + y0*w1 + z0*x1,
        w0*z1 + x0*y1 - y0*x1 + z0*w1,
    ])


def _normalize_quat(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    return q / n if n > 1e-10 else np.array([1.0, 0.0, 0.0, 0.0])


def _rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to [w, x, y, z] quaternion (Shepperd method)."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return _normalize_quat(np.array([w, x, y, z]))


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert [w, x, y, z] quaternion to 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def _symmetrize(P: np.ndarray) -> np.ndarray:
    return (P + P.T) / 2


def _nearest_spd(P: np.ndarray) -> np.ndarray:
    """
    Return the nearest symmetric positive-definite matrix to P.
    Clips any negative eigenvalues to a small positive floor.
    """
    P = (P + P.T) / 2
    eigvals, eigvecs = np.linalg.eigh(P)
    eigvals = np.maximum(eigvals, 1e-8)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


# ------------------------------------------------------------------
# Default noise covariances
# ------------------------------------------------------------------

def _default_Q() -> np.ndarray:
    Q = np.eye(10)
    Q[0:3, 0:3] *= 0.01    # position noise
    Q[3:6, 3:6] *= 0.1     # velocity noise
    Q[6:10, 6:10] *= 0.001 # orientation noise
    return Q


def _default_R() -> np.ndarray:
    R = np.eye(7)
    R[0:3, 0:3] *= 0.5     # position measurement noise (m)
    R[3:7, 3:7] *= 0.01    # quaternion measurement noise
    return R
