import numpy as np
import pytest
from src.ukf import UKF, _rot_to_quat, _quat_to_rot, _quat_mult, _normalize_quat


# ------------------------------------------------------------------
# Quaternion math
# ------------------------------------------------------------------

def test_normalize_quat():
    q = np.array([2.0, 0.0, 0.0, 0.0])
    assert np.allclose(_normalize_quat(q), [1, 0, 0, 0])


def test_rot_quat_roundtrip():
    """R → q → R should recover the original rotation matrix."""
    # 90-degree rotation around Z axis
    angle = np.pi / 2
    R = np.array([
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle),  np.cos(angle), 0],
        [0,              0,             1],
    ])
    q = _rot_to_quat(R)
    R_recovered = _quat_to_rot(q)
    assert np.allclose(R, R_recovered, atol=1e-6)


def test_identity_rotation():
    """Identity matrix should give quaternion [1,0,0,0]."""
    q = _rot_to_quat(np.eye(3))
    assert np.allclose(q, [1, 0, 0, 0], atol=1e-6)


def test_quat_mult_identity():
    """q ⊗ identity = q."""
    q = _normalize_quat(np.array([1.0, 0.2, 0.3, 0.1]))
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(_quat_mult(q, identity), q, atol=1e-10)


# ------------------------------------------------------------------
# UKF initialisation
# ------------------------------------------------------------------

def test_ukf_initialize():
    ukf = UKF()
    T = np.eye(4)
    T[:3, 3] = [1.0, 2.0, 3.0]
    ukf.initialize(T)

    assert np.allclose(ukf.position, [1.0, 2.0, 3.0])
    assert np.allclose(ukf.orientation_quat, [1, 0, 0, 0], atol=1e-6)


# ------------------------------------------------------------------
# UKF update-only (no IMU) — synthetic straight-line trajectory
# ------------------------------------------------------------------

def test_ukf_follows_vo_straight_line():
    """
    Simulate a car moving along X axis: x = 0, 1, 2, ... 19 metres.

    Without real IMU, predict() uses zero accel/gyro so the filter must
    infer velocity from VO updates — it lags during warm-up.
    We test that the filter moves in the right direction and stays
    within a loose bound after the full run.
    """
    ukf = UKF()
    dt = 0.1

    for i in range(20):
        T = np.eye(4)
        T[0, 3] = float(i)
        if i > 0:
            ukf.predict(accel=np.zeros(3), gyro=np.zeros(3), dt=dt)
        ukf.update(T)

    # Filter should move in positive X direction
    assert ukf.position[0] > 10.0, "UKF did not follow X trajectory"
    # Y and Z should stay near zero
    assert abs(ukf.position[1]) < 0.5
    assert abs(ukf.position[2]) < 0.5


def test_ukf_smooth_noisy_vo():
    """
    VO measurements with large Gaussian noise (std=2.0m).
    After sufficient warm-up the UKF should reduce error vs raw input.
    Uses lower R so the filter is more responsive to measurements.
    """
    rng = np.random.default_rng(42)
    noise_std = 2.0

    # Lower R → filter trusts measurements more → faster convergence
    R = np.eye(7)
    R[0:3, 0:3] *= 0.05
    R[3:7, 3:7] *= 0.01
    ukf = UKF(R=R)

    raw_errors = []
    ukf_errors = []

    for i in range(80):
        true_x = float(i) * 0.5     # 0.5m steps
        noisy_x = true_x + rng.normal(0, noise_std)

        T = np.eye(4)
        T[0, 3] = noisy_x
        if i > 0:
            ukf.predict(accel=np.zeros(3), gyro=np.zeros(3), dt=0.1)
        ukf.update(T)

        if i >= 30:   # skip warm-up
            raw_errors.append(abs(noisy_x - true_x))
            ukf_errors.append(abs(ukf.position[0] - true_x))

    assert np.mean(ukf_errors) < np.mean(raw_errors), (
        f"UKF mean error {np.mean(ukf_errors):.3f} should be less than "
        f"raw VO mean error {np.mean(raw_errors):.3f}"
    )


# ------------------------------------------------------------------
# UKF covariance stays positive-definite
# ------------------------------------------------------------------

def test_covariance_positive_definite():
    """P must remain positive definite after many updates."""
    ukf = UKF()
    rng = np.random.default_rng(0)

    for i in range(100):
        T = np.eye(4)
        T[:3, 3] = [float(i) * 0.1, 0, 0]
        if i > 0:
            ukf.predict(accel=rng.normal(0, 0.01, 3),
                        gyro=rng.normal(0, 0.001, 3), dt=0.1)
        ukf.update(T)

    eigenvalues = np.linalg.eigvalsh(ukf.covariance)
    assert np.all(eigenvalues > 0), f"Non-positive eigenvalues: {eigenvalues}"
