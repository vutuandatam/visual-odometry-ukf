import numpy as np
import pytest
from src.evaluation import ate, rpe, align_umeyama, poses_to_positions, _rotation_error


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def make_straight_line(n=50, step=1.0):
    """Ground truth: straight line along X."""
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 0, 3] = np.arange(n) * step
    return poses


def make_poses_with_drift(gt_poses, drift_per_frame=0.05):
    """Add cumulative drift to GT poses."""
    rng = np.random.default_rng(0)
    est = gt_poses.copy()
    cum = np.zeros(3)
    for i in range(len(est)):
        cum += rng.normal(0, drift_per_frame, 3)
        est[i, :3, 3] += cum
    return est


# ------------------------------------------------------------------
# rotation_error
# ------------------------------------------------------------------

def test_rotation_error_identity():
    assert _rotation_error(np.eye(3)) == pytest.approx(0.0, abs=1e-6)


def test_rotation_error_90deg():
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    assert _rotation_error(R) == pytest.approx(90.0, abs=1e-4)


# ------------------------------------------------------------------
# ATE
# ------------------------------------------------------------------

def test_ate_perfect():
    """ATE should be zero when estimated == ground truth."""
    gt = make_straight_line()
    positions = poses_to_positions(gt)
    result = ate(positions, positions, align=False)
    assert result["rmse"] == pytest.approx(0.0, abs=1e-8)


def test_ate_constant_offset():
    """A constant offset should give zero ATE after Umeyama alignment."""
    gt = make_straight_line()
    positions = poses_to_positions(gt)
    shifted = positions + np.array([5.0, 3.0, -2.0])
    result = ate(shifted, positions, align=True)
    assert result["rmse"] == pytest.approx(0.0, abs=1e-6)


def test_ate_drift_increases_error():
    """Drifted trajectory should have higher ATE than aligned one."""
    gt = make_straight_line(n=100)
    est = make_poses_with_drift(gt, drift_per_frame=0.1)
    result_drifted = ate(poses_to_positions(est), poses_to_positions(gt))
    result_perfect = ate(poses_to_positions(gt), poses_to_positions(gt))
    assert result_drifted["rmse"] > result_perfect["rmse"]


def test_ate_returns_all_keys():
    gt = make_straight_line()
    pos = poses_to_positions(gt)
    result = ate(pos, pos)
    for key in ("rmse", "mean", "median", "std", "max"):
        assert key in result


# ------------------------------------------------------------------
# RPE
# ------------------------------------------------------------------

def test_rpe_perfect():
    """RPE should be zero for perfect trajectory."""
    gt = make_straight_line()
    result = rpe(gt, gt)
    assert result["trans"]["rmse"] == pytest.approx(0.0, abs=1e-8)
    assert result["rot"]["rmse"] == pytest.approx(0.0, abs=1e-6)


def test_rpe_drift_increases_error():
    """Drifted trajectory should have higher RPE than perfect."""
    gt = make_straight_line(n=100)
    est = make_poses_with_drift(gt, drift_per_frame=0.05)
    result_drifted = rpe(est, gt)
    result_perfect = rpe(gt, gt)
    assert result_drifted["trans"]["rmse"] > result_perfect["trans"]["rmse"]


def test_rpe_delta():
    """RPE with delta=5 should run without error."""
    gt = make_straight_line(n=50)
    result = rpe(gt, gt, delta=5)
    assert result["trans"]["rmse"] == pytest.approx(0.0, abs=1e-8)


# ------------------------------------------------------------------
# Umeyama alignment
# ------------------------------------------------------------------

def test_umeyama_recovers_rotation():
    """Align should recover a pure rotation offset."""
    gt = make_straight_line(n=30)
    positions = poses_to_positions(gt)

    # Rotate by 45 degrees around Y axis
    angle = np.pi / 4
    R = np.array([
        [ np.cos(angle), 0, np.sin(angle)],
        [0,              1, 0            ],
        [-np.sin(angle), 0, np.cos(angle)],
    ])
    rotated = (R @ positions.T).T

    aligned = align_umeyama(rotated, positions)
    assert np.allclose(aligned, positions, atol=1e-6)
