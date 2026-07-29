import numpy as np


def align_umeyama(estimated: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """
    Align estimated trajectory to ground truth using Umeyama method (scale=1).
    Returns the aligned estimated positions, shape (N, 3).

    This removes the effect of initial pose difference before computing ATE,
    which is the standard approach in KITTI evaluation.
    """
    assert estimated.shape == gt.shape

    mu_e = estimated.mean(axis=0)
    mu_g = gt.mean(axis=0)

    e_centered = estimated - mu_e
    g_centered = gt - mu_g

    H = e_centered.T @ g_centered / len(estimated)
    U, _, Vt = np.linalg.svd(H)

    # Handle reflection
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = mu_g - R @ mu_e

    return (R @ estimated.T).T + t


def ate(
    estimated: np.ndarray,
    gt: np.ndarray,
    align: bool = True,
) -> dict:
    """
    Absolute Trajectory Error (ATE).

    Measures global consistency — how far the estimated trajectory
    deviates from ground truth in absolute world coordinates.

    Parameters
    ----------
    estimated : (N, 3) XYZ positions
    gt        : (N, 3) XYZ ground truth positions
    align     : align trajectories with Umeyama before computing (standard)

    Returns
    -------
    dict with keys: rmse, mean, median, std, max  (all in metres)
    """
    assert len(estimated) == len(gt), "Trajectory lengths must match"

    if align:
        estimated = align_umeyama(estimated, gt)

    errors = np.linalg.norm(estimated - gt, axis=1)   # per-frame Euclidean error

    return {
        "rmse":   float(np.sqrt(np.mean(errors**2))),
        "mean":   float(np.mean(errors)),
        "median": float(np.median(errors)),
        "std":    float(np.std(errors)),
        "max":    float(np.max(errors)),
    }


def rpe(
    estimated_poses: np.ndarray,
    gt_poses: np.ndarray,
    delta: int = 1,
) -> dict:
    """
    Relative Pose Error (RPE).

    Measures local consistency — how well consecutive relative motions match.
    This catches drift even when ATE is deceivingly low.

    Parameters
    ----------
    estimated_poses : (N, 4, 4) homogeneous transforms
    gt_poses        : (N, 4, 4) homogeneous transforms
    delta           : frame interval for relative pose computation (default 1)

    Returns
    -------
    dict with:
        trans  — translational RPE stats (metres)
        rot    — rotational RPE stats (degrees)
    """
    assert len(estimated_poses) == len(gt_poses)

    trans_errors = []
    rot_errors = []

    for i in range(len(estimated_poses) - delta):
        # Relative transform in estimated trajectory: Q_i = T_i^{-1} @ T_{i+delta}
        Q_est = np.linalg.inv(estimated_poses[i]) @ estimated_poses[i + delta]
        Q_gt  = np.linalg.inv(gt_poses[i]) @ gt_poses[i + delta]

        # Error transform: E = Q_gt^{-1} @ Q_est
        E = np.linalg.inv(Q_gt) @ Q_est

        # Translational error: magnitude of translation part of E
        trans_errors.append(np.linalg.norm(E[:3, 3]))

        # Rotational error: angle of rotation part of E
        rot_errors.append(_rotation_error(E[:3, :3]))

    trans_errors = np.array(trans_errors)
    rot_errors   = np.array(rot_errors)

    return {
        "trans": {
            "rmse":   float(np.sqrt(np.mean(trans_errors**2))),
            "mean":   float(np.mean(trans_errors)),
            "median": float(np.median(trans_errors)),
        },
        "rot": {
            "rmse":   float(np.sqrt(np.mean(rot_errors**2))),
            "mean":   float(np.mean(rot_errors)),
            "median": float(np.median(rot_errors)),
        },
    }


def print_results(seq: str, method: str, ate_result: dict, rpe_result: dict):
    """Pretty-print evaluation results."""
    print(f"\n{'='*55}")
    print(f"  Seq: {seq}   Method: {method}")
    print(f"{'='*55}")
    print(f"  ATE  RMSE   : {ate_result['rmse']:.4f} m")
    print(f"  ATE  mean   : {ate_result['mean']:.4f} m")
    print(f"  ATE  median : {ate_result['median']:.4f} m")
    print(f"  ATE  max    : {ate_result['max']:.4f} m")
    print(f"  RPE  trans  : {rpe_result['trans']['rmse']:.4f} m/frame")
    print(f"  RPE  rot    : {rpe_result['rot']['rmse']:.4f} deg/frame")
    print(f"{'='*55}")


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _rotation_error(R: np.ndarray) -> float:
    """
    Rotation angle (degrees) from a 3x3 rotation matrix.
    Uses: theta = arccos((trace(R) - 1) / 2)
    """
    cos_angle = (np.trace(R) - 1.0) / 2.0
    cos_angle = np.clip(cos_angle, -1.0, 1.0)   # guard against float noise
    return float(np.degrees(np.arccos(cos_angle)))


def poses_to_positions(poses: np.ndarray) -> np.ndarray:
    """Extract (N, 3) XYZ positions from (N, 4, 4) pose array."""
    return poses[:, :3, 3]
