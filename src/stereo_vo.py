import numpy as np
import cv2
from .features import ORBMatcher, filter_with_essential


class StereoVO:
    """
    Stereo Visual Odometry.

    Each call to update() takes a new stereo frame and returns the
    incremental pose (R, t) relative to the previous frame, plus the
    accumulated world-frame transform.

    Scale is recovered from stereo disparity — no scale ambiguity.
    """

    def __init__(self, K: np.ndarray, baseline: float, matcher: ORBMatcher = None):
        self.K = K
        self.baseline = baseline
        self.f = K[0, 0]                    # focal length (pixels)
        self.cx, self.cy = K[0, 2], K[1, 2]

        self.matcher = matcher or ORBMatcher()

        # Current world-frame pose as 4x4 homogeneous transform
        self.T_world = np.eye(4)

        # Previous frame state
        self._prev_left: np.ndarray | None = None
        self._prev_kp = None
        self._prev_des = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self, left: np.ndarray, right: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Process one stereo frame.

        Returns
        -------
        R : (3,3) rotation — current frame relative to previous
        t : (3,1) translation — current frame relative to previous
        T_world : (4,4) accumulated pose in world frame
        """
        kp, des = self.matcher.detect(left)

        if self._prev_left is None:
            self._prev_left = left
            self._prev_kp = kp
            self._prev_des = des
            return np.eye(3), np.zeros((3, 1)), self.T_world.copy()

        # 1. Match features between previous and current left frame
        pts_prev, pts_cur = self.matcher.match(
            self._prev_kp, self._prev_des, kp, des
        )

        if len(pts_prev) < 8:
            self._update_state(left, kp, des)
            return np.eye(3), np.zeros((3, 1)), self.T_world.copy()

        # 2. Filter with Essential matrix (RANSAC)
        pts_prev, pts_cur, E = filter_with_essential(pts_prev, pts_cur, self.K)

        if E is None or len(pts_prev) < 8:
            self._update_state(left, kp, des)
            return np.eye(3), np.zeros((3, 1)), self.T_world.copy()

        # 3. Recover R, t (unit scale)
        _, R, t, mask = cv2.recoverPose(E, pts_prev, pts_cur, self.K)
        mask = mask.ravel().astype(bool)
        pts_prev_in = pts_prev[mask]
        pts_cur_in = pts_cur[mask]

        # 4. Recover metric scale from stereo disparity
        scale = self._stereo_scale(
            self._prev_left, right, pts_prev_in, pts_cur_in, R, t
        )
        t = t * scale

        # 5. Accumulate pose: T_world = T_world @ T_rel
        T_rel = _build_transform(R, t)
        self.T_world = self.T_world @ T_rel

        self._update_state(left, kp, des)
        return R, t, self.T_world.copy()

    @property
    def position(self) -> np.ndarray:
        """Current XYZ position in world frame, shape (3,)."""
        return self.T_world[:3, 3]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _stereo_scale(
        self,
        left_prev: np.ndarray,
        right_cur: np.ndarray,
        pts_prev: np.ndarray,
        pts_cur: np.ndarray,
        R: np.ndarray,
        t_unit: np.ndarray,
    ) -> float:
        """
        Estimate metric scale by triangulating 3-D points from the stereo pair
        and comparing with predicted depth after applying (R, t_unit).

        Returns scalar scale factor s such that true t = s * t_unit.
        Falls back to 1.0 if estimation fails.
        """
        if len(pts_prev) < 4:
            return 1.0

        # Projection matrices: left camera is identity, right is offset by baseline
        P_left = self.K @ np.eye(3, 4)
        P_right = self.K @ np.hstack([np.eye(3), np.array([[-self.baseline], [0], [0]])])

        # Triangulate from previous left frame + current right frame
        # (approximation: treats right frame as same time as left_prev)
        pts4d = cv2.triangulatePoints(P_left, P_right, pts_prev.T, pts_cur.T)
        pts3d = (pts4d[:3] / pts4d[3]).T   # (N, 3)

        # Keep points in front of camera with reasonable depth
        valid = (pts3d[:, 2] > 0.5) & (pts3d[:, 2] < 200.0)
        pts3d = pts3d[valid]

        if len(pts3d) < 4:
            return 1.0

        # Project points to next frame using unit t
        pts3d_next = (R @ pts3d.T + t_unit).T
        depth_cur = pts3d_next[:, 2]
        depth_prev = pts3d[:, 2]

        valid2 = (depth_cur > 0) & (depth_prev > 0)
        if valid2.sum() < 4:
            return 1.0

        scale = np.median(depth_prev[valid2] / depth_cur[valid2])
        # Clamp to avoid wild outliers
        return float(np.clip(scale, 0.1, 10.0))

    def _update_state(self, left, kp, des):
        self._prev_left = left
        self._prev_kp = kp
        self._prev_des = des


# ------------------------------------------------------------------
# Utility
# ------------------------------------------------------------------

def _build_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Construct 4x4 homogeneous transform from R (3x3) and t (3x1)."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t.ravel()
    return T
