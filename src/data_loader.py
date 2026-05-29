import numpy as np
import cv2
from pathlib import Path


class KITTIDataset:
    """
    Reads KITTI Odometry dataset from disk.

    Expected folder layout:
        dataset/
            sequences/
                00/
                    image_0/   ← left grayscale
                    image_1/   ← right grayscale
                    calib.txt
                    times.txt
            poses/
                00.txt         ← ground truth (only for seq 00-10)

    For IMU/GPS data you need the raw dataset (oxts/).
    """

    def __init__(self, dataset_root: str, sequence: str = "00"):
        self.root = Path(dataset_root)
        self.sequence = sequence
        self.seq_dir = self.root / "sequences" / sequence

        self._check_paths()
        self.calib = self._load_calib()
        self.timestamps = self._load_timestamps()
        self.poses_gt = self._load_poses()
        self.n_frames = len(list((self.seq_dir / "image_0").glob("*.png")))

    def _check_paths(self):
        assert self.seq_dir.exists(), f"Sequence dir not found: {self.seq_dir}"
        assert (self.seq_dir / "image_0").exists(), "image_0 folder missing"
        assert (self.seq_dir / "image_1").exists(), "image_1 folder missing"
        assert (self.seq_dir / "calib.txt").exists(), "calib.txt missing"

    def _load_calib(self) -> dict:
        calib = {}
        with open(self.seq_dir / "calib.txt") as f:
            for line in f:
                key, *vals = line.strip().split()
                calib[key.rstrip(":")] = np.array(vals, dtype=np.float64)

        # P0, P1 = 3x4 projection matrices for left/right camera
        P0 = calib["P0"].reshape(3, 4)
        P1 = calib["P1"].reshape(3, 4)

        # Intrinsic matrix K from P0
        K = P0[:3, :3]

        # Baseline in meters (stereo offset)
        # P1[0,3] = -f*b  →  b = -P1[0,3] / f
        baseline = -P1[0, 3] / P1[0, 0]

        return {"P0": P0, "P1": P1, "K": K, "baseline": baseline}

    def _load_timestamps(self) -> np.ndarray:
        ts_file = self.seq_dir / "times.txt"
        if not ts_file.exists():
            return None
        return np.loadtxt(ts_file)

    def _load_poses(self) -> np.ndarray | None:
        poses_file = self.root / "poses" / f"{self.sequence}.txt"
        if not poses_file.exists():
            print(f"[warn] No ground truth poses for sequence {self.sequence}")
            return None

        poses = []
        with open(poses_file) as f:
            for line in f:
                T = np.array(line.strip().split(), dtype=np.float64).reshape(3, 4)
                # Append homogeneous row to get 4x4 transform
                T = np.vstack([T, [0, 0, 0, 1]])
                poses.append(T)
        return np.array(poses)  # (N, 4, 4)

    def get_frame(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns (left_img, right_img) as grayscale uint8."""
        left_path = self.seq_dir / "image_0" / f"{idx:06d}.png"
        right_path = self.seq_dir / "image_1" / f"{idx:06d}.png"
        left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
        assert left is not None, f"Cannot read {left_path}"
        return left, right

    def __len__(self):
        return self.n_frames

    @property
    def K(self) -> np.ndarray:
        return self.calib["K"]

    @property
    def baseline(self) -> float:
        return self.calib["baseline"]

    @property
    def gt_positions(self) -> np.ndarray | None:
        """Returns (N, 3) XYZ positions from ground truth poses."""
        if self.poses_gt is None:
            return None
        return self.poses_gt[:, :3, 3]
