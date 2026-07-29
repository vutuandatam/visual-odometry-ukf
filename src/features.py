import numpy as np
import cv2


class ORBMatcher:
    """
    Extracts ORB keypoints and matches them between consecutive frames.
    Uses ratio test + optional cross-check to filter bad matches.
    """

    def __init__(self, n_features: int = 2000, ratio_thresh: float = 0.75):
        self.orb = cv2.ORB_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ratio_thresh = ratio_thresh

    def detect(self, img: np.ndarray) -> tuple[list, np.ndarray]:
        """Returns (keypoints, descriptors)."""
        kp, des = self.orb.detectAndCompute(img, None)
        return kp, des

    def match(
        self,
        kp1: list,
        des1: np.ndarray,
        kp2: list,
        des2: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Matches descriptors using Lowe's ratio test.
        Returns (pts1, pts2): matched pixel coordinates, shape (N, 2).
        """
        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            return np.empty((0, 2)), np.empty((0, 2))

        raw = self.matcher.knnMatch(des1, des2, k=2)

        good = []
        for pair in raw:
            if len(pair) == 2:
                m, n = pair
                if m.distance < self.ratio_thresh * n.distance:
                    good.append(m)

        if len(good) < 8:
            return np.empty((0, 2)), np.empty((0, 2))

        pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
        return pts1, pts2


def filter_with_essential(
    pts1: np.ndarray,
    pts2: np.ndarray,
    K: np.ndarray,
    prob: float = 0.999,
    threshold: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Essential matrix via RANSAC and returns inlier point pairs.
    Returns (pts1_inlier, pts2_inlier, E).
    """
    if len(pts1) < 8:
        return pts1, pts2, None

    E, mask = cv2.findEssentialMat(
        pts1, pts2, K, method=cv2.RANSAC, prob=prob, threshold=threshold
    )
    if mask is None:
        return pts1, pts2, E

    mask = mask.ravel().astype(bool)
    return pts1[mask], pts2[mask], E
