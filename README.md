# visual-odometry-ukf

Stereo visual odometry with an Unscented Kalman Filter, evaluated on the KITTI
odometry benchmark — built to measure honestly, not to look good.

The pipeline runs end to end and is quantitatively evaluated with ATE and RPE.
It also **underperforms**, and the most useful part of this repository is the
[error analysis](ERROR_ANALYSIS.md): a root-cause investigation that traces the
201 m ATE to accumulated rotation error in the front-end, and explains with an
observability argument why the UKF cannot fix it.

---

## Results — KITTI sequence 00

Sequence 00: ~3.7 km, 4541 frames.

| Method    | ATE RMSE   | ATE mean  |
|-----------|------------|-----------|
| VO only   | **201.55 m** | 165.83 m |
| VO + UKF  | **201.62 m** | 165.92 m |

ATE is computed after Umeyama alignment with scale locked to 1, so these numbers
describe trajectory **shape** error, not a coordinate-origin offset.

| Ground truth | VO only | VO + UKF |
|---|---|---|
| ![GT](results/seq00_gt.png) | ![VO](results/seq00_vo.png) | ![VO+UKF](results/seq00_ukf.png) |

Two observations drive the whole analysis: the loop sizes match ground truth
(**scale is roughly correct**), but the trajectory is rotated and drifts; and the
VO+UKF curve lies exactly on top of the VO curve (**the filter adds nothing**).

Adding the UKF makes the result marginally *worse* — 201.55 → 201.62 m. That is
not a tuning bug. It is the expected outcome when a filter's only information
source is the very estimate it is meant to correct. See
[ERROR_ANALYSIS.md §4](ERROR_ANALYSIS.md) for the observability argument.

## What this is, and what it is not

- **It is** frame-to-frame stereo visual odometry: feature matching, relative
  pose per frame, and pose integration, plus an optional UKF layer.
- **It is not** SLAM. There is no local bundle adjustment, no pose graph and no
  loop closure. Drift is therefore unbounded and grows between `O(√N)` and
  `O(N)` — which is exactly what the numbers above show, on a sequence full of
  closed loops that a SLAM back-end would exploit.

Stating this plainly matters more than a better headline number: the repository
is intended to show measurement and diagnosis, not a tuned benchmark score.

## Repository layout

| Path | Purpose |
|---|---|
| `src/data_loader.py` | KITTI sequence loading, calibration, ground-truth poses |
| `src/features.py` | ORB feature detection and ratio-test matching |
| `src/stereo_vo.py` | Relative pose per frame and stereo scale recovery |
| `src/ukf.py` | Unscented Kalman Filter over state `[p, v, q]` |
| `src/evaluation.py` | ATE (Umeyama-aligned) and RPE metrics |
| `src/visualizer.py` | Trajectory plotting and comparison |
| `tests/` | Unit tests for the UKF and the evaluation metrics |
| `ERROR_ANALYSIS.md` | Root-cause analysis and impact-ranked fix list |
| `PROGRESS.md` | Work log |

## Setup

Requires Python 3.10+ and the [KITTI odometry
dataset](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) (grayscale
sequences, calibration files and ground-truth poses).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The dataset is **not** tracked in this repository. Place it so that sequences
resolve as `<KITTI_ROOT>/sequences/00/` with poses under `<KITTI_ROOT>/poses/`.

## Usage

```bash
# Plot ground truth only
python main.py --data /path/to/kitti --seq 00 --mode gt

# Run visual odometry and report ATE / RPE against ground truth
python main.py --data /path/to/kitti --seq 00 --mode vo

# Run VO + UKF and print the ATE comparison between both
python main.py --data /path/to/kitti --seq 00 --mode ukf

# Write the figure to a file instead of opening a window
python main.py --data /path/to/kitti --seq 00 --mode ukf --save results/seq00_ukf.png
```

## Tests

```bash
python -m pytest tests/ -v
```

Covers the UKF (sigma-point generation, prediction and update behaviour) and the
evaluation metrics (Umeyama alignment, ATE and RPE on synthetic trajectories
with known ground truth).

## Key finding

The bottleneck is the **front-end, not the filter**.

Relative rotation is recovered from the Essential matrix on monocular 2D–2D
correspondences. On KITTI the vehicle drives mostly forward, so the epipole sits
near the image centre and decomposing `E` into `(R, t)` is weakly conditioned in
precisely this configuration. Small per-frame heading errors then compound
multiplicatively: a heading error `θ_err` with distance `L` still ahead produces
a lateral position error of roughly `L·sin(θ_err)`.

Meanwhile the metric 3D points available from the stereo pair are used only to
extract a scalar scale factor, and the richer 3D–2D geometry is discarded.

The highest-impact fix is therefore to replace Essential-matrix pose recovery
with **PnP** — triangulate left–right at time `t`, then solve `solvePnPRansac`
against 2D features at `t+1`. The full impact-ranked list is in
[ERROR_ANALYSIS.md §6](ERROR_ANALYSIS.md).

## Roadmap

1. Essential matrix → PnP for relative pose (largest expected improvement)
2. Correct stereo triangulation (left–right at the same timestamp)
3. Keyframing with a minimum-parallax threshold to reject stationary frames
4. Feed real IMU data (KITTI raw `oxts/`) into the UKF — only meaningful once
   the VO front-end is sound, since only then is the fusion genuine
5. Loop closure / pose-graph optimisation to bound global drift
