# Error Analysis — Visual Odometry + UKF (KITTI seq 00)

_Root-cause analysis · 12 June 2026_

Grounded in the actual code in this repository (`src/stereo_vo.py`, `src/ukf.py`,
`main.py`, `src/evaluation.py`) rather than in general theory.

---

## 1. Observed behaviour

| Method   | ATE RMSE     | mean      |
|----------|--------------|-----------|
| VO only  | **201.55 m** | 165.83 m |
| VO + UKF | **201.62 m** | 165.92 m |

- Sequence 00: ~3.7 km, 4541 frames.
- ATE is measured **after Umeyama alignment** (`evaluation.py:4–29`, scale locked
  to 1), so 201 m is an error in trajectory **shape**, not an origin offset.
- Visually (`results/seq00_ukf.png`): **scale is correct** — the loops are the
  same few-hundred-metre size as ground truth — but the whole trajectory is
  rotated and drifts; the VO+UKF curve (red) lies exactly on the VO curve (blue).

These two signals set the direction of the diagnosis: the error lies in
**accumulated rotation**, not scale; and **the UKF contributes no information**.

---

## 2. The nature of VO error: integration, with rotation dominant

VO is **dead reckoning**: `T_k = T_0 · ΔT_1 · ΔT_2 ··· ΔT_k`. Every `ΔT` carries
error and these **compound** — rotations compound multiplicatively, and
translation is **rotated by the accumulated rotation error**.

The core point: **orientation error dominates position drift.** A heading error
`θ_err` at a point with distance `L` still ahead produces a lateral position
error of `≈ L·sin(θ_err)`. So a small angular error causes a large position error
downstream.

- **Bias-type** drift: `θ_err(k) ~ k·δ` (linear).
- **Zero-mean white-noise** drift: `θ_err(k) ~ √k·σ` (random walk).

The plots show the trajectory "fanning out", which is the signature of rotation
error rather than scale error — a wrong scale would stretch or shrink the
trajectory **uniformly**, yet the loop sizes match ground truth.

---

## 3. Specific error sources in the code

### (A) Rotation from the Essential matrix — the main culprit

`stereo_vo.py` uses `findEssentialMat` + `recoverPose` on **monocular** 2D–2D
correspondences (prev_left → cur_left). On KITTI the vehicle **drives mostly
straight**: motion is largely along the optical axis, so the epipole sits near
the image centre and **decomposing `E` into `(R, t)` is weakly conditioned in
exactly this configuration**. `recoverPose` returns a noisy, biased `R`.

The irony: the code already has metric 3D points from the stereo pair, but uses
them only to extract **a single scalar scale factor**, discarding the far richer
3D–2D geometry. This is the largest methodological weakness.

### (B) Geometrically incorrect scale estimation

`_stereo_scale` triangulates with `P_left` / `P_right` but feeds in `pts_prev`
(left camera, time t−1) paired with `pts_cur` (left camera, time t) — **two point
sets from different timestamps**, treated as if they were a simultaneous stereo
pair (a comment in the code admits this).

Triangulation requires two views **at the same instant, of the same 3D point,
with a known relative pose (= the baseline)**. Here the true relative pose is the
baseline *plus* the unknown vehicle motion ⇒ **depth is biased ⇒ scale has high
variance**. Having to `clip(scale, 0.1, 10)` is a band-aid over that instability.

The correct approach: match **left–right at the same time t** to obtain metric
3D, then PnP onto the 2D features of t+1 (or 3D–3D alignment between frames).

### (C) No keyframing / no low-parallax handling

Every frame is integrated. Sequence 00 contains **stops at traffic lights** where
translation ≈ 0, `E` becomes degenerate, and the resulting garbage `(R, t)` is
still multiplied into the pose. There is no minimum-parallax check and no motion
model to reject such frames.

### (D) No back-end

This is **pure frame-to-frame VO, not SLAM**: no local bundle adjustment, no pose
graph, **no loop closure**. Sequence 00 contains many closed loops that a SLAM
back-end would exploit to **bound the drift**; this VO lets drift grow without
limit (`O(√N)` to `O(N)`).

### (E) A note on the metric

ATE uses Umeyama alignment, so 201 m is shape error **after** optimal alignment —
the classic signature of drift: **small local RPE but enormous global ATE**. RPE
should be run with translation and rotation separated in order to **quantify**
rotation versus translation; the code already supports this (`evaluation.rpe`).

---

## 4. Why the UKF cannot rescue it — an observability argument

The UKF state is `[p, v, q]` (`ukf.py`); prediction uses an IMU process model and
the update uses the VO pose. In odometry mode, `main.py:85` calls
`ukf.predict(accel=0, gyro=0, dt)`, i.e. a "constant velocity, constant heading"
model. **The only information entering the filter is the VO measurement itself.**

1. A Kalman filter reduces error by **optimally combining two or more sources
   with statistically independent errors**. With a single source, the best
   possible posterior merely equals that source — and with a weak process model
   it additionally lags and over-smooths, making it slightly *worse*, which is
   exactly what 201.55 → 201.62 shows.
2. VO error is **not zero-mean white noise** but a **slowly drifting,
   time-correlated (systematic) bias**. A KF assumes zero-mean Gaussian
   measurement noise. Systematic drift **violates that assumption**, so the
   filter cannot distinguish "genuinely slow motion" from "drift" and follows the
   drift faithfully.
3. Observability: measuring a VO-derived state with VO itself makes **the drift
   unobservable**. Removing it requires either (i) an independent sensor with
   uncorrelated error (IMU / GNSS / wheel odometry), or (ii) a back-end injecting
   absolute constraints (loop closure).

**Consequence:** a filter cannot remove a bias that is common to its only input.
This is the root cause — **not a matter of tuning Q and R**.

---

## 5. Back-of-the-envelope check

~3724 m over 4541 frames ≈ 0.82 m/frame. A lateral error of ~200 m over a spatial
extent of ~700 m implies an accumulated heading error on the order of **tens of
degrees**, corresponding to a rotation bias of roughly **0.01–0.05°/frame**
compounding. A pure scale error would stretch or shrink the trajectory
**uniformly**, but the loop sizes match ground truth ⇒ **scale is approximately
correct** — reinforcing the conclusion that **rotation is the culprit**.

---

## 6. Fixes ranked by impact

| # | Action | Expected impact |
|---|--------|-----------------|
| 1 | **Essential → PnP** (stereo 3D at t → 2D at t+1, `solvePnPRansac`) | Largest — fixes both (A) and (B); ATE expected to fall to tens of metres |
| 2 | **Correct stereo triangulation** (left–right at the same t) | Removes the scale bias, makes the `clip` unnecessary |
| 3 | **Keyframing + parallax threshold** | Rejects stationary / degenerate frames |
| 4 | **Real IMU (KITTI raw `oxts/`) into the UKF** | Only meaningful **after** the VO is sound; only then is the fusion genuine |
| 5 | Loop closure / pose graph | Bounds global drift (turns VO into SLAM) |

**Bottom line:** the problem is not the filter, it is the **VO front-end**. The
UKF is only worth revisiting once #1–#2 have brought the ATE down and (#4) an
independent information source exists. Item #1 is what would produce the most
convincing before/after result.
