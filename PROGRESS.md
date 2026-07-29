# Progress Tracker — Visual Odometry + UKF (KITTI)

_Cập nhật: 12/06/2026_

Stereo Visual Odometry trên KITTI Odometry, hợp nhất với Unscented Kalman Filter.
Pipeline: KITTI loader → ORB feature matching → Stereo VO (scale từ disparity) → UKF → ATE/RPE eval.

**Legend:** ✅ xong & committed · 🟡 xong nhưng CHƯA commit · 🔴 blocker · 🔵 chưa làm / nợ kỹ thuật

---

## Trạng thái tổng quan: ~Tuần 5 / pipeline ĐÃ chạy end-to-end trên data thật

Toàn bộ module đã viết, test pass, và **pipeline đã chạy được trên KITTI thật (seq 00)**.
Đã có kết quả VO đầu tiên. Việc còn lại: số hóa (ATE/RPE), chạy UKF, và giảm drift.

### Kết quả đầu tiên — seq 00 (12/06/2026)
- Dataset seq 00/05/08 đã giải nén vào `data/kitti/dataset/`.
- `results/seq00_gt.png` — ground truth (loader OK: baseline 0.537 m, K chuẩn KITTI, 4541 frame).
- `results/seq00_vo.png` — VO vs GT. Chạy ~3 phút cho 4541 frame.
  - ✅ **Scale mét đúng** — vòng lặp VO cùng cỡ hàng trăm mét như GT (stereo disparity scale chạy tốt).
  - ✅ Bắt được cấu trúc tổng thể của quỹ đạo.
  - 🟡 **Drift heading nặng** — quỹ đạo xoay/trôi dần. Bình thường với VO frame-to-frame thuần
    (không loop closure / bundle adjustment). Nguồn drift chính: rotation lấy từ Essential matrix
    (`recoverPose`, kiểu monocular) → nên đổi sang **PnP (3D-2D)** cho stereo để ổn định hơn.
- `results/seq00_ukf.png` + số ATE (Umeyama-aligned):

  | Method | ATE RMSE | mean |
  |--------|----------|------|
  | VO only | **201.55 m** | 165.83 m |
  | VO + UKF | **201.62 m** | 165.92 m |

  → **UKF KHÔNG cải thiện** (còn nhỉnh hơn xíu). Trên ảnh, đường VO+UKF và VO trùng khít.
    Đúng như dự đoán: không có IMU thì UKF chỉ "đi theo" VO, không có nguồn tin độc lập để fuse.
    **2 việc lớn lộ ra:** (a) UKF vô nghĩa nếu thiếu IMU; (b) ATE ~200 m là quá lớn — drift VO
    (chủ yếu rotation) mới là vấn đề thật, phải sửa trước thì UKF mới có ý nghĩa.

---

## Module (src/)

| File | Vai trò | Trạng thái |
|------|---------|-----------|
| `data_loader.py` | KITTI loader (sequences, calib, poses, timestamps) | ✅ |
| `features.py` | ORB detect + match + Essential RANSAC | ✅ |
| `stereo_vo.py` | Stereo VO, metric scale từ disparity | ✅ |
| `ukf.py` | UKF 10-state (pos, vel, quat); IMU predict + VO update | ✅ |
| `visualizer.py` | Vẽ trajectory / so sánh | ✅ |
| `evaluation.py` | ATE/RPE + Umeyama alignment | 🟡 **untracked** |
| `main.py` | CLI: mode gt / vo / ukf | ✅ |

**Tests:** 18 passed (`test_ukf.py` ✅, `test_evaluation.py` 🟡 untracked)

---

## Roadmap

- [x] **Tuần 1–2** — Data pipeline + Stereo VO + visualizer ✅ (commit `726043c`)
- [x] **Tuần 3** — UKF fusion + tests ✅ (commit `7f38c8c`)
- [x] **Tuần 4** — Evaluation (ATE/RPE) ✅ code xong + **đã nối vào `main.py`** (chưa commit)
- [x] **Tuần 5** — Chạy end-to-end seq 00 ✅ trajectory plots + số ATE/RPE đã có (`results/`)
- [ ] **Tuần 6** — **Giảm drift VO: đổi rotation Essential → PnP (3D-2D)** ⬅️ ưu tiên cao nhất
- [ ] **Tuần 7** — Quyết hướng UKF: tải KITTI raw (có IMU) để fusion thật, hoặc reframe là "smoothing"
- [ ] **Tuần 8** — Chạy seq 05/08, bảng tổng hợp, README + hình; (tùy chọn) ORB → LightGlue

---

## Blocker & nợ kỹ thuật

1. 🔴 **Dataset chưa giải nén.** `data/kitti/` đang rỗng. Zip nằm ở `~/Downloads/`:
   `data_odometry_gray.zip` (22 GB), `data_odometry_poses.zip`, `data_odometry_calib.zip`.
   → Chưa giải nén thì pipeline không chạy được. Việc số 1.

2. 🟡 **`evaluation.py` + `test_evaluation.py` chưa commit.** Công sức Tuần 4 chưa vào git.

3. 🔵 **UKF hiện chạy không có IMU.** Bản KITTI *odometry* không có dữ liệu IMU, nên `main.py`
   mode `ukf` predict với accel=gyro=0 → UKF chỉ đóng vai smoother, chưa phải "fusion" thật.
   Muốn fusion đúng nghĩa cần bản KITTI **raw** (thư mục `oxts/`). Cần quyết định:
   (a) giữ nguyên, mô tả trung thực là "UKF smoothing of VO", hoặc (b) tải KITTI raw để có IMU.

4. 🔵 **`evaluation.py` chưa được gọi trong `main.py`.** Module ATE/RPE có rồi nhưng pipeline
   mới chỉ vẽ hình, chưa in số. Cần nối eval vào để mỗi lần chạy ra luôn bảng metric.

5. 🔵 **Chưa có kết quả nào** trong `results/` và `notebooks/` (đều rỗng). Chưa có README.

---

## Việc tiếp theo (thứ tự)

1. Giải nén 3 zip vào `data/kitti/` (xem lệnh bên dưới). Có thể chỉ giải nén **1 sequence**
   trước (vd seq 00) cho nhẹ đĩa, thay vì cả 22 GB.
2. Chạy `--mode vo` trên seq 00 → kiểm tra VO ra hình hợp lý.
3. Nối `evaluation.py` vào `main.py`, in ATE/RPE cho vo và ukf.
4. Commit `evaluation.py` + `test_evaluation.py`.
5. Sinh plots + bảng số → lưu `results/`, viết README.

---

## Cách chạy

```bash
# Layout sau khi giải nén: data/kitti/dataset/sequences/XX/... + data/kitti/dataset/poses/XX.txt
python main.py --data data/kitti/dataset --seq 00 --mode gt   --save results/seq00_gt.png
python main.py --data data/kitti/dataset --seq 00 --mode vo   --save results/seq00_vo.png
python main.py --data data/kitti/dataset --seq 00 --mode ukf  --save results/seq00_ukf.png
```

```bash
# Giải nén (Git Bash). calib + poses nhỏ, giải nén hết; gray 22GB có thể lọc 1 seq:
unzip -o ~/Downloads/data_odometry_calib.zip -d data/kitti/
unzip -o ~/Downloads/data_odometry_poses.zip -d data/kitti/
# Cả bộ ảnh (22GB):
unzip -o ~/Downloads/data_odometry_gray.zip -d data/kitti/
# HOẶC chỉ seq 00 cho nhẹ:
unzip -o ~/Downloads/data_odometry_gray.zip "dataset/sequences/00/*" -d data/kitti/
```
