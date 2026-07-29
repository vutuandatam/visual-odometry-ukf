# Error Analysis — Visual Odometry + UKF (KITTI seq 00)

_Phân tích lỗi dưới góc độ khoa học · 12/06/2026_

Bám sát code thực tế trong repo (`src/stereo_vo.py`, `src/ukf.py`, `main.py`,
`src/evaluation.py`), không lý thuyết chung chung.

---

## 1. Hiện tượng quan sát

| Method   | ATE RMSE  | mean      |
|----------|-----------|-----------|
| VO only  | **201.55 m** | 165.83 m |
| VO + UKF | **201.62 m** | 165.92 m |

- Seq 00: quãng đường ~3.7 km, 4541 frame.
- ATE đo **sau khi căn Umeyama** (`evaluation.py:4–29`, scale khóa =1) → 201 m là
  sai khác **hình dạng** quỹ đạo, không phải lệch gốc tọa độ.
- Trực quan (`results/seq00_ukf.png`): **scale đúng** (các vòng lặp cùng cỡ hàng
  trăm mét như GT) nhưng **cả quỹ đạo bị xoay/trôi**; đường VO+UKF (đỏ) trùng khít
  VO (xanh).

Hai dấu hiệu này đã định hướng chẩn đoán: lỗi nằm ở **rotation tích lũy**, không
phải scale; và **UKF không đóng góp thông tin**.

---

## 2. Bản chất sai số VO: tích phân, và rotation chi phối

VO là **dead-reckoning**: `T_k = T_0 · ΔT_1 · ΔT_2 ··· ΔT_k`. Mỗi `ΔT` có sai số
và chúng **dồn tích** — rotation dồn theo kiểu nhân, translation bị **rotation tích
lũy xoay đi**.

Điểm khoa học cốt lõi: **sai số orientation chi phối drift vị trí.** Một sai lệch
heading `θ_err` tại điểm còn quãng đường `L` phía trước tạo ra sai số vị trí ngang
`≈ L·sin(θ_err)`. Nên lỗi góc nhỏ → lỗi vị trí lớn ở hạ lưu.

- Drift kiểu **bias**: `θ_err(k) ~ k·δ` (tuyến tính).
- Drift kiểu **nhiễu trắng zero-mean**: `θ_err(k) ~ √k·σ` (random walk).

Ảnh cho thấy quỹ đạo "vung ra" → đúng dạng lỗi rotation, không phải scale (scale
sai sẽ co/giãn **đều** toàn cục, mà loop size lại khớp GT).

---

## 3. Nguồn lỗi cụ thể trong code

### (A) Rotation lấy từ Essential matrix — thủ phạm chính
`stereo_vo.py` dùng `findEssentialMat` + `recoverPose` trên tương ứng 2D–2D **đơn
mắt** (prev_left → cur_left). KITTI là xe **chạy thẳng**: chuyển động chủ yếu dọc
trục quang → epipole gần tâm ảnh → **bài toán phân rã E thành (R,t) suy biến yếu**
đúng ở cấu hình này. recoverPose cho R nhiễu/lệch.

Nghịch lý: code đã có sẵn 3D điểm metric từ stereo nhưng chỉ dùng để rút **một số
scale vô hướng** rồi vứt bỏ hình học 3D–2D giàu thông tin. Đây là điểm yếu phương
pháp luận lớn nhất.

### (B) Ước lượng scale sai hình học
`_stereo_scale` triangulate bằng `P_left`/`P_right` nhưng nạp `pts_prev` (left,
thời điểm t−1) ghép với `pts_cur` (left, thời điểm t) — **hai tập điểm khác thời
điểm**, lại coi như cặp stereo đồng thời (comment trong code tự thừa nhận).

Triangulation đòi hỏi 2 view **cùng thời điểm, cùng điểm 3D, pose tương đối đã biết
(= baseline)**. Ở đây pose tương đối thực = baseline + chuyển động xe chưa biết →
**độ sâu bị bias → scale phương sai cao**. Việc phải `clip(scale, 0.1, 10)` chính
là băng dán cho sự bất ổn này.

Cách đúng: match **left–right cùng thời điểm t** để có 3D metric, rồi PnP sang 2D
của t+1 (hoặc khớp 3D–3D giữa hai frame).

### (C) Không có keyframe / xử lý low-parallax
Mọi frame đều tích phân. seq 00 có đoạn **dừng đèn đỏ** → translation ≈ 0 → E suy
biến → (R,t) rác vẫn bị nhân vào pose. Không có kiểm tra parallax tối thiểu hay
motion model để loại.

### (D) Không có back-end
Đây là **VO thuần (frame-to-frame), không phải SLAM**: không local bundle
adjustment, không pose-graph, **không loop closure**. seq 00 có nhiều vòng khép kín
mà SLAM sẽ tận dụng để **chặn drift**; VO này để drift tăng không giới hạn
(`O(√N)` đến `O(N)`).

### (E) Lưu ý về metric
ATE dùng Umeyama → 201 m là sai khác hình dạng **sau** căn tối ưu — chữ ký kinh
điển của drift: **RPE (cục bộ) nhỏ nhưng ATE (toàn cục) khổng lồ**. Nên chạy RPE
tách trans/rot để **định lượng** rotation vs translation — code đã hỗ trợ sẵn
(`evaluation.rpe`).

---

## 4. Vì sao UKF không cứu được — lập luận observability

State UKF = `[p, v, q]` (`ukf.py`); predict = IMU process model; update = VO pose.
Trong chế độ odometry, `main.py:85` gọi `ukf.predict(accel=0, gyro=0, dt)` → mô
hình "vận tốc không đổi, hướng không đổi". **Nguồn thông tin duy nhất vào filter là
chính phép đo VO.**

1. Kalman filter giảm sai số bằng cách **kết hợp tối ưu ≥2 nguồn tin có sai số độc
   lập thống kê**. Một nguồn duy nhất → hậu nghiệm tốt nhất chỉ bằng nguồn đó (với
   process model yếu thì còn trễ/làm mượt nhẹ → hơi tệ hơn, đúng như
   201.55→201.62).
2. Sai số VO **không phải nhiễu trắng zero-mean** mà là **bias trôi chậm, tương
   quan thời gian** (hệ thống). KF giả định nhiễu đo Gaussian zero-mean. Drift hệ
   thống **vi phạm giả định** → filter không phân biệt được "chuyển động thật chậm"
   với "drift" → bám theo drift trung thành.
3. Observability: đo một state-suy-ra-từ-VO bằng chính VO → **drift là không quan
   sát được (unobservable)**. Muốn khử cần (i) cảm biến độc lập sai số không tương
   quan (IMU/GPS/bánh xe), hoặc (ii) back-end bơm ràng buộc tuyệt đối (loop
   closure).

**Hệ quả:** filter không thể khử một bias chung cho nguồn đầu vào duy nhất của nó.
Đây là lý do gốc rễ, **không phải lỗi tinh chỉnh Q/R**.

---

## 5. Ước lượng định lượng (back-of-envelope)

~3724 m / 4541 frame ≈ 0.82 m/frame. Sai số ngang ~200 m trên miền không gian
~700 m ⇒ heading tích lũy cỡ **vài chục độ**, tương đương bias rotation cỡ
**~0.01–0.05°/frame** dồn lại. Một sai số scale thuần sẽ co/giãn **đều** toàn quỹ
đạo, nhưng loop size khớp GT ⇒ **scale ≈ đúng** → củng cố kết luận: **rotation là
thủ phạm.**

---

## 6. Thứ tự sửa theo tác động (impact-ranked)

| # | Việc | Tác động kỳ vọng |
|---|------|------------------|
| 1 | **Essential → PnP** (stereo 3D@t → 2D@t+1, `solvePnPRansac`) | Lớn nhất — sửa cả (A) lẫn (B); ATE kỳ vọng giảm về hàng chục m |
| 2 | **Stereo triangulate đúng** (left–right cùng t) | Khử bias scale, bỏ được `clip` |
| 3 | **Keyframe + ngưỡng parallax** | Loại frame đứng yên/suy biến |
| 4 | **IMU (KITTI raw `oxts/`) cho UKF** | Chỉ có nghĩa **sau** khi VO ổn; lúc đó fusion mới thật |
| 5 | Loop closure / pose-graph | Chặn drift toàn cục (nâng VO→SLAM) |

**Câu chốt:** vấn đề không phải ở filter, mà ở **front-end VO**. UKF chỉ đáng bàn
sau khi #1–#2 kéo ATE xuống và (#4) có nguồn tin độc lập. Mục #1 là thứ tạo ra
"before/after" thuyết phục nhất nếu để báo cáo/CV.
