import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

from src.data_loader import KITTIDataset
from src.features import ORBMatcher
from src.stereo_vo import StereoVO
from src.ukf import UKF
from src.visualizer import plot_trajectory, compare_trajectories
from src.evaluation import ate, rpe, print_results


def main():
    parser = argparse.ArgumentParser(description="Visual Odometry + UKF on KITTI")
    parser.add_argument("--data", type=str, required=True, help="Path to KITTI dataset root")
    parser.add_argument("--seq", type=str, default="00", help="Sequence number (00, 05, 08)")
    parser.add_argument("--mode", type=str, default="gt", choices=["gt", "vo", "ukf"],
                        help="gt=ground truth only | vo=visual odometry | ukf=VO+UKF")
    parser.add_argument("--save", type=str, default=None, help="Save plot to this path instead of showing")
    args = parser.parse_args()

    print(f"Loading sequence {args.seq} from {args.data} ...")
    dataset = KITTIDataset(dataset_root=args.data, sequence=args.seq)
    print(f"  Frames   : {len(dataset)}")
    print(f"  Baseline : {dataset.baseline:.4f} m")
    print(f"  K matrix :\n{dataset.K}")

    if args.mode == "gt":
        if dataset.poses_gt is None:
            print("No ground truth available for this sequence.")
            return
        positions = dataset.gt_positions
        print(f"  GT poses : {len(positions)} frames loaded")
        plot_trajectory(positions, title=f"Ground Truth — seq {args.seq}", save_path=args.save)

    elif args.mode == "vo":
        matcher = ORBMatcher(n_features=2000, ratio_thresh=0.75)
        vo = StereoVO(K=dataset.K, baseline=dataset.baseline, matcher=matcher)

        poses_est = []
        for i in tqdm(range(len(dataset)), desc="Running VO"):
            left, right = dataset.get_frame(i)
            _, _, T = vo.update(left, right)
            poses_est.append(T.copy())

        poses_est = np.array(poses_est)
        estimated = poses_est[:, :3, 3]

        if dataset.poses_gt is not None:
            gt = dataset.gt_positions
            ate_res = ate(estimated, gt)
            rpe_res = rpe(poses_est, dataset.poses_gt)
            print_results(args.seq, "VO", ate_res, rpe_res)
            compare_trajectories(
                gt, estimated,
                labels=("Ground Truth", "VO"),
                save_path=args.save,
            )
        else:
            plot_trajectory(estimated, title=f"VO Trajectory — seq {args.seq}", save_path=args.save)

    elif args.mode == "ukf":
        matcher = ORBMatcher(n_features=2000, ratio_thresh=0.75)
        vo = StereoVO(K=dataset.K, baseline=dataset.baseline, matcher=matcher)
        ukf = UKF()

        vo_positions = []
        ukf_positions = []

        prev_ts = None
        for i in tqdm(range(len(dataset)), desc="Running VO+UKF"):
            left, right = dataset.get_frame(i)
            _, _, T_vo = vo.update(left, right)
            vo_positions.append(T_vo[:3, 3].copy())

            # dt from timestamps; fall back to 0.1s (10 Hz) if unavailable
            ts = dataset.timestamps[i] if dataset.timestamps is not None else i * 0.1
            dt = (ts - prev_ts) if prev_ts is not None else 0.1
            prev_ts = ts

            # No IMU data in odometry split — predict with zero accel/gyro
            # (UKF acts as a smoother in this mode)
            if i > 0:
                ukf.predict(accel=np.zeros(3), gyro=np.zeros(3), dt=dt)

            ukf.update(T_vo)
            ukf_positions.append(ukf.position.copy())

        vo_positions = np.array(vo_positions)
        ukf_positions = np.array(ukf_positions)

        if dataset.poses_gt is not None:
            gt = dataset.gt_positions
            ate_vo  = ate(vo_positions, gt)
            ate_ukf = ate(ukf_positions, gt)
            print(f"\n{'='*55}")
            print(f"  Seq {args.seq}  —  ATE RMSE comparison (Umeyama-aligned)")
            print(f"{'='*55}")
            print(f"  VO only   : {ate_vo['rmse']:.4f} m   (mean {ate_vo['mean']:.4f} m)")
            print(f"  VO + UKF  : {ate_ukf['rmse']:.4f} m   (mean {ate_ukf['mean']:.4f} m)")
            print(f"{'='*55}")
            fig, ax = __import__("matplotlib.pyplot", fromlist=["subplots"]).subplots(figsize=(12, 9))
            ax.plot(gt[:, 0], gt[:, 2], "g-", lw=2, label="Ground Truth")
            ax.plot(vo_positions[:, 0], vo_positions[:, 2], "b--", lw=1.5, label="VO only")
            ax.plot(ukf_positions[:, 0], ukf_positions[:, 2], "r-", lw=1.5, label="VO + UKF")
            ax.set_xlabel("X (m)"); ax.set_ylabel("Z (m)")
            ax.set_title(f"Trajectory — seq {args.seq}")
            ax.legend(); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
            import matplotlib.pyplot as plt
            plt.tight_layout()
            if args.save:
                plt.savefig(args.save, dpi=150); print(f"Saved: {args.save}")
            else:
                plt.show()
            plt.close()
        else:
            compare_trajectories(vo_positions, ukf_positions,
                                 labels=("VO only", "VO + UKF"), save_path=args.save)


if __name__ == "__main__":
    main()
