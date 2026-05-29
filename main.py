import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

from src.data_loader import KITTIDataset
from src.features import ORBMatcher
from src.stereo_vo import StereoVO
from src.visualizer import plot_trajectory, compare_trajectories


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

        estimated = []
        for i in tqdm(range(len(dataset)), desc="Running VO"):
            left, right = dataset.get_frame(i)
            _, _, T = vo.update(left, right)
            estimated.append(T[:3, 3].copy())

        estimated = np.array(estimated)

        if dataset.poses_gt is not None:
            gt = dataset.gt_positions
            compare_trajectories(
                gt, estimated,
                labels=("Ground Truth", "VO"),
                save_path=args.save,
            )
        else:
            plot_trajectory(estimated, title=f"VO Trajectory — seq {args.seq}", save_path=args.save)

    else:
        print("UKF mode not implemented yet — coming in Week 3.")


if __name__ == "__main__":
    main()
