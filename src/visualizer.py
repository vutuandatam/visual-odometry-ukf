import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path


def plot_trajectory(positions: np.ndarray, title: str = "Trajectory", save_path: str = None):
    """
    positions: (N, 3) array — X, Y, Z
    Shows top-down view (X-Z plane, standard for KITTI).
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(positions[:, 0], positions[:, 2], "b-", linewidth=1.5, label="Trajectory")
    ax.scatter(positions[0, 0], positions[0, 2], c="green", s=100, zorder=5, label="Start")
    ax.scatter(positions[-1, 0], positions[-1, 2], c="red", s=100, zorder=5, label="End")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title(title)
    ax.legend()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def compare_trajectories(gt: np.ndarray, estimated: np.ndarray, labels=("Ground Truth", "Estimated"), save_path: str = None):
    """
    gt, estimated: (N, 3) arrays
    """
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.plot(gt[:, 0], gt[:, 2], "g-", linewidth=2, label=labels[0])
    ax.plot(estimated[:, 0], estimated[:, 2], "b--", linewidth=1.5, label=labels[1])
    ax.scatter(gt[0, 0], gt[0, 2], c="green", s=120, zorder=5)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title("Trajectory Comparison")
    ax.legend()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def make_gif(positions_dict: dict, save_path: str, fps: int = 30):
    """
    positions_dict: {"Ground Truth": (N,3), "VO": (N,3), ...}
    Animates all trajectories simultaneously, saves as GIF.
    """
    colors = ["green", "blue", "red", "orange"]
    fig, ax = plt.subplots(figsize=(10, 8))

    # Compute axis limits
    all_pos = np.concatenate(list(positions_dict.values()), axis=0)
    margin = 20
    ax.set_xlim(all_pos[:, 0].min() - margin, all_pos[:, 0].max() + margin)
    ax.set_ylim(all_pos[:, 2].min() - margin, all_pos[:, 2].max() + margin)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    lines = {}
    for (label, pos), color in zip(positions_dict.items(), colors):
        line, = ax.plot([], [], color=color, linewidth=1.5, label=label)
        lines[label] = (line, pos)

    ax.legend()
    n_frames = min(len(p) for _, p in positions_dict.items())

    def update(frame):
        for label, (line, pos) in lines.items():
            line.set_data(pos[:frame, 0], pos[:frame, 2])
        ax.set_title(f"Frame {frame}/{n_frames}")
        return [line for line, _ in lines.values()]

    ani = animation.FuncAnimation(fig, update, frames=n_frames, interval=1000 // fps, blit=True)
    ani.save(save_path, writer="pillow", fps=fps)
    print(f"GIF saved: {save_path}")
    plt.close()
