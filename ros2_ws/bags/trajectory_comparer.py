from pathlib import Path
import matplotlib.pyplot as plt
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
from matplotlib.ticker import MaxNLocator
import numpy as np

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 24,
    }
)


def extract_tcp_positions(bag_path):
    x_coords, y_coords, z_coords = [], [], []
    typestore = get_typestore(Stores.LATEST)

    with Reader(str(bag_path)) as reader:
        connection = next(
            (c for c in reader.connections if c.topic == "/current_pose"), None
        )

        if not connection:
            print(f"Warning: Topic /current_pose not found in {bag_path.name}")
            return x_coords, y_coords, z_coords
        for conn, timestamp, rawdata in reader.messages(connections=[connection]):
            msg = typestore.deserialize_cdr(rawdata, conn.msgtype)
            x_coords.append(msg.pose.position.x)
            y_coords.append(msg.pose.position.y)
            z_coords.append(msg.pose.position.z)

    return x_coords, y_coords, z_coords


def select_bag_folders():
    current_dir = Path(__file__).parent.absolute()
    bag_folders = [
        p
        for p in current_dir.iterdir()
        if p.is_dir() and (p / "metadata.yaml").exists()
    ]
    if not bag_folders:
        print("No ROS 2 bag folders found in the current directory.")
        return []
    print("\nAvailable ROS 2 bags:")
    for i, folder in enumerate(bag_folders, 1):
        print(f"[{i}] {folder.name}")
    while True:
        user_input = (
            input(
                "\nSelect bag numbers to plot (comma-separated, e.g., 1,3) or type 'all': "
            )
            .strip()
            .lower()
        )

        if user_input == "all":
            return bag_folders

        try:
            # Parse comma-separated numbers
            choices = [int(x.strip()) for x in user_input.split(",") if x.strip()]

            # Validate all selections are within bounds
            if all(1 <= c <= len(bag_folders) for c in choices) and choices:
                return [bag_folders[c - 1] for c in choices]

            print("One or more numbers were invalid. Please choose from the list.")
        except ValueError:
            print("Please enter valid numbers separated by commas, or 'all'.")


def prompt_target_position():
    while True:
        user_input = input(
            "\nEnter target TCP position as x,y,z (e.g., 0.5,0.3,0.2): "
        ).strip()
        try:
            parts = [float(v.strip()) for v in user_input.split(",")]
            if len(parts) == 3:
                return tuple(parts)
            print("Please enter exactly three comma-separated values.")
        except ValueError:
            print("Please enter valid numeric values separated by commas.")


def plot_target_position(ax, target):
    x, y, z = target
    # Standing dot at the target position
    ax.scatter(
        [x], [y], [z], color="red", marker="o", s=50, label=r"$x_{\mathrm{target}}$"
    )
    # Thin dotted line dropping straight down to the x,y plane at z=0
    ax.plot([x, x], [y, y], [0, z], linestyle=":", linewidth=1, color="red")


def main():
    selected_bags = select_bag_folders()
    if not selected_bags:
        return

    target = prompt_target_position()

    # Setup the single 3D plot for comparison
    fig = plt.figure(figsize=(10, 8), dpi=300)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_zlim(0, 1.61)
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, 0)
    data_plotted = False
    # Track distinct line colors automatically
    for folder in selected_bags:
        print(f"Processing: {folder.name}...")
        x, y, z = extract_tcp_positions(folder)
        if not x:
            continue
        # Plot each bag's trajectory as a separate line
        ax.plot(x, y, z, label=folder.name, linewidth=2)
        data_plotted = True

    if not data_plotted:
        print("No valid data could be extracted from any of the selected bags.")
        return

    plot_target_position(ax, target)

    # Formatting
    ax.set_xlabel(r"$x$ [m]", labelpad=12)
    ax.set_ylabel(r"$y$ [m]", labelpad=12)
    ax.set_zlabel(r"$z$ [m]", labelpad=20)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=2))
    ax.set_yticks([-0.5])
    ax.zaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.legend(loc="upper left", bbox_to_anchor=(-0.2, 1))
    ax.grid(True)
    ax.view_init(elev=5, azim=-18, roll=0)

    # Real-world proportioned box: no axis is stretched relative to another
    x_range = np.subtract(*ax.get_xlim3d()[::-1])
    y_range = np.subtract(*ax.get_ylim3d()[::-1])
    z_range = np.subtract(*ax.get_zlim3d()[::-1])
    ax.set_box_aspect((x_range, y_range, z_range))

    plt.savefig("out.pdf", bbox_inches="tight", pad_inches=0.35)
    plt.show()


if __name__ == "__main__":
    main()
