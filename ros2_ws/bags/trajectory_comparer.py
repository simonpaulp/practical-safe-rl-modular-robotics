from pathlib import Path
import matplotlib.pyplot as plt
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

def extract_tcp_positions(bag_path):
    x_coords, y_coords, z_coords = [], [], []
    typestore = get_typestore(Stores.LATEST)
    
    with Reader(str(bag_path)) as reader:
        connection = next((c for c in reader.connections if c.topic == '/current_pose'), None)
        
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
    bag_folders = [p for p in current_dir.iterdir() if p.is_dir() and (p / "metadata.yaml").exists()]

    if not bag_folders:
        print("No ROS 2 bag folders found in the current directory.")
        return []

    print("\nAvailable ROS 2 bags:")
    for i, folder in enumerate(bag_folders, 1):
        print(f"[{i}] {folder.name}")

    while True:
        user_input = input("\nSelect bag numbers to plot (comma-separated, e.g., 1,3) or type 'all': ").strip().lower()
        
        if user_input == 'all':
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

def main():
    selected_bags = select_bag_folders()
    if not selected_bags:
        return

    # Setup the single 3D plot for comparison
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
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

    # Formatting
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_zlabel('Z Position (m)')
    ax.set_title('TCP Trajectory Comparison')
    ax.legend()
    ax.grid(True)
    
    plt.show()

if __name__ == "__main__":
    main()