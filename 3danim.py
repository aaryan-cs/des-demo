import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

# -------------------------
# Load simulation results
# -------------------------
df = pd.read_csv("simulation_results.csv")  # df must have columns: tid, start, end

# -------------------------
# Parameters
# -------------------------
TRACK_LEN = 100          # track length along X
TRACK_Y_SPACING = 5      # spacing between multiple tracks (if you extend)
FPS = 20
SIM_SPEED = 5            # how many sim units per second of video
OUTPUT_FILE = "train_3d_demo.mp4"

# -------------------------
# Setup figure
# -------------------------
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')
ax.set_xlim(0, TRACK_LEN)
ax.set_ylim(-5, 5)
ax.set_zlim(0, df['end'].max()+10)
ax.set_xlabel("Track X")
ax.set_ylabel("Track Y")
ax.set_zlabel("Time")
ax.set_title("3D Train Movement Demo")

# Assign each train a track position in Y
unique_trains = df['tid'].unique()
y_positions = {tid: i*TRACK_Y_SPACING for i, tid in enumerate(unique_trains)}

# Create train markers
trains_data = []
for _, row in df.iterrows():
    trains_data.append({
        "tid": row["tid"],
        "start": row["start"],
        "end": row["end"],
        "duration": row["end"] - row["start"],
        "y": y_positions[row["tid"]],
        "marker": ax.plot([], [], [], 'o', markersize=8, label=row["tid"])[0]
    })

ax.legend(loc='upper right')

# -------------------------
# Animation function
# -------------------------
def update(frame):
    time_now = frame / FPS * SIM_SPEED
    for tr in trains_data:
        if tr["start"] <= time_now <= tr["end"]:
            progress = (time_now - tr["start"]) / tr["duration"]
            x = progress * TRACK_LEN
            z = time_now
            tr["marker"].set_data([x], [tr["y"]])
            tr["marker"].set_3d_properties([z])
        else:
            tr["marker"].set_data([], [])
            tr["marker"].set_3d_properties([])
    ax.set_title(f"3D Train Demo – Time {time_now:.1f}")
    return [tr["marker"] for tr in trains_data]

# -------------------------
# Run animation
# -------------------------
frames = int(df['end'].max() / SIM_SPEED * FPS) + 50
ani = animation.FuncAnimation(fig, update, frames=frames, interval=1000/FPS, blit=True)

# Save animation
ani.save(OUTPUT_FILE, writer='ffmpeg', dpi=150)
print(f"3D animation saved as {OUTPUT_FILE}")
