"""
Animated train movement demo
- Reads a CSV exported from your simulation (df.to_csv).
- Each train moves across a straight track segment between its start and end times.
- Saves an MP4 video you can embed in PPT.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --------------------------
# Load simulation results
# --------------------------
# First, in your simulation code, save df:
# df.to_csv("simulation_results.csv", index=False)
df = pd.read_csv("simulation_results.csv")

# --------------------------
# Animation parameters
# --------------------------
TRACK_LEN = 100      # length of track (arbitrary units)
FPS = 20             # frames per second in animation
SIM_SPEED = 5        # how many simulation time units = 1 second of video
OUTPUT_FILE = "train_demo.mp4"

# --------------------------
# Setup figure
# --------------------------
fig, ax = plt.subplots(figsize=(10, 3))
ax.set_xlim(0, TRACK_LEN)
ax.set_ylim(-1, 1)
ax.set_yticks([])
ax.set_xlabel("Track position")
ax.set_title("Train Movement Demo")

# Create train markers
trains = []
for _, row in df.iterrows():
    trains.append({
        "tid": row["tid"],
        "start": row["start"],
        "end": row["end"],
        "duration": row["end"] - row["start"],
        "marker": ax.plot([], [], "o", label=row["tid"], markersize=10)[0]
    })

ax.legend(loc="upper right")

# --------------------------
# Update function for animation
# --------------------------
def update(frame):
    time_now = frame / FPS * SIM_SPEED
    for tr in trains:
        if tr["start"] <= time_now <= tr["end"]:
            progress = (time_now - tr["start"]) / tr["duration"]
            x = progress * TRACK_LEN
            tr["marker"].set_data([x], [0])  # wrap in lists
        else:
            tr["marker"].set_data([], [])  # empty list for invisible
    ax.set_title(f"Train Movement Demo – time {time_now:.1f}")
    return [tr["marker"] for tr in trains]


# --------------------------
# Create animation
# --------------------------
max_time = df["end"].max()
frames = int(max_time / SIM_SPEED * FPS) + 50  # some padding

ani = animation.FuncAnimation(
    fig, update, frames=frames, interval=1000/FPS, blit=True
)

# Save video
ani.save(OUTPUT_FILE, writer="ffmpeg", dpi=150)
print(f"Animation saved as {OUTPUT_FILE}")
