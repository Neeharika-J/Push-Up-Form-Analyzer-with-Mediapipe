import matplotlib.pyplot as plt


def plot_position_graph(timestamps, shoulder_y_values, hip_y_values):

    fig, ax = plt.subplots(figsize=(12, 5))

    # Background
    fig.patch.set_facecolor("#181A1F")
    ax.set_facecolor("#22252B")

    # Plot shoulder and hip movement
    ax.plot(
        timestamps,
        shoulder_y_values,
        label="Shoulder movement",
        color="#00D4FF",
        linewidth=2.2
    )

    ax.plot(
        timestamps,
        hip_y_values,
        label="Hip movement",
        color="#FFAA45",
        linewidth=2.2
    )

    ax.set_xlabel("Time (seconds)", color="white", fontsize=11)
    ax.set_ylabel("Vertical position (normalized)", color="white", fontsize=11)

    ax.set_title(
        "Torso and Hip Movement During Push-ups",
        color="white",
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.invert_yaxis()

    ax.grid(
        True,
        color="#666A73",
        linestyle="--",
        linewidth=0.6,
        alpha=0.35
    )

    ax.tick_params(colors="#CCCCCC")

    for spine in ax.spines.values():
        spine.set_color("#555963")

    legend = ax.legend(
        facecolor="#30343C",
        edgecolor="#555963",
        fontsize=10
    )

    for text in legend.get_texts():
        text.set_color("white")

    plt.tight_layout()
    plt.show()


def plot_speed_graph(speed_timestamps, shoulder_speed_list, hip_speed_list):

    fig, ax = plt.subplots(figsize=(12, 5))

    # Background
    fig.patch.set_facecolor("#181A1F")
    ax.set_facecolor("#22252B")

    # Plot speeds
    ax.plot(
        speed_timestamps,
        shoulder_speed_list,
        label="Shoulder speed",
        color="#00D4FF",
        linewidth=2.2
    )

    ax.plot(
        speed_timestamps,
        hip_speed_list,
        label="Hip speed",
        color="#FFAA45",
        linewidth=2.2
    )

    # Zero-speed reference
    ax.axhline(
        y=0,
        color="#FFFFFF",
        linestyle="--",
        linewidth=1,
        alpha=0.5
    )

    ax.set_xlabel("Time (seconds)", color="white", fontsize=11)
    ax.set_ylabel("Speed (normalized units/second)", color="white", fontsize=11)

    ax.set_title(
        "Shoulder vs Hip Speed During Push-ups",
        color="white",
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.grid(
        True,
        color="#666A73",
        linestyle="--",
        linewidth=0.6,
        alpha=0.35
    )

    ax.tick_params(colors="#CCCCCC")

    for spine in ax.spines.values():
        spine.set_color("#555963")

    legend = ax.legend(
        facecolor="#30343C",
        edgecolor="#555963",
        fontsize=10
    )

    for text in legend.get_texts():
        text.set_color("white")

    plt.tight_layout()
    plt.show()