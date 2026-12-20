import serial
import re
import threading
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import sys

# ==========================================
# CONFIGURATION
# ==========================================
SERIAL_PORT = '/dev/tty.usbmodem101'
BAUD_RATE = 115200
THRESHOLD = 0.55

# ==========================================
# SHARED GLOBAL VARIABLES (Thread-Safe)
# ==========================================
data_lock = threading.Lock()
latest_matrix = np.zeros((8, 8))
latest_valid = 0.0
latest_x = 0.5
latest_y = 0.5
new_data_available = False

# ==========================================
# SERIAL READ THREAD
# ==========================================
def serial_reader_thread():
    global latest_matrix, latest_valid, latest_x, latest_y, new_data_available
    
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print(f"Connected to port {SERIAL_PORT} at {BAUD_RATE} bps.")
    except Exception as e:
        print(f"Failed to open serial port: {e}")
        sys.exit(1)

    state = "WAIT_START"
    row_idx = 0
    temp_matrix = np.zeros((8, 8))
    
    # Regex to extract the values
    # Ex: AI => valid = 0.906 | x = 0.507 | y = 0.458
    ai_regex = re.compile(r"valid\s*=\s*([\d.]+)\s*\|\s*x\s*=\s*([\d.]+)\s*\|\s*y\s*=\s*([\d.]+)")

    while True:
        try:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if not line:
                continue

            if "Print data no" in line:
                state = "READ_MATRIX"
                row_idx = 0
                
            elif state == "READ_MATRIX":
                # Check if the line contains the data separated by comma
                if "," in line:
                    vals = line.split(',')
                    if len(vals) == 8:
                        temp_matrix[row_idx] = [float(v) for v in vals]
                        row_idx += 1
                        if row_idx == 8:
                            state = "WAIT_AI"
                else:
                    # If anything goes wrong, reset the state
                    state = "WAIT_START"
                    
            elif state == "WAIT_AI":
                if "AI =>" in line:
                    match = ai_regex.search(line)
                    if match:
                        v = float(match.group(1))
                        x = float(match.group(2))
                        y = float(match.group(3))
                        
                        # Update the global variables in a safe way
                        with data_lock:
                            latest_matrix = temp_matrix.copy()
                            latest_valid = v
                            latest_x = x
                            latest_y = y
                            new_data_available = True
                            
                    state = "WAIT_START"
                    
        except Exception as e:
            print(f"Serial read error: {e}")
            break

# ==========================================
# PLOT CONFIGURATION (Matplotlib)
# ==========================================
fig = plt.figure(figsize=(9, 6))
fig.canvas.manager.set_window_title('ToF AI Inference Monitor')

# Grid to separate the 8x8 Matrix and the Status side bar
gs = fig.add_gridspec(1, 2, width_ratios=[4, 1])

# Axis 0: Matrix 8x8
ax_matrix = fig.add_subplot(gs[0])
ax_matrix.set_title("ToF 8x8 Depth Map")

ax_matrix.invert_xaxis()

# Starting image in grayscale
im = ax_matrix.imshow(np.zeros((8,8)), cmap='gray', vmin=0, vmax=1500, origin='lower')

# 2. Invert the X axis (0 on the RIGHT side)
ax_matrix.set_xlim(7.5, -0.5)
# Centroid marker (red X)
marker, = ax_matrix.plot([], [], 'rx', markersize=20, markeredgewidth=4)

# Axis 1: Valid indicator (Red/Green)
ax_status = fig.add_subplot(gs[1])
ax_status.axis('off')
ax_status.set_xlim(0, 1)
ax_status.set_ylim(0, 1)
ax_status.set_title("Status")

# Centralized square (bottom-left corner at x=0.2, y=0.3, with width and height of 0.6)
status_led = plt.Rectangle((0.2, 0.3), 0.6, 0.6, color='red')
ax_status.add_patch(status_led)

# Information text
info_text = ax_status.text(0.5, 0.1, "", ha='center', va='center', fontsize=12, fontweight='bold')

# ==========================================
# INTERFACE UPDATE FUNCTION
# ==========================================
def update_plot(frame):
    global new_data_available
    
    with data_lock:
        if not new_data_available:
            return im, marker, status_led, info_text
        
        mat = latest_matrix.copy()
        val = latest_valid
        x = latest_x
        y = latest_y
        new_data_available = False

    # Update the matrix image
    im.set_data(mat)
    # Adjust the color range based on the current min/max to improve contrast (optional)
    im.set_clim(vmin=np.min(mat)*0.9, vmax=np.max(mat)*1.1)

    # AI gives X and Y from 0.0 to 1.0 (normalized)
    # The Matplotlib plots from 0 to 7 at the 8x8 matrix axis
    plot_x = x * 7.0
    plot_y = y * 7.0

    # Update status and the X marker
    if val > THRESHOLD:
        if 0.4<x<0.6 and 0.4<y<0.6:
            status_led.set_color('lime')  # Green
        else:
            status_led.set_color('cyan')
        marker.set_data([plot_x], [plot_y])
    else:
        status_led.set_color('red')
        marker.set_data([], [])  # Hides the marker

    # Update the side text
    info_text.set_text(f"Valid: {val:.3f}\n\nX: {x:.2f}\nY: {y:.2f}")

    return im, marker, status_led, info_text

# ==========================================
# MAIN
# ==========================================
if __name__ == '__main__':
    # Initializes the thread that reads the serial port in the background
    # (daemon=True kills the thread when the plot window is closed)
    serial_thread = threading.Thread(target=serial_reader_thread, daemon=True)
    serial_thread.start()

    # Initializes the interface animation
    ani = animation.FuncAnimation(fig, update_plot, interval=50, blit=False)
    
    plt.tight_layout()
    plt.show()