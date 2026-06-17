import os
import re
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# Folder containing all reports
REPORT_DIR = r"D:\PacketClassificationProject\Reports\CNN_LengthReduction"

# Patterns for both filename types
PATTERN_LENGTH = re.compile(r"CNN_Length_(\d+)\.txt")
PATTERN_BYTES  = re.compile(r"CNN_Bytes_(\d+)\.txt")

# Pattern to extract accuracy inside file
ACCURACY_PATTERN = re.compile(r"Test Accuracy:\s*([\d\.]+)%")

byte_lengths = []
accuracies = []

# -----------------------------------------
# READ ALL REPORT FILES
# -----------------------------------------
for filename in os.listdir(REPORT_DIR):

    # Try both filename patterns
    match_len = PATTERN_LENGTH.match(filename)
    match_bytes = PATTERN_BYTES.match(filename)

    if match_len:
        byte_len = int(match_len.group(1))
    elif match_bytes:
        byte_len = int(match_bytes.group(1))
    else:
        continue

    filepath = os.path.join(REPORT_DIR, filename)

    with open(filepath, "r") as f:
        content = f.read()

    acc_match = ACCURACY_PATTERN.search(content)
    if acc_match:
        accuracy = float(acc_match.group(1))
        byte_lengths.append(byte_len)
        accuracies.append(accuracy)

# Sort by byte length (descending: 255 → 1)
byte_lengths, accuracies = zip(*sorted(zip(byte_lengths, accuracies), reverse=True))

# -----------------------------------------
# PLOT ACCURACY vs BYTE LENGTH
# -----------------------------------------
plt.figure(figsize=(14, 7))
plt.plot(byte_lengths, accuracies, marker='o', linewidth=2, label="Accuracy (%)")

plt.title("CNN Accuracy vs Byte Length (255 → 1)", fontsize=16)
plt.xlabel("Byte Length Used", fontsize=14)
plt.ylabel("Accuracy (%)", fontsize=14)
plt.grid(True)

# -----------------------------------------
# MARK ZERO-PADDED REGION (bytes 12–19)
# -----------------------------------------
ZERO_START = 12
ZERO_END = 19

plt.axvspan(ZERO_START, ZERO_END, color='red', alpha=0.15,
            label="Zero-padded region (bytes 12–19)")

plt.legend(fontsize=12)
plt.tight_layout()

# Save chart
output_path = os.path.join(REPORT_DIR, "Accuracy_vs_ByteLength.png")
plt.savefig(output_path, dpi=300)

plt.show()

print(f"Chart saved to: {output_path}")
