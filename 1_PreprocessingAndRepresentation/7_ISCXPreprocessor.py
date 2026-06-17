import os
import re
import numpy as np
from pathlib import Path
from datetime import datetime
from scapy.all import PcapReader, IP, TCP, UDP

# Paths
base_location = r"D:\PacketClassificationProject\Data\ISCX\RawVPN"
processed_location = r"D:\PacketClassificationProject\Data\ISCX\Processed"


def clean_app_name(name):
    return re.sub(r'\d+[a-zA-Z]*$', '', name)


def process_packet(pkt, drop_stats):
    """
    Applies Deep Packet preprocessing.
    Updates drop_stats dictionary to track exactly WHY packets drop.
    """
    # 1. Check for IPv4
    if IP not in pkt:
        drop_stats["non_ipv4"] += 1
        return None

    ip_layer = pkt[IP]

    # 2. Filter DNS (Port 53 UDP/TCP)
    if UDP in ip_layer and (ip_layer[UDP].sport == 53 or ip_layer[UDP].dport == 53):
        drop_stats["dns"] += 1
        return None
    if TCP in ip_layer and (ip_layer[TCP].sport == 53 or ip_layer[TCP].dport == 53):
        drop_stats["dns"] += 1
        return None

    # 3. Filter TCP Control Packets mathematically (SYN, ACK, FIN with 0 payload)
    if TCP in ip_layer:
        ip_total_len = ip_layer.len
        ip_hdr_len = ip_layer.ihl * 4
        tcp_hdr_len = ip_layer[TCP].dataofs * 4

        tcp_payload_len = ip_total_len - ip_hdr_len - tcp_hdr_len

        if tcp_payload_len <= 0:
            flags = ip_layer[TCP].flags
            if 'S' in flags or 'A' in flags or 'F' in flags:
                drop_stats["empty_tcp_control"] += 1
                return None

    # Proceed with keeping the packet
    raw_bytes = bytearray(bytes(ip_layer))

    # 4. Mask IP Addresses (Bytes 12 to 19)
    if len(raw_bytes) >= 20:
        raw_bytes[12:20] = b'\x00' * 8

    # 5. UDP Header Padding
    if UDP in ip_layer:
        ip_hl = ip_layer.ihl * 4
        if len(raw_bytes) >= ip_hl + 8:
            raw_bytes = raw_bytes[:ip_hl + 8] + (b'\x00' * 12) + raw_bytes[ip_hl + 8:]

    # 6. Truncate / Zero-Pad to exactly 1500 bytes
    target_length = 1500
    if len(raw_bytes) > target_length:
        raw_bytes = raw_bytes[:target_length]
    elif len(raw_bytes) < target_length:
        raw_bytes += b'\x00' * (target_length - len(raw_bytes))

    # 7. Normalize [0, 1]
    vector = np.array(raw_bytes, dtype=np.float32) / 255.0
    return vector


def run_processing():
    dataset_path = Path(base_location)
    output_path = Path(processed_location)
    output_path.mkdir(parents=True, exist_ok=True)

    app_files = {}

    print(f"Scanning directory {base_location} for files...")
    for file_path in dataset_path.rglob('*'):
        if file_path.is_file() and file_path.suffix.lower() in ['.pcap', '.pcapng']:
            parts = file_path.stem.split('_')
            app_name = clean_app_name(parts[1]) if len(parts) >= 2 else "unknown_app"
            if app_name not in app_files:
                app_files[app_name] = []
            app_files[app_name].append(file_path)

    print(f"Found {len(app_files)} unique applications. Starting processing...")

    # --- SETUP REPORT FILE ---
    report_filename = output_path / "ISCXPreprocessReport.txt"

    # Global counters for the final summary
    global_seen = 0
    global_kept = 0
    global_dropped = 0

    with open(report_filename, "w") as report:
        report.write("============================================================\n")
        report.write("             DEEP PACKET PREPROCESSING REPORT               \n")
        report.write(f"             Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        report.write("============================================================\n\n")

        for app_name, file_list in sorted(app_files.items()):
            print(f"\nProcessing app: {app_name} ({len(file_list)} files)")
            app_vectors = []

            stats = {
                "total_seen": 0,
                "non_ipv4": 0,
                "dns": 0,
                "empty_tcp_control": 0
            }

            for file_path in file_list:
                try:
                    with PcapReader(str(file_path)) as pcap_reader:
                        for pkt in pcap_reader:
                            stats["total_seen"] += 1
                            vector = process_packet(pkt, stats)
                            if vector is not None:
                                app_vectors.append(vector)
                except Exception as e:
                    print(f"  Error reading {file_path.name}: {e}")

            total_dropped = stats["non_ipv4"] + stats["dns"] + stats["empty_tcp_control"]
            drop_percentage = (total_dropped / stats["total_seen"] * 100) if stats["total_seen"] > 0 else 0
            total_kept = len(app_vectors)

            # Write App statistics to the TXT file
            report.write(f"Application: {app_name.upper()} (from {len(file_list)} files)\n")
            report.write(f"  - Total Packets Seen: {stats['total_seen']}\n")
            report.write(f"  - Valid Packets Kept: {total_kept}\n")
            report.write(f"  - Total Dropped:      {total_dropped} ({drop_percentage:.2f}%)\n")
            report.write(f"      > Empty TCP ACKs/SYNs/FINs: {stats['empty_tcp_control']}\n")
            report.write(f"      > DNS Packets:              {stats['dns']}\n")
            report.write(f"      > Non-IPv4/Other Packets:   {stats['non_ipv4']}\n")
            report.write("-" * 60 + "\n")

            # Print basic info to console so you know it's working
            print(f"  -> Kept: {total_kept} | Dropped: {total_dropped} ({drop_percentage:.1f}%)")

            # Save the numpy array
            if app_vectors:
                final_array = np.vstack(app_vectors)
                save_file = output_path / f"{app_name}_processed.npy"
                np.save(save_file, final_array)

            # Update global counts
            global_seen += stats["total_seen"]
            global_kept += total_kept
            global_dropped += total_dropped

            del app_vectors

        # Write Global Summary at the end of the TXT file
        global_drop_pct = (global_dropped / global_seen * 100) if global_seen > 0 else 0
        report.write("\n============================================================\n")
        report.write("                     GLOBAL SUMMARY                         \n")
        report.write("============================================================\n")
        report.write(f"Total Applications Processed:  {len(app_files)}\n")
        report.write(f"Total Packets Encountered:     {global_seen}\n")
        report.write(f"Total Valid Packets Kept:      {global_kept}\n")
        report.write(f"Total Packets Dropped:         {global_dropped}\n")
        report.write(f"Global Drop Percentage:        {global_drop_pct:.2f}%\n")
        report.write("============================================================\n")

    print(f"\nProcessing completely finished.")
    print(f"*** Detailed statistics saved to: {report_filename.name} ***")


if __name__ == "__main__":
    run_processing()