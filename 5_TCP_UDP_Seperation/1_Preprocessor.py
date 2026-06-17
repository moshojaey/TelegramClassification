import os
import numpy as np
from pathlib import Path
from datetime import datetime
from scapy.all import PcapReader, IP, TCP, UDP

# Updated Paths
base_location = Path(r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\Normal")
processed_location = Path(r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\LotfollahiPreprocessUDPTCP")


def process_packet(pkt, drop_stats):
    """
    Applies Deep Packet preprocessing.
    Returns (vector, label) where label is 1 for TCP and 0 for UDP.
    """
    if IP not in pkt:
        drop_stats["non_ipv4"] += 1
        return None

    ip_layer = pkt[IP]

    if UDP in ip_layer and (ip_layer[UDP].sport == 53 or ip_layer[UDP].dport == 53):
        drop_stats["dns"] += 1
        return None
    if TCP in ip_layer and (ip_layer[TCP].sport == 53 or ip_layer[TCP].dport == 53):
        drop_stats["dns"] += 1
        return None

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

    # Determine protocol label: 1 = TCP, 0 = UDP
    if TCP in ip_layer:
        protocol_label = 1
    elif UDP in ip_layer:
        protocol_label = 0
    else:
        protocol_label = -1  # Neither TCP nor UDP (kept, but labelled unknown)

    raw_bytes = bytearray(bytes(ip_layer))

    if len(raw_bytes) >= 20:
        raw_bytes[12:20] = b'\x00' * 8

    if UDP in ip_layer:
        ip_hl = ip_layer.ihl * 4
        if len(raw_bytes) >= ip_hl + 8:
            raw_bytes = raw_bytes[:ip_hl + 8] + (b'\x00' * 12) + raw_bytes[ip_hl + 8:]

    target_length = 1500
    if len(raw_bytes) > target_length:
        raw_bytes = raw_bytes[:target_length]
    elif len(raw_bytes) < target_length:
        raw_bytes += b'\x00' * (target_length - len(raw_bytes))

    # Normalize to [0, 1]
    vector = np.array(raw_bytes, dtype=np.float32) / 255.0

    # Append protocol label as the last element
    vector_with_label = np.append(vector, np.float32(protocol_label))

    return vector_with_label


def run_processing():
    if not base_location.exists():
        print(f"Directory not found: {base_location}")
        return

    # Iterate over the dataset folders (1, 2, 3, etc.)
    for dataset_dir in base_location.iterdir():
        if not dataset_dir.is_dir():
            continue

        dataset_name = dataset_dir.name
        print(f"\n{'=' * 50}")
        print(f"STARTING DATASET: {dataset_name}")
        print(f"{'=' * 50}")

        # Create isolated output folder for this dataset
        output_path = processed_location / dataset_name
        output_path.mkdir(parents=True, exist_ok=True)

        app_files = {}

        # Scan files only within THIS dataset's folder
        for file_path in dataset_dir.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in ['.pcap', '.pcapng']:
                app_name = file_path.stem
                if app_name not in app_files:
                    app_files[app_name] = []
                app_files[app_name].append(file_path)

        report_filename = output_path / f"LotfollahiPreprocessReport_{dataset_name}.txt"

        global_seen = 0
        global_kept = 0
        global_dropped = 0

        with open(report_filename, "w") as report:
            report.write("============================================================\n")
            report.write(f"      DEEP PACKET PREPROCESSING REPORT - DATASET {dataset_name} \n")
            report.write(f"      Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            report.write("============================================================\n\n")

            for app_name, file_list in sorted(app_files.items()):
                print(f"Processing class: {app_name} ({len(file_list)} files)")
                app_vectors = []

                stats = {
                    "total_seen": 0, "non_ipv4": 0, "dns": 0, "empty_tcp_control": 0
                }

                for file_path in file_list:
                    try:
                        with PcapReader(str(file_path)) as pcap_reader:
                            for pkt in pcap_reader:
                                stats["total_seen"] += 1
                                result = process_packet(pkt, stats)
                                if result is not None:
                                    app_vectors.append(result)
                    except Exception as e:
                        print(f"  Error reading {file_path.name}: {e}")

                total_dropped = stats["non_ipv4"] + stats["dns"] + stats["empty_tcp_control"]
                drop_percentage = (total_dropped / stats["total_seen"] * 100) if stats["total_seen"] > 0 else 0
                total_kept = len(app_vectors)

                report.write(f"Class: {app_name.upper()}\n")
                report.write(f"  - Total Packets Seen: {stats['total_seen']}\n")
                report.write(f"  - Valid Packets Kept: {total_kept}\n")
                report.write(f"  - Total Dropped:      {total_dropped} ({drop_percentage:.2f}%)\n")
                report.write(f"      > Empty TCP ACKs/SYNs/FINs: {stats['empty_tcp_control']}\n")
                report.write(f"      > DNS Packets:              {stats['dns']}\n")
                report.write(f"      > Non-IPv4/Other Packets:   {stats['non_ipv4']}\n")
                report.write("-" * 60 + "\n")

                print(f"  -> Kept: {total_kept} | Dropped: {total_dropped} ({drop_percentage:.1f}%)")

                if app_vectors:
                    final_array = np.vstack(app_vectors)
                    save_file = output_path / f"{app_name}_processed.npy"
                    np.save(save_file, final_array)

                global_seen += stats["total_seen"]
                global_kept += total_kept
                global_dropped += total_dropped

                del app_vectors

            global_drop_pct = (global_dropped / global_seen * 100) if global_seen > 0 else 0
            report.write("\n============================================================\n")
            report.write("                     GLOBAL SUMMARY                         \n")
            report.write("============================================================\n")
            report.write(f"Total Packets Encountered:     {global_seen}\n")
            report.write(f"Total Valid Packets Kept:      {global_kept}\n")
            report.write(f"Total Packets Dropped:         {global_dropped}\n")
            report.write(f"Global Drop Percentage:        {global_drop_pct:.2f}%\n")
            report.write("============================================================\n")

        print(f"Finished Dataset {dataset_name}. Report: {report_filename.name}")


if __name__ == "__main__":
    run_processing()