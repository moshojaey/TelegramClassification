import os
import random
import logging

# Mute Scapy routing warnings
logging.getLogger("scapy.runtime").setLevel(logging.ERROR)

from scapy.all import PcapReader
from scapy.layers.inet import IP, TCP, UDP, ICMP
from scapy.layers.l2 import ARP
from scapy.layers.inet6 import IPv6

# Safe import for DHCP layers to prevent environment errors
try:
    from scapy.layers.dhcp import DHCP, DHCP6, BOOTP

    HAS_DHCP_LAYERS = True
except ImportError:
    HAS_DHCP_LAYERS = False

# --- CONFIGURATION ---
ROOT_DIR = r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\Normal"
DEST_DIR = r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\CLA-BERT"

LABEL_MAP = {
    "non_telegram": 0,
    "telegram": 1
}

# --- STATS REPORTING STRUCTURE ---
stats = {
    "total_read": 0,
    "success": 0,
    "removed": 0,
    "size_less_than_80": 0,
    "protocol_ARP": 0,
    "protocol_ICMP": 0,
    "protocol_DHCP": 0,
    "no_ip_layer": 0,
    "no_transport_layer": 0,
    "packet_too_short": 0
}


def preprocess_packet(packet):
    """
    Applies precise filtering and header-stripping rules defined in the CLA-BERT article.
    Strips Ethernet, IP layers, and port numbers dynamically with zero manual byte counting.
    """
    global stats
    stats["total_read"] += 1

    # 1. Size restriction (Raw packet size must be >= 80 bytes)
    raw_packet_bytes = bytes(packet)
    if len(raw_packet_bytes) < 80:
        stats["size_less_than_80"] += 1
        stats["removed"] += 1
        return None

    # 2. Filter ARP, ICMP, DHCP (transmission-unrelated traffic)
    if packet.haslayer(ARP):
        stats["protocol_ARP"] += 1
        stats["removed"] += 1
        return None

    if packet.haslayer(ICMP):
        stats["protocol_ICMP"] += 1
        stats["removed"] += 1
        return None

    # Check for DHCP / BOOTP layers
    is_dhcp = False
    if HAS_DHCP_LAYERS:
        if packet.haslayer(DHCP) or packet.haslayer(DHCP6) or packet.haslayer(BOOTP):
            is_dhcp = True
    else:
        # Fallback if scapy DHCP module is not imported
        if packet.haslayer("DHCP") or packet.haslayer("DHCP6") or packet.haslayer("BOOTP"):
            is_dhcp = True

    # Fallback UDP port check for DHCP
    if packet.haslayer(UDP):
        udp_layer = packet[UDP]
        if udp_layer.sport in [67, 68, 546, 547] or udp_layer.dport in [67, 68, 546, 547]:
            is_dhcp = True

    if is_dhcp:
        stats["protocol_DHCP"] += 1
        stats["removed"] += 1
        return None

    # 3. Protocol Verification (Must contain IP/IPv6 and Transport layer TCP/UDP)
    if not (packet.haslayer(IP) or packet.haslayer(IPv6)):
        stats["no_ip_layer"] += 1
        stats["removed"] += 1
        return None

    has_tcp = packet.haslayer(TCP)
    has_udp = packet.haslayer(UDP)
    if not (has_tcp or has_udp):
        stats["no_transport_layer"] += 1
        stats["removed"] += 1
        return None

    # 4. Header & Port Stripping
    # By converting the Scapy TCP or UDP layer directly to raw bytes,
    # the Ethernet and IP (including options/variable headers) layers are discarded.
    # Slicing from index 4 onwards removes the source and destination ports.
    try:
        if has_tcp:
            transport_bytes = bytes(packet[TCP])
        else:
            transport_bytes = bytes(packet[UDP])

        if len(transport_bytes) <= 4:
            stats["packet_too_short"] += 1
            stats["removed"] += 1
            return None

        cleaned_bytes = transport_bytes[4:]
        stats["success"] += 1
        return cleaned_bytes
    except Exception:
        stats["packet_too_short"] += 1
        stats["removed"] += 1
        return None


def generate_byte_pair_tokens(byte_seq):
    """
    Consolidates raw bytes into overlapping two-byte units (bigrams).
    Example: [0x15, 0xf3, 0x97] -> "15f3 f397"
    """
    byte_pairs = []
    for i in range(len(byte_seq) - 1):
        byte_pairs.append(byte_seq[i:i + 2].hex())
    return " ".join(byte_pairs)


def main():
    print("Initializing Preprocessing (Streaming Mode: O(1) Memory Overhead)...")
    random.seed(42)  # Set deterministic seed for reproducible train/val/test splits

    os.makedirs(DEST_DIR, exist_ok=True)

    # Establish direct stream-write handlers for splits to avoid RAM explosion
    master_file = open(os.path.join(DEST_DIR, "dataset.tsv"), "w", encoding="utf-8")
    train_file = open(os.path.join(DEST_DIR, "train.tsv"), "w", encoding="utf-8")
    valid_file = open(os.path.join(DEST_DIR, "valid.tsv"), "w", encoding="utf-8")
    test_file = open(os.path.join(DEST_DIR, "test.tsv"), "w", encoding="utf-8")

    for f in [master_file, train_file, valid_file, test_file]:
        f.write("label\ttext\n")

    # Locate subfolders inside Normal directory
    subfolders = [f for f in os.listdir(ROOT_DIR) if os.path.isdir(os.path.join(ROOT_DIR, f))]

    for sub in subfolders:
        sub_path = os.path.join(ROOT_DIR, sub)
        print(f"\nProcessing Group Folder: {sub}")

        for category in ["non_telegram", "telegram"]:
            cat_pcap_dir = os.path.join(sub_path, category)
            pcap_filename = "Non_Telegram.pcap" if category == "non_telegram" else "Telegram.pcap"
            pcap_path = os.path.join(cat_pcap_dir, pcap_filename)

            if not os.path.exists(pcap_path):
                print(f"  [Warning] Expected file missing: {pcap_path}")
                continue

            print(f"  Reading stream: {pcap_path} ...")
            label_val = LABEL_MAP[category]

            # Setup mirrored text output paths
            dest_cat_dir = os.path.join(DEST_DIR, sub, category)
            os.makedirs(dest_cat_dir, exist_ok=True)
            txt_out_path = os.path.join(dest_cat_dir, pcap_filename.replace(".pcap", ".txt"))

            pcap_count = 0
            with PcapReader(pcap_path) as pcap_reader, open(txt_out_path, "w", encoding="utf-8") as f_out:
                for packet in pcap_reader:
                    cleaned_bytes = preprocess_packet(packet)
                    if cleaned_bytes is not None:
                        token_str = generate_byte_pair_tokens(cleaned_bytes)
                        if token_str:
                            # 1. Save to mirrored packet sequence file
                            f_out.write(token_str + "\n")

                            # 2. Save to global master dataset file
                            master_file.write(f"{label_val}\t{token_str}\n")

                            # 3. Stream-split dynamically on-the-fly (8:1:1 split)
                            rand_val = random.random()
                            if rand_val < 0.80:
                                train_file.write(f"{label_val}\t{token_str}\n")
                            elif rand_val < 0.90:
                                valid_file.write(f"{label_val}\t{token_str}\n")
                            else:
                                test_file.write(f"{label_val}\t{token_str}\n")

                            pcap_count += 1

            print(f"  Successfully processed {pcap_count:,} packets to {txt_out_path}")

    # Close file handles
    for f in [master_file, train_file, valid_file, test_file]:
        f.close()

    # --- GENERATING FINAL REPORT ---
    report_lines = [
        "=" * 60,
        "           CLA-BERT PREPROCESSING PERFORMANCE REPORT",
        "=" * 60,
        f"Total Raw Packets Read:            {stats['total_read']:,}",
        f"Successfully Preprocessed (Saved): {stats['success']:,} ({stats['success'] / max(1, stats['total_read']) * 100:.2f}%)",
        f"Total Discarded/Removed Packets:  {stats['removed']:,} ({stats['removed'] / max(1, stats['total_read']) * 100:.2f}%)",
        "-" * 60,
        "Detailed Reasons for Removal:",
        f"  1. Size < 80 bytes (Short Packet):  {stats['size_less_than_80']:,}",
        f"  2. Address Resolution Protocol (ARP): {stats['protocol_ARP']:,}",
        f"  3. Internet Control Message (ICMP):   {stats['protocol_ICMP']:,}",
        f"  4. DHCP / BOOTP Protocols:            {stats['protocol_DHCP']:,}",
        f"  5. Missing L3 IP Headers:             {stats['no_ip_layer']:,}",
        f"  6. Missing L4 TCP/UDP Headers:        {stats['no_transport_layer']:,}",
        f"  7. Too short after header stripping:  {stats['packet_too_short']:,}",
        "=" * 60
    ]

    report_text = "\n".join(report_lines)
    print("\n" + report_text)

    report_file_path = os.path.join(DEST_DIR, "preprocessing_report.txt")
    with open(report_file_path, "w", encoding="utf-8") as f_rep:
        f_rep.write(report_text)
    print(f"\nReport saved to: {report_file_path}")


if __name__ == "__main__":
    main()