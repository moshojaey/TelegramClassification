# ==========================================================================================
# BINARY DATASET CREATOR (TELEGRAM vs. NON-TELEGRAM)
#
# Features:
# 1. Telegram: Copies existing 50k file. For Dataset 2, merges Express/Proton and subsamples 50k.
# 2. Non-Telegram: Uniformly and randomly subsamples 50,000 packets from the combined pool
#    of ALL other applications. Every packet has an equal statistical chance of selection.
# ==========================================================================================

import os
import random
import logging
import shutil
from pathlib import Path

# Suppress Scapy's unknown Link-Layer warnings
logging.getLogger("scapy.runtime").setLevel(logging.ERROR)

from scapy.utils import PcapReader, PcapWriter
from scapy.layers.l2 import Ether

# ==========================================
# CONFIGURATION - CHANGE THESE AS NEEDED
# ==========================================
SOURCE_ROOT = r"D:\PacketClassificationProject\Data\ITC\Nonbinary\Subsampled"
DESTINATION_ROOT = r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\Normal"
TARGET_PACKETS = 50000

TELEGRAM_NAMES = ["telegram.pcap", "telegram_express.pcap", "telegram_proton.pcap"]


def write_packets_safely(packets, out_file):
    """Writes packets while preserving framing and fixing Scapy Raw layer issues."""
    with PcapWriter(str(out_file), append=False, sync=True) as writer:
        for pkt in packets:
            try:
                if type(pkt).__name__ == "Raw":
                    eth_pkt = Ether(bytes(pkt))
                    eth_pkt.time = pkt.time
                    writer.write(eth_pkt)
                else:
                    writer.write(pkt)
            except KeyError:
                eth_pkt = Ether(bytes(pkt))
                eth_pkt.time = getattr(pkt, 'time', 0)
                writer.write(eth_pkt)
            except Exception:
                pass


def process_telegram(ds_num, tg_files, out_dir):
    """Handles Telegram files, including the Dataset 2 merging requirement."""
    print(f"[Dataset {ds_num}] Processing Telegram class...")
    tg_out_dir = out_dir / "telegram"
    tg_out_dir.mkdir(parents=True, exist_ok=True)
    out_file = tg_out_dir / "Telegram.pcap"

    if not tg_files:
        print(f"[Dataset {ds_num}] WARNING: No Telegram files found.")
        return

    # If it's a single file and likely already 50k, just copy it to save time
    if len(tg_files) == 1:
        shutil.copy2(tg_files[0], out_file)
        print(f"[Dataset {ds_num}] Copied {tg_files[0].name} directly.")
        return

    # If multiple files (e.g., Dataset 2), pool and subsample
    print(f"[Dataset {ds_num}] Multiple Telegram files found. Merging and subsampling...")
    pool = []
    for f in tg_files:
        try:
            with PcapReader(str(f)) as pr:
                for pkt in pr:
                    pool.append(pkt)
        except Exception:
            pass

    random.shuffle(pool)
    final_pool = pool[:TARGET_PACKETS]

    write_packets_safely(final_pool, out_file)
    print(f"[Dataset {ds_num}] Extracted {len(final_pool)} packets for Telegram class.")


def process_non_telegram(ds_num, non_tg_files, out_dir):
    """Uniformly subsamples from ALL non-telegram packets combined."""
    print(f"[Dataset {ds_num}] Processing Non-Telegram class (Global Random Sampling)...")
    ntg_out_dir = out_dir / "non_telegram"
    ntg_out_dir.mkdir(parents=True, exist_ok=True)
    out_file = ntg_out_dir / "Non_Telegram.pcap"

    if not non_tg_files:
        print(f"[Dataset {ds_num}] WARNING: No Non-Telegram files found.")
        return

    # Step 1: Count total available packets across all non-telegram files
    file_counts = []
    total_packets = 0
    for f in non_tg_files:
        count = 0
        try:
            with PcapReader(str(f)) as pr:
                for _ in pr: count += 1
        except Exception:
            pass
        if count > 0:
            file_counts.append((f, count))
            total_packets += count

    print(f"[Dataset {ds_num}] Total Non-Telegram packets available: {total_packets}")
    if total_packets == 0:
        return

    # Step 2: Determine global indices to select
    extract_count = min(TARGET_PACKETS, total_packets)
    global_indices = set(random.sample(range(total_packets), extract_count))

    # Step 3: Extract the selected global indices
    final_pool = []
    current_global_idx = 0

    for f, count in file_counts:
        # Determine which global indices fall into this specific file
        file_start_idx = current_global_idx
        file_end_idx = current_global_idx + count - 1

        # Filter global indices that belong to this file and adjust to local file index
        local_indices_needed = {g_idx - file_start_idx for g_idx in global_indices if
                                file_start_idx <= g_idx <= file_end_idx}

        if local_indices_needed:
            max_local = max(local_indices_needed)
            local_idx = 0
            try:
                with PcapReader(str(f)) as pr:
                    for pkt in pr:
                        if local_idx in local_indices_needed:
                            final_pool.append(pkt)
                        local_idx += 1
                        if local_idx > max_local:
                            break
            except Exception:
                pass

        current_global_idx += count

    # Step 4: Shuffle the final combined non-telegram pool and write
    random.shuffle(final_pool)
    write_packets_safely(final_pool, out_file)
    print(f"[Dataset {ds_num}] Extracted and shuffled {len(final_pool)} Non-Telegram packets.")


def process_dataset(ds_num, src_root, dst_root):
    ds_src = src_root / str(ds_num)
    ds_dst = dst_root / str(ds_num)

    if not ds_src.is_dir():
        return

    print(f"\n=========================================")
    print(f"               DATASET {ds_num}              ")
    print(f"=========================================")

    all_files = [f for f in ds_src.iterdir() if f.is_file() and f.suffix.lower() in ['.pcap', '.pcapng']]

    tg_files = []
    non_tg_files = []

    for f in all_files:
        if f.name.lower() in TELEGRAM_NAMES:
            tg_files.append(f)
        else:
            non_tg_files.append(f)

    process_telegram(ds_num, tg_files, ds_dst)
    process_non_telegram(ds_num, non_tg_files, ds_dst)


def run():
    src_root = Path(SOURCE_ROOT)
    dst_root = Path(DESTINATION_ROOT)

    if not src_root.exists():
        print(f"Error: Source directory {src_root} does not exist.")
        return

    # Process Datasets 1, 2, and 3
    for ds_num in [1, 2, 3]:
        process_dataset(ds_num, src_root, dst_root)

    print("\nBinary dataset creation completed successfully.")


if __name__ == "__main__":
    run()
