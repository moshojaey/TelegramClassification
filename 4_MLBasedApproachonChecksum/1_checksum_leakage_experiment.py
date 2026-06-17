"""
CHECKSUM LEAKAGE ISOLATION EXPERIMENT
======================================
Trains a classifier using ONLY the IP header checksum (bytes 10-11)
extracted from preprocessed .npy files, then tests on Dataset 2.

If a simple classifier using just these 2 bytes scores well above 50%,
the checksum is leaking discriminative signal into the CNN.

Usage:
    Set BASE_DIR, TRAIN_DATASET, TEST_DATASET below and run.
"""

import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from datetime import datetime

# -----------------------------------------------
# CONFIG — match your existing experiment setup
# -----------------------------------------------
BASE_DIR      = r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\LotfollahiPreprocess"
TRAIN_DATASET = "1"
TEST_DATASET  = "2"
REPORT_DIR    = r"D:\PacketClassificationProject\Reports\ChecksumLeakage"

# Byte indices to extract.  Edit FEATURE_SETS to test different theories.
# All indices are relative to the start of your preprocessed array (typically IP header byte 0).
FEATURE_SETS = {
    "checksum_only":       [10, 11],           # IP checksum — our main suspect
    "checksum_plus_ttl":   [8, 10, 11],        # TTL + checksum
    "full_ip_header":      list(range(0, 20)), # All 20 bytes of IP header
    "byte_10_only":        [10],               # High byte alone
    "byte_11_only":        [11],               # Low byte alone  (the cliff byte)
    "bytes_8_to_11":       [8, 9, 10, 11],     # TTL, Protocol, Checksum
    "total_length":        [2, 3],             # IP Total Length field
}

os.makedirs(REPORT_DIR, exist_ok=True)


# -----------------------------------------------
# DATA LOADING
# -----------------------------------------------
def load_dataset(folder_path):
    """Load and balance Telegram / Non-Telegram .npy arrays."""
    files = {
        "Non_Telegram": os.path.join(folder_path, "Non_Telegram_processed.npy"),
        "Telegram":     os.path.join(folder_path, "Telegram_processed.npy"),
    }
    label_map = {"Non_Telegram": 0, "Telegram": 1}

    data_dict = {}
    min_samples = float("inf")
    for label, path in files.items():
        arr = np.load(path)
        data_dict[label] = arr
        min_samples = min(min_samples, arr.shape[0])
        print(f"  Loaded {label}: {arr.shape[0]} samples  (array width: {arr.shape[1]} bytes)")

    X_list, y_list = [], []
    for label, arr in data_dict.items():
        idx = np.random.choice(arr.shape[0], int(min_samples), replace=False)
        X_list.append(arr[idx])
        y_list.extend([label_map[label]] * int(min_samples))

    return np.vstack(X_list), np.array(y_list)


# -----------------------------------------------
# CLASSIFIERS TO TEST
# -----------------------------------------------
def get_classifiers():
    return {
        "Logistic Regression":   LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":         RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting":     GradientBoostingClassifier(n_estimators=200, random_state=42),
    }


# -----------------------------------------------
# MAIN EXPERIMENT
# -----------------------------------------------
def run():
    print("=" * 60)
    print("  CHECKSUM LEAKAGE ISOLATION EXPERIMENT")
    print(f"  Train: Dataset {TRAIN_DATASET}   Test: Dataset {TEST_DATASET}")
    print(f"  Run date: {datetime.now()}")
    print("=" * 60)

    train_path = os.path.join(BASE_DIR, TRAIN_DATASET)
    test_path  = os.path.join(BASE_DIR, TEST_DATASET)

    print("\n[Loading train dataset...]")
    X_train_full, y_train = load_dataset(train_path)

    print("\n[Loading test dataset...]")
    X_test_full, y_test = load_dataset(test_path)

    n_bytes = X_train_full.shape[1]
    print(f"\nArray width: {n_bytes} bytes per packet")

    # Validate all feature indices are within range
    all_indices = sorted(set(i for indices in FEATURE_SETS.values() for i in indices))
    if max(all_indices) >= n_bytes:
        print(f"\nWARNING: Some feature indices exceed array width ({n_bytes}).")
        print("Skipping out-of-range feature sets.\n")

    results_summary = []

    for feature_name, byte_indices in FEATURE_SETS.items():
        if max(byte_indices) >= n_bytes:
            print(f"\n[SKIP] {feature_name} — index {max(byte_indices)} out of range")
            continue

        print(f"\n{'─'*60}")
        print(f"  Feature set: {feature_name}  (bytes {byte_indices})")
        print(f"{'─'*60}")

        X_tr = X_train_full[:, byte_indices].astype(np.float32)
        X_te = X_test_full[:,  byte_indices].astype(np.float32)

        # Scale for Logistic Regression
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_te_scaled = scaler.transform(X_te)

        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append(f"  Feature set : {feature_name}")
        report_lines.append(f"  Byte indices: {byte_indices}")
        report_lines.append(f"  Train samples: {len(y_train)}   Test samples: {len(y_test)}")
        report_lines.append(f"  Run date: {datetime.now()}")
        report_lines.append("=" * 60)

        for clf_name, clf in get_classifiers().items():
            print(f"  Training {clf_name}...", end="", flush=True)

            # Logistic Regression benefits from scaling; trees don't need it
            if "Logistic" in clf_name:
                clf.fit(X_tr_scaled, y_train)
                y_pred = clf.predict(X_te_scaled)
            else:
                clf.fit(X_tr, y_train)
                y_pred = clf.predict(X_te)

            acc = accuracy_score(y_test, y_pred)
            print(f"  →  Accuracy: {acc*100:.2f}%")

            report_lines.append(f"\n--- {clf_name} ---")
            report_lines.append(f"Test Accuracy: {acc*100:.2f}%\n")
            report_lines.append(classification_report(
                y_test, y_pred,
                target_names=["Non_Telegram", "Telegram"]
            ))
            cm = confusion_matrix(y_test, y_pred)
            report_lines.append(f"Confusion Matrix:\n{cm}")

            results_summary.append({
                "feature_set": feature_name,
                "bytes":       str(byte_indices),
                "classifier":  clf_name,
                "accuracy":    acc,
            })

        # Write per-feature-set report
        report_path = os.path.join(REPORT_DIR, f"leakage_{feature_name}.txt")
        with open(report_path, "w") as f:
            f.write("\n".join(report_lines))
        print(f"  Saved: {report_path}")

    # -----------------------------------------------
    # SUMMARY TABLE
    # -----------------------------------------------
    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    print(f"{'Feature set':<30} {'Classifier':<25} {'Accuracy':>10}")
    print("-" * 68)
    for r in sorted(results_summary, key=lambda x: -x["accuracy"]):
        print(f"{r['feature_set']:<30} {r['classifier']:<25} {r['accuracy']*100:>9.2f}%")

    # Write summary to file
    summary_path = os.path.join(REPORT_DIR, "leakage_SUMMARY.txt")
    with open(summary_path, "w") as f:
        f.write("CHECKSUM LEAKAGE EXPERIMENT — SUMMARY\n")
        f.write(f"Train: Dataset {TRAIN_DATASET}  |  Test: Dataset {TEST_DATASET}\n")
        f.write(f"Run: {datetime.now()}\n\n")
        f.write(f"{'Feature set':<30} {'Classifier':<25} {'Accuracy':>10}\n")
        f.write("-" * 68 + "\n")
        for r in sorted(results_summary, key=lambda x: -x["accuracy"]):
            f.write(f"{r['feature_set']:<30} {r['classifier']:<25} {r['accuracy']*100:>9.2f}%\n")

    print(f"\nSummary saved: {summary_path}")
    print("\nINTERPRETATION GUIDE:")
    print("  > 70% on checksum_only  → strong leakage, checksum encodes Telegram signal")
    print("  55-70% on checksum_only → moderate leakage, worth zeroing out")
    print("  ~50% on checksum_only   → no leakage, cliff has a different cause")
    print("  Compare checksum_only vs total_length to isolate which field leaks more")


if __name__ == "__main__":
    run()
