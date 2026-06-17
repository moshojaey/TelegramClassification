import os
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, BatchNormalization, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# -----------------------------
# CONFIG
# -----------------------------
TARGET_LENGTH = 1500  # Feature length without the label column
BASE_DIR = r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\LotfollahiPreprocessUDPTCP"
DATASET_FOLDERS = ["1", "2", "3"]

REPORT_DIR = r"D:\PacketClassificationProject\Reports\CNN_CrossDataset_TCPUDP"
os.makedirs(REPORT_DIR, exist_ok=True)


# -----------------------------
# DATA LOADING + BALANCING
# (Handles the extra protocol label column at index 1500)
# -----------------------------
def load_binary_dataset(folder_path):
    """
    Loads Telegram and Non-Telegram .npy files.
    Each row is 1501 floats: [0:1500] = packet bytes, [1500] = protocol label (1=TCP, 0=UDP).
    Returns:
        X      : (N, 1500, 1)  - balanced, protocol-label stripped
        y      : (N, 2)        - one-hot class labels
        proto  : (N,)          - protocol labels (1=TCP, 0=UDP), aligned with X/y rows
    """
    files = {
        "Non_Telegram": os.path.join(folder_path, "Non_Telegram_processed.npy"),
        "Telegram":     os.path.join(folder_path, "Telegram_processed.npy")
    }

    data_dict = {}
    min_samples = float("inf")

    for label, file_path in files.items():
        data = np.load(file_path)           # (N, 1501)
        data_dict[label] = data
        if data.shape[0] < min_samples:
            min_samples = data.shape[0]

    X_list, y_list, proto_list = [], [], []
    label_map = {"Non_Telegram": 0, "Telegram": 1}

    for label, data in data_dict.items():
        idx = np.random.choice(data.shape[0], min_samples, replace=False)
        subsampled = data[idx]                          # (min_samples, 1501)

        features = subsampled[:, :TARGET_LENGTH]        # (min_samples, 1500)
        features = np.expand_dims(features, axis=-1)    # (min_samples, 1500, 1)
        proto    = subsampled[:, TARGET_LENGTH]         # (min_samples,) — TCP/UDP label

        X_list.append(features)
        y_list.extend([label_map[label]] * min_samples)
        proto_list.append(proto)

    X     = np.vstack(X_list)
    y     = to_categorical(np.array(y_list), num_classes=2)
    proto = np.concatenate(proto_list)

    return X, y, proto


def split_by_protocol(X, y, proto):
    """Splits arrays into TCP-only and UDP-only subsets."""
    tcp_mask = (proto == 1)
    udp_mask = (proto == 0)
    return (X[tcp_mask], y[tcp_mask]), (X[udp_mask], y[udp_mask])


# -----------------------------
# CNN MODEL ARCHITECTURE
# (Identical to original)
# -----------------------------
def build_deep_packet_cnn(input_shape, num_classes):
    model = Sequential()
    model.add(Input(shape=input_shape))

    model.add(Conv1D(filters=200, kernel_size=4, strides=3, activation='relu'))
    model.add(BatchNormalization())

    model.add(Conv1D(filters=200, kernel_size=5, strides=1, activation='relu'))
    model.add(BatchNormalization())

    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())

    model.add(Dense(256, activation='relu'))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(64, activation='relu'))

    model.add(Dense(num_classes, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    return model


# -----------------------------
# HELPER: Write protocol-split evaluation block to report file
# -----------------------------
def write_protocol_eval(f, model, X, y, proto, dataset_id, split_label):
    """
    Evaluates model on full set, then separately on TCP and UDP packets.
    split_label: e.g. "VALIDATION" or "TEST ON DATASET 2"
    """
    f.write(f"\n{'=' * 60}\n")
    f.write(f"  {split_label} — DATASET {dataset_id}\n")
    f.write(f"{'=' * 60}\n")

    # --- Full (combined) ---
    loss, acc = model.evaluate(X, y, verbose=0)
    y_pred = np.argmax(model.predict(X, verbose=0), axis=1)
    y_true = np.argmax(y, axis=1)

    f.write(f"\n[ALL PACKETS]  Total: {X.shape[0]}\n")
    f.write(f"  Accuracy: {acc * 100:.2f}%\n")
    f.write("\n  Classification Report:\n")
    f.write(classification_report(y_true, y_pred, target_names=["Non_Telegram", "Telegram"]))
    f.write("\n  Confusion Matrix:\n")
    f.write(str(confusion_matrix(y_true, y_pred)))
    f.write("\n")

    # --- Per-protocol ---
    for proto_name, proto_val in [("TCP", 1), ("UDP", 0)]:
        mask = (proto == proto_val)
        X_p = X[mask]
        y_p = y[mask]

        f.write(f"\n  [{proto_name} PACKETS ONLY]  Count: {X_p.shape[0]}\n")

        if X_p.shape[0] == 0:
            f.write(f"  No {proto_name} packets found in this split.\n")
            continue

        _, acc_p = model.evaluate(X_p, y_p, verbose=0)
        y_pred_p = np.argmax(model.predict(X_p, verbose=0), axis=1)
        y_true_p = np.argmax(y_p, axis=1)

        f.write(f"  Accuracy: {acc_p * 100:.2f}%\n")
        f.write(f"\n  Classification Report:\n")
        f.write(classification_report(y_true_p, y_pred_p, target_names=["Non_Telegram", "Telegram"]))
        f.write(f"\n  Confusion Matrix:\n")
        f.write(str(confusion_matrix(y_true_p, y_pred_p)))
        f.write("\n")


# -----------------------------
# TRAIN + CROSS-DATASET TESTING
# -----------------------------
def run_cross_dataset_experiment(train_id):
    train_path = os.path.join(BASE_DIR, train_id)

    # --- Load training dataset (with protocol labels) ---
    X_full, y_full, proto_full = load_binary_dataset(train_path)

    # --- Train/Validation split (indices preserved so proto aligns) ---
    indices = np.arange(X_full.shape[0])
    train_idx, val_idx = train_test_split(indices, test_size=0.20, random_state=42)

    X_train, y_train, proto_train = X_full[train_idx], y_full[train_idx], proto_full[train_idx]
    X_val,   y_val,   proto_val   = X_full[val_idx],   y_full[val_idx],   proto_full[val_idx]

    # --- TCP/UDP counts for header info ---
    def proto_counts(proto_arr):
        return int(np.sum(proto_arr == 1)), int(np.sum(proto_arr == 0))

    train_tcp, train_udp = proto_counts(proto_train)
    val_tcp,   val_udp   = proto_counts(proto_val)

    # --- Build & train model ---
    model = build_deep_packet_cnn(input_shape=(TARGET_LENGTH, 1), num_classes=2)

    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=300,
        batch_size=128,
        callbacks=[early_stop],
        verbose=1
    )

    # --- Write report ---
    report_path = os.path.join(REPORT_DIR, f"CNN_TrainOn_{train_id}.txt")
    with open(report_path, "w") as f:
        f.write("============================================================\n")
        f.write(" CNN CROSS-DATASET GENERALIZATION REPORT (TCP/UDP BREAKDOWN)\n")
        f.write(f" Training Dataset: {train_id}\n")
        f.write(f" Run Date: {datetime.now()}\n")
        f.write("============================================================\n\n")

        f.write(f"Training Samples:   {X_train.shape[0]}  (TCP: {train_tcp} | UDP: {train_udp})\n")
        f.write(f"Validation Samples: {X_val.shape[0]}  (TCP: {val_tcp}   | UDP: {val_udp})\n\n")

        # --- Validation evaluation (TCP + UDP breakdown) ---
        write_protocol_eval(f, model, X_val, y_val, proto_val,
                            dataset_id=train_id, split_label="VALIDATION")

        # --- Cross-dataset test evaluation ---
        for test_id in DATASET_FOLDERS:
            if test_id == train_id:
                continue

            test_path = os.path.join(BASE_DIR, test_id)
            X_test, y_test, proto_test = load_binary_dataset(test_path)

            test_tcp, test_udp = proto_counts(proto_test)
            f.write(f"\n  Test Set Size: {X_test.shape[0]}  (TCP: {test_tcp} | UDP: {test_udp})\n")

            write_protocol_eval(f, model, X_test, y_test, proto_test,
                                dataset_id=test_id,
                                split_label=f"TEST ON DATASET {test_id}")

    print(f"\n*** FULL REPORT SAVED: {report_path} ***")


# -----------------------------
# MAIN LOOP
# -----------------------------
if __name__ == "__main__":
    for train_id in DATASET_FOLDERS:
        run_cross_dataset_experiment(train_id)