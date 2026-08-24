import os
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv1D, BatchNormalization, Activation, 
    MaxPooling1D, Add, GlobalAveragePooling1D, Flatten, Dense
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# -----------------------------
# CONFIG & HYPERPARAMETERS
# -----------------------------
TARGET_LENGTH = 1500  # Feature length without the label column
BASE_DIR = r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\LotfollahiPreprocessUDPTCP"
DATASET_FOLDERS = ["1", "2", "3"]

REPORT_DIR = r"D:\PacketClassificationProject\Reports\ResNet1D_CrossDataset_TCPUDP"
os.makedirs(REPORT_DIR, exist_ok=True)

# 1D ResNet Architecture Hyperparameters (Optimized defaults for packet payload/header streams)
RESNET_CONFIG = {
    "filters": [64, 128, 256],      # Number of filters for each residual block stage
    "kernel_sizes": [7, 5, 3],      # Kernel sizes for the convolutional layers in each stage
    "dense_units": 128,             # Units in the intermediate dense classification head
    "dropout_rate": 0.3,            # Dropout for regularization to improve cross-dataset generalization
    "learning_rate": 0.001          # Optimizer learning rate
}


# -----------------------------
# DATA LOADING + BALANCING
# -----------------------------
def load_binary_dataset(folder_path):
    """
    Loads Telegram and Non-Telegram .npy files.
    Each row is 1501 floats: [0:1500] = packet bytes, [1500] = protocol label (1=TCP, 0=UDP).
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
# 1D RESNET MODEL ARCHITECTURE
# -----------------------------
def residual_block_1d(x, filters, kernel_size):
    """Standard 1D Residual Block with identity shortcut matching."""
    shortcut = x

    # First Conv branch
    fx = Conv1D(filters=filters, kernel_size=kernel_size, padding='same')(x)
    fx = BatchNormalization()(fx)
    fx = Activation('relu')(fx)

    # Second Conv branch
    fx = Conv1D(filters=filters, kernel_size=kernel_size, padding='same')(fx)
    fx = BatchNormalization()(fx)

    # Match dimensions if filter sizes changed between input and output shortcut
    if shortcut.shape[-1] != filters:
        shortcut = Conv1D(filters=filters, kernel_size=1, padding='same')(shortcut)
        shortcut = BatchNormalization()(shortcut)

    # Add shortcut to output
    out = Add()([fx, shortcut])
    out = Activation('relu')(out)
    return out


def build_resnet_1d(input_shape, num_classes, config):
    """Constructs a customizable 1D Residual Network tailored for raw packet sequences."""
    inputs = Input(shape=input_shape)

    # Initial Stem Convolution to capture broad local patterns
    x = Conv1D(filters=32, kernel_size=11, strides=2, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling1D(pool_size=3, strides=2, padding='same')(x)

    # Stacked Residual Blocks based on configuration parameters
    for filters, kernel_size in zip(config["filters"], config["kernel_sizes"]):
        x = residual_block_1d(x, filters=filters, kernel_size=kernel_size)
        x = MaxPooling1D(pool_size=2, strides=2, padding='same')(x)

    # Global pooling or Flattening head
    x = GlobalAveragePooling1D()(x)
    
    # Fully Connected Dense Classifier Head with Regularization
    x = Dense(config["dense_units"], activation='relu')(x)
    if config["dropout_rate"] > 0:
        x = tf.keras.layers.Dropout(config["dropout_rate"])(x)

    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inputs, outputs=outputs, name="Packet_1D_ResNet")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config["learning_rate"]),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# -----------------------------
# HELPER: Write protocol-split evaluation block to report file
# -----------------------------
def write_protocol_eval(f, model, X, y, proto, dataset_id, split_label):
    """
    Evaluates model on full set, then separately on TCP and UDP packets.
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

    # --- Train/Validation split ---
    indices = np.arange(X_full.shape[0])
    train_idx, val_idx = train_test_split(indices, test_size=0.20, random_state=42)

    X_train, y_train, proto_train = X_full[train_idx], y_full[train_idx], proto_full[train_idx]
    X_val,   y_val,   proto_val   = X_full[val_idx],   y_full[val_idx],   proto_full[val_idx]

    # --- TCP/UDP counts ---
    def proto_counts(proto_arr):
        return int(np.sum(proto_arr == 1)), int(np.sum(proto_arr == 0))

    train_tcp, train_udp = proto_counts(proto_train)
    val_tcp,   val_udp   = proto_counts(proto_val)

    # --- Build & train 1D ResNet model ---
    model = build_resnet_1d(
        input_shape=(TARGET_LENGTH, 1), 
        num_classes=2, 
        config=RESNET_CONFIG
    )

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
    report_path = os.path.join(REPORT_DIR, f"ResNet1D_TrainOn_{train_id}.txt")
    with open(report_path, "w") as f:
        f.write("============================================================\n")
        f.write(" 1D RESNET CROSS-DATASET GENERALIZATION REPORT (TCP/UDP)\n")
        f.write(f" Training Dataset: {train_id}\n")
        f.write(f" Run Date: {datetime.now()}\n")
        f.write("------------------------------------------------------------\n")
        f.write(f" Hyperparameters: {RESNET_CONFIG}\n")
        f.write("============================================================\n\n")

        f.write(f"Training Samples:   {X_train.shape[0]}  (TCP: {train_tcp} | UDP: {train_udp})\n")
        f.write(f"Validation Samples: {X_val.shape[0]}  (TCP: {val_tcp}   | UDP: {val_udp})\n\n")

        # --- Validation evaluation ---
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

    print(f"\n*** FULL RESNET REPORT SAVED: {report_path} ***")


# -----------------------------
# MAIN LOOP
# -----------------------------
if __name__ == "__main__":
    for train_id in DATASET_FOLDERS:
        run_cross_dataset_experiment(train_id)