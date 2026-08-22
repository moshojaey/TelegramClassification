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
TARGET_LENGTH = 20  # First 20 bytes (IPv4 Header)
TRAIN_DATASET_IDS = ["1", "2"]
TEST_DATASET_ID = "3"

BASE_DIR = r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\LotfollahiPreprocess"
REPORT_DIR = r"D:\PacketClassificationProject\Reports\CNN_CrossDataset_Final"
os.makedirs(REPORT_DIR, exist_ok=True)

# Permanently drop/sanitize biased/spurious header fields:
# Byte 8: TTL (Topology artifact)
# Bytes 10-11: Header Checksum (Mathematical checksum artifact)
DROPPED_BYTES = [8, 10, 11]


# -----------------------------
# DATA LOADING + BALANCING + SANITIZATION
# -----------------------------
def load_and_sanitize_dataset_20bytes(folder_path):
    """
    Loads Telegram and Non_Telegram .npy files, balances them, keeps the first 20 bytes,
    and permanently zeroes out biased/spurious header fields (TTL, Checksum).
    """
    files = {
        "Non_Telegram": os.path.join(folder_path, "Non_Telegram_processed.npy"),
        "Telegram": os.path.join(folder_path, "Telegram_processed.npy")
    }

    data_dict = {}
    min_samples = float("inf")

    for label, file_path in files.items():
        data = np.load(file_path)
        # Slice to first 20 bytes
        data = data[:, :TARGET_LENGTH]
        
        # PERMANENTLY MASK biased/spurious features (TTL & Checksum)
        for b_idx in DROPPED_BYTES:
            data[:, b_idx] = 0.0

        data = np.expand_dims(data, axis=-1)  # (samples, 20, 1)
        data_dict[label] = data

        if data.shape[0] < min_samples:
            min_samples = data.shape[0]

    # Subsample both classes to equal size for this specific folder
    X_list, y_list = [], []
    label_map = {"Non_Telegram": 0, "Telegram": 1}

    for label, data in data_dict.items():
        idx = np.random.choice(data.shape[0], min_samples, replace=False)
        subsampled = data[idx]
        X_list.append(subsampled)
        y_list.extend([label_map[label]] * min_samples)

    X = np.vstack(X_list)
    y = np.array(y_list)

    return X, y


# -----------------------------
# CNN MODEL ARCHITECTURE
# -----------------------------
def build_deep_packet_cnn(input_shape, num_classes):
    model = Sequential()
    model.add(Input(shape=input_shape))

    model.add(Conv1D(filters=32, kernel_size=3, strides=1, activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling1D(pool_size=2))

    model.add(Conv1D(filters=64, kernel_size=3, strides=1, activation='relu'))
    model.add(BatchNormalization())
    model.add(Flatten())

    model.add(Dense(64, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    return model


# -----------------------------
# MAIN EXPERIMENT EXECUTION
# -----------------------------
def run_multi_train_experiment():
    train_tag = "_".join(TRAIN_DATASET_IDS)
    report_path = os.path.join(
        REPORT_DIR, 
        f"CNN_SanitizedMasking_TrainOn_{train_tag}_TestOn_{TEST_DATASET_ID}.txt"
    )
    
    print(f"[*] Loading and combining training datasets: {TRAIN_DATASET_IDS}...")
    X_train_list, y_train_list = [], []
    
    for ds_id in TRAIN_DATASET_IDS:
        ds_path = os.path.join(BASE_DIR, ds_id)
        X_ds, y_ds = load_and_sanitize_dataset_20bytes(ds_path)
        X_train_list.append(X_ds)
        y_train_list.append(y_ds)

    # Combine datasets 1 and 2
    X_combined = np.vstack(X_train_list)
    y_combined = np.concatenate(y_train_list)

    # Convert to categorical
    y_combined_cat = to_categorical(y_combined, num_classes=2)

    # Train/Validation split on the combined pool
    X_train, X_val, y_train, y_val = train_test_split(
        X_combined, y_combined_cat, test_size=0.20, random_state=42, shuffle=True
    )

    print(f"[*] Training multi-source sanitized model (Train shape: {X_train.shape})...")
    model = build_deep_packet_cnn(input_shape=(TARGET_LENGTH, 1), num_classes=2)

    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=128,
        callbacks=[early_stop],
        verbose=1
    )

    print(f"[*] Loading and sanitizing Independent Test Dataset {TEST_DATASET_ID}...")
    test_path = os.path.join(BASE_DIR, TEST_DATASET_ID)
    X_test_raw, y_test_raw = load_and_sanitize_dataset_20bytes(test_path)
    y_test = to_categorical(y_test_raw, num_classes=2)
    y_true = y_test_raw

    # Baseline evaluation on Sanitized Dataset 3
    baseline_loss, baseline_acc = model.evaluate(X_test_raw, y_test, verbose=0)
    baseline_preds = np.argmax(model.predict(X_test_raw), axis=1)

    print(f"\n[+] Sanitized Test Accuracy (Train [{train_tag}] -> Test {TEST_DATASET_ID}): {baseline_acc * 100:.2f}%")

    # Open Report Writer
    with open(report_path, "w") as f:
        f.write("============================================================\n")
        f.write(" CNN MULTI-SOURCE TRAINING FEATURE EXPERIMENT (TTL & Checksum Dropped)\n")
        f.write(f" Training Datasets: {TRAIN_DATASET_IDS}\n")
        f.write(f" Testing Dataset:   {TEST_DATASET_ID}\n")
        f.write(f" Permanently Dropped Bytes: {DROPPED_BYTES} (TTL, Checksum)\n")
        f.write(f" Run Date: {datetime.now()}\n")
        f.write("============================================================\n\n")

        f.write(f"Sanitized Baseline External Test Accuracy on Dataset {TEST_DATASET_ID}: {baseline_acc * 100:.2f}%\n")
        f.write(f"Sanitized Baseline Loss: {baseline_loss:.4f}\n\n")
        
        f.write(f"--- Classification Report (Train [{train_tag}] -> Test {TEST_DATASET_ID}) ---\n")
        f.write(classification_report(y_true, baseline_preds, target_names=["Non_Telegram", "Telegram"]))
        f.write("\n" + "="*60 + "\n\n")
        f.write("REMAINING ACTIVE BYTE MASKING ANALYSIS ON DATASET 3:\n\n")

        byte_field_annotations = {
            0: "Ver / IHL / ToS", 1: "ToS / DiffServ", 2: "Total Length (High Byte)", 3: "Total Length (Low Byte)",
            4: "Identification (OS Stack)", 5: "Identification (OS Stack)", 6: "Flags / Fragment Offset", 7: "Fragment Offset",
            8: "Time to Live (TTL) [PRE-DROPPED]", 9: "Protocol", 10: "Header Checksum [PRE-DROPPED]", 11: "Header Checksum [PRE-DROPPED]",
            12: "Source IP (Preprocessed to 0)", 13: "Source IP (Preprocessed to 0)", 
            14: "Source IP (Preprocessed to 0)", 15: "Source IP (Preprocessed to 0)",
            16: "Dest IP (Preprocessed to 0)", 17: "Dest IP (Preprocessed to 0)", 
            18: "Dest IP (Preprocessed to 0)", 19: "Dest IP (Preprocessed to 0)"
        }

        for byte_idx in range(TARGET_LENGTH):
            if byte_idx in DROPPED_BYTES:
                f.write(f"Byte {str(byte_idx).zfill(2)} [{byte_field_annotations.get(byte_idx)}] -> Permanently Dropped/Ignored\n")
                continue

            # Create a copy of test data and mask target byte to 0
            X_test_masked = X_test_raw.copy()
            X_test_masked[:, byte_idx, 0] = 0.0  

            _, masked_acc = model.evaluate(X_test_masked, y_test, verbose=0)
            acc_drop = (baseline_acc - masked_acc) * 100

            description = byte_field_annotations.get(byte_idx, "Unknown Field")
            log_str = (f"Byte {str(byte_idx).zfill(2)} [{description}] "
                       f"-> Masked Accuracy: {masked_acc * 100:.2f}% | "
                       f"Drop from Baseline: {acc_drop:+.2f}%\n")
            
            print(log_str.strip())
            f.write(log_str)

        f.write("\n============================================================\n")
        f.write(" EXPERIMENT COMPLETE\n")
        f.write("============================================================\n")

    print(f"\n*** MULTI-SOURCE REPORT SAVED: {report_path} ***")


if __name__ == "__main__":
    run_multi_train_experiment()