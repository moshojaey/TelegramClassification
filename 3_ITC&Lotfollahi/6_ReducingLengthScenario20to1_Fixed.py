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
TARGET_LENGTH = 1500
TRAIN_DATASET = "1"
TEST_DATASET = "2"

BASE_DIR = r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\LotfollahiPreprocess"
REPORT_DIR = r"D:\PacketClassificationProject\Reports\CNN_LengthReduction"
os.makedirs(REPORT_DIR, exist_ok=True)

BYTE_RANGE = list(range(20, 0, -1))   # 20 -> 1


# -----------------------------
# DATA LOADING + BALANCING
# -----------------------------
def load_binary_dataset(folder_path):
    files = {
        "Non_Telegram": os.path.join(folder_path, "Non_Telegram_processed.npy"),
        "Telegram": os.path.join(folder_path, "Telegram_processed.npy")
    }

    data_dict = {}
    min_samples = float("inf")

    for label, file_path in files.items():
        data = np.load(file_path)
        data = np.expand_dims(data, axis=-1)
        data_dict[label] = data
        min_samples = min(min_samples, data.shape[0])

    X_list, y_list = [], []
    label_map = {"Non_Telegram": 0, "Telegram": 1}

    for label, data in data_dict.items():
        idx = np.random.choice(data.shape[0], min_samples, replace=False)
        X_list.append(data[idx])
        y_list.extend([label_map[label]] * min_samples)

    X = np.vstack(X_list)
    y = to_categorical(np.array(y_list), num_classes=2)

    return X, y


# -----------------------------
# CNN MODEL
# -----------------------------
def compute_conv_output(length, kernel_size, stride):
    """Output length after a Conv1D with no padding (valid)."""
    return max(0, (length - kernel_size) // stride + 1)


def build_cnn(input_length):
    """
    Adaptive CNN that scales its convolutional blocks to the input length.

    For each Conv1D we need: output_length = (input - kernel) // stride + 1 >= 1
    i.e. input >= kernel_size.  We shrink kernel/stride to fit rather than
    letting Keras silently zero-pad or collapse dimensions.

    Architecture tiers (by input_length):
      >= 13  : Conv1(k=4,s=3) -> Conv2(k=5,s=1) -> Pool(2)   [original design]
      7-12   : Conv1(k=4,s=3) -> Conv2(k=3,s=1) -> no pool
      4-6    : Conv1(k=3,s=2) -> no second conv  -> no pool
      1-3    : no conv at all  -> Dense only
    """
    model = Sequential()
    model.add(Input(shape=(input_length, 1)))

    current_length = input_length

    if current_length >= 16:
        # --- Full original architecture ---
        model.add(Conv1D(filters=200, kernel_size=4, strides=3, activation='relu'))
        model.add(BatchNormalization())
        current_length = compute_conv_output(current_length, 4, 3)

        model.add(Conv1D(filters=200, kernel_size=5, strides=1, activation='relu'))
        model.add(BatchNormalization())
        current_length = compute_conv_output(current_length, 5, 1)

        if current_length >= 2:
            model.add(MaxPooling1D(pool_size=2))

    elif current_length >= 7:
        # --- Reduced: shrink second kernel from 5->3 to fit ---
        model.add(Conv1D(filters=200, kernel_size=4, strides=3, activation='relu'))
        model.add(BatchNormalization())
        current_length = compute_conv_output(current_length, 4, 3)

        # current_length is now 1 or 2; kernel=3 won't fit -> use kernel=min(3, current)
        k2 = min(3, current_length)
        if k2 >= 2:
            model.add(Conv1D(filters=200, kernel_size=k2, strides=1, activation='relu'))
            model.add(BatchNormalization())
            current_length = compute_conv_output(current_length, k2, 1)

    elif current_length >= 4:
        # --- Minimal: one small conv only ---
        k1 = min(3, current_length)
        model.add(Conv1D(filters=128, kernel_size=k1, strides=2, activation='relu'))
        model.add(BatchNormalization())
        current_length = compute_conv_output(current_length, k1, 2)

    # else: 1-3 bytes -> skip conv entirely, go straight to Dense

    model.add(Flatten())

    model.add(Dense(256, activation='relu'))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(2, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model



# -----------------------------
# MAIN EXPERIMENT
# -----------------------------
def run_experiment():
    train_path = os.path.join(BASE_DIR, TRAIN_DATASET)
    test_path = os.path.join(BASE_DIR, TEST_DATASET)

    # Load datasets
    X_train_full, y_train_full = load_binary_dataset(train_path)
    X_test_full, y_test_full = load_binary_dataset(test_path)

    # Train/Val split
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.20, random_state=42
    )

    for length in BYTE_RANGE:
        print(f"\n=== Running experiment with first {length} bytes ===")

        # Crop packets
        X_train_crop = X_train[:, :length, :]
        X_val_crop = X_val[:, :length, :]
        X_test_crop = X_test_full[:, :length, :]

        # Build model
        model = build_cnn(length)
        tier = ("full (Conv k4s3 -> Conv k5s1 -> Pool)" if length >= 16
                else "reduced (Conv k4s3 -> Conv k<=3s1)" if length >= 7
                else "minimal (Conv k<=3s2)" if length >= 4
                else "dense only (no conv)")
        print(f"    Architecture tier: {tier}")

        # Train
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        model.fit(
            X_train_crop, y_train,
            validation_data=(X_val_crop, y_val),
            epochs=200,
            batch_size=128,
            callbacks=[early_stop],
            verbose=1
        )

        # Evaluate
        loss, acc = model.evaluate(X_test_crop, y_test_full, verbose=0)
        y_pred = np.argmax(model.predict(X_test_crop), axis=1)
        y_true = np.argmax(y_test_full, axis=1)

        report = classification_report(y_true, y_pred, target_names=["Non_Telegram", "Telegram"])
        cm = confusion_matrix(y_true, y_pred)

        tier = ("full (Conv k4s3 -> Conv k5s1 -> Pool)" if length >= 16
                else "reduced (Conv k4s3 -> Conv k<=3s1)" if length >= 7
                else "minimal (Conv k<=3s2)" if length >= 4
                else "dense only (no conv)")

        # Save report
        report_path = os.path.join(REPORT_DIR, f"CNN_Bytes_{length}.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("============================================================\n")
            f.write(f" CNN BYTE-LIMIT EXPERIMENT\n")
            f.write(f" Train: Dataset {TRAIN_DATASET}\n")
            f.write(f" Test:  Dataset {TEST_DATASET}\n")
            f.write(f" Bytes Used: {length}\n")
            f.write(f" Architecture: {tier}\n")
            f.write(f" Run Date: {datetime.now()}\n")
            f.write("============================================================\n\n")

            f.write(f"Test Accuracy: {acc * 100:.2f}%\n\n")
            f.write("=== Classification Report ===\n")
            f.write(report + "\n\n")
            f.write("=== Confusion Matrix ===\n")
            f.write(str(cm))

        print(f"Saved report for {length} bytes -> {report_path}")


if __name__ == "__main__":
    run_experiment()
