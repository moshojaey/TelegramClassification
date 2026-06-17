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

# -----------------------------
# LENGTH REDUCTION SCHEDULE
# -----------------------------
LENGTH_STEPS = (
    list(range(255, 200, -10)) +   # fast drop
    list(range(200, 100, -5)) +    # medium drop
    list(range(100, 40, -2)) +     # slow drop
    list(range(40, 20, -1))        # very slow drop
)

# Avoid lengths where everything becomes zero due to preprocessing
MIN_VALID_BYTES = 20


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
def build_cnn(input_length):
    model = Sequential()
    model.add(Input(shape=(input_length, 1)))

    model.add(Conv1D(filters=200, kernel_size=4, strides=3, activation='relu'))
    model.add(BatchNormalization())

    model.add(Conv1D(filters=200, kernel_size=5, strides=1, activation='relu'))
    model.add(BatchNormalization())

    model.add(MaxPooling1D(pool_size=2))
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

    for length in LENGTH_STEPS:
        if length < MIN_VALID_BYTES:
            continue

        print(f"\n=== Running experiment with first {length} bytes ===")

        # Crop packets
        X_train_crop = X_train[:, :length, :]
        X_val_crop = X_val[:, :length, :]
        X_test_crop = X_test_full[:, :length, :]

        # Build model
        model = build_cnn(length)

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

        # Save report
        report_path = os.path.join(REPORT_DIR, f"CNN_Length_{length}.txt")
        with open(report_path, "w") as f:
            f.write("============================================================\n")
            f.write(f" CNN LENGTH REDUCTION EXPERIMENT\n")
            f.write(f" Train: Dataset {TRAIN_DATASET}\n")
            f.write(f" Test:  Dataset {TEST_DATASET}\n")
            f.write(f" Bytes Used: {length}\n")
            f.write(f" Run Date: {datetime.now()}\n")
            f.write("============================================================\n\n")

            f.write(f"Test Accuracy: {acc * 100:.2f}%\n\n")
            f.write("=== Classification Report ===\n")
            f.write(report + "\n\n")
            f.write("=== Confusion Matrix ===\n")
            f.write(str(cm))

        print(f"Saved report for {length} bytes → {report_path}")


if __name__ == "__main__":
    run_experiment()
