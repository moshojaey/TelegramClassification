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
BASE_DIR = r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\LotfollahiPreprocess"
DATASET_FOLDERS = ["1", "2", "3"]

REPORT_DIR = r"D:\PacketClassificationProject\Reports\CNN_CrossDataset_Final"
os.makedirs(REPORT_DIR, exist_ok=True)


# -----------------------------
# DATA LOADING + BALANCING
# -----------------------------
def load_binary_dataset(folder_path):
    """Loads Telegram and Non-Telegram .npy files and balances them."""
    files = {
        "Non_Telegram": os.path.join(folder_path, "Non_Telegram_processed.npy"),
        "Telegram": os.path.join(folder_path, "Telegram_processed.npy")
    }

    data_dict = {}
    min_samples = float("inf")

    for label, file_path in files.items():
        data = np.load(file_path)
        data = np.expand_dims(data, axis=-1)  # (samples, 1500, 1)
        data_dict[label] = data

        if data.shape[0] < min_samples:
            min_samples = data.shape[0]

    # Subsample both classes to equal size
    X_list, y_list = [], []
    label_map = {"Non_Telegram": 0, "Telegram": 1}

    for label, data in data_dict.items():
        idx = np.random.choice(data.shape[0], min_samples, replace=False)
        subsampled = data[idx]
        X_list.append(subsampled)
        y_list.extend([label_map[label]] * min_samples)

    X = np.vstack(X_list)
    y = to_categorical(np.array(y_list), num_classes=2)

    return X, y


# -----------------------------
# CNN MODEL ARCHITECTURE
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
# TRAIN + CROSS-DATASET TESTING
# -----------------------------
def run_cross_dataset_experiment(train_id):
    train_path = os.path.join(BASE_DIR, train_id)

    # Load training dataset
    X_full, y_full = load_binary_dataset(train_path)

    # Train/Validation split ONLY on training dataset
    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=0.20, random_state=42
    )

    # Build model
    model = build_deep_packet_cnn(input_shape=(TARGET_LENGTH, 1), num_classes=2)

    # Train
    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=300,
        batch_size=128,
        callbacks=[early_stop],
        verbose=1
    )

    # Prepare report
    report_path = os.path.join(REPORT_DIR, f"CNN_TrainOn_{train_id}.txt")
    with open(report_path, "w") as f:
        f.write("============================================================\n")
        f.write(" CNN CROSS-DATASET GENERALIZATION REPORT\n")
        f.write(f" Training Dataset: {train_id}\n")
        f.write(f" Run Date: {datetime.now()}\n")
        f.write("============================================================\n\n")

        f.write(f"Training Samples: {X_train.shape[0]}\n")
        f.write(f"Validation Samples: {X_val.shape[0]}\n\n")

        # Evaluate on other datasets ONLY
        for test_id in DATASET_FOLDERS:
            if test_id == train_id:
                continue

            test_path = os.path.join(BASE_DIR, test_id)
            X_test, y_test = load_binary_dataset(test_path)

            f.write(f"\n================ TEST ON DATASET {test_id} ================\n")
            loss, acc = model.evaluate(X_test, y_test, verbose=0)

            y_pred = np.argmax(model.predict(X_test), axis=1)
            y_true = np.argmax(y_test, axis=1)

            f.write(f"External Test Accuracy: {acc * 100:.2f}%\n")
            f.write("\nClassification Report:\n")
            f.write(classification_report(y_true, y_pred, target_names=["Non_Telegram", "Telegram"]))
            f.write("\nConfusion Matrix:\n")
            f.write(str(confusion_matrix(y_true, y_pred)))
            f.write("\n\n")

    print(f"\n*** FULL REPORT SAVED: {report_path} ***")


# -----------------------------
# MAIN LOOP
# -----------------------------
if __name__ == "__main__":
    for train_id in DATASET_FOLDERS:
        run_cross_dataset_experiment(train_id)
