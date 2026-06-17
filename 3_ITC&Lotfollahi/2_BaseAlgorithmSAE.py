import os
import numpy as np
import tensorflow as tf
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, BatchNormalization, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# --- 1. SETTINGS & PATHS ---
TARGET_LENGTH = 1500
BASE_DIR = r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\LotfollahiPreprocess"
DATASET_FOLDERS = ["1", "2", "3"]

# Where to save reports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(SCRIPT_DIR, "SAE_ITC_Telegram_Reports")
os.makedirs(REPORT_DIR, exist_ok=True)


def load_and_subsample_binary_data(folder_path):
    """
    Loads Non_Telegram_processed.npy and Telegram_processed.npy,
    balances classes by subsampling to the minimum class size,
    returns flat vectors (samples, 1500).
    """
    files = {
        "Non_Telegram": os.path.join(folder_path, "Non_Telegram_processed.npy"),
        "Telegram": os.path.join(folder_path, "Telegram_processed.npy")
    }

    data_dict = {}
    min_samples = float("inf")

    print(f"\nLoading data from: {folder_path}")
    for label, file_path in files.items():
        data = np.load(file_path)  # shape: (N, 1500)
        data_dict[label] = data
        n = data.shape[0]
        print(f" - {label}: {n} samples")
        if n < min_samples:
            min_samples = n

    print(f"Minimum class size: {min_samples}. Subsampling both classes...")

    X_list, y_list = [], []
    label_map = {"Non_Telegram": 0, "Telegram": 1}

    for label, data in data_dict.items():
        idx = np.random.choice(data.shape[0], min_samples, replace=False)
        subsampled = data[idx]
        X_list.append(subsampled)
        y_list.extend([label_map[label]] * min_samples)

    X = np.vstack(X_list)  # (2 * min_samples, 1500)
    y = np.array(y_list)
    y = to_categorical(y, num_classes=2)

    return X, y, label_map


def build_sae_pretrainer(input_shape):
    """Builds the Deep Autoencoder for Phase 1 (Pre-training)."""
    inputs = Input(shape=input_shape)

    x = Dense(400, activation='relu')(inputs)
    x = BatchNormalization()(x)
    x = Dropout(0.05)(x)

    x = Dense(300, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.05)(x)

    x = Dense(200, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.05)(x)

    x = Dense(100, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.05)(x)

    encoded = Dense(50, activation='relu', name='bottleneck')(x)
    encoded = BatchNormalization()(encoded)
    encoded = Dropout(0.05)(encoded)

    x = Dense(100, activation='relu')(encoded)
    x = Dense(200, activation='relu')(x)
    x = Dense(300, activation='relu')(x)
    x = Dense(400, activation='relu')(x)
    decoded = Dense(input_shape[0], activation='sigmoid')(x)

    autoencoder = Model(inputs=inputs, outputs=decoded)
    autoencoder.compile(optimizer='adam', loss='mse')

    encoder = Model(inputs=inputs, outputs=encoded)

    return autoencoder, encoder


def build_sae_classifier(encoder, num_classes):
    """Builds Phase 2 classifier on top of the pre-trained encoder."""
    inputs = encoder.input
    encoded_output = encoder.output
    classifier_output = Dense(num_classes, activation='softmax', name='classifier_output')(encoded_output)

    model = Model(inputs=inputs, outputs=classifier_output)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    return model


def run_sae_on_dataset(dataset_id, folder_path):
    print("\n" + "=" * 60)
    print(f" SAE Training on Dataset {dataset_id} ({folder_path}) ")
    print("=" * 60)

    # Load & balance
    X, y, label_map = load_and_subsample_binary_data(folder_path)
    num_classes = len(label_map)
    print(f"Total balanced data shape: X={X.shape}, y={y.shape}")

    # 64/16/20 split
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.20, random_state=42)

    print(f"Data Splits -> Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")

    # Phase 1: Autoencoder pre-training
    print("\n--- PHASE 1: SAE Pre-training (Autoencoder) ---")
    autoencoder, encoder = build_sae_pretrainer(input_shape=(TARGET_LENGTH,))

    early_stop_pretrain = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

    autoencoder.fit(
        X_train, X_train,
        validation_data=(X_val, X_val),
        epochs=200,
        batch_size=128,
        callbacks=[early_stop_pretrain],
        verbose=1
    )

    # Phase 2: Classifier fine-tuning
    print("\n--- PHASE 2: SAE Fine-tuning (Classification) ---")
    classifier_model = build_sae_classifier(encoder, num_classes)

    early_stop_finetune = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

    classifier_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=200,
        batch_size=128,
        callbacks=[early_stop_finetune],
        verbose=1
    )

    # Evaluation
    print("\nEvaluating on Test Set...")
    loss, accuracy = classifier_model.evaluate(X_test, y_test, verbose=0)

    y_pred_probs = classifier_model.predict(X_test)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)

    class_names = ["Non_Telegram", "Telegram"]

    clf_report = classification_report(y_true_classes, y_pred_classes, target_names=class_names)
    cm = confusion_matrix(y_true_classes, y_pred_classes)

    # Save report
    report_filename = os.path.join(REPORT_DIR, f"SAE_Results_Dataset_{dataset_id}.txt")
    with open(report_filename, "w") as f:
        f.write("============================================================\n")
        f.write("        DEEP PACKET - SAE EVALUATION REPORT (ITC)          \n")
        f.write(f"        Dataset ID: {dataset_id}\n")
        f.write(f"        Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("============================================================\n\n")
        f.write(f"Data Folder: {folder_path}\n")
        f.write(f"Data Splits -> Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}\n")
        f.write("Total Epochs Configured: 200 Pre-training / 200 Fine-tuning\n\n")

        f.write("--- OVERALL TEST RESULTS ---\n")
        f.write(f"Test Loss:     {loss:.4f}\n")
        f.write(f"Test Accuracy: {accuracy * 100:.2f}%\n\n")

        f.write("--- CLASSIFICATION REPORT ---\n")
        f.write(clf_report)
        f.write("\n\n--- CONFUSION MATRIX ---\n")
        f.write(np.array2string(cm, separator=', '))

    print(f"\n*** Dataset {dataset_id} complete. Report saved to: {report_filename} ***")


if __name__ == "__main__":
    for folder in DATASET_FOLDERS:
        dataset_path = os.path.join(BASE_DIR, folder)
        run_sae_on_dataset(folder, dataset_path)
