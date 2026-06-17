import os
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, BatchNormalization, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# ================================================================
#  CONFIG
# ================================================================
TARGET_LENGTH    = 1500
BASE_DIR         = r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\LotfollahiPreprocessUDPTCP"
DATASET_FOLDERS  = ["1", "2", "3"]
REPORT_DIR       = r"D:\PacketClassificationProject\Reports\CNN_Seperated_TCPUDP"

os.makedirs(REPORT_DIR, exist_ok=True)

# Protocol constants
TCP = 1
UDP = 0
PROTO_NAME = {TCP: "TCP", UDP: "UDP"}


# ================================================================
#  DATA LOADING
#  Each row: [0:1500] = features, [1500] = protocol (1=TCP, 0=UDP)
# ================================================================
def load_binary_dataset(folder_path):
    """
    Returns:
        X     : (N, 1500, 1)  — balanced, protocol column stripped
        y     : (N, 2)        — one-hot  {0=Non_Telegram, 1=Telegram}
        proto : (N,)          — 1=TCP / 0=UDP, aligned with X/y
    """
    files = {
        "Non_Telegram": os.path.join(folder_path, "Non_Telegram_processed.npy"),
        "Telegram":     os.path.join(folder_path, "Telegram_processed.npy"),
    }

    data_dict   = {}
    min_samples = float("inf")
    for label, path in files.items():
        data = np.load(path)
        data_dict[label] = data
        min_samples = min(min_samples, data.shape[0])

    X_list, y_list, proto_list = [], [], []
    label_map = {"Non_Telegram": 0, "Telegram": 1}

    for label, data in data_dict.items():
        idx        = np.random.choice(data.shape[0], min_samples, replace=False)
        sub        = data[idx]
        features   = np.expand_dims(sub[:, :TARGET_LENGTH], axis=-1)   # (N,1500,1)
        proto      = sub[:, TARGET_LENGTH]                              # (N,)

        X_list.append(features)
        y_list.extend([label_map[label]] * min_samples)
        proto_list.append(proto)

    X     = np.vstack(X_list)
    y     = to_categorical(np.array(y_list), num_classes=2)
    proto = np.concatenate(proto_list)
    return X, y, proto


def filter_by_protocol(X, y, proto, proto_val):
    """Returns only the rows matching proto_val (TCP=1 or UDP=0)."""
    mask = (proto == proto_val)
    return X[mask], y[mask]


# ================================================================
#  CNN ARCHITECTURE  (identical to original)
# ================================================================
def build_deep_packet_cnn(input_shape=(TARGET_LENGTH, 1), num_classes=2):
    model = Sequential([
        Input(shape=input_shape),

        Conv1D(filters=200, kernel_size=4, strides=3, activation='relu'),
        BatchNormalization(),

        Conv1D(filters=200, kernel_size=5, strides=1, activation='relu'),
        BatchNormalization(),

        MaxPooling1D(pool_size=2),
        Flatten(),

        Dense(256, activation='relu'),
        Dense(128, activation='relu'),
        Dense(64,  activation='relu'),

        Dense(num_classes, activation='softmax'),
    ])
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model


# ================================================================
#  REPORT HELPERS
# ================================================================
WIDE  = 72
THIN  = 60

def _banner(f, text, char="=", width=WIDE):
    f.write(f"\n{char * width}\n")
    f.write(f"  {text}\n")
    f.write(f"{char * width}\n")

def _section(f, text, char="-", width=THIN):
    f.write(f"\n  {char * (width - 2)}\n")
    f.write(f"  {text}\n")
    f.write(f"  {char * (width - 2)}\n")


def write_eval_block(f, model, X, y, label, dataset_id):
    """
    Evaluates `model` on (X, y) and writes a full metrics block.
    `label`      : short string, e.g. "VALIDATION" or "TEST  — DATASET 2"
    `dataset_id` : string folder id, e.g. "2"
    """
    _section(f, f"{label}   |   Dataset {dataset_id}   |   Samples: {X.shape[0]}")

    if X.shape[0] == 0:
        f.write("    *** No samples available for this split — skipped. ***\n")
        return

    loss, acc = model.evaluate(X, y, verbose=0)
    y_pred    = np.argmax(model.predict(X, verbose=0), axis=1)
    y_true    = np.argmax(y, axis=1)

    f.write(f"\n    Loss     : {loss:.4f}\n")
    f.write(f"    Accuracy : {acc * 100:.2f}%\n")

    f.write("\n    Classification Report:\n")
    report = classification_report(
        y_true, y_pred,
        target_names=["Non_Telegram", "Telegram"],
        digits=4
    )
    for line in report.splitlines():
        f.write(f"      {line}\n")

    cm = confusion_matrix(y_true, y_pred)
    f.write("\n    Confusion Matrix (rows=Actual, cols=Predicted):\n")
    f.write(f"      {'':20s}  Pred:Non_Telegram  Pred:Telegram\n")
    labels = ["Non_Telegram", "Telegram"]
    for i, row_label in enumerate(labels):
        f.write(f"      Actual:{row_label:<14s}  {cm[i][0]:>17d}  {cm[i][1]:>13d}\n")

    # Per-class accuracy
    f.write("\n    Per-Class Accuracy:\n")
    for i, cls in enumerate(labels):
        cls_total   = cm[i].sum()
        cls_correct = cm[i][i]
        cls_acc     = 100.0 * cls_correct / cls_total if cls_total > 0 else 0.0
        f.write(f"      {cls:<16s}: {cls_correct}/{cls_total}  ({cls_acc:.2f}%)\n")

    f.write("\n")


# ================================================================
#  SINGLE PIPELINE  (one protocol)
# ================================================================
def run_protocol_pipeline(train_id, proto_val):
    """
    Trains and evaluates a CNN using only packets of `proto_val`
    (TCP=1 or UDP=0).  Writes a self-contained report file.
    """
    pname      = PROTO_NAME[proto_val]
    train_path = os.path.join(BASE_DIR, train_id)

    # ── Load & filter training dataset ────────────────────────────
    X_full, y_full, proto_full = load_binary_dataset(train_path)
    X_proto, y_proto = filter_by_protocol(X_full, y_full, proto_full, proto_val)

    print(f"\n[{pname}] TrainDataset={train_id}  |  {pname} samples available: {X_proto.shape[0]}")

    if X_proto.shape[0] < 10:
        print(f"  !! Too few {pname} samples in dataset {train_id} — skipping.")
        return

    # ── Train / validation split ───────────────────────────────────
    indices = np.arange(X_proto.shape[0])
    train_idx, val_idx = train_test_split(indices, test_size=0.20, random_state=42)

    X_train, y_train = X_proto[train_idx], y_proto[train_idx]
    X_val,   y_val   = X_proto[val_idx],   y_proto[val_idx]

    # ── Class balance info ─────────────────────────────────────────
    def class_counts(y_oh):
        labels = np.argmax(y_oh, axis=1)
        return int(np.sum(labels == 0)), int(np.sum(labels == 1))

    tr_nt, tr_t = class_counts(y_train)
    va_nt, va_t = class_counts(y_val)

    # ── Build & train ──────────────────────────────────────────────
    model = build_deep_packet_cnn()

    early_stop = EarlyStopping(monitor='val_loss', patience=15,
                               restore_best_weights=True, verbose=1)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=300,
        batch_size=128,
        callbacks=[early_stop],
        verbose=1,
    )

    best_epoch_idx = int(np.argmin(history.history['val_loss']))
    best_epoch     = best_epoch_idx + 1
    best_val_loss  = history.history['val_loss'][best_epoch_idx]
    # val_accuracy from history is measured with BN in training mode.
    # The definitive numbers come from write_eval_block below (BN in inference
    # mode via model.evaluate), so we do NOT echo history-based accuracy in the
    # training summary — that was the source of the contradiction.

    # ── Write report ───────────────────────────────────────────────
    report_filename = f"CNN_{pname}_TrainOn_{train_id}.txt"
    report_path     = os.path.join(REPORT_DIR, report_filename)

    with open(report_path, "w", encoding="utf-8") as f:

        # ── Header ────────────────────────────────────────────────
        f.write("=" * WIDE + "\n")
        f.write(f"  CNN SEPARATED PROTOCOL REPORT  —  {pname}-ONLY PIPELINE\n")
        f.write("=" * WIDE + "\n")
        f.write(f"  Protocol        : {pname} only  (proto_val = {proto_val})\n")
        f.write(f"  Training Dataset: {train_id}\n")
        f.write(f"  Run Date        : {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}\n")
        f.write(f"  Architecture    : Conv1D(200,k4,s3) -> BN -> Conv1D(200,k5) -> BN\n")
        f.write(f"                    -> MaxPool(2) -> FC[256->128->64->2]\n")
        f.write(f"  Optimizer       : Adam  |  Loss: Categorical Crossentropy\n")
        f.write(f"  Early Stopping  : patience=15  (monitor=val_loss)\n")
        f.write("=" * WIDE + "\n\n")

        # ── Dataset summary ───────────────────────────────────────
        _banner(f, "DATASET SUMMARY", char="-", width=WIDE)
        f.write(f"\n  Training split  : {X_train.shape[0]:>6d} samples"
                f"   (Non-Telegram: {tr_nt} | Telegram: {tr_t})\n")
        f.write(f"  Validation split: {X_val.shape[0]:>6d} samples"
                f"   (Non-Telegram: {va_nt} | Telegram: {va_t})\n\n")

        # ── Training summary ──────────────────────────────────────
        _banner(f, "TRAINING SUMMARY", char="-", width=WIDE)
        f.write(f"\n  Total epochs run : {len(history.history['val_loss'])}\n")
        f.write(f"  Best epoch       : {best_epoch}  (lowest val_loss)\n")
        f.write(f"  Best val_loss    : {best_val_loss:.4f}\n")
        f.write(f"\n  NOTE: Accuracy is reported in the VALIDATION RESULTS section\n")
        f.write(f"  below, evaluated post-training with BatchNorm in inference\n")
        f.write(f"  mode. This is the single authoritative accuracy figure.\n\n")

        # ── Validation evaluation ─────────────────────────────────
        _banner(f, f"VALIDATION RESULTS  —  {pname} packets  |  Dataset {train_id}", width=WIDE)
        write_eval_block(f, model, X_val, y_val,
                         label="VALIDATION", dataset_id=train_id)

        # ── Cross-dataset test evaluation ─────────────────────────
        _banner(f, f"CROSS-DATASET TEST RESULTS  —  {pname} packets only", width=WIDE)

        for test_id in DATASET_FOLDERS:
            if test_id == train_id:
                continue

            test_path              = os.path.join(BASE_DIR, test_id)
            X_t_full, y_t_full, proto_t = load_binary_dataset(test_path)
            X_test, y_test         = filter_by_protocol(X_t_full, y_t_full, proto_t, proto_val)

            te_nt, te_t = class_counts(y_test)
            f.write(f"\n  Test dataset {test_id}  :  {X_test.shape[0]} {pname} samples"
                    f"   (Non-Telegram: {te_nt} | Telegram: {te_t})\n")

            write_eval_block(f, model, X_test, y_test,
                             label=f"TEST — DATASET {test_id}", dataset_id=test_id)

        # ── Footer ────────────────────────────────────────────────
        f.write("\n" + "=" * WIDE + "\n")
        f.write(f"  END OF REPORT\n")
        f.write("=" * WIDE + "\n")

    print(f"  [DONE]  Report saved --> {report_path}")
    return report_path


# ================================================================
#  MAIN
# ================================================================
if __name__ == "__main__":

    print("\n" + "#" * WIDE)
    print("  CNN SEPARATED PROTOCOL PIPELINES")
    print("  TCP-only  and  UDP-only  cross-dataset experiments")
    print("#" * WIDE + "\n")

    for proto_val in [TCP, UDP]:
        pname = PROTO_NAME[proto_val]
        print(f"\n{'#' * WIDE}")
        print(f"  STARTING {pname}-ONLY PIPELINE")
        print(f"{'#' * WIDE}\n")

        for train_id in DATASET_FOLDERS:
            run_protocol_pipeline(train_id, proto_val)

    print(f"\n{'#' * WIDE}")
    print("  ALL EXPERIMENTS COMPLETE")
    print(f"  Reports saved in: {REPORT_DIR}")
    print(f"{'#' * WIDE}\n")