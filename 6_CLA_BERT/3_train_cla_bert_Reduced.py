import os
import json
import time
import torch
import torch.nn as nn
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import BertConfig, BertModel
from torch.cuda.amp import autocast, GradScaler

# --- CONFIGURATION BLOCK ---
BASE_DIR = r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\CLA-BERT"
NUM_CLASSES = 2
BATCH_SIZE = 8
LEARNING_RATE = 2e-5
NUM_EPOCHS = 16
MAX_LEN = 64

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using execution device: {device}")


# --- DATASET LOADER ---
class CLABERTDataset(Dataset):
    def __init__(self, sequences, labels, max_len=128):
        self.sequences = sequences
        self.labels = labels
        self.max_len = max_len

        # Reserved special token IDs
        self.PAD_ID = 65536
        self.UNK_ID = 65537
        self.CLS_ID = 65538
        self.SEP_ID = 65539

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq_str = self.sequences[idx]
        label = self.labels[idx]

        tokens = seq_str.strip().split()
        token_ids = []
        for t in tokens:
            if t:
                try:
                    token_ids.append(int(t, 16))
                except ValueError:
                    token_ids.append(self.UNK_ID)

        if len(token_ids) > (self.max_len - 2):
            token_ids = token_ids[:self.max_len - 2]

        input_ids = [self.CLS_ID] + token_ids + [self.SEP_ID]

        padding_len = self.max_len - len(input_ids)
        if padding_len > 0:
            input_ids += [self.PAD_ID] * padding_len

        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)


def load_group_data(group_num, base_dir=BASE_DIR):
    sequences = []
    labels = []

    nt_path = os.path.join(base_dir, str(group_num), "non_telegram", "Non_Telegram.txt")
    if os.path.exists(nt_path):
        with open(nt_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    sequences.append(line.strip())
                    labels.append(0)

    t_path = os.path.join(base_dir, str(group_num), "telegram", "Telegram.txt")
    if os.path.exists(t_path):
        with open(t_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    sequences.append(line.strip())
                    labels.append(1)

    return sequences, labels


# --- MODEL ARCHITECTURE ---
class CLABERT(nn.Module):
    def __init__(self, vocab_size=65540, hidden_size=128, num_classes=2,
                 cnn_channels=64, lstm_hidden=256, num_heads=4, lstm_layers=2):
        super(CLABERT, self).__init__()

        # 1. Packet-Level Module (BERT)
        config = BertConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_attention_heads=4,
            num_hidden_layers=2,
            max_position_embeddings=64,
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1
        )

        # Create BERT model first
        self.bert = BertModel(config)

        # Enable gradient checkpointing after initialization
        self.bert.gradient_checkpointing_enable()

        # 2. Byte-Level Convolutional Layer with Dropout
        self.conv = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=cnn_channels,
            kernel_size=3,
            padding=1
        )
        self.relu = nn.ReLU()
        self.conv_dropout = nn.Dropout(p=0.1)

        # 3. Byte-Level Recurrent Layer (BiLSTM)
        self.bilstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True,
            dropout=0.1 if lstm_layers > 1 else 0.0
        )

        # 4. Multi-head Attention (MHA) for Feature Interaction
        self.cls_project = nn.Linear(hidden_size, 2 * lstm_hidden)
        self.mha = nn.MultiheadAttention(
            embed_dim=2 * lstm_hidden,
            num_heads=num_heads,
            batch_first=True
        )

        # Layer Normalization layers to balance features before concatenation
        self.cls_norm = nn.LayerNorm(hidden_size)
        self.attn_norm = nn.LayerNorm(2 * lstm_hidden)

        # 5. Output Classifier with Regularization
        self.classifier_dropout = nn.Dropout(p=0.2)
        self.classifier = nn.Linear(hidden_size + (2 * lstm_hidden), num_classes)

        # Apply weight initialization recursively
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids).to(input_ids.device)

        # Step 1 & 2: Packet-Level Feature Extraction (BERT)
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        last_hidden_state = outputs.last_hidden_state  # [B, L, hidden_size]

        # Step 3: Separation of cls and token outputs
        cls_output = last_hidden_state[:, 0, :]  # [B, hidden_size]
        token_output = last_hidden_state[:, 1:, :]  # [B, L-1, hidden_size]

        # Mask out sequence padding noise
        if attention_mask is not None:
            token_mask = attention_mask[:, 1:].unsqueeze(-1).float()  # [B, L-1, 1]
            token_output = token_output * token_mask

        # Step 4: CNN Layer Processing (Shape: [B, hidden_size, L-1])
        x_conv = token_output.transpose(1, 2)
        x_conv = self.conv(x_conv)
        x_conv = self.relu(x_conv)
        x_conv = self.conv_dropout(x_conv)

        cnn_out = x_conv.transpose(1, 2)  # [B, L-1, cnn_channels]

        # Step 5: Bi-LSTM Layer Processing (Full GPU-based processing)
        lstm_out, _ = self.bilstm(cnn_out)  # [B, L-1, 2 * lstm_hidden]

        # Step 6: Multi-Head Attention Mechanism
        cls_query_mapped = self.cls_project(cls_output).unsqueeze(1)  # [B, 1, 2 * lstm_hidden]

        # Key padding mask blocks attention to padding steps (True = ignore)
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = (attention_mask[:, 1:] == 0)  # [B, L-1]

        attn_output, _ = self.mha(
            query=cls_query_mapped,
            key=lstm_out,
            value=lstm_out,
            key_padding_mask=key_padding_mask
        )  # Shape: [B, 1, 2 * lstm_hidden]

        # Step 7: Concatenating Outputs with Layer Normalization to balance scales
        cls_output_norm = self.cls_norm(cls_output)
        attn_output_squeezed = self.attn_norm(attn_output.squeeze(1))

        combined = torch.cat([cls_output_norm, attn_output_squeezed], dim=1)  # [B, hidden_size + 2 * lstm_hidden]

        # Step 8: Final Classification
        combined_regularized = self.classifier_dropout(combined)
        logits = self.classifier(combined_regularized)
        return logits


# --- TRAINING & EVALUATION UTILITIES ---
def evaluate_model(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.inference_mode():
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(device)
            attention_mask = (batch_x != 65536).long().to(device)

            logits = model(input_ids=batch_x, attention_mask=attention_mask)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.numpy())

    acc = accuracy_score(all_labels, all_preds)
    pr = precision_score(all_labels, all_preds, average='binary', zero_division=0)
    rc = recall_score(all_labels, all_preds, average='binary', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='binary', zero_division=0)

    return acc, pr, rc, f1


def train_model(model, train_loader, val_loader, device, num_epochs=NUM_EPOCHS, lr=LEARNING_RATE):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler()
    best_val_f1 = -1.0
    best_val_metrics = (0.0, 0.0, 0.0, 0.0)
    best_model_state = None

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            attention_mask = (batch_x != 65536).long().to(device)

            optimizer.zero_grad(set_to_none=True)

            with autocast():
                logits = model(
                    input_ids=batch_x,
                    attention_mask=attention_mask
                )

                loss = criterion(logits, batch_y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * batch_x.size(0)

        train_loss /= len(train_loader.dataset)
        val_acc, val_pr, val_rc, val_f1 = evaluate_model(model, val_loader, device)

        print(
            f"    Epoch {epoch + 1:02d}/{num_epochs:02d} | Train Loss: {train_loss:.4f} | Val ACC: {val_acc:.4f} | Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_metrics = (val_acc, val_pr, val_rc, val_f1)
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    model.to(device)
    return model, best_val_metrics


# --- MAIN RUNNER ---
def main():
    print("=" * 60)
    print("      CLA-BERT FULL ALGORITHM CROSS-DATASET EVALUATION")
    print("=" * 60)

    groups_data = {}
    for i in [1, 2, 3]:
        seqs, labels = load_group_data(i)
        groups_data[i] = (seqs, labels)
        print(f"Loaded Group {i}: {len(seqs):,} total samples.")

    performance_results = {}

    runs = [
        {"train_grp": 1, "test_grps": [2, 3]},
        {"train_grp": 2, "test_grps": [1, 3]},
        {"train_grp": 3, "test_grps": [1, 2]}
    ]

    for run in runs:
        train_grp = run["train_grp"]
        test_grps = run["test_grps"]

        print("\n" + "#" * 60)
        print(f"RUN: Train on Group {train_grp} ---> Test on Groups {test_grps}")
        print("#" * 60)

        t_seqs, t_labels = groups_data[train_grp]
        if len(t_seqs) < 10:
            print(f"Skipping Run: Group {train_grp} has insufficient samples.")
            continue

        # Determine if stratification is mathematically possible
        class_counts = Counter(t_labels)
        can_stratify = all(count >= 2 for count in class_counts.values()) and len(class_counts) > 1

        # Partition training group into 70% Train, 15% Val, 15% Held-out Internal Test
        if can_stratify:
            train_seq, temp_seq, train_lbl, temp_lbl = train_test_split(
                t_seqs, t_labels, test_size=0.30, random_state=42, stratify=t_labels
            )
            val_seq, int_test_seq, val_lbl, int_test_lbl = train_test_split(
                temp_seq, temp_lbl, test_size=0.50, random_state=42, stratify=temp_lbl
            )
        else:
            print("  [Warning] Class distribution is too small to stratify. Falling back to simple split.")
            train_seq, temp_seq, train_lbl, temp_lbl = train_test_split(
                t_seqs, t_labels, test_size=0.30, random_state=42
            )
            val_seq, int_test_seq, val_lbl, int_test_lbl = train_test_split(
                temp_seq, temp_lbl, test_size=0.50, random_state=42
            )

        train_dataset = CLABERTDataset(train_seq, train_lbl, max_len=MAX_LEN)
        val_dataset = CLABERTDataset(val_seq, val_lbl, max_len=MAX_LEN)
        int_test_dataset = CLABERTDataset(int_test_seq, int_test_lbl, max_len=MAX_LEN)

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            pin_memory=True,
            num_workers=4,
            persistent_workers=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            pin_memory=True,
            num_workers=4,
            persistent_workers=True
        )

        int_test_loader = DataLoader(
            int_test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            pin_memory=True,
            num_workers=4,
            persistent_workers=True
        )

        print("  Initializing model architecture parameters...")
        model = CLABERT(
            vocab_size=65540,
            hidden_size=128,
            cnn_channels=64,
            lstm_hidden=256,
            num_heads=4,
            lstm_layers=2
        ).to(device)

        print(f"  Training on Group {train_grp} for {NUM_EPOCHS} epochs...")
        start_time = time.time()
        # Returns model and best validation metrics directly to avoid a redundant epoch run
        model, (val_acc, val_pr, val_rc, val_f1) = train_model(model, train_loader, val_loader, device)
        elapsed_time = time.time() - start_time
        print(f"  Training completed in {elapsed_time / 60:.2f} minutes.")

        # Evaluate on Held-out Internal Test
        int_acc, int_pr, int_rc, int_f1 = evaluate_model(model, int_test_loader, device)
        print(
            f"  Internal Held-out Test Group {train_grp} -> ACC: {int_acc:.4f} | PR: {int_pr:.4f} | RC: {int_rc:.4f} | F1: {int_f1:.4f}")

        run_key = f"Train_{train_grp}"
        performance_results[run_key] = {
            "validation_results": {
                "accuracy": val_acc,
                "precision": val_pr,
                "recall": val_rc,
                "f1_score": val_f1
            },
            "internal_test_results": {
                "accuracy": int_acc,
                "precision": int_pr,
                "recall": int_rc,
                "f1_score": int_f1,
                "sample_size": len(int_test_seq)
            },
            "external_test_results": {}
        }

        # Evaluate on the other external Test Groups
        for test_grp in test_grps:
            test_seq, test_lbl = groups_data[test_grp]
            if not test_seq:
                print(f"  [Warning] Test Group {test_grp} is empty. Skipping.")
                continue

            test_dataset = CLABERTDataset(test_seq, test_lbl, max_len=MAX_LEN)
            test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

            t_acc, t_pr, t_rc, t_f1 = evaluate_model(model, test_loader, device)
            print(
                f"  Evaluated on External Test Group {test_grp} -> ACC: {t_acc:.4f} | PR: {t_pr:.4f} | RC: {t_rc:.4f} | F1: {t_f1:.4f}")

            performance_results[run_key]["external_test_results"][f"Test_Group_{test_grp}"] = {
                "accuracy": t_acc,
                "precision": t_pr,
                "recall": t_rc,
                "f1_score": t_f1,
                "sample_size": len(test_seq)
            }

    # --- SAVE PERFORMANCE LOGS TO JSON ---
    results_path = os.path.join(BASE_DIR, "cross_dataset_results.json")
    with open(results_path, "w", encoding="utf-8") as f_res:
        json.dump(performance_results, f_res, indent=4)

    print("\n" + "=" * 60)
    print(f"All cross-dataset evaluations completed.")
    print(f"Detailed metrics saved in JSON format to:\n{results_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()