"""
NEURAL CONTEXTUAL BANDIT - CROSS-DATASET PACKET CLASSIFICATION BENCHMARK
=========================================================================
(v2 - addresses external code review; see CHANGELOG at bottom of this
docstring for exactly what changed and why)

Formulation
-----------
Classification is cast as a single-step (bandit) MDP:
    state  s = raw packet byte sequence, shape (1500, 1), normalized to [0,1]
    action a in {0, 1}   (0 = Non_Telegram, 1 = Telegram)
    reward r = +1 if a == true_label else -1
    episode terminates immediately after one action (done = True)

NOTE ON NAMING: because gamma=0 and there is no next-state, this is a
DEEP CONTEXTUAL BANDIT with experience replay, NOT full DQN. There is
no bootstrapped return r + gamma*max_a' Q(s',a') and therefore no
target network is needed -- it has been removed (see changelog).

Two experiments are run for every (train_id -> test_id) pair:

  SCENARIO A - "Blind generalization"
      Agent trained ONLY on the source dataset, never sees the target
      test dataset. Evaluation = 100% greedy inference, zero learning.

  SCENARIO B - "Few-shot test-time adaptation"
      Clone of the Scenario-A agent (weights only -- NOT the replay
      buffer, which correctly starts empty so no source-domain
      experience leaks into the adaptation phase) is allowed to
      observe and learn from exactly 100 labeled target-domain samples
      (50 Telegram + 50 Non_Telegram, fixed seed). Evaluated greedily
      on the remaining samples. Scenario A is re-evaluated on that
      same remaining subset for an apples-to-apples comparison.

CHANGELOG (v1 -> v2, per code review)
--------------------------------------
1. Renamed DQNAgent -> BanditAgent; docstring clarifies this is a
   contextual bandit, not DQN (target != r + gamma*max Q(s',a')).
2. Removed the target network entirely -- it was built and synced but
   never queried, since the bandit target is just the reward. Keeping
   it around falsely implied real bootstrapped DQN semantics.
3. Replay buffer intentionally stores (state, action, reward) only --
   consistent with #1, no next_state/done needed for single-step
   episodes.
4. The "unchosen action" masked-target trick (target = q_current
   except at the chosen action, MSE loss) was flagged as a possible
   bug. It is not: with MSE, (q_current - target)^2 = 0 for unchosen
   actions => zero gradient, i.e. we only ever update the Q-value of
   the action actually taken. Setting unchosen targets to 0 (as the
   review suggested) would be the actual bug, since it would push
   unrelated Q-values toward zero every step. Kept as-is, documented
   inline at the loss computation.
5. Added an explicit note in the report that the validation split is
   used for early stopping / model (weight) selection, matching
   standard supervised practice -- not just "trained on training
   data only".
6. Increased adaptation intensity: more epochs and multiple replay
   draws per sample, since the replay buffer legitimately starts
   empty for the adaptation agent (100 samples x few epochs was thin).
7. Byte sequences are now normalized to [0, 1] via /255.0 before
   training -- this was missing in v1 and could substantially affect
   results, since raw 0-255 magnitudes destabilize gradient-based
   training.
8. Added TF_DETERMINISTIC_OPS=1 (set before importing TensorFlow) to
   reduce (not fully eliminate -- GPU nondeterminism is never 100%
   guaranteed) run-to-run variance.
9. Shrunk the network (fewer filters, one dense layer instead of
   three) per request, and added live console progress reporting
   (percent complete + running reward/accuracy) during training and
   adaptation, since v1 gave no visible progress feedback.

v2 -> v3 (speed fixes -- the model was already small, the slowness was
call-overhead, not compute):
10. The training/adaptation loops called .predict()/.fit() ONCE PER
    INDIVIDUAL SAMPLE. Each such call has fixed overhead (tf.data
    pipeline setup, retracing, progress-bar bookkeeping) that dwarfs
    the actual math for a single 1500-length sample. Both loops now
    process mini-batches: pick actions for a whole batch in one
    forward pass, then one replay() call per batch instead of per
    sample. This cuts the number of predict/train calls from N
    (dataset size) to N/BATCH_SIZE -- the single biggest speedup here.
11. Replaced .predict()/.fit() with direct model(x, training=False)
    and .train_on_batch() respectively -- both skip extra bookkeeping
    that .predict()/.fit() perform on every call (meant for large
    multi-epoch dataset training, not thousands of tiny calls).
12. The 100-sample adaptation phase had the same per-sample overhead
    problem at a smaller scale; it's now processed as a single batch
    per epoch instead of 100 individual act()/replay() calls.
"""

import os
# Must be set BEFORE importing TensorFlow to have any effect.
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import sys
import copy
import random
import numpy as np
from datetime import datetime
from collections import deque

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support
)

import tensorflow as tf
from tensorflow.keras.models import Sequential, clone_model
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, BatchNormalization, Input
from tensorflow.keras.optimizers import Adam

# =====================================================================
# CONFIG
# =====================================================================
TARGET_LENGTH   = 1500
BASE_DIR        = r"D:\PacketClassificationProject\Data\ITC\Binary\Telegram\LotfollahiPreprocess"
DATASET_FOLDERS = ["1", "2", "3"]

REPORT_DIR = r"D:\PacketClassificationProject\Reports\Bandit_CrossDataset_Final"
os.makedirs(REPORT_DIR, exist_ok=True)

NUM_ACTIONS = 2
CLASS_NAMES = ["Non_Telegram", "Telegram"]

# Bandit hyperparameters
EPSILON_START = 1.0
EPSILON_MIN   = 0.05
EPSILON_DECAY = 0.97          # per-epoch multiplicative decay
REPLAY_CAPACITY = 30000
BATCH_SIZE = 128
TRAIN_EPOCHS = 25
VAL_PATIENCE = 6
LEARNING_RATE = 1e-3

# Few-shot adaptation (Scenario B)
ADAPT_SAMPLES_PER_CLASS = 50    # -> 100 total
ADAPT_EPOCHS = 30               # increased per review point #6
ADAPT_REPLAYS_PER_SAMPLE = 3    # extra replay draws per sample per epoch (point #6)
ADAPT_EPSILON = 0.15

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)


# =====================================================================
# PROGRESS PRINTING HELPER
# =====================================================================
def print_progress(prefix, current, total, extra=""):
    pct = 100.0 * current / max(total, 1)
    bar_len = 30
    filled = int(bar_len * current / max(total, 1))
    bar = "#" * filled + "-" * (bar_len - filled)
    sys.stdout.write(f"\r{prefix} [{bar}] {pct:5.1f}% ({current}/{total}) {extra}")
    sys.stdout.flush()
    if current >= total:
        sys.stdout.write("\n")


# =====================================================================
# DATA LOADING + BALANCING + NORMALIZATION
# =====================================================================
def load_binary_dataset(folder_path):
    """Loads Telegram / Non_Telegram .npy files, balances classes,
    normalizes byte values to [0,1] (review point #7), returns integer
    labels (RL rewards need raw class ids, not one-hot)."""
    files = {
        "Non_Telegram": os.path.join(folder_path, "Non_Telegram_processed.npy"),
        "Telegram": os.path.join(folder_path, "Telegram_processed.npy")
    }

    data_dict = {}
    min_samples = float("inf")

    for label, file_path in files.items():
        data = np.load(file_path).astype(np.float32)
        data = data / 255.0                      # <-- normalization added (point #7)
        data = np.expand_dims(data, axis=-1)      # (samples, 1500, 1)
        data_dict[label] = data
        if data.shape[0] < min_samples:
            min_samples = data.shape[0]

    X_list, y_list = [], []
    label_map = {"Non_Telegram": 0, "Telegram": 1}

    for label, data in data_dict.items():
        idx = np.random.choice(data.shape[0], min_samples, replace=False)
        X_list.append(data[idx])
        y_list.extend([label_map[label]] * min_samples)

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.int64)

    perm = np.random.permutation(X.shape[0])
    return X[perm], y[perm]


def sample_adaptation_set(X, y, per_class=ADAPT_SAMPLES_PER_CLASS, seed=SEED):
    rng = np.random.RandomState(seed)
    adapt_idx = []
    for c in [0, 1]:
        class_idx = np.where(y == c)[0]
        chosen = rng.choice(class_idx, size=per_class, replace=False)
        adapt_idx.extend(chosen.tolist())
    adapt_idx = np.array(adapt_idx)
    rng.shuffle(adapt_idx)
    remaining_idx = np.setdiff1d(np.arange(len(y)), adapt_idx)
    return X[adapt_idx], y[adapt_idx], X[remaining_idx], y[remaining_idx], adapt_idx, remaining_idx


# =====================================================================
# Q-NETWORK -- SMALLER, per request
# =====================================================================
def build_q_network(input_shape, num_actions):
    model = Sequential()
    model.add(Input(shape=input_shape))

    # Smaller backbone than v1 (200->32 and 200->48 filters, one dense
    # layer instead of three) -- fewer parameters, faster to train.
    model.add(Conv1D(filters=32, kernel_size=8, strides=4, activation='relu'))
    model.add(BatchNormalization())

    model.add(Conv1D(filters=48, kernel_size=5, strides=2, activation='relu'))
    model.add(BatchNormalization())

    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())

    model.add(Dense(64, activation='relu'))
    model.add(Dense(num_actions, activation='linear'))  # Q-values, not probabilities

    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss='mse')
    return model


# =====================================================================
# REPLAY BUFFER -- (state, action, reward) only; see changelog #3
# =====================================================================
class ReplayBuffer:
    def __init__(self, capacity=REPLAY_CAPACITY):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward):
        self.buffer.append((state, action, reward))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states = np.array([b[0] for b in batch])
        actions = np.array([b[1] for b in batch])
        rewards = np.array([b[2] for b in batch], dtype=np.float32)
        return states, actions, rewards

    def __len__(self):
        return len(self.buffer)


# =====================================================================
# CONTEXTUAL BANDIT AGENT (no target network -- see changelog #2)
# =====================================================================
class BanditAgent:
    def __init__(self, input_shape, num_actions=NUM_ACTIONS, epsilon=EPSILON_START):
        self.input_shape = input_shape
        self.num_actions = num_actions
        self.epsilon = epsilon
        self.q_network = build_q_network(input_shape, num_actions)
        self.replay_buffer = ReplayBuffer()

    def _predict(self, states, batch_size=4096):
        """Direct __call__ instead of .predict() -- .predict() rebuilds a
        tf.data pipeline and manages a progress bar on EVERY call, which
        is pure overhead when we call it thousands of times on small
        batches. model(x, training=False) skips all of that and is the
        single biggest speed fix here (often 10-50x for this workload).

        Chunked into `batch_size`-sized pieces so large evaluation sets
        (tens of thousands of samples) don't get pushed through the
        network as one giant tensor and OOM the GPU. For the small
        batches used inside the training loop this adds a negligible
        single extra slice op."""
        n = states.shape[0]
        if n <= batch_size:
            return self.q_network(states, training=False).numpy()

        outputs = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            chunk = self.q_network(states[start:end], training=False).numpy()
            outputs.append(chunk)
        return np.concatenate(outputs, axis=0)

    def act(self, state, explore=True):
        # Kept for API compatibility / single-sample inference (e.g. a
        # live demo). NOT used in the hot training loop anymore -- see
        # act_batch_epsilon_greedy() below, which the training loops use.
        if explore and np.random.rand() < self.epsilon:
            return np.random.randint(self.num_actions)
        q_values = self._predict(state[np.newaxis, ...])[0]
        return int(np.argmax(q_values))

    def act_batch(self, states, explore=False):
        q_values = self._predict(states)
        greedy = np.argmax(q_values, axis=1)
        if not explore:
            return greedy, q_values
        actions = greedy.copy()
        rand_mask = np.random.rand(len(states)) < self.epsilon
        actions[rand_mask] = np.random.randint(self.num_actions, size=rand_mask.sum())
        return actions, q_values

    # Alias kept explicit for readability at call sites in the training loops.
    def act_batch_epsilon_greedy(self, states):
        return self.act_batch(states, explore=True)

    def remember(self, state, action, reward):
        self.replay_buffer.push(state, action, reward)

    def remember_batch(self, states, actions, rewards):
        for s, a, r in zip(states, actions, rewards):
            self.replay_buffer.push(s, a, r)

    def replay(self, batch_size=BATCH_SIZE):
        if len(self.replay_buffer) < batch_size:
            return None

        states, actions, rewards = self.replay_buffer.sample(batch_size)

        q_current = self._predict(states)
        targets = q_current.copy()
        # Masked update (review point #4): overwrite ONLY the chosen
        # action's target with the observed reward. For unchosen
        # actions target == prediction, so (pred-target)^2 == 0 and
        # gradient is zero there -- i.e. we never move Q-values for
        # actions that weren't taken. This is intentional and correct,
        # not a bug; setting unchosen targets to 0 (as suggested in
        # review) would incorrectly deflate untouched Q-values.
        targets[np.arange(len(actions)), actions] = rewards

        # train_on_batch instead of fit(): fit() has extra bookkeeping
        # (callbacks, history object, data-adapter re-creation) meant for
        # long multi-epoch runs over big datasets; train_on_batch is the
        # lightweight single-step version and is noticeably faster when
        # called thousands of times on small batches, which is our case.
        loss = self.q_network.train_on_batch(states, targets)
        return float(loss)

    def decay_epsilon(self):
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)

    def clone(self):
        """Copies weights only -- NOT the replay buffer, so an adapted
        agent never inherits source-domain experience (review point #6
        confirms this is correct/desired behavior)."""
        new_agent = BanditAgent(self.input_shape, self.num_actions, epsilon=self.epsilon)
        new_agent.q_network.set_weights(self.q_network.get_weights())
        return new_agent


# =====================================================================
# TRAINING LOOP (source dataset only -- Scenario A model)
# =====================================================================
def train_agent_on_source(X_train, y_train, X_val, y_val, input_shape, log_lines):
    agent = BanditAgent(input_shape=input_shape, num_actions=NUM_ACTIONS)

    best_val_acc = -1.0
    best_weights = None
    patience_counter = 0

    log_lines.append(f"Training samples: {len(X_train)} | Validation samples: {len(X_val)}")
    log_lines.append("NOTE: validation split is used for early stopping AND best-weight "
                      "selection (standard supervised-style model selection), not just "
                      "monitoring. (review point #5)")
    log_lines.append("")

    for epoch in range(1, TRAIN_EPOCHS + 1):
        perm = np.random.permutation(len(X_train))
        epoch_rewards, epoch_losses = [], []
        n = len(perm)

        # Process in mini-batches instead of one sample at a time: pick
        # actions for a whole chunk in one forward pass, then do one
        # replay() call per chunk instead of per sample. This is the
        # main speed fix -- it cuts the number of predict/train_on_batch
        # calls from N (dataset size) down to N/BATCH_SIZE.
        for start in range(0, n, BATCH_SIZE):
            batch_idx = perm[start:start + BATCH_SIZE]
            states = X_train[batch_idx]
            true_labels = y_train[batch_idx]

            actions, _ = agent.act_batch_epsilon_greedy(states)
            rewards = np.where(actions == true_labels, 1.0, -1.0)

            agent.remember_batch(states, actions, rewards)
            epoch_rewards.extend(rewards.tolist())

            loss = agent.replay(BATCH_SIZE)
            if loss is not None:
                epoch_losses.append(loss)

            step = min(start + BATCH_SIZE, n)
            running_reward = np.mean(epoch_rewards)
            print_progress(f"  Epoch {epoch:02d}/{TRAIN_EPOCHS}", step, n,
                            extra=f"eps={agent.epsilon:.3f} run_reward={running_reward:+.3f}")

        agent.decay_epsilon()

        val_preds, _ = agent.act_batch(X_val, explore=False)
        val_acc = accuracy_score(y_val, val_preds)
        mean_reward = np.mean(epoch_rewards)
        mean_loss = np.mean(epoch_losses) if epoch_losses else float('nan')

        log_lines.append(
            f"  Epoch {epoch:02d}/{TRAIN_EPOCHS} | epsilon={agent.epsilon:.3f} | "
            f"mean_train_reward={mean_reward:+.3f} | mean_td_loss={mean_loss:.4f} | "
            f"val_accuracy={val_acc*100:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = agent.q_network.get_weights()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= VAL_PATIENCE:
                log_lines.append(f"  Early stopping at epoch {epoch} (best val_accuracy={best_val_acc*100:.2f}%)")
                break

    if best_weights is not None:
        agent.q_network.set_weights(best_weights)

    log_lines.append(f"Best validation accuracy: {best_val_acc*100:.2f}%\n")
    return agent


# =====================================================================
# EVALUATION / DETAILED METRICS
# =====================================================================
def detailed_metrics(y_true, y_pred, label_prefix=""):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float('nan')
    fnr = fn / (fn + tp) if (fn + tp) > 0 else float('nan')
    report_text = classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0)

    return {
        "prefix": label_prefix, "accuracy": acc,
        "precision_per_class": precision, "recall_per_class": recall,
        "f1_per_class": f1, "support_per_class": support,
        "confusion_matrix": cm, "fpr": fpr, "fnr": fnr,
        "report_text": report_text, "y_pred": y_pred,
    }


def mcnemar_test(y_true, pred_a, pred_b):
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)
    n01 = np.sum(correct_a & ~correct_b)
    n10 = np.sum(~correct_a & correct_b)
    n = n01 + n10
    if n == 0:
        return 0.0, 1.0, n01, n10
    statistic = ((abs(n01 - n10) - 1) ** 2) / n
    try:
        from scipy.stats import chi2
        p_value = 1 - chi2.cdf(statistic, df=1)
    except ImportError:
        p_value = float('nan')
    return statistic, p_value, n01, n10


def format_metrics_block(m, n_samples):
    lines = [f"--- {m['prefix']} (n={n_samples}) ---",
             f"Accuracy: {m['accuracy']*100:.2f}%",
             f"False Positive Rate: {m['fpr']*100:.2f}%",
             f"False Negative Rate: {m['fnr']*100:.2f}%", "",
             "Per-class metrics:"]
    for i, cname in enumerate(CLASS_NAMES):
        lines.append(
            f"  {cname:15s} precision={m['precision_per_class'][i]:.4f} "
            f"recall={m['recall_per_class'][i]:.4f} f1={m['f1_per_class'][i]:.4f} "
            f"support={m['support_per_class'][i]}"
        )
    lines += ["", "Full classification report:", m['report_text'],
              "Confusion Matrix [rows=true, cols=pred] (Non_Telegram, Telegram):",
              str(m['confusion_matrix']), ""]
    return "\n".join(lines)


# =====================================================================
# SCENARIO B: FEW-SHOT TEST-TIME ADAPTATION
# =====================================================================
def run_adaptation(base_agent, X_adapt, y_adapt, log_lines):
    agent = base_agent.clone()
    agent.epsilon = ADAPT_EPSILON

    log_lines.append(f"Adaptation set size: {len(X_adapt)} "
                      f"({np.sum(y_adapt==0)} Non_Telegram / {np.sum(y_adapt==1)} Telegram)")

    for epoch in range(1, ADAPT_EPOCHS + 1):
        perm = np.random.permutation(len(X_adapt))
        n = len(perm)

        states = X_adapt[perm]
        true_labels = y_adapt[perm]
        actions, _ = agent.act_batch_epsilon_greedy(states)
        rewards = np.where(actions == true_labels, 1.0, -1.0).tolist()
        correctness = (actions == true_labels).astype(int).tolist()
        agent.remember_batch(states, actions, rewards)

        # FULL-INFORMATION UPDATE (fix for stuck-at-chance adaptation):
        # true_labels are known ground truth, so the reward for BOTH
        # actions is known in advance -- this is a disguised supervised
        # problem, not a partial-feedback bandit. The old code masked the
        # training target to only the action actually taken
        # (targets[i, actions[i]] = reward), which meant the untaken
        # action's Q-value never received a gradient. Combined with a low
        # ADAPT_EPSILON (0.15) and only 100 samples, whichever action the
        # cloned (source-domain-biased) agent favored first just got
        # reinforced/dampened in isolation, with no pressure ever pushing
        # the *other* action's Q-value toward being correct. Net effect:
        # the policy got stuck exactly at chance accuracy and never
        # escaped, which matches what you're seeing in the logs.
        # Since we know the true label, we can supply the correct target
        # for every action every step: +1 for the true class, -1 for
        # every other class. This is strictly more informative and turns
        # adaptation into what it actually is -- a tiny supervised
        # fine-tune -- which converges far faster on only 100 samples.
        targets_full = -np.ones((n, agent.num_actions), dtype=np.float32)
        targets_full[np.arange(n), true_labels] = 1.0

        for _ in range(ADAPT_REPLAYS_PER_SAMPLE):
            batch_n = min(BATCH_SIZE, n)
            idx = np.random.choice(n, size=batch_n, replace=False)
            agent.q_network.train_on_batch(states[idx], targets_full[idx])

        print_progress(f"  Adapt epoch {epoch:02d}/{ADAPT_EPOCHS}", n, n,
                        extra=f"eps={agent.epsilon:.3f} online_acc={np.mean(correctness)*100:.1f}%")

        agent.decay_epsilon()
        log_lines.append(
            f"  Adapt epoch {epoch:02d}/{ADAPT_EPOCHS} | epsilon={agent.epsilon:.3f} | "
            f"mean_reward={np.mean(rewards):+.3f} | online_accuracy_on_adapt_set={np.mean(correctness)*100:.2f}%"
        )

    return agent


# =====================================================================
# MAIN EXPERIMENT ORCHESTRATION
# =====================================================================
def run_cross_dataset_bandit_experiment(train_id):
    train_path = os.path.join(BASE_DIR, train_id)
    X_full, y_full = load_binary_dataset(train_path)

    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=0.20, random_state=SEED, stratify=y_full
    )

    input_shape = (TARGET_LENGTH, 1)
    log_lines = []
    log_lines.append("=" * 70)
    log_lines.append(" NEURAL CONTEXTUAL BANDIT - CROSS-DATASET GENERALIZATION REPORT")
    log_lines.append(f" Training Dataset: {train_id}")
    log_lines.append(f" Run Date: {datetime.now()}")
    log_lines.append("=" * 70)
    log_lines.append("")
    log_lines.append(">>> PHASE 0: TRAINING BASE AGENT ON SOURCE DATASET ONLY <<<")
    log_lines.append("")

    print(f"\n=== Training base agent on dataset {train_id} ===")
    base_agent = train_agent_on_source(X_train, y_train, X_val, y_val, input_shape, log_lines)

    for test_id in DATASET_FOLDERS:
        if test_id == train_id:
            continue

        print(f"\n=== Evaluating / adapting on dataset {test_id} ===")
        test_path = os.path.join(BASE_DIR, test_id)
        X_test, y_test = load_binary_dataset(test_path)

        X_adapt, y_adapt, X_remain, y_remain, adapt_idx, remain_idx = sample_adaptation_set(
            X_test, y_test, per_class=ADAPT_SAMPLES_PER_CLASS, seed=SEED
        )

        log_lines.append("")
        log_lines.append("#" * 70)
        log_lines.append(f"# TEST DATASET {test_id}  (full test size = {len(X_test)})")
        log_lines.append("#" * 70)
        log_lines.append("")

        log_lines.append(">>> SCENARIO A: No test-time learning (blind generalization) <<<")
        preds_full, _ = base_agent.act_batch(X_test, explore=False)
        metrics_A_full = detailed_metrics(y_test, preds_full, "SCENARIO A - full test set")
        log_lines.append(format_metrics_block(metrics_A_full, len(X_test)))

        preds_A_remain, _ = base_agent.act_batch(X_remain, explore=False)
        metrics_A_remain = detailed_metrics(y_remain, preds_A_remain, "SCENARIO A - remaining subset (excl. 100 adapt samples)")
        log_lines.append(format_metrics_block(metrics_A_remain, len(X_remain)))

        log_lines.append(">>> SCENARIO B: Test-time adaptation on 100 labeled samples "
                          f"({ADAPT_SAMPLES_PER_CLASS} per class) <<<")
        adapted_agent = run_adaptation(base_agent, X_adapt, y_adapt, log_lines)

        preds_B_remain, _ = adapted_agent.act_batch(X_remain, explore=False)
        metrics_B_remain = detailed_metrics(y_remain, preds_B_remain, "SCENARIO B - remaining subset (post-adaptation)")
        log_lines.append(format_metrics_block(metrics_B_remain, len(X_remain)))

        acc_A, acc_B = metrics_A_remain["accuracy"], metrics_B_remain["accuracy"]
        delta = acc_B - acc_A
        rel_improvement = (delta / acc_A * 100) if acc_A > 0 else float('nan')
        stat, p_value, n01, n10 = mcnemar_test(y_remain, preds_A_remain, preds_B_remain)

        log_lines.append(f">>> HEAD-TO-HEAD COMPARISON (identical remaining subset, n={len(X_remain)}) <<<")
        log_lines.append(f"Scenario A accuracy (no adaptation):        {acc_A*100:.2f}%")
        log_lines.append(f"Scenario B accuracy (100-sample adaptation): {acc_B*100:.2f}%")
        log_lines.append(f"Absolute accuracy delta (B - A):            {delta*100:+.2f} percentage points")
        log_lines.append(f"Relative improvement:                        {rel_improvement:+.2f}%")
        log_lines.append("")
        log_lines.append("Per-class F1 delta (B - A):")
        for i, cname in enumerate(CLASS_NAMES):
            f1_delta = metrics_B_remain['f1_per_class'][i] - metrics_A_remain['f1_per_class'][i]
            log_lines.append(f"  {cname:15s} F1 delta = {f1_delta:+.4f}")
        log_lines.append("")
        log_lines.append("McNemar's test (paired, continuity-corrected):")
        log_lines.append(f"  Samples where A correct & B wrong (n01): {n01}")
        log_lines.append(f"  Samples where A wrong & B correct (n10): {n10}")
        log_lines.append(f"  Chi-square statistic: {stat:.4f}")
        log_lines.append(f"  p-value: {p_value:.6f}" if not np.isnan(p_value) else "  p-value: N/A (scipy not available)")
        significance = "statistically significant (p < 0.05)" if (not np.isnan(p_value) and p_value < 0.05) else "not statistically significant at alpha=0.05"
        log_lines.append(f"  -> Difference is {significance}")
        log_lines.append("")
        log_lines.append("=" * 70)
        log_lines.append("")

    report_path = os.path.join(REPORT_DIR, f"Bandit_TrainOn_{train_id}.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(log_lines))

    print(f"\n*** FULL BENCHMARK REPORT SAVED: {report_path} ***")
    return report_path


if __name__ == "__main__":
    for train_id in DATASET_FOLDERS:
        run_cross_dataset_bandit_experiment(train_id)