import os
import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    set_seed,
)

st.set_page_config(
    page_title="Fake News Detection with BERT",
    page_icon="📰",
    layout="wide",
)

MODEL_NAME = "bert-base-uncased"
DEFAULT_MODEL_DIR = "saved_bert_fake_news"
DEFAULT_DATA_DIR = "data"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def init_session_state():
    defaults = {
        "model": None,
        "tokenizer": None,
        "trainer": None,
        "metrics": None,
        "cm": None,
        "page_message": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session_state()

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def find_file(root_dir: str, target_names: list[str]) -> Optional[str]:
    root = Path(root_dir)
    if not root.exists():
        return None

    targets = {name.lower() for name in target_names}
    for path in root.rglob("*"):
        if path.is_file() and path.name.lower() in targets:
            return str(path)
    return None


def infer_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    cols = {c.lower().strip(): c for c in df.columns}

    title_candidates = ["title", "headline", "news_title", "article_title"]
    text_candidates = ["text", "content", "article", "body", "news", "article_text"]

    title_col = next((cols[c] for c in title_candidates if c in cols), None)
    text_col = next((cols[c] for c in text_candidates if c in cols), None)
    return title_col, text_col


@st.cache_data(show_spinner=False)
def load_dataset(data_dir: str) -> pd.DataFrame:
    true_path = find_file(data_dir, ["True.csv", "true.csv"])
    fake_path = find_file(data_dir, ["Fake.csv", "fake.csv"])

    if true_path is None or fake_path is None:
        raise FileNotFoundError(
            f"Could not find True.csv and Fake.csv inside: {data_dir}\n"
            "Expected structure:\n"
            "data/True.csv\n"
            "data/Fake.csv"
        )

    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)

    true_title_col, true_text_col = infer_columns(true_df)
    fake_title_col, fake_text_col = infer_columns(fake_df)

    if true_text_col is None or fake_text_col is None:
        raise ValueError(
            "Could not infer the text column. Please make sure the CSV has a text/content/article column."
        )

    def build_text(df: pd.DataFrame, title_col: Optional[str], text_col: str) -> pd.DataFrame:
        out = df.copy()
        if title_col is not None:
            out["combined_text"] = (
                out[title_col].fillna("").astype(str) + " " + out[text_col].fillna("").astype(str)
            )
        else:
            out["combined_text"] = out[text_col].fillna("").astype(str)

        out["combined_text"] = out["combined_text"].apply(clean_text)
        return out[["combined_text"]].copy()

    true_df2 = build_text(true_df, true_title_col, true_text_col)
    fake_df2 = build_text(fake_df, fake_title_col, fake_text_col)

    true_df2["label"] = 1
    fake_df2["label"] = 0

    df = pd.concat([true_df2, fake_df2], ignore_index=True)
    df = df.dropna()
    df = df[df["combined_text"].str.len() > 20].copy()
    df = df.drop_duplicates(subset=["combined_text"]).copy()
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    return df


def sample_balanced(df: pd.DataFrame, frac: float) -> pd.DataFrame:
    if frac >= 1.0:
        return df.copy()

    sampled_parts = []
    for label in sorted(df["label"].unique()):
        group = df[df["label"] == label]
        n = max(1, int(len(group) * frac))
        sampled_parts.append(group.sample(n=n, random_state=42))

    sampled = pd.concat(sampled_parts, ignore_index=True)
    sampled = sampled.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return sampled


def make_splits(df: pd.DataFrame, test_size: float = 0.15, val_size: float = 0.15):
    if test_size + val_size >= 0.5:
        raise ValueError("test_size + val_size should be less than 0.5")

    train_df, temp_df = train_test_split(
        df,
        test_size=test_size + val_size,
        random_state=42,
        stratify=df["label"],
    )

    relative_test_size = test_size / (test_size + val_size)

    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        random_state=42,
        stratify=temp_df["label"],
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


@st.cache_resource(show_spinner=False)
def load_tokenizer():
    return BertTokenizerFast.from_pretrained(MODEL_NAME)


def tokenize_texts(tokenizer, texts, max_length=256):
    return tokenizer(
        list(texts),
        truncation=True,
        padding=False,
        max_length=max_length,
    )


class NewsDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels.astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits = eval_pred.predictions
    labels = eval_pred.label_ids
    preds = np.argmax(logits, axis=1)

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="binary",
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        weight = None
        if self.class_weights is not None:
            weight = self.class_weights.to(logits.device)

        loss_fct = torch.nn.CrossEntropyLoss(weight=weight)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))

        return (loss, outputs) if return_outputs else loss


def plot_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)

    classes = ["Fake", "Real"]
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    return fig


def has_saved_model_files(output_dir: str) -> bool:
    if not os.path.isdir(output_dir):
        return False

    files = {f.lower() for f in os.listdir(output_dir)}
    has_config = "config.json" in files
    has_weights = "model.safetensors" in files or "pytorch_model.bin" in files
    has_tokenizer = (
        "tokenizer.json" in files
        or "vocab.txt" in files
        or "tokenizer_config.json" in files
    )
    return has_config and has_weights and has_tokenizer


def load_trained_model(output_dir: str):
    if not has_saved_model_files(output_dir):
        return None, None

    try:
        tokenizer = BertTokenizerFast.from_pretrained(output_dir)
        model = BertForSequenceClassification.from_pretrained(output_dir)
        return model, tokenizer
    except Exception:
        return None, None


def save_model(trainer, tokenizer, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)


def predict_text(model, tokenizer, text, max_length=256):
    model.eval()

    try:
        device = next(model.parameters()).device
    except Exception:
        device = DEVICE

    encoded = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)
        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]

    pred = int(np.argmax(probs))
    label = "Real" if pred == 1 else "Fake"
    confidence = float(np.max(probs))
    return label, confidence, probs


def safe_to_device(model):
    try:
        return model.to(DEVICE)
    except Exception:
        return model

st.sidebar.title("Fake News BERT App")

page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Dataset", "Train & Evaluate", "Predict", "About"],
)

data_dir = st.sidebar.text_input("Dataset folder", value=DEFAULT_DATA_DIR)
model_dir = st.sidebar.text_input("Saved model folder", value=DEFAULT_MODEL_DIR)

sample_frac = st.sidebar.slider(
    "Training subset size",
    min_value=0.1,
    max_value=1.0,
    value=1.0,
    step=0.05,
    help="Use 1.0 for final evaluation. Lower values are only for quick demos.",
)

test_size = st.sidebar.slider(
    "Test split size",
    min_value=0.1,
    max_value=0.3,
    value=0.15,
    step=0.05,
)

val_size = st.sidebar.slider(
    "Validation split size",
    min_value=0.1,
    max_value=0.3,
    value=0.15,
    step=0.05,
)

epochs = st.sidebar.slider("Epochs", 1, 5, 3)
batch_size = st.sidebar.selectbox("Batch size", [4, 8, 16], index=1)
learning_rate = st.sidebar.selectbox("Learning rate", [2e-5, 3e-5, 5e-5], index=0)
max_length = st.sidebar.selectbox("Max token length", [128, 256, 384], index=1)

train_button = st.sidebar.button("Train / Retrain BERT Model", type="primary")
load_button = st.sidebar.button("Load Saved Model")

st.sidebar.write(f"**Device:** {DEVICE}")

def render_overview():
    st.title("📰 Fake News Detection Using BERT")
    st.write(
        "This mini-project fine-tunes **BERT** for binary classification of news articles as **Fake** or **Real**."
    )
    st.write(
        "The app loads the dataset, cleans and combines title + text, removes duplicates, splits into train/validation/test sets, "
        "trains a class-weighted BERT model, and then predicts on user input."
    )
    st.info(
        "Use the sidebar to move between pages. Train the model first, then test predictions in the Predict page."
    )


def render_dataset():
    st.header("Dataset")
    try:
        df = load_dataset(data_dir)
        sampled_df = sample_balanced(df, sample_frac)

        c1, c2, c3 = st.columns(3)
        c1.metric("Total rows", len(df))
        c2.metric("Rows used now", len(sampled_df))
        c3.metric("Classes", 2)

        st.write("Label mapping: **0 = Fake**, **1 = Real**")
        st.dataframe(sampled_df.head(10), use_container_width=True)

        counts = sampled_df["label"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["Fake", "Real"], [counts.get(0, 0), counts.get(1, 0)])
        ax.set_title("Class Distribution")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    except Exception as e:
        st.error(str(e))


def render_train_and_evaluate():
    st.header("Train & Evaluate")

    st.write(
        "This page trains the BERT model, evaluates it on a validation set, and then checks final performance on a held-out test set."
    )

    try:
        df = load_dataset(data_dir)
        sampled_df = sample_balanced(df, sample_frac)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total rows", len(df))
        c2.metric("Rows used", len(sampled_df))
        c3.metric("Device", "CUDA" if torch.cuda.is_available() else "CPU")
        c4.metric("Saved model", "Yes" if has_saved_model_files(model_dir) else "No")

        st.subheader("Training configuration")
        config_cols = st.columns(4)
        config_cols[0].write(f"**Epochs:** {epochs}")
        config_cols[1].write(f"**Batch size:** {batch_size}")
        config_cols[2].write(f"**Learning rate:** {learning_rate}")
        config_cols[3].write(f"**Max length:** {max_length}")

        st.subheader("Current dataset preview")
        st.dataframe(sampled_df.head(8), use_container_width=True)

        counts = sampled_df["label"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["Fake", "Real"], [counts.get(0, 0), counts.get(1, 0)])
        ax.set_title("Class Distribution")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    except Exception as e:
        st.error(f"Dataset could not be loaded: {e}")
        return

    st.subheader("Actions")
    st.caption("Use the buttons in the sidebar, or use the status panel below after training.")

    left, right = st.columns(2)

    with left:
        st.markdown("### Train / Retrain")
        st.write("Click the sidebar button **Train / Retrain BERT Model** to start training.")

    with right:
        st.markdown("### Load saved model")
        st.write("Click the sidebar button **Load Saved Model** to load a previously saved checkpoint.")

    st.divider()

    st.subheader("Model status")

    if st.session_state.model is not None and st.session_state.tokenizer is not None:
        st.success("A model is currently loaded in session.")
    else:
        st.info("No model is currently loaded in session.")

    if st.session_state.metrics is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{st.session_state.metrics['accuracy']:.4f}")
        m2.metric("Precision", f"{st.session_state.metrics['precision']:.4f}")
        m3.metric("Recall", f"{st.session_state.metrics['recall']:.4f}")
        m4.metric("F1 Score", f"{st.session_state.metrics['f1']:.4f}")

        if st.session_state.cm is not None:
            st.pyplot(plot_confusion_matrix(st.session_state.cm))
    else:
        st.warning("No evaluation results yet. Train the model to display metrics here.")

    if st.session_state.page_message:
        st.success(st.session_state.page_message)

    if train_button:
        try:
            set_seed(42)

            df = load_dataset(data_dir)
            sampled_df = sample_balanced(df, sample_frac)

            train_df, val_df, test_df = make_splits(
                sampled_df,
                test_size=test_size,
                val_size=val_size,
            )

            tokenizer = load_tokenizer()

            train_enc = tokenize_texts(tokenizer, train_df["combined_text"], max_length=max_length)
            val_enc = tokenize_texts(tokenizer, val_df["combined_text"], max_length=max_length)
            test_enc = tokenize_texts(tokenizer, test_df["combined_text"], max_length=max_length)

            train_dataset = NewsDataset(train_enc, train_df["label"])
            val_dataset = NewsDataset(val_enc, val_df["label"])
            test_dataset = NewsDataset(test_enc, test_df["label"])

            model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
            model = safe_to_device(model)

            data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

            counts = train_df["label"].value_counts().to_dict()
            total = len(train_df)
            class_weights = torch.tensor(
                [
                    total / (2.0 * counts.get(0, 1)),
                    total / (2.0 * counts.get(1, 1)),
                ],
                dtype=torch.float,
            )

            training_args = TrainingArguments(
                output_dir=model_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                learning_rate=learning_rate,
                weight_decay=0.01,

                eval_strategy="epoch",
                save_strategy="epoch",
                logging_strategy="steps",   # ✅ IMPORTANT
                logging_steps=10,           # ✅ SHOW PROGRESS

                load_best_model_at_end=True,
                metric_for_best_model="f1",
                greater_is_better=True,

                save_total_limit=1,
                report_to="none",

                fp16=torch.cuda.is_available(),
                dataloader_num_workers=0,   # ✅ IMPORTANT (fix freeze)
            )

            trainer = WeightedTrainer(
                class_weights=class_weights,
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                data_collator=data_collator,
                compute_metrics=compute_metrics,
            )   

            st.write("🚀 Training started...")

            train_output = trainer.train()

            st.write("✅ Training finished")
            st.write(train_output)

            save_model(trainer, tokenizer, model_dir)

            test_metrics, cm, _, _ = trainer_predict_and_metrics(trainer, test_dataset)

            st.session_state.trainer = trainer
            st.session_state.model = trainer.model
            st.session_state.tokenizer = tokenizer
            st.session_state.metrics = test_metrics
            st.session_state.cm = cm

            st.success("Training complete and model saved.")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{test_metrics['accuracy']:.4f}")
            m2.metric("Precision", f"{test_metrics['precision']:.4f}")
            m3.metric("Recall", f"{test_metrics['recall']:.4f}")
            m4.metric("F1 Score", f"{test_metrics['f1']:.4f}")

            st.pyplot(plot_confusion_matrix(cm))

            y_true = trainer.predict(test_dataset).label_ids
            y_pred = np.argmax(trainer.predict(test_dataset).predictions, axis=1)
            st.text("Classification Report")
            st.code(
                classification_report(
                    y_true,
                    y_pred,
                    target_names=["Fake", "Real"],
                    zero_division=0,
                )
            )

        except Exception as e:
            st.error(f"Training failed: {e}")

    if st.session_state.metrics is not None:
        st.subheader("Last Evaluation")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{st.session_state.metrics['accuracy']:.4f}")
        m2.metric("Precision", f"{st.session_state.metrics['precision']:.4f}")
        m3.metric("Recall", f"{st.session_state.metrics['recall']:.4f}")
        m4.metric("F1 Score", f"{st.session_state.metrics['f1']:.4f}")

        if st.session_state.cm is not None:
            st.pyplot(plot_confusion_matrix(st.session_state.cm))


def trainer_predict_and_metrics(trainer, test_dataset):
    preds = trainer.predict(test_dataset)
    y_true = preds.label_ids
    y_pred = np.argmax(preds.predictions, axis=1)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )[0],
        "recall": precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )[1],
        "f1": precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )[2],
    }
    cm = confusion_matrix(y_true, y_pred)
    return metrics, cm, y_true, y_pred


def render_predict():
    st.header("Predict")

    if st.session_state.model is None or st.session_state.tokenizer is None:
        model, tokenizer = load_trained_model(model_dir)
        if model is not None and tokenizer is not None:
            st.session_state.model = safe_to_device(model)
            st.session_state.tokenizer = tokenizer

    if st.session_state.model is None or st.session_state.tokenizer is None:
        st.warning("Train the model first, then use this page for prediction.")
        return

    title = st.text_input(
        "Article title",
        value="The Federal Reserve kept interest rates unchanged after its latest meeting.",
    )
    body = st.text_area(
        "Article text",
        value=(
            "The Federal Reserve said it would keep interest rates unchanged and continue "
            "monitoring inflation and employment data before making further decisions."
        ),
        height=180,
    )

    input_text = clean_text(title + " " + body)

    if st.button("Predict", type="primary"):
        try:
            label, confidence, probs = predict_text(
                st.session_state.model,
                st.session_state.tokenizer,
                input_text,
                max_length=max_length,
            )

            st.success(f"Prediction: **{label}**")
            st.write(f"Confidence: **{confidence:.4f}**")
            st.write(
                {
                    "Fake probability": float(probs[0]),
                    "Real probability": float(probs[1]),
                }
            )
        except Exception as e:
            st.error(f"Prediction failed: {e}")


def render_about():
    st.header("About")
    st.write(
        "This app uses a BERT-based classifier for fake news detection, with class-weighted training, "
        "duplicate removal, and separate train/validation/test splits for more realistic evaluation."
    )
    st.write(
        "It is designed for a mini-project demo and presentation workflow."
    )


if page == "Overview":
    render_overview()
elif page == "Dataset":
    render_dataset()
elif page == "Train & Evaluate":
    render_train_and_evaluate()
elif page == "Predict":
    render_predict()