# train_berturk.py

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import evaluate


# 9 duyguluk label listesi
LABEL_LIST = [
    "mutluluk",
    "üzüntü",
    "öfke",
    "korku",
    "yalnızlık",
    "suçluluk",
    "utanç",
    "enerjik",
    "bitkin",
]
LABEL2ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL = {i: l for i, l in enumerate(LABEL_LIST)}

# Yollar
DATA_PATH = "data/anı_dataset.xlsx"
OUTPUT_DIR = "models/berturk_emotion"
MODEL_NAME = "dbmdz/bert-base-turkish-cased"

# Hyperparametreler
MAX_LENGTH = 128
EPOCHS = 3
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
LEARNING_RATE = 2e-5


def load_dataset_from_excel(path: str):
    """
    Excel'den veriyi okur, train/test için HF Dataset objeleri döner.
    Beklenen sütun isimleri: 'duygu' ve 'anı'
    """
    df = pd.read_excel(path)

    if "duygu" not in df.columns or "anı" not in df.columns:
        raise ValueError("Excel'de 'duygu' ve 'anı' sütunları olmalı.")

    df = df.rename(columns={"duygu": "label", "anı": "text"})
    df = df.dropna(subset=["label", "text"])

    # Label normalize
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    # Beklenmeyen label kontrolü
    bad_labels = set(df["label"]) - set(LABEL_LIST)
    if bad_labels:
        raise ValueError(f"Bilinmeyen etiket(ler) bulundu: {bad_labels}")

    # Train / test böl
    train_df, test_df = train_test_split(
        df, test_size=0.1, random_state=42, stratify=df["label"]
    )

    train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
    test_dataset = Dataset.from_pandas(test_df.reset_index(drop=True))

    return train_dataset, test_dataset


def preprocess_examples(examples, tokenizer):
    """
    Tokenization + label -> id dönüşümü
    """
    enc = tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )
    enc["labels"] = [LABEL2ID[l] for l in examples["label"]]
    return enc


def main():
    print("[INFO] Veri seti yükleniyor...")
    train_ds, test_ds = load_dataset_from_excel(DATA_PATH)

    print("[INFO] Tokenizer ve model yükleniyor:", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Orijinal kolonları düşürerek encode
    train_enc = train_ds.map(
        lambda ex: preprocess_examples(ex, tokenizer),
        batched=True,
        remove_columns=train_ds.column_names,
    )
    test_enc = test_ds.map(
        lambda ex: preprocess_examples(ex, tokenizer),
        batched=True,
        remove_columns=test_ds.column_names,
    )

    num_labels = len(LABEL_LIST)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # Metrikler
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_metric.compute(
                predictions=preds, references=labels
            )["accuracy"],
            "f1_macro": f1_metric.compute(
                predictions=preds, references=labels, average="macro"
            )["f1"],
        }

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_enc,
        eval_dataset=test_enc,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    print("[INFO] Eğitim başlıyor (BERTurk)...")
    trainer.train()
    print("[INFO] Eğitim bitti.")

    # 🔹 Log'ları JSON olarak kaydet
    log_history_path = os.path.join(OUTPUT_DIR, "training_log.json")
    with open(log_history_path, "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Log kaydedildi: {log_history_path}")

    print("[INFO] Model kaydediliyor:", OUTPUT_DIR)
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    metrics = trainer.evaluate(test_enc)
    print("[RESULT] Test metrikleri:", metrics)


if __name__ == "__main__":
    main()
