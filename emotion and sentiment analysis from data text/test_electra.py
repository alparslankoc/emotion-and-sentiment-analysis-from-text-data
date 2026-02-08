# test_electra.py

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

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

MODEL_DIR = "models/electra_emotion"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

def predict_emotion(text: str):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        pred_id = int(torch.argmax(probs, dim=-1))
        return LABEL_LIST[pred_id], float(probs[0][pred_id])

if __name__ == "__main__":
    sentences = [
        "Bugün hiçbir şey yapmak istemiyorum, kendimi inanılmaz bitkin hissediyorum.",
        "Arkadaşlarımla akşam dışarı çıkacağım için bütün gün enerjik ve heyecanlıydım.",
        "Geçmişte yaptığım hataları düşündükçe yüzümde utançla bir sıcaklık yükseldi."
    ]

    for s in sentences:
        label, score = predict_emotion(s)
        print(f"Metin: {s}\n→ Tahmin: {label} (güven: {score:.2f})\n")
