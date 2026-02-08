# test_berturk.py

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

MODEL_DIR = "models/berturk_emotion"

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
        "Bugün güneşli havada yürürken içimde tarif edilemez bir sevinç oluştu.",
        "Kimse aramayınca bütün gün kendimi çok yalnız hissettim.",
        "Sınavdan beklediğimden çok daha düşük not alınca sinirden delirdim.",
        "Gecenin bir yarısı tek başıma yürürken içimi tuhaf bir korku kapladı.",
        "Yapmamam gereken bir şeyi yaptım ve bütün gün suçluluk hissettim."
    ]

    for s in sentences:
        label, score = predict_emotion(s)
        print(f"Metin: {s}\n→ Tahmin: {label} (güven: {score:.2f})\n")
