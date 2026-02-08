import os
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HOME", str(Path(".hf_home").resolve()))
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")

ROOT = Path(__file__).resolve().parent
BASE_MODEL = (ROOT / "models" / "mistral_base").resolve()
ADAPTER_PATH = (ROOT / "models" / "mistral_emotion_adapter").resolve()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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
ID2LABEL = {i: l for i, l in enumerate(LABEL_LIST)}

def build_prompt(text: str) -> str:
    return (
        "Sen bir duygu sınıflandırma asistanısın.\n"
        "Aşağıdaki metnin duygusunu SADECE sınıf ID olarak döndür.\n\n"
        "Sınıflar:\n"
        "0: mutluluk\n"
        "1: üzüntü\n"
        "2: öfke\n"
        "3: korku\n"
        "4: yalnızlık\n"
        "5: suçluluk\n"
        "6: utanç\n"
        "7: enerjik\n"
        "8: bitkin\n\n"
        f"Metin:\n{text}\n\n"
        "Cevap (sadece ID): "
    )

_digit_re = re.compile(r"\b([0-8])\b")

def extract_id_from_generated(gen_text: str):
    raw = gen_text.strip()
    raw_first = raw.splitlines()[0].strip()

    m = _digit_re.search(raw_first)
    if m:
        return int(m.group(1)), raw_first

    m = _digit_re.search(raw)
    if m:
        return int(m.group(1)), raw

    return None, raw

def load_model():
    print("CWD:", Path.cwd())
    print("ROOT:", ROOT)
    print("HF_HOME:", os.environ.get("HF_HOME"))
    print("BASE_MODEL:", BASE_MODEL)
    print("ADAPTER_PATH:", ADAPTER_PATH)
    print("Device:", DEVICE)
    print("Torch:", torch.__version__)

    if DEVICE != "cuda":
        raise RuntimeError("CUDA görünmüyor. torch.cuda.is_available() False dönüyor.")

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    print("Tokenizer yukleniyor...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(BASE_MODEL),
        use_fast=True,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("Base model yukleniyor (4bit)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL),
        quantization_config=bnb_cfg,
        device_map="auto",
        local_files_only=True,
    )

    print("Adapter yukleniyor...")
    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_PATH),
        local_files_only=True,
    )
    model.eval()
    print("Model + Adapter hazir")
    return tokenizer, model

@torch.inference_mode()
def predict(tokenizer, model, text: str):
    prompt = build_prompt(text)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)

    out = model.generate(
        **inputs,
        max_new_tokens=1,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )

    full = tokenizer.decode(out[0], skip_special_tokens=True)
    gen_part = full[len(prompt):].strip()
    pred_id, raw = extract_id_from_generated(gen_part)

    if pred_id is None:
        out = model.generate(
            **inputs,
            max_new_tokens=4,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
        full = tokenizer.decode(out[0], skip_special_tokens=True)
        gen_part = full[len(prompt):].strip()
        pred_id, raw = extract_id_from_generated(gen_part)

    if pred_id is None:
        return None, f"COZUMLEME HATASI: {raw}", raw

    return pred_id, ID2LABEL.get(pred_id, "bilinmiyor"), raw

def all_label_tests():
    return {
        0: ["Bugün harika bir haber aldım, içim kıpır kıpır.", "Sınavdan beklediğimden yüksek aldım, çok sevindim.", "Arkadaşım sürpriz yaptı, mutluluktan uçuyorum."],
        1: ["İçime bir hüzün çöktü, her şey çok anlamsız geliyor.", "Bu akşam nedense çok üzgünüm, gözlerim doluyor.", "Kaybettiğim şeyi düşününce içim acıyor."],
        2: ["Trafikte önüme kırdı, sinirim tepeme çıktı!", "Beni sürekli oyalamaları çok öfkelendiriyor.", "Bu haksızlığa dayanamıyorum, çok kızgınım."],
        3: ["Gece tek başıma yürürken arkadan ses gelince korktum.", "Deprem olacak diye tedirginim, içim ürperiyor.", "Karşıdan köpek koşunca panikledim."],
        4: ["Bu şehirde kimsem yok, kendimi çok yalnız hissediyorum.", "Kalabalığın içinde bile yapayalnızım.", "Kimse beni anlamıyor gibi, yalnız kaldım."],
        5: ["Böyle dememeliydim, kendimi suçlu hissediyorum.", "Onu kırdım, vicdan azabı çekiyorum.", "Hata yaptım, pişmanım ve suçluyum."],
        6: ["Topluluk önünde rezil oldum, utançtan yerin dibine girdim.", "Herkes bana baktı, çok utandım.", "Yanlış bir şey söyledim, yüzüm kızardı, çok utanç vericiydi."],
        7: ["Sabah çok enerjik uyandım, her şeyi yapabilirim!", "Kendimi inanılmaz dinç ve canlı hissediyorum.", "Bugün aşırı motivasyonluyum, enerji doluyum."],
        8: ["Bugün hiç halim yok, çok bitkinim.", "O kadar yoruldum ki kollarımı kaldıramıyorum.", "Gün boyu yorgunluktan tükendim."],
    }

def run_all_label_test(tokenizer, model):
    print("\n" + "=" * 70)
    print("TUM ETIKETLERI SANITY TEST (her label için 3 örnek)")
    print("=" * 70)

    tests = all_label_tests()
    correct, total = 0, 0

    for true_id, examples in tests.items():
        for text in examples:
            pred_id, pred_label, raw = predict(tokenizer, model, text)
            ok = (pred_id == true_id)
            correct += 1 if ok else 0
            total += 1

            print("-" * 70)
            print("True :", true_id, "->", ID2LABEL[true_id])
            print("Metin:", text)
            print("Raw  :", raw)
            print("Pred :", pred_id, "->", pred_label, ("✅" if ok else "❌"))

    print("\nSonuc:", f"{correct}/{total}", f"Accuracy={correct/total:.3f}")

if __name__ == "__main__":
    tokenizer, model = load_model()

    demo_texts = [
        "Bugün çok güzel bir haber aldım, içim kıpır kıpır.",
        "Trafikte önüme kıran araba beni çok sinirlendirdi.",
        "Yalnız kaldığım bu akşamda içime bir hüzün çöktü.",
        "Sahneye çıkarken inanılmaz enerjik hissediyordum.",
        "Öyle dememeliydim, kendimi suçlu hissediyorum.",
        "Bugün hiç halim yok, çok bitkinim.",
        "Gece tek başıma yürürken arkadan ses gelince korktum.",
        "Bu şehirde tek başımayım, kendimi yalnız hissediyorum.",
        "Topluluk önünde rezil oldum, utançtan yerin dibine girdim.",
    ]

    print("\n" + "=" * 70)
    print("DEMO TEST")
    print("=" * 70)
    for t in demo_texts:
        pid, plabel, raw = predict(tokenizer, model, t)
        print("-" * 60)
        print("Metin :", t)
        print("Raw   :", raw)
        print("Tahmin:", pid, "->", plabel)

    run_all_label_test(tokenizer, model)
