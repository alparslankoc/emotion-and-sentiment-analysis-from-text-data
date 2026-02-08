# backend_app.py
import os
import re
import time
import gc
import traceback
import threading
from typing import Dict, Any, List, Tuple

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel

# =========================
# GLOBALS / LOCKS
# =========================
PREDICT_LOCK = threading.Lock()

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

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS_CONFIG: Dict[str, Dict[str, Any]] = {
    "berturk": {
        "display_name": "BERTurk (SequenceClassifier)",
        "type": "cls",
        "path": r"models/berturk_emotion",
        "max_len": 128,
    },
    "electra": {
        "display_name": "ELECTRA-small (SequenceClassifier)",
        "type": "cls",
        "path": r"models/electra_emotion",
        "max_len": 128,
    },
    "mistral": {
        "display_name": "Mistral-7B QLoRA (CausalLM+Adapter)",
        "type": "llm",
        "base_path": r"models/mistral_base",
        "adapter_path": r"models/mistral_emotion_adapter",
        "max_len": 384,
        "max_new_tokens": 8,
    },
    "llama": {
        "display_name": "LLaMA-3-8B QLoRA (CausalLM+Adapter)",
        "type": "llm",
        "base_path": r"models/llama_base",
        "adapter_path": r"models/llama3tr_emotion_adapter",
        "max_len": 384,
        "max_new_tokens": 8,
    },
}

# =========================
# PROMPT (LLM)
# =========================
def build_prompt(text: str) -> str:
    return f"""Aşağıdaki metnin duygusunu sınıf ID olarak döndür.

Sınıflar:
0: mutluluk
1: üzüntü
2: öfke
3: korku
4: yalnızlık
5: suçluluk
6: utanç
7: enerjik
8: bitkin

Metin:
\"\"\"{text}\"\"\"

Sadece ID'yi yaz.
"""

def extract_id(generated_part: str) -> int:
    m = re.search(r"\b([0-8])\b", generated_part)
    if not m:
        return -1
    return int(m.group(1))

# =========================
# LOADER / CACHE
# =========================
class ModelBundle:
    def __init__(self, tokenizer, model, model_type: str, cfg: Dict[str, Any]):
        self.tokenizer = tokenizer
        self.model = model
        self.model_type = model_type
        self.cfg = cfg

MODEL_CACHE: Dict[str, ModelBundle] = {}

def _ensure_exists(path: str, key: str):
    if not os.path.exists(path):
        raise HTTPException(status_code=400, detail=f"[{key}] path bulunamadı: {path}")

def load_model(model_key: str) -> ModelBundle:
    if model_key in MODEL_CACHE:
        return MODEL_CACHE[model_key]

    if model_key not in MODELS_CONFIG:
        raise HTTPException(status_code=404, detail=f"Bilinmeyen model_key: {model_key}")

    cfg = MODELS_CONFIG[model_key]
    mtype = cfg["type"]

    if mtype == "cls":
        model_dir = cfg["path"]
        _ensure_exists(model_dir, model_key)

        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)

        if DEVICE == "cuda":
            model = model.to("cuda")
        model.eval()

        bundle = ModelBundle(tok, model, "cls", cfg)
        MODEL_CACHE[model_key] = bundle
        return bundle

    if mtype == "llm":
        base_path = cfg["base_path"]
        adapter_path = cfg["adapter_path"]
        _ensure_exists(base_path, model_key + ":base")
        _ensure_exists(adapter_path, model_key + ":adapter")

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        tok = AutoTokenizer.from_pretrained(base_path, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        device_map = {"": 0} if DEVICE == "cuda" else "cpu"

        base = AutoModelForCausalLM.from_pretrained(
            base_path,
            quantization_config=bnb_cfg,
            device_map=device_map,
            torch_dtype=torch.bfloat16,
        )

        model = PeftModel.from_pretrained(base, adapter_path)
        model.eval()

        bundle = ModelBundle(tok, model, "llm", cfg)
        MODEL_CACHE[model_key] = bundle
        return bundle

    raise HTTPException(status_code=500, detail="Geçersiz model tipi")

# =========================
# LLM CONFIDENCE (candidate log-likelihood)
# =========================
@torch.inference_mode()
def score_id_candidates(
    tok,
    model,
    prompt: str,
    candidates: List[str] = None,
    max_prompt_len: int = 384
) -> Tuple[int, float, List[float]]:
    if candidates is None:
        candidates = [str(i) for i in range(9)]

    enc_prompt = tok(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_len,
        padding=False,
    )
    enc_prompt = {k: v.to(model.device) for k, v in enc_prompt.items()}

    prompt_ids = enc_prompt["input_ids"]
    prompt_attn = enc_prompt.get("attention_mask", torch.ones_like(prompt_ids))

    scores: List[float] = []

    for c in candidates:
        forms = [c, " " + c, "\n" + c]
        best_form_score = None

        for f in forms:
            enc_c = tok(f, add_special_tokens=False, return_tensors="pt")
            enc_c = {k: v.to(model.device) for k, v in enc_c.items()}
            cand_ids = enc_c["input_ids"]
            if cand_ids.numel() == 0:
                continue

            input_ids = torch.cat([prompt_ids, cand_ids], dim=1)
            attn = torch.cat([prompt_attn, torch.ones_like(cand_ids)], dim=1)

            out = model(input_ids=input_ids, attention_mask=attn)
            logits = out.logits  # (1, T, V)

            L = cand_ids.shape[1]
            cand_logits = logits[:, -L-1:-1, :]  # (1, L, V)
            log_probs = torch.log_softmax(cand_logits, dim=-1)

            token_logp = log_probs.gather(2, cand_ids.unsqueeze(-1)).squeeze(-1)  # (1, L)
            score = float(token_logp.sum().item())

            if best_form_score is None or score > best_form_score:
                best_form_score = score

        if best_form_score is None:
            best_form_score = -1e9
        scores.append(best_form_score)

    scores_t = torch.tensor(scores, device="cpu", dtype=torch.float32)
    probs = torch.softmax(scores_t, dim=0).tolist()

    best_idx = int(torch.argmax(scores_t).item())
    best_id = best_idx
    best_conf = float(probs[best_idx])
    return best_id, best_conf, probs

# =========================
# PREDICT
# =========================
@torch.inference_mode()
def predict_with_bundle(bundle: ModelBundle, text: str) -> Dict[str, Any]:
    t0 = time.time()

    if bundle.model_type == "cls":
        tok = bundle.tokenizer
        model = bundle.model

        enc = tok(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=bundle.cfg.get("max_len", 128),
        )
        enc = {k: v.to(model.device) for k, v in enc.items()}

        out = model(**enc)
        probs = torch.softmax(out.logits, dim=-1)[0]
        pred_id = int(torch.argmax(probs).item())
        score = float(probs[pred_id].item())

        probs_list = [{"label": ID2LABEL[i], "p": float(probs[i].item())} for i in range(len(LABEL_LIST))]
        probs_list.sort(key=lambda x: x["p"], reverse=True)

        dt_ms = (time.time() - t0) * 1000.0
        return {
            "pred_id": pred_id,
            "label": ID2LABEL[pred_id],
            "confidence": score,
            "latency_ms": round(dt_ms, 2),
            "probs_top3": probs_list[:3],
        }

    if bundle.model_type == "llm":
        tok = bundle.tokenizer
        model = bundle.model
        prompt = build_prompt(text)

        # 1) generate
        inp = tok(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=bundle.cfg.get("max_len", 384),
        )
        inp = {k: v.to(model.device) for k, v in inp.items()}

        out = model.generate(
            **inp,
            max_new_tokens=bundle.cfg.get("max_new_tokens", 8),
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )

        dec = tok.decode(out[0], skip_special_tokens=True)
        gen_part = dec[len(prompt):].strip()
        raw_generation = gen_part[:200]
        gen_id = extract_id(gen_part)

        # 2) confidence via log-likelihood scoring
        best_id, best_conf, probs = score_id_candidates(
            tok=tok,
            model=model,
            prompt=prompt,
            candidates=[str(i) for i in range(9)],
            max_prompt_len=bundle.cfg.get("max_len", 384),
        )

        note = {}
        if gen_id < 0:
            pred_id = best_id
            conf = best_conf
            note["error"] = "ID parse edilemedi, logits-scoring fallback kullanıldı"
        else:
            pred_id = gen_id
            conf = float(probs[gen_id])
            if gen_id != best_id:
                note["mismatch"] = {"generated_pred": gen_id, "loglik_best": best_id}

        probs_list = [{"label": ID2LABEL[i], "p": float(probs[i])} for i in range(9)]
        probs_list.sort(key=lambda x: x["p"], reverse=True)

        dt_ms = (time.time() - t0) * 1000.0
        result = {
            "pred_id": pred_id,
            "label": ID2LABEL[pred_id],
            "confidence": conf,
            "latency_ms": round(dt_ms, 2),
            "raw_generation": raw_generation,
            "probs_top3": probs_list[:3],
        }
        if note:
            result["note"] = note
        return result

    raise HTTPException(status_code=500, detail="Geçersiz bundle tipi")

# =========================
# FASTAPI
# =========================
app = FastAPI(title="Emotion Model Backend", version="1.4")

# CORS (frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    model_key: str
    text: str

@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE}

@app.get("/models")
def list_models():
    return [{"model_key": k, "name": v["display_name"], "type": v["type"]} for k, v in MODELS_CONFIG.items()]

@app.post("/predict")
def predict(req: PredictRequest):
    # ✅ aynı anda 2 request gelirse (özellikle React double-call / hızlı tıklama) LLM'ler kilitlenebiliyor
    with PREDICT_LOCK:
        try:
            if not req.model_key or req.model_key not in MODELS_CONFIG:
                raise HTTPException(status_code=400, detail=f"Geçersiz model_key: {req.model_key}")

            if not req.text or not req.text.strip():
                raise HTTPException(status_code=400, detail="text boş olamaz")

            bundle = load_model(req.model_key)
            result = predict_with_bundle(bundle, req.text.strip())

            return {
                "model_key": req.model_key,
                "model_name": MODELS_CONFIG[req.model_key]["display_name"],
                "input": req.text.strip(),
                "result": result,
            }

        except HTTPException:
            raise
        except Exception as e:
            print("\n[ERROR]", repr(e))
            print(traceback.format_exc())

            # toparlama
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

            raise HTTPException(status_code=500, detail=f"Internal error: {type(e).__name__}")
