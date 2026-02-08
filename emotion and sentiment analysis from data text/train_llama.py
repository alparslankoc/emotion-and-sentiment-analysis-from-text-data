import os
from huggingface_hub import snapshot_download

# Env: HF_TOKEN (gated repo)
REPO_ID = "Metin/LLaMA-3-8B-Instruct-TR-DPO"
LOCAL_DIR = "models/llama_base"
os.environ.setdefault("HF_TOKEN", "")

def download_model():
    os.makedirs("models", exist_ok=True)
    path = snapshot_download(
        repo_id=REPO_ID,
        local_dir=LOCAL_DIR,
        token=os.environ["HF_TOKEN"],
        local_dir_use_symlinks=False,
    )
    print(f"İndirildi: {path}")

if __name__ == "__main__":
    download_model()
    # Eğitimi Colab’de yaptın; burada sadece indirme var.
    # Train kısmı (yorum):
    # from transformers import ...
    # def train():
    #     pass
