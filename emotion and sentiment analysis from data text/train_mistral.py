import os
from huggingface_hub import snapshot_download

# Env: HF_TOKEN
REPO_ID = "malhajar/Mistral-7B-Instruct-v0.2-turkish"
LOCAL_DIR = "models/mistral_base"
os.environ.setdefault("HF_TOKEN", "")

def download_model():
    os.makedirs("models", exist_ok=True)
    path = snapshot_download(
        repo_id=REPO_ID,
        local_dir=LOCAL_DIR,
        token=os.environ["HF_TOKEN"],
        local_dir_use_symlinks=False,  # Windows uyumu
    )
    print(f"İndirildi: {path}")

if __name__ == "__main__":
    download_model()
    # Eğitimi Colab’de yaptın; burada sadece indirme var.
    # Train kısmı (yorum):
    # from transformers import ...
    # def train():
    #     pass
