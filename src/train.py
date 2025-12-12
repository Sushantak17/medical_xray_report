import os
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW

from datasets import load_dataset
from transformers import T5Tokenizer

from src.xray_dataset import XRayReportDataset
from src.model import XRayReportGenerator


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def train(
    model_save_dir="models/xray_t5",
    batch_size=4,
    max_text_length=128,
    num_epochs=1,
    lr=1e-4,
    log_every=50,
):
    os.makedirs(model_save_dir, exist_ok=True)

    # 1. Device
    device = get_device()
    print("Using device:", device)

    # 2. Dataset (Hugging Face, local cache)
    hf_dataset = load_dataset(
        "ykumards/open-i",
        split="train",
        cache_dir="data/openi_cache",
    )

    # 3. Tokenizer
    tokenizer = T5Tokenizer.from_pretrained("t5-small")

    # 4. Our PyTorch dataset
    xray_dataset = XRayReportDataset(
        hf_dataset=hf_dataset,
        tokenizer=tokenizer,
        max_text_length=max_text_length,
    )

    # 5. DataLoader
    dataloader = DataLoader(
        xray_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,   # set >0 if you want faster loading
    )

    # 6. Model
    model = XRayReportGenerator(
        image_feature_dim=512,
        text_model_name="t5-small",
        pretrained_cnn=False,
        freeze_cnn=False,
        freeze_t5_encoder=False,
    ).to(device)

    # 7. Optimizer
    optimizer = AdamW(model.parameters(), lr=lr)

    # 8. Training loop
    global_step = 0
    model.train()

    for epoch in range(num_epochs):
        print(f"\n===== Epoch {epoch + 1}/{num_epochs} =====")
        running_loss = 0.0

        for batch_idx, batch in enumerate(dataloader):
            pixel_values = batch["pixel_values"].to(device)      # [B, 3, 224, 224]
            labels = batch["labels"].to(device)                  # [B, seq_len]

            optimizer.zero_grad()

            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            global_step += 1

            if global_step % log_every == 0:
                avg_loss = running_loss / log_every
                print(f"Step {global_step}, avg loss: {avg_loss:.4f}")
                running_loss = 0.0

        # Save checkpoint at the end of each epoch
        epoch_path = os.path.join(model_save_dir, f"epoch_{epoch + 1}.pt")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch + 1,
            },
            epoch_path,
        )
        print(f"Saved checkpoint to {epoch_path}")

    # Save final model (for inference)
    final_path = os.path.join(model_save_dir, "final_model.pt")
    torch.save(model.state_dict(), final_path)
    print(f"\nTraining done. Final model saved to {final_path}")


if __name__ == "__main__":
    train()
