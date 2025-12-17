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
    model_save_dir="../models/xray_t5_findings_20ep",
    batch_size=4,
    max_text_length=256,
    num_epochs=20,
    lr=3e-5,               # smaller LR for end-to-end training
    log_every=50,
    resume_model=None, 
):
    os.makedirs(model_save_dir, exist_ok=True)

    # 1. Device
    device = get_device()
    print("Using device:", device)

    # 2. Dataset & train/val split
    hf_dataset = load_dataset(
        "ykumards/open-i",
        split="train",
        cache_dir="data/openi_cache",
    )

    split_dataset = hf_dataset.train_test_split(
        test_size=0.2,
        seed=42,
    )
    hf_train = split_dataset["train"]
    hf_val = split_dataset["test"]

    print(f"Train samples: {len(hf_train)}, Val samples: {len(hf_val)}")

    # 3. Tokenizer
    tokenizer = T5Tokenizer.from_pretrained("t5-small")

    # 4. Datasets
    train_dataset = XRayReportDataset(
        hf_dataset=hf_train,
        tokenizer=tokenizer,
        max_text_length=max_text_length,
    )

    val_dataset = XRayReportDataset(
        hf_dataset=hf_val,
        tokenizer=tokenizer,
        max_text_length=max_text_length,
    )

    # 5. DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    # 6. Model: END-TO-END TRAINING (CNN NOT FROZEN)
    if resume_model is not None:
        print("Resuming training from loaded checkpoint...")
        model = resume_model
    else:
        print("Starting new training...")
        model = XRayReportGenerator(
            image_feature_dim=512,
            text_model_name="t5-small",
            pretrained_cnn=True,
            freeze_cnn=False,
            freeze_t5_encoder=False,
        ).to(device)

    # 7. Optimizer
    optimizer = AdamW(model.parameters(), lr=lr)

    # 8. Training loop with validation
    global_step = 0
    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        print(f"\n===== Epoch {epoch + 1}/{num_epochs} =====")
        running_loss = 0.0

        # --- TRAIN ---
        model.train()
        for batch_idx, batch in enumerate(train_loader):
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            global_step += 1

            if global_step % log_every == 0:
                avg_loss = running_loss / log_every
                print(f"Step {global_step}, train avg loss: {avg_loss:.4f}")
                running_loss = 0.0

        # --- VALIDATION ---
        model.eval()
        val_loss_total = 0.0
        val_steps = 0

        with torch.no_grad():
            for batch in val_loader:
                pixel_values = batch["pixel_values"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss

                val_loss_total += loss.item()
                val_steps += 1

        avg_val_loss = val_loss_total / max(val_steps, 1)
        print(f"Epoch {epoch + 1} validation loss: {avg_val_loss:.4f}")

        # Save epoch checkpoint
        epoch_path = os.path.join(model_save_dir, f"epoch_{epoch + 1}.pt")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch + 1,
                "val_loss": avg_val_loss,
            },
            epoch_path,
        )
        print(f"Saved checkpoint to {epoch_path}")

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = os.path.join(model_save_dir, "best_model.pt")
            torch.save(model.state_dict(), best_path)
            print(f"New best model saved to {best_path} (val_loss={best_val_loss:.4f})")

    # Save final model
    final_path = os.path.join(model_save_dir, "final_model.pt")
    torch.save(model.state_dict(), final_path)
    print(f"\nTraining done. Final model saved to {final_path}")


if __name__ == "__main__":
    train()
