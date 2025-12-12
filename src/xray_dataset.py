import io

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


class XRayReportDataset(Dataset):
    """
    PyTorch Dataset that wraps the Hugging Face Open-I dataset
    and prepares (image, impression text) pairs for our model.
    """

    def __init__(self, hf_dataset, tokenizer, max_text_length=128, use_frontal=True):
        """
        hf_dataset: Hugging Face dataset object (ykumards/open-i, split='train')
        tokenizer:  T5 (or other) tokenizer
        max_text_length: max tokens for impression text
        use_frontal: use frontal view if available, else lateral
        """
        self.dataset = hf_dataset
        self.tokenizer = tokenizer
        self.max_text_length = max_text_length
        self.use_frontal = use_frontal

        # Image transforms for the CNN encoder (ImageNet-style)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),   # resize all images to 224x224
            ImageConvertToRGB(),             # custom transform defined below
            transforms.ToTensor(),           # [0, 255] -> [0.0, 1.0], CxHxW
            transforms.Normalize(            # normalize with ImageNet stats
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        # Pre-compute indices of samples that have both:
        # - a usable image
        # - a non-empty impression
        self.valid_indices = []
        for idx, example in enumerate(self.dataset):
            img_bytes = self._get_image_bytes(example)
            text = (example.get("impression") or "").strip()
            if img_bytes is not None and text:
                self.valid_indices.append(idx)

    def __len__(self):
        return len(self.valid_indices)

    def _get_image_bytes(self, example):
        """Pick frontal if available, else lateral, else None."""
        if self.use_frontal and example["img_frontal"] is not None:
            return example["img_frontal"]
        if example["img_lateral"] is not None:
            return example["img_lateral"]
        return None

    def _bytes_to_pil(self, img_bytes):
        """Convert raw bytes to a PIL.Image."""
        return Image.open(io.BytesIO(img_bytes))

    def __getitem__(self, idx):
        # Map idx -> original dataset index
        real_idx = self.valid_indices[idx]
        example = self.dataset[real_idx]

        # ---- 1. Image ----
        img_bytes = self._get_image_bytes(example)
        image = self._bytes_to_pil(img_bytes)
        image = self.transform(image)          # tensor, shape [3, 224, 224]

        # ---- 2. Text (impression) ----
        text = example["impression"]

        encoding = self.tokenizer(
            text,
            max_length=self.max_text_length,
            padding="max_length",      # pad to max_text_length
            truncation=True,           # cut off if too long
            return_tensors="pt",       # return PyTorch tensors
        )
        input_ids = encoding["input_ids"].squeeze(0)        # [seq_len]
        attention_mask = encoding["attention_mask"].squeeze(0)

        # Labels: same as input_ids, but pad tokens set to -100 so loss ignores them
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "pixel_values": image,          # float tensor [3, 224, 224]
            "input_ids": input_ids,         # long tensor [seq_len]
            "attention_mask": attention_mask,
            "labels": labels,               # long tensor [seq_len]
            "raw_text": text,               # for debug/inspection
        }


class ImageConvertToRGB:
    """
    Small custom transform:
    - Some X-rays are single channel (grayscale).
    - Pretrained CNNs (like ResNet/DenseNet) expect 3 channels (RGB).
    - This transform converts PIL image to RGB (3 channels).
    """
    def __call__(self, img: Image.Image) -> Image.Image:
        return img.convert("RGB")
