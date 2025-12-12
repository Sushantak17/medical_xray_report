import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from transformers import T5ForConditionalGeneration

class CNNEncoder(nn.Module):
    """
    CNN-based image encoder for chest X-rays.
    Uses DenseNet121 pretrained on ImageNet and projects
    the image into a fixed-size feature vector.
    """

    def __init__(self, output_dim=512, pretrained=True):
        super().__init__()

        # Load DenseNet121 backbone
        densenet = models.densenet121(pretrained=pretrained)

        # We only need the convolutional feature extractor, not the classifier
        self.features = densenet.features  # outputs [batch, 1024, H, W]

        # Global average pooling to get [batch, 1024, 1, 1]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Final linear layer to map 1024 -> output_dim
        self.fc = nn.Linear(1024, output_dim)

    def forward(self, x):
        """
        x: image tensor of shape [batch, 3, 224, 224]
        returns: feature tensor of shape [batch, output_dim]
        """
        # Convolutional features
        x = self.features(x)           # [B, 1024, H', W']

        # Apply non-linearity (DenseNet usually followed by ReLU)
        x = F.relu(x)

        # Global average pooling
        x = self.pool(x)              # [B, 1024, 1, 1]

        # Flatten
        x = torch.flatten(x, 1)       # [B, 1024]

        # Linear projection
        x = self.fc(x)                # [B, output_dim]

        return x

class XRayReportGenerator(nn.Module):
    """
    Full multimodal model:
    - CNNEncoder: image -> feature vector
    - T5 decoder: feature vector -> impression text
    """

    def __init__(
        self,
        image_feature_dim=512,
        text_model_name="t5-small",
        pretrained_cnn=False,
        freeze_cnn=False,
        freeze_t5_encoder=False,
    ):
        super().__init__()

        # 1) Image encoder (CNN)
        self.encoder = CNNEncoder(output_dim=image_feature_dim, pretrained=pretrained_cnn)

        # 2) Text model (T5)
        self.t5 = T5ForConditionalGeneration.from_pretrained(text_model_name)

        # Dimension of T5 hidden states (d_model)
        d_model = self.t5.config.d_model  # e.g. 512 or 768

        # 3) Linear layer to project image features -> T5 encoder hidden size
        self.image_proj = nn.Linear(image_feature_dim, d_model)

        # Optionally freeze parts for stability / speed
        if freeze_cnn:
            for param in self.encoder.parameters():
                param.requires_grad = False

        if freeze_t5_encoder:
            for param in self.t5.encoder.parameters():
                param.requires_grad = False

    def forward(self, pixel_values, labels=None):
        """
        pixel_values: [batch, 3, 224, 224]
        labels: token IDs of target impression text, padded, with -100 for ignored positions
        returns: T5 output object (with .loss, .logits, etc.)
        """

        # ---- 1. Encode image with CNN ----
        # [B, 3, 224, 224] -> [B, image_feature_dim]
        image_features = self.encoder(pixel_values)

        # ---- 2. Project to T5 encoder hidden size ----
        # [B, image_feature_dim] -> [B, d_model]
        encoder_hidden = self.image_proj(image_features)

        # Treat this as a sequence of length 1
        # [B, d_model] -> [B, 1, d_model]
        encoder_hidden = encoder_hidden.unsqueeze(1)

        # Attention mask: all ones (we have one valid token per sample)
        attention_mask = torch.ones(
            encoder_hidden.size()[:2],  # [B, 1]
            dtype=torch.long,
            device=encoder_hidden.device,
        )

        # ---- 3. Call T5 with our custom encoder embeddings ----
        # We pass inputs_embeds to T5 encoder instead of input_ids
        outputs = self.t5(
            inputs_embeds=encoder_hidden,
            attention_mask=attention_mask,
            labels=labels,
        )

        # outputs.loss is the training loss
        # outputs.logits are the token logits
        return outputs

    def generate(
        self,
        pixel_values,
        max_new_tokens=64,
        num_beams=4,
    ):
        """
        Generate impression text from X-ray images.
        pixel_values: [batch, 3, 224, 224]
        returns: generated token IDs (to be decoded by tokenizer)
        """
        # 1. Image -> features
        image_features = self.encoder(pixel_values)

        # 2. Project to T5 encoder hidden size and make seq_len = 1
        encoder_hidden = self.image_proj(image_features).unsqueeze(1)

        attention_mask = torch.ones(
            encoder_hidden.size()[:2],
            dtype=torch.long,
            device=encoder_hidden.device,
        )

        # 3. Use T5's generate() with inputs_embeds
        generated_ids = self.t5.generate(
            inputs_embeds=encoder_hidden,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
        )

        return generated_ids
