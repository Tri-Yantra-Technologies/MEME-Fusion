"""Modality selection and partial fine-tuning for the eight experiments."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, CLIPVisionModelWithProjection

from .fusion_models import EarlyFusionModel, HybridFusionModel, LateFusionVotingModel, UnimodalModel

CLIP = "openai/clip-vit-base-patch32"
CLIP_REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
BGE = "BAAI/bge-m3"
BGE_REV = "5617a9f61b028005a4858fdac845db406aefb181"
MODELS = ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8")


def tokenizer_for(model):
    if model not in ("M2", "M3"):
        return AutoTokenizer.from_pretrained(BGE, revision=BGE_REV)


class MemeFusion(nn.Module):
    def __init__(self, model, classes):
        super().__init__()
        if model not in MODELS:
            raise ValueError(f"Unknown experiment {model}")
        self.model = model
        if model != "M1":
            self.image = CLIPVisionModelWithProjection.from_pretrained(CLIP, revision=CLIP_REV)
            self.image.requires_grad_(False)
            self.image.vision_model.encoder.layers[-2:].requires_grad_(True)
            self.image.vision_model.post_layernorm.requires_grad_(True)
            self.image.visual_projection.requires_grad_(True)
            image_dim = self.image.config.projection_dim
        if model not in ("M2", "M3"):
            self.text = AutoModel.from_pretrained(BGE, revision=BGE_REV)
            self.text.requires_grad_(False)
            self.text.encoder.layer[-4:].requires_grad_(True)
            text_dim = self.text.config.hidden_size

        if model in ("M1", "M2", "M3"):
            self.head = UnimodalModel(text_dim if model == "M1" else image_dim, classes)
        else:
            head = {"M4": EarlyFusionModel, "M5": LateFusionVotingModel}.get(model, HybridFusionModel)
            self.head = head(image_dim, text_dim, classes)

    def forward(self, pixels=None, input_ids=None, attention_mask=None):
        if self.model != "M1":
            image = self.image(pixel_values=pixels).image_embeds
            if self.model in ("M2", "M3"):
                return self.head(image)

        tokens = self.text(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        text = F.normalize((tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1), dim=1)
        if self.model == "M1":
            return self.head(text)
        if self.model in ("M4", "M5"):
            return self.head(image, text)
        logits, _ = self.head(image, text)
        return logits
