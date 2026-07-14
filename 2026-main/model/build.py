import logging

import torch
import torch.nn as nn

from .clip_model import build_CLIP_from_openai_pretrained, convert_weights
from .CrossEmbeddingLayer_tse import TexualEmbeddingLayer, VisualEmbeddingLayer
from model import objectives
from .mars_enhanced_model import build_mars_enhanced_model


class RDE(nn.Module):
    def __init__(self, args, num_classes=11003):
        super().__init__()
        self.args = args
        self.num_classes = num_classes
        self._set_task()

        self.base_model, base_cfg = build_CLIP_from_openai_pretrained(
            args.pretrain_choice, args.img_size, args.stride_size, text_length=args.text_length
        )
        self.embed_dim = base_cfg["embed_dim"]
        self.logit_scale = torch.ones([]) * (1 / args.temperature)
        self.visul_emb_layer = VisualEmbeddingLayer(ratio=args.select_ratio)
        self.texual_emb_layer = TexualEmbeddingLayer(ratio=args.select_ratio)

        if "TAL" in self.current_task:
            self.loss_type = "TAL"
        elif "TRL" in self.current_task:
            self.loss_type = "TRL"
        elif "InfoNCE" in self.current_task:
            self.loss_type = "InfoNCE"
        elif "SDM" in self.current_task:
            self.loss_type = "SDM"
        else:
            raise ValueError(f"Unknown loss type in {self.current_task}")

    def _set_task(self):
        loss_names = self.args.loss_names
        self.current_task = [l.strip() for l in loss_names.split("+")]
        logging.getLogger("IADP.model").info(f"Training Model with {self.current_task} tasks")

    def encode_image(self, image):
        x, _ = self.base_model.encode_image(image)
        return x[:, 0, :].float()

    def encode_text(self, text):
        # 确保文本与图像在同一设备上
        device = next(self.parameters()).device
        if torch.is_tensor(text) and text.device != device:
            text = text.to(device, non_blocking=False)
        x, _ = self.base_model.encode_text(text.long())
        return x[torch.arange(x.shape[0]), text.argmax(dim=-1)].float()

    def encode_image_tse(self, image):
        feats, atten_i = self.base_model.encode_image(image)
        i_tse = self.visul_emb_layer(feats, atten_i)
        return i_tse.float()

    def encode_text_tse(self, text):
        device = next(self.parameters()).device
        if torch.is_tensor(text) and text.device != device:
            text = text.to(device, non_blocking=False)
        feats, atten_t = self.base_model.encode_text(text.long())
        t_tse = self.texual_emb_layer(feats, text, atten_t)
        return t_tse.float()

    def forward(self, batch):
        ret = {"temperature": 1 / self.logit_scale}
        images = batch["images"]
        caption_ids = batch["caption_ids"]
        if torch.is_tensor(caption_ids) and caption_ids.device != images.device:
            caption_ids = caption_ids.to(images.device, non_blocking=False)

        image_feats, atten_i, text_feats, atten_t = self.base_model(images, caption_ids)
        i_feats = image_feats[:, 0, :].float()
        t_feats = text_feats[torch.arange(text_feats.shape[0]), caption_ids.argmax(dim=-1)].float()

        i_tse = self.visul_emb_layer(image_feats, atten_i)
        t_tse = self.texual_emb_layer(text_feats, caption_ids, atten_t)

        label_hat = batch["label_hat"].to(i_feats.device)
        label_smooth = getattr(self.args, 'label_smooth', 0.0)
        loss1, loss2, _ = objectives.compute_rbs(
            i_feats,
            t_feats,
            i_tse,
            t_tse,
            batch["pids"],
            label_hat=label_hat,
            margin=self.args.margin,
            tau=self.args.tau,
            loss_type=self.loss_type,
            logit_scale=self.logit_scale,
            label_smooth=label_smooth,
        )
        ret.update({"bge_loss": loss1})
        ret.update({"tse_loss": loss2})
        return ret

    def compute_per_loss(self, batch):
        images = batch["images"]
        caption_ids = batch["caption_ids"]
        image_feats, atten_i, text_feats, atten_t = self.base_model(images, caption_ids)
        i_feats = image_feats[:, 0, :].float()
        t_feats = text_feats[torch.arange(text_feats.shape[0]), caption_ids.argmax(dim=-1)].float()
        i_tse = self.visul_emb_layer(image_feats, atten_i)
        t_tse = self.texual_emb_layer(text_feats, caption_ids, atten_t)
        label_smooth = getattr(self.args, 'label_smooth', 0.0)
        lossA, simsA = objectives.compute_per_loss(
            i_feats,
            t_feats,
            batch["pids"],
            tau=self.args.tau,
            margin=self.args.margin,
            loss_type=self.loss_type,
            logit_scale=self.logit_scale,
            label_smooth=label_smooth,
        )
        lossB, simsB = objectives.compute_per_loss(
            i_tse,
            t_tse,
            batch["pids"],
            tau=self.args.tau,
            margin=self.args.margin,
            loss_type=self.loss_type,
            logit_scale=self.logit_scale,
            label_smooth=label_smooth,
        )
        return lossA.detach().cpu(), lossB.detach().cpu(), simsA, simsB


def build_model(args, num_classes=11003):
    if getattr(args, "use_mars_enhanced", False):
        return build_mars_enhanced_model(args, num_classes)
    model = RDE(args, num_classes)
    # 对齐ICL-main：convert model to fp16
    convert_weights(model)
    return model


def build_clip_model(args):
    model = RDE(args)
    return model

