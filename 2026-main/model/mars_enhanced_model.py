import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List
from collections import OrderedDict

from .clip_model import build_CLIP_from_openai_pretrained, LayerNorm, convert_weights, QuickGELU
from .CrossEmbeddingLayer_tse import TexualEmbeddingLayer, VisualEmbeddingLayer
from model import objectives

class MIRMDecoder(nn.Module):
    """MIRM Decoder for reconstructing masked image patches.
    Based on CrossTransformer from MARS, adapted for IADP architecture.
    """
    def __init__(self, 
                 feature_dim: int,
                 num_heads: int = 8,
                 num_layers: int = 4,
                 dropout: float = 0.1,
                 context_dim: Optional[int] = None):
        super().__init__()
        self.feature_dim = feature_dim
        self.context_dim = context_dim or feature_dim
        
        # Self-attention and cross-attention blocks
        self.blocks = nn.ModuleList()
        for _ in range(num_layers):
            self.blocks.append(MIRMDecoderBlock(feature_dim, num_heads, dropout, self.context_dim))
    
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, N, D] masked image tokens (with mask tokens)
            context: [B, M, D] text features (optional, for cross-attention)
        Returns:
            [B, N, D] decoded features
        """
        for block in self.blocks:
            x = block(x, context=context)
        return x


class MIRMDecoderBlock(nn.Module):
    """Single decoder block with self-attention and cross-attention."""
    def __init__(self, dim: int, num_heads: int, dropout: float, context_dim: int):
        super().__init__()
        head_dim = dim // num_heads
        assert head_dim * num_heads == dim, "dim must be divisible by num_heads"
        
        # Self-attention
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = LayerNorm(dim)
        
        # Cross-attention (with text context)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True, kdim=context_dim, vdim=context_dim)
        self.norm2 = LayerNorm(dim)
        
        # 对齐MARS-main: 如果context_dim != dim，当context=None时需要对x进行投影
        self.context_proj = None
        if context_dim != dim:
            self.context_proj = nn.Linear(dim, context_dim)
        
        # Feed-forward
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )
        self.norm3 = LayerNorm(dim)
    
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-attention
        x_norm = self.norm1(x)
        x_attn, _ = self.self_attn(x_norm, x_norm, x_norm)
        x = x + x_attn
        
        # Cross-attention (对齐MARS-main: context=None时使用x作为context，相当于self-attention)
        x_norm = self.norm2(x)
        # 对齐MARS-main: context=None时使用x作为context
        if context is not None:
            cross_context = context
        else:
            # 如果context_dim != dim，需要对x进行投影
            if self.context_proj is not None:
                cross_context = self.context_proj(x_norm)
            else:
                cross_context = x_norm
        x_cross, _ = self.cross_attn(x_norm, cross_context, cross_context)
        x = x + x_cross
        
        # Feed-forward
        x = x + self.ff(self.norm3(x))
        return x


# CrossModalTransformer and related classes removed (no longer used after replacing attribute loss with SGM)
# Cross-Modal interaction is only used in MIRM decoder (visual_decoder) and SGM (cross_former)


class SGMResidualAttentionBlock(nn.Module):
    """
    SGM专用的ResidualAttentionBlock，只返回张量（不返回attention weights）
    对齐MLLM4Text-ReID-main的实现
    """
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def forward(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        x = x + self.attn(self.ln_1(x), self.ln_1(x), self.ln_1(x), need_weights=False, attn_mask=self.attn_mask)[0]
        x = x + self.mlp(self.ln_2(x))
        return x


class SGMTransformer(nn.Module):
    """
    SGM专用的Transformer，使用SGMResidualAttentionBlock（只返回张量）
    对齐MLLM4Text-ReID-main的实现
    """
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[SGMResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])
    
    def forward(self, x: torch.Tensor):
        return self.resblocks(x)


class MARSEnhancedRDE(nn.Module):
    def __init__(self, args, num_classes=11003):
        super().__init__()
        self.args = args
        self.num_classes = num_classes
        self.loss_type = 'TAL'
        self._set_task()
        self._configure_loss_type()

        self.base_model, base_cfg = build_CLIP_from_openai_pretrained(
            args.pretrain_choice, args.img_size, args.stride_size, text_length=args.text_length)
        self.embed_dim = base_cfg['embed_dim']
        self.vision_width = base_cfg.get('vision_width', 768)
        self.text_width = base_cfg.get('text_width', 512)
        self.logit_scale = torch.ones([]) * (1 / args.temperature)

        self.visul_emb_layer = VisualEmbeddingLayer(ratio=args.select_ratio)
        self.texual_emb_layer = TexualEmbeddingLayer(ratio=args.select_ratio)

        # SGM (Similarity-Guided Masking) 替换MARS的attribute loss
        self.sgm_weight = float(getattr(args, 'sgm_weight', 1.0))  # SGM loss weight
        self.adf_bge_weight = float(
            getattr(args, 'adf_bge_weight', getattr(args, 'aml_bge_weight', 0.5))
        )
        self.adf_tse_weight = float(
            getattr(args, 'adf_tse_weight', getattr(args, 'aml_tse_weight', 0.5))
        )
        
        # SGM: 添加SGM head和cross-modal transformer（类似MLLM4Text-ReID-main）
        if self.sgm_weight > 0:
            
            # Cross-modal attention (对齐MLLM4Text-ReID-main: 使用embed_dim)
            self.cross_attn = nn.MultiheadAttention(
                self.embed_dim,  # 对齐MLLM4Text-ReID-main: 使用embed_dim而不是text_width
                self.embed_dim // 64,  # num_heads
                batch_first=True
            )
            
            # Cross-modal transformer (对齐MLLM4Text-ReID-main: 使用SGMTransformer类，使用embed_dim)
            cmt_depth = getattr(args, 'cmt_depth', 4)
            # 使用SGMTransformer，它使用SGMResidualAttentionBlock（只返回张量，不返回attention weights）
            self.cross_modal_transformer = SGMTransformer(
                width=self.embed_dim,  # 对齐MLLM4Text-ReID-main: 使用embed_dim
                layers=cmt_depth,
                heads=self.embed_dim // 64,
                attn_mask=None
            )
            
            # Layer norms (对齐MLLM4Text-ReID-main: 使用embed_dim)
            self.ln_pre_t = LayerNorm(self.embed_dim)
            self.ln_pre_i = LayerNorm(self.embed_dim)
            self.ln_post = LayerNorm(self.embed_dim)
            
            # 初始化权重 (对齐MLLM4Text-ReID-main)
            scale = self.cross_modal_transformer.width ** -0.5
            proj_std = scale * ((2 * self.cross_modal_transformer.layers) ** -0.5)
            attn_std = scale
            fc_std = (2 * self.cross_modal_transformer.width) ** -0.5
            
            # 初始化cross_modal_transformer的resblocks
            # 注意：Transformer内部使用ResidualAttentionBlock，但我们需要处理它返回列表的情况
            # 修改Transformer.forward来正确处理ResidualAttentionBlock的返回值
            for block in self.cross_modal_transformer.resblocks:
                nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
                nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
                nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
                nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)
            
            # 初始化cross_attn
            nn.init.normal_(self.cross_attn.in_proj_weight, std=attn_std)
            nn.init.normal_(self.cross_attn.out_proj.weight, std=proj_std)
            
            # SGM head (对齐MLLM4Text-ReID-main: 使用embed_dim)
            # 从base_cfg获取vocab_size（与CLIP模型一致）
            vocab_size = base_cfg.get('vocab_size', 49408)  # CLIP vocab size
            self.sgm_head = nn.Sequential(
                OrderedDict([
                    ('dense', nn.Linear(self.embed_dim, self.embed_dim)),
                    ('gelu', QuickGELU()),
                    ('ln', LayerNorm(self.embed_dim)),
                    ('fc', nn.Linear(self.embed_dim, vocab_size))
                ])
            )
            # 初始化SGM head
            nn.init.normal_(self.sgm_head.dense.weight, std=fc_std)
            nn.init.normal_(self.sgm_head.fc.weight, std=proj_std)
        else:
            self.cross_attn = None
            self.cross_modal_transformer = None
            self.ln_pre_t = None
            self.ln_pre_i = None
            self.ln_post = None
            self.sgm_head = None
        
        # MIRM components (only build when enabled to avoid unused parameters)
        self.mask_ratio = float(getattr(args, 'mask_ratio', 0.75))
        self.mirm_weight = float(getattr(args, 'mirm_weight', 1.0))
        self.enable_mirm = self.mask_ratio > 0.0 and self.mirm_weight > 0.0
        
        # Calculate number of patches for decoder position embedding
        # Based on CLIP VisionTransformer patch calculation (matching clip_model.py)
        patch_size = getattr(args, 'stride_size', 16)  # Usually same as stride_size
        img_size = args.img_size if isinstance(args.img_size, tuple) else (args.img_size, args.img_size)
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        # Match VisionTransformer: num_x = (W - patch_size) // stride_size + 1
        stride_size = getattr(args, 'stride_size', patch_size)
        num_x = (img_size[1] - patch_size) // stride_size + 1
        num_y = (img_size[0] - patch_size) // stride_size + 1
        num_patches = num_x * num_y
        
        # MIRM Decoder (uses text features as context)
        # Support both decoder_layers/decoder_heads and cross_layers/cross_heads for backward compatibility
        decoder_layers = getattr(args, 'decoder_layers', None) or getattr(args, 'cross_layers', 4)
        decoder_heads = getattr(args, 'decoder_heads', None) or getattr(args, 'cross_heads', 8)

        if self.enable_mirm:
            self.visual_decoder = MIRMDecoder(
                feature_dim=self.embed_dim,
                num_heads=decoder_heads,
                num_layers=decoder_layers,
                dropout=getattr(args, 'decoder_dropout', 0.1),
                context_dim=self.text_width  # Text features as context
            )

            # Decoder prediction head: maps features to pixel values
            # Each patch is patch_size x patch_size * 3
            patch_pixels = patch_size * patch_size * 3
            # Note: visual encoder output is projected to embed_dim, not vision_width
            # So mask_token and decoder should use embed_dim
            self.decoder_pred = nn.Linear(self.embed_dim, patch_pixels, bias=True)

            # Mask token and decoder position embedding
            # Use embed_dim instead of vision_width because visual encoder output is projected
            scale = self.embed_dim ** -0.5
            self.mask_token = nn.Parameter(scale * torch.randn(1, 1, self.embed_dim))
            self.visual_decoder_pos_embed = nn.Parameter(scale * torch.randn(num_patches + 1, self.embed_dim))
        else:
            self.visual_decoder = None
            self.decoder_pred = None
            self.mask_token = None
            self.visual_decoder_pos_embed = None
        
        # Store patch_size and stride_size for patchify
        self.patch_size = patch_size
        self.stride_size = stride_size

    def _set_task(self):
        loss_names = self.args.loss_names
        self.current_task = [l.strip() for l in loss_names.split('+')]

    def _configure_loss_type(self):
        self.loss_type = 'TAL'

    def encode_image(self, image):
        x, _ = self.base_model.encode_image(image)
        return x[:, 0, :].float()
      
    def encode_text(self, text):
        device = next(self.parameters()).device
        if torch.is_tensor(text) and text.device != device:
            text = text.to(device, non_blocking=False)
        x, _ = self.base_model.encode_text(text.long())
        return x[torch.arange(x.shape[0]), text.argmax(dim=-1)].float()

    def encode_image_tse(self, image):
        x, atten_i = self.base_model.encode_image(image)
        i_tse_f = self.visul_emb_layer(x, atten_i)   
        return i_tse_f.float()
 
    def encode_text_tse(self, text):
        device = next(self.parameters()).device
        if torch.is_tensor(text) and text.device != device:
            text = text.to(device, non_blocking=False)
        x, atten_t = self.base_model.encode_text(text.long())
        t_tse_f = self.texual_emb_layer(x, text, atten_t)
        return t_tse_f.float()

    def _patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        Convert images to patches, matching the encoder's patch extraction.
        VisionTransformer uses conv1 with kernel_size=patch_size, stride=stride_size.
        Args:
            imgs: [N, 3, H, W]
        Returns:
            [N, L, p*p*3] where L = num_patches, p = patch_size
        """
        p = self.patch_size
        stride = self.stride_size
        
        # Extract patches using unfold (matches conv1 behavior exactly)
        # conv1: nn.Conv2d(3, width, kernel_size=patch_size, stride=stride_size, bias=False)
        x = F.unfold(imgs, kernel_size=p, stride=stride, padding=0)  # [N, 3*p*p, num_patches]
        x = x.permute(0, 2, 1)  # [N, num_patches, 3*p*p]
        
        return x
    
    def _forward_mirm_loss(self, imgs: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute MIRM loss on masked patches only.
        Args:
            imgs: [N, 3, H, W] original images
            pred: [N, L, p*p*3] predicted patches
            mask: [N, L] binary mask (0 is keep, 1 is remove)
        Returns:
            Scalar loss value
        """
        target = self._patchify(imgs)
        
        # 对齐MARS: 实现norm_pix_loss
        if getattr(self.args, 'norm_pix_loss', False):
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.e-6)**.5
        
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # [N, L], mean loss per patch
        
        # 对齐MARS: 只计算被mask的patches的loss
        loss = (loss * mask).sum() / mask.sum()  # mean loss on removed patches
        return loss
    
    def _compute_mirm_loss(self, images: torch.Tensor, text_feats: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Compute MIRM (Masked AutoEncoder) loss.
        Args:
            images: [B, 3, H, W] input images
            text_feats: [B, L, D] or [B, D] text features (used as context for decoder)
        Returns:
            MIRM loss scalar or None if not applicable
        """
        if not self.enable_mirm:
            return None
        
        # Get visual encoder from base model
        visual_encoder = self.base_model.visual
        
        # 对齐ICL-main：convert_weights将visual encoder权重转换为fp16
        # ICL-main的encode_image使用image.type(self.dtype)，其中dtype是visual.conv1.weight.dtype
        # 所以输入也需要转换为fp16
        images_input = images.to(visual_encoder.conv1.weight.dtype)
        encoder_output = visual_encoder(images_input, mask_ratio=self.mask_ratio)
        
        # Parse output: (x, mask, ids_restore, atten) when mask_ratio > 0
        if isinstance(encoder_output, tuple) and len(encoder_output) >= 3:
            x, mask, ids_restore = encoder_output[0], encoder_output[1], encoder_output[2]
        else:
            # No masking (shouldn't happen if mask_ratio > 0)
            return None
        
        # x shape: [B, num_patches + 1, D] (includes CLS token)
        # Remove CLS token for processing
        cls_token = x[:, 0:1, :]  # [B, 1, D]
        x = x[:, 1:, :]  # [B, len_keep, D]
        
        B, len_keep, D = x.shape
        num_patches = mask.shape[1]  # Total number of patches
        len_mask = num_patches - len_keep
        
        # Add mask tokens
        mask_tokens = self.mask_token.repeat(B, len_mask, 1)
        x_ = torch.cat([x, mask_tokens], dim=1)  # [B, num_patches, D]
        
        # Unshuffle to restore original order
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, D))
        
        # Add CLS token back
        x = torch.cat([cls_token, x_], dim=1)  # [B, num_patches + 1, D]
        
        # Add decoder position embedding
        x = x + self.visual_decoder_pos_embed[:x.size(1)].to(x.dtype)
        
        # Prepare text context
        if text_feats.dim() == 3:
            # [B, L, D] - use as is (sequence of tokens)
            text_context = text_feats
        elif text_feats.dim() == 2:
            # [B, D] - expand to [B, 1, D]
            text_context = text_feats.unsqueeze(1)
        else:
            # Fallback: use mean of text features
            text_context = text_feats.mean(dim=1, keepdim=True) if text_feats.dim() == 3 else text_feats.unsqueeze(1)
        
        # 对齐ICL-main：convert_weights将visual_decoder和decoder_pred权重转换为fp16
        # 所以输入也需要转换为fp16
        x_input = x.to(visual_encoder.conv1.weight.dtype)
        text_context_input = text_context.to(visual_encoder.conv1.weight.dtype)
        x_decoded = self.visual_decoder(x_input, context=text_context_input)
        x_pred = self.decoder_pred(x_decoded)
        
        # Convert back to float for loss computation (对齐ICL-main：最终返回fp32)
        x = x_pred.float()
        
        # Remove CLS token for loss computation
        x = x[:, 1:, :]  # [B, num_patches, p*p*3]
        
        # 对齐MARS: 计算loss（不在函数内乘以权重，权重在外部处理）
        loss = self._forward_mirm_loss(images, x, mask)
        
        return loss
    
    def cross_former(self, q, k, v):
        """
        SGM: Cross-modal transformer for SGM (对齐MLLM4Text-ReID-main)
        Args:
            q: text features [B, L, embed_dim] (经过text_projection投影后)
            k: image features [B, N+1, embed_dim] (包含CLS token在位置0)
            v: image features [B, N+1, embed_dim] (包含CLS token在位置0)
        Returns:
            x: cross-modal features [B, L, embed_dim]
        """
        # Cross-attention: text attends to image
        x = self.cross_attn(
            self.ln_pre_t(q),
            self.ln_pre_i(k),
            self.ln_pre_i(v),
            need_weights=False
        )[0]
        
        # Self-attention layers (对齐MLLM4Text-ReID-main: 直接调用SGMTransformer.forward)
        # SGMTransformer使用SGMResidualAttentionBlock，只返回张量（不返回attention weights）
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.cross_modal_transformer(x)  # SGMTransformer.forward返回张量
        x = x.permute(1, 0, 2)  # LND -> NLD
        
        x = self.ln_post(x)
        return x
    
    def _compute_sgm_loss(self, sgm_ids, image_feats, text_feats):
        """
        SGM: Compute SGM loss using cross-modal features (对齐MLLM4Text-ReID-main)
        Args:
            sgm_ids: masked token ids [B, L]
            image_feats: image features [B, N+1, embed_dim] (包含CLS token在位置0)
            text_feats: text features [B, L, embed_dim] (经过text_projection投影后)
        Returns:
            scores: [B*L, vocab_size] SGM prediction scores
        """
        if self.sgm_head is None or sgm_ids is None:
            return None
        
        # Encode masked text - encode_text returns (features, attention_weights)
        # 对齐MLLM4Text-ReID-main: base_model.encode_text返回投影后的特征 [B, L, embed_dim]
        sgm_feats, _ = self.base_model.encode_text(sgm_ids.long())  # [B, L, embed_dim]
        
        # Cross-modal fusion (对齐MLLM4Text-ReID-main)
        x = self.cross_former(sgm_feats, image_feats, image_feats)  # [B, L, embed_dim]
        
        # SGM prediction
        x = self.sgm_head(x)  # [B, L, vocab_size]
        
        # Reshape for loss computation
        scores = x.float().reshape(-1, x.size(-1))  # [B*L, vocab_size]
        
        # Get labels from batch (will be set in forward)
        # For now, return None if labels not available
        return scores

    def forward(self, batch):
        ret = dict()
        ret.update({'temperature': 1 / self.logit_scale})

        images = batch['images']
        caption_ids = batch['caption_ids']
        rcaption_ids = batch.get('rcaption_ids', None)
        
        image_feats, atten_i, text_feats, atten_t = self.base_model(images, caption_ids)
        i_feats = image_feats[:, 0, :].float()
        t_feats = text_feats[torch.arange(text_feats.shape[0]), caption_ids.argmax(dim=-1)].float()

        i_tse_f = self.visul_emb_layer(image_feats, atten_i)
        t_tse_f = self.texual_emb_layer(text_feats, caption_ids, atten_t)

        # SGM: provide similarity from the *current* forward to avoid an extra base_model() call in processor
        if self.training and bool(getattr(self.args, "sgm_update_similarity", True)):
            try:
                with torch.no_grad():
                    text_feats_norm = F.normalize(text_feats.float(), dim=-1)  # [B, L, D]
                    image_feats_norm = F.normalize(image_feats[:, 1:, :].float(), dim=-1)  # [B, N, D] exclude CLS
                    sim = torch.einsum('bld,bnd->bln', text_feats_norm, image_feats_norm).max(-1)[0]  # [B, L]
                    ret["sgm_similarity"] = sim.detach()
            except Exception:
                pass
        

        pids = batch['pids'].to(i_feats.device)
        label_hat = batch['label_hat'].to(i_feats.device)
        
        mars_warmup = getattr(self.args, "mars_warmup_epochs", 0)
        current_epoch = getattr(self, "epoch", 0)
        mars_active = mars_warmup <= 0 or current_epoch > mars_warmup

        if 'aug' in self.current_task and rcaption_ids is not None:
            if torch.is_tensor(rcaption_ids) and rcaption_ids.device != images.device:
                rcaption_ids = rcaption_ids.to(images.device, non_blocking=False)
            x, atten_t_r = self.base_model.encode_text(rcaption_ids.long())
            t_feats_r = x[torch.arange(rcaption_ids.shape[0]), rcaption_ids.argmax(dim=-1)].float()
            t_tse_f_r = self.texual_emb_layer(x, rcaption_ids, atten_t_r)

            # 对齐原始ICL实现：确保在fp32下进行归一化和相似度计算，避免fp16精度问题
            i_feats = i_feats.float()
            t_feats = t_feats.float()
            i_tse_f = i_tse_f.float()
            t_tse_f = t_tse_f.float()
            t_feats_r = t_feats_r.float()
            t_tse_f_r = t_tse_f_r.float()

            i_feats = i_feats / i_feats.norm(dim=-1, keepdim=True)
            t_feats = t_feats / t_feats.norm(dim=-1, keepdim=True)
            i_tse_f = i_tse_f / i_tse_f.norm(dim=-1, keepdim=True)
            t_tse_f = t_tse_f / t_tse_f.norm(dim=-1, keepdim=True)
            t_feats_r = t_feats_r / t_feats_r.norm(dim=-1, keepdim=True)
            t_tse_f_r = t_tse_f_r / t_tse_f_r.norm(dim=-1, keepdim=True)
            
            sims1_base = i_feats @ t_feats.t()
            sims2_base = i_tse_f @ t_tse_f.t()
            sims1_aug = i_feats @ t_feats_r.t()
            sims2_aug = i_tse_f @ t_tse_f_r.t()
            
            labels1 = labels2 = label_hat 
            lllam = max([0.1, 1 - 0.03 * getattr(self, 'epoch', 0)]) 

            # 动态调整 label_smooth: 当启用 MIRM (mask_ratio > 0) 时，强制关闭 label_smooth
            current_label_smooth = getattr(self.args, 'label_smooth', 0.0)
            # if self.mask_ratio > 0.0 and self.mirm_weight > 0.0:
            #     current_label_smooth = 0.0

            loss1 = (objectives.compute_TAL_per(sims1_base, batch['pids'], self.args.tau, margin=self.args.margin, label_smooth=current_label_smooth) * label_hat).sum()
            loss2 = (objectives.compute_TAL_per(sims2_base, batch['pids'], self.args.tau, margin=self.args.margin, label_smooth=current_label_smooth) * label_hat).sum()
            ret.update({'bge_loss': loss1})
            ret.update({'tse_loss': loss2})

            loss11 = (objectives.compute_TAL_per(sims1_aug, batch['pids'], self.args.tau, margin=self.args.margin, label_smooth=current_label_smooth) * labels1).sum() * lllam  
            loss22 = (objectives.compute_TAL_per(sims2_aug, batch['pids'], self.args.tau, margin=self.args.margin, label_smooth=current_label_smooth) * labels2).sum() * lllam
            ret.update({'bge_aug_loss': loss11})
            ret.update({'tse_aug_loss': loss22})
            del sims1_base, sims2_base, sims1_aug, sims2_aug, t_feats_r, t_tse_f_r
        else:
            # 对齐原始ICL实现：compute_rbs内部调用compute_TAL_per已经保证了非负
            
            # 动态调整 label_smooth: 当启用 MIRM (mask_ratio > 0) 时，强制关闭 label_smooth
            current_label_smooth = getattr(self.args, 'label_smooth', 0.0)
            # if self.mask_ratio > 0.0 and self.mirm_weight > 0.0:
            #     current_label_smooth = 0.0

            loss1, loss2, _ = objectives.compute_rbs(
                i_feats, t_feats, i_tse_f, t_tse_f, batch['pids'],
                label_hat=label_hat, margin=self.args.margin, tau=self.args.tau,
                loss_type=self.loss_type, logit_scale=self.logit_scale, label_smooth=current_label_smooth
            )
            ret.update({'bge_loss': loss1})
            ret.update({'tse_loss': loss2})

        # cmt_loss已移除（Cross-Modal不再用于直接特征增强）
        
        # SGM: SGM loss (替换MARS的attribute loss，对齐MLLM4Text-ReID-main)
        sgm_term = torch.tensor(0.0, device=i_feats.device)
        sgm_acc = torch.tensor(0.0, device=i_feats.device)
        if mars_active and self.sgm_head is not None and self.sgm_weight > 0:
            sgm_ids = batch.get('sgm_ids', None)
            sgm_labels = batch.get('sgm_labels', None)
            if sgm_ids is not None and sgm_labels is not None:
                sgm_scores = self._compute_sgm_loss(sgm_ids, image_feats, text_feats)
                if sgm_scores is not None:
                    sgm_labels_flat = sgm_labels.reshape(-1)  # [B*L]
                    # 对齐MLLM4Text-ReID-main: 使用objectives.compute_sgm
                    sgm_loss = objectives.compute_sgm(sgm_scores, sgm_labels_flat)
                    # 对齐MARS: 返回原始loss，权重在processor中处理
                    sgm_term = sgm_loss
                    
                    # 对齐MLLM4Text-ReID-main: 计算SGM accuracy
                    pred = sgm_scores.max(1)[1]
                    sgm_label_idx = torch.nonzero(sgm_labels_flat, as_tuple=False).squeeze(-1)
                    if sgm_label_idx.numel() > 0:
                        sgm_acc = (pred[sgm_label_idx] == sgm_labels_flat[sgm_label_idx]).float().mean()
                    else:
                        sgm_acc = torch.tensor(0.0, device=i_feats.device)
        ret.update({'sgm_loss': sgm_term})
        ret.update({'sgm_acc': sgm_acc})
        
        # MIRM (Masked AutoEncoder) loss
        # 对齐MARS: MIRM loss不在函数内乘以权重，权重在外部处理（processor中）
        mirm_loss_value = torch.tensor(0.0, device=i_feats.device)
        if mars_active and self.enable_mirm and self.training:
            # Only compute MIRM loss during training
            mirm_loss = self._compute_mirm_loss(images, text_feats)
            if mirm_loss is not None:
                # 对齐MARS: 返回原始loss，不乘以权重（权重在processor中处理）
                mirm_loss_value = mirm_loss
        ret.update({'mirm_loss': mirm_loss_value})

        return ret

    def compute_per_loss(self, batch):
        images = batch['images']
        caption_ids = batch['caption_ids']
        image_feats, atten_i, text_feats, atten_t = self.base_model(images, caption_ids)
        i_feats = image_feats[:, 0, :].float()
        t_feats = text_feats[torch.arange(text_feats.shape[0]), caption_ids.argmax(dim=-1)].float()

        i_tse_f = self.visul_emb_layer(image_feats, atten_i)
        t_tse_f = self.texual_emb_layer(text_feats, caption_ids, atten_t)

        label_smooth = getattr(self.args, 'label_smooth', 0.0)
        # 动态调整 label_smooth: 当启用 MIRM (mask_ratio > 0) 时，强制关闭 label_smooth
        # if self.mask_ratio > 0.0 and self.mirm_weight > 0.0:
        #     label_smooth = 0.0

        lossA, simsA = objectives.compute_per_loss(i_feats, t_feats, batch['pids'], \
                                                    tau=self.args.tau, \
                                                    margin=self.args.margin, \
                                                    loss_type=self.loss_type, \
                                                    logit_scale=self.logit_scale, \
                                                    label_smooth=label_smooth)
        lossB, simsB = objectives.compute_per_loss(i_tse_f, t_tse_f, batch['pids'],\
                                                    tau=self.args.tau, \
                                                    margin=self.args.margin, \
                                                    loss_type=self.loss_type, \
                                                    logit_scale=self.logit_scale, \
                                                    label_smooth=label_smooth)
        
        return lossA.detach().cpu(), lossB.detach().cpu(), simsA, simsB

    @torch.no_grad()
    def compute_adf_similarity(
        self,
        bge_txt_feats: torch.Tensor,
        bge_img_feats: torch.Tensor,
        tse_txt_feats: torch.Tensor,
        tse_img_feats: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Compute ADF similarity fusion. Try GPU first, fallback to CPU if OOM."""
        # 始终计算并显示 ADF 结果，包括 0.5:0.5 的情况。
        #     return None

        device = next(self.parameters()).device
        num_txt = bge_txt_feats.size(0)
        
        # 尝试将特征移到 GPU
        try:
            bge_txt_feats = bge_txt_feats.to(device)
            bge_img_feats = bge_img_feats.to(device)
            tse_txt_feats = tse_txt_feats.to(device)
            tse_img_feats = tse_img_feats.to(device)
        except RuntimeError:
            # 如果显存不足以放下所有特征，回退到 CPU
            device = 'cpu'
        bge_txt_feats = bge_txt_feats.cpu()
        bge_img_feats = bge_img_feats.cpu()
        tse_txt_feats = tse_txt_feats.cpu()
        tse_img_feats = tse_img_feats.cpu()
        
        sims_components: List[torch.Tensor] = []

        try:
            sims_bge = bge_txt_feats @ bge_img_feats.t()
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                # GPU OOM, 尝试分块或回退到 CPU
                if device != 'cpu':
                    torch.cuda.empty_cache()
                    # 尝试在 CPU 上计算
                    bge_txt_feats = bge_txt_feats.cpu()
                    bge_img_feats = bge_img_feats.cpu()
                    sims_bge = bge_txt_feats @ bge_img_feats.t()
                else:
                    # CPU 也 OOM (罕见)，分块
                    chunk_size = 1000
                    sims_bge_blocks = []
                    for i in range(0, num_txt, chunk_size):
                        txt_end = min(i + chunk_size, num_txt)
                        chunk = bge_txt_feats[i:txt_end] @ bge_img_feats.t()
                        sims_bge_blocks.append(chunk)
                        del chunk
                    sims_bge = torch.cat(sims_bge_blocks, dim=0)
            else:
                raise
        sims_components.append(sims_bge)

        try:
            sims_tse = tse_txt_feats @ tse_img_feats.t()
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                if device != 'cpu':
                    torch.cuda.empty_cache()
                    tse_txt_feats = tse_txt_feats.cpu()
                    tse_img_feats = tse_img_feats.cpu()
                    sims_tse = tse_txt_feats @ tse_img_feats.t()
                else:
                    # CPU 也 OOM (罕见)，分块
                    chunk_size = 1000
                    sims_tse_blocks = []
                    for i in range(0, num_txt, chunk_size):
                        txt_end = min(i + chunk_size, num_txt)
                        chunk = tse_txt_feats[i:txt_end] @ tse_img_feats.t()
                        sims_tse_blocks.append(chunk)
                        del chunk
                    sims_tse = torch.cat(sims_tse_blocks, dim=0)
            else:
                raise
        sims_components.append(sims_tse)

        if not sims_components:
            return None

        # 计算融合的相似度矩阵
        total_weight = self.adf_bge_weight + self.adf_tse_weight
        if total_weight > 0:
            sims = (self.adf_bge_weight / total_weight) * sims_components[0] + \
                   (self.adf_tse_weight / total_weight) * sims_components[1]
        else:
            sims = 0.5 * sims_components[0] + 0.5 * sims_components[1]
        
        return sims.detach()

    def compute_aml_similarity(self, *args, **kwargs):
        """Backward-compatible alias for checkpoints/configs using the old name."""
        return self.compute_adf_similarity(*args, **kwargs)

    def _unpatchify(self, x_patches):
        """
        Reconstruct image from patches.
        x_patches: [N, L, p*p*3]
        """
        N, L, D = x_patches.shape
        p = self.patch_size
        stride = self.stride_size
        
        # [N, L, 3*p*p] -> [N, 3*p*p, L]
        x = x_patches.permute(0, 2, 1)
        
        H, W = self.args.img_size if isinstance(self.args.img_size, tuple) else (self.args.img_size, self.args.img_size)
        
        imgs = F.fold(x, output_size=(H, W), kernel_size=p, stride=stride, padding=0)
        
        if stride < p:
            ones = torch.ones_like(x)
            divisor = F.fold(ones, output_size=(H, W), kernel_size=p, stride=stride, padding=0)
            imgs = imgs / (divisor + 1e-6)
            
        return imgs

    @torch.no_grad()
    def visualize_reconstruction(self, images, text_ids=None):
        """
        Helper for visualizing MIRM reconstruction.
        """
        if not self.enable_mirm:
            raise RuntimeError("MIRM is disabled. Set both mask_ratio>0 and mirm_weight>0 to enable reconstruction.")
        self.eval()
        device = next(self.parameters()).device
        
        if text_ids is None:
            text_ids = torch.zeros((images.shape[0], 77), dtype=torch.long, device=device)
            
        # 1. Get Text Features (Context)
        # Use encode_text from base_model
        text_feats, _ = self.base_model.encode_text(text_ids)
        
        # 2. Visual Encoder with Masking
        visual_encoder = self.base_model.visual
        dtype = visual_encoder.conv1.weight.dtype
        images_input = images.to(dtype)
        
        # Pass mask_ratio from self
        x, mask, ids_restore, _ = visual_encoder(images_input, mask_ratio=self.mask_ratio)
        
        # 3. Process features
        cls_token = x[:, 0:1, :]
        x = x[:, 1:, :]
        B, len_keep, D = x.shape
        num_patches = mask.shape[1]
        len_mask = num_patches - len_keep
        
        mask_tokens = self.mask_token.repeat(B, len_mask, 1)
        x_ = torch.cat([x, mask_tokens], dim=1)
        # Unshuffle
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, D))
        # Add CLS back
        x = torch.cat([cls_token, x_], dim=1)
        # Add Decoder Pos Embed
        x = x + self.visual_decoder_pos_embed[:x.size(1)].to(x.dtype)
        
        # 4. Decoder
        if text_feats.dim() == 2:
            text_context = text_feats.unsqueeze(1)
        else:
            text_context = text_feats
            
        x_decoded = self.visual_decoder(x.to(dtype), context=text_context.to(dtype))
        x_pred = self.decoder_pred(x_decoded)
        x_pred = x_pred.float() # Convert to float for image gen
        
        # ----------------------------------------------------
        # 如果启用了 norm_pix_loss，在可视化时必须将其反归一化回去
        # 这里的反归一化应该是针对 unpatchify 之后的图像层面，而不是 patch 层面
        # ----------------------------------------------------
        # 5. Remove CLS FIRST before un-normalizing
        x_pred = x_pred[:, 1:, :]
        
        # 6. Unpatchify (将预测的 patches 拼回原图形状)
        # ----------------------------------------------------
        # 如果启用了 norm_pix_loss，必须在 patch 级别上进行反归一化
        # 因为模型预测出的是基于目标均值方差归一化后的值
        # ----------------------------------------------------
        if getattr(self.args, 'norm_pix_loss', False):
            # 获取原始 target 的均值和方差，用于还原预测的 patch 像素
            target = self._patchify(images) # [B, num_patches, p*p*3]
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            
            # 使用真实的均值和方差进行反归一化
            x_pred = x_pred * (var + 1.e-6)**.5 + mean

        imgs_rec = self._unpatchify(x_pred)
        
        # 7. Create Masked Image for visualization
        patches_orig = self._patchify(images) # [N, L, D]
        mask_expanded = mask.unsqueeze(-1).repeat(1, 1, patches_orig.shape[-1])
        patches_masked = patches_orig * (1 - mask_expanded)
        imgs_masked = self._unpatchify(patches_masked)
        
        # 最后，为了最完美的视觉效果（这是学术界画MIRM图常用的Trick）：
        # 我们把没有被Mask掉的原始像素，直接“贴”回重建图像里
        # 这样人们看到的就是“完美的上下文”+“模型猜测的补全部分”
        # 获取原图
        orig_imgs = images.clone()
        
        # 把未遮挡的原始像素保留，只替换被遮挡的部分
        mask_img_format = self._unpatchify(mask_expanded) # 0表示可见，1表示被mask
        mask_img_format = (mask_img_format > 0.5).float()
        
        imgs_rec = orig_imgs * (1 - mask_img_format) + imgs_rec * mask_img_format
        
        return images, imgs_masked, imgs_rec, mask


def build_mars_enhanced_model(args, num_classes=11003):
    model = MARSEnhancedRDE(args, num_classes)
    # 对齐ICL-main：convert model to fp16
    convert_weights(model)
    return model
