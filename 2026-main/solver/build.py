import logging
import torch

from .lr_scheduler import LRSchedulerWithWarmup


def build_optimizer(args, model):
    logger = logging.getLogger("IADP.solver")
    params = []

    lr = args.lr
    weight_decay = args.weight_decay
    optimizer_name = args.optimizer.lower()
    
    logger.info(f"Using {args.lr_factor}x learning rate for randomly initialized modules")

    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        lr_i = lr
        weight_decay_i = weight_decay

        if "cross" in key:
            lr_i = lr * args.lr_factor
        if "bias" in key:
            lr_i = lr * args.bias_lr_factor
            weight_decay_i = args.weight_decay_bias
        if "classifier" in key or "sgm_head" in key:
            lr_i = lr * args.lr_factor
        if "visul_emb_layer" in key or "texual_emb_layer" in key:
            lr_i = 1e-3
        if "base_model.positional_embedding" in key and args.text_length != 77:
            lr_i = lr * args.lr_factor

        params.append({"params": [value], "lr": lr_i, "weight_decay": weight_decay_i})

    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            params,
            lr=lr,
            momentum=args.momentum,
        )
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            params,
            lr=lr,
            betas=(args.alpha, args.beta),
            eps=1e-3,
        )
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(
            params,
            lr=lr,
            betas=(args.alpha, args.beta),
            eps=1e-8,
        )
    else:
        raise NotImplementedError(f"Unsupported optimizer: {optimizer_name}")

    return optimizer


def build_lr_scheduler(args, optimizer):
    milestones = args.milestones
    total_epochs = args.num_epoch
    mode = args.lrscheduler

    return LRSchedulerWithWarmup(
        optimizer,
        milestones=milestones,
        gamma=args.gamma,
        warmup_factor=args.warmup_factor,
        warmup_epochs=args.warmup_epochs,
        warmup_method=args.warmup_method,
        total_epochs=total_epochs,
        mode=mode,
        target_lr=args.target_lr,
        power=args.power,
    )