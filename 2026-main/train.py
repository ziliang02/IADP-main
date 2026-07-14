import os
import os.path as op
import logging
import gc
import multiprocessing
from datetime import datetime, timezone, timedelta

import torch
import torch.distributed as dist

from datasets import build_dataloader
from processor.processor import do_train, do_inference
from utils.logger import setup_logger
from utils.options import get_args
from utils.checkpoint import Checkpointer
from utils.iotools import save_train_configs
from utils.comm import get_rank, synchronize
from solver import build_optimizer, build_lr_scheduler
from model import build_model
from utils.metrics import Evaluator


def set_seed(seed: int = 321):
    """设置随机种子以确保可复现性"""
    import numpy as np
    import random
    import os
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # 设置CuBLAS工作空间配置以支持确定性算法
    # os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.backends.cudnn.deterministic = True
    # 开启 benchmark 以提升速度 (对齐 ICL 策略: 速度优先，兼顾可复现)
    torch.backends.cudnn.benchmark = True
    # 关闭严格确定性算法限制，避免性能大幅下降
    # torch.use_deterministic_algorithms(True)


def safe_destroy_process_group():
    try:
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    except Exception:
        pass


if __name__ == "__main__":
    num_gpus_env = int(os.environ.get("WORLD_SIZE", "1"))
    if num_gpus_env == 1:
        try:
            multiprocessing.set_start_method('spawn', force=True)
        except RuntimeError:
            pass
    
    args = get_args()
    
    # 只有在不从checkpoint恢复时才设置随机种子
    # 如果从checkpoint恢复，随机状态会在checkpointer.resume()中恢复
    resuming_from_ckpt = args.resume and args.resume_ckpt_file
    if not resuming_from_ckpt:
        set_seed(321)

    args.loss_names = f"TAL+sr{args.select_ratio}_tau{args.tau}_margin{args.margin}_n{args.noisy_rate}+aug"
    args.img_aug = True
    args.txt_aug = True

    if not getattr(args, "use_mars_enhanced", False):
        # Baseline path does not use SGM/MIRM; keep dataloader/model behavior explicit.
        args.sgm_weight = 0.0
        args.mirm_weight = 0.0

    if args.resume:
        if not args.resume_ckpt_file:
            raise ValueError("--resume requires --resume_ckpt_file to be specified")
        resume_ckpt_path = op.abspath(args.resume_ckpt_file)
        if not os.path.isfile(resume_ckpt_path):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt_path}")
        args.resume_ckpt_file = resume_ckpt_path

    num_gpus = int(os.environ.get("WORLD_SIZE", "1"))
    args.distributed = num_gpus > 1

    if args.distributed:
        local_rank_env = int(os.environ.get("LOCAL_RANK", getattr(args, "local_rank", 0)))
        torch.cuda.set_device(local_rank_env)
        dist.init_process_group(backend="nccl", init_method="env://")
        synchronize()

    task_name = getattr(args, "task_name", "") or args.name
    time_tag = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H-%M")
    suffix = "_with_pre" if getattr(args, "pre_model_root", "") else "_without_pre"
    
    if resuming_from_ckpt:
        checkpoint_dir = op.dirname(args.resume_ckpt_file)
        args.output_dir = checkpoint_dir if (op.basename(checkpoint_dir) and task_name in checkpoint_dir) else \
            op.join(args.output_dir, f"{args.dataset_name}{suffix}", task_name, time_tag)
    else:
        args.output_dir = op.join(args.output_dir, f"{args.dataset_name}{suffix}", task_name, time_tag)
    
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(op.join(args.output_dir, "img"), exist_ok=True)

    logger = setup_logger("IADP", save_dir=args.output_dir, if_train=args.training, 
                          distributed_rank=get_rank(), resume=resuming_from_ckpt)
    
    if resuming_from_ckpt:
        logger.info(f"Resuming from checkpoint: {args.resume_ckpt_file}")
        logger.info(f"Resuming training in existing directory: {args.output_dir}")
        logger.info("=" * 80)
    else:
        save_train_configs(args.output_dir, args)
    
    logger.info(f"Logging to: {args.output_dir}")
    logger.info(str(args).replace(",", "\n"))

    train_loader, val_img_loader, val_txt_loader, num_classes = build_dataloader(args)
    
    local_rank = (get_rank() % torch.cuda.device_count()) if args.distributed else 0
    if args.distributed:
        torch.cuda.set_device(local_rank)
    
    model = build_model(args, num_classes)
    if args.distributed:
        torch.distributed.barrier()
    
    logger.info("Total params: %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6))

    pre_root = getattr(args, "pre_model_root", "")
    model_pre = None
    if pre_root:
        if op.isfile(pre_root):
            model_pre = pre_root
        elif op.isdir(pre_root):
            model_pre = op.join(pre_root, "ALBEF.pth")
        elif pre_root.endswith(('.pth', '.ckpt', '.pt')):
            model_pre = pre_root

    if model_pre and os.path.exists(model_pre):
        logger.info(f"Loading pretrained model from: {model_pre}")
        checkpoint = torch.load(model_pre, map_location="cpu", weights_only=False)
        if "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        clean_dict = {}
        model_state = model.state_dict()
        for k, v in state_dict.items():
            refine_k = k.replace("module.", "")
            if any(buf in refine_k for buf in ("image_queue", "text_queue", "idx_queue", "queue_ptr")):
                if refine_k in model_state and model_state[refine_k].shape == v.shape:
                    clean_dict[refine_k] = v
                else:
                    logger.info(
                        "Skipping momentum-queue buffer from checkpoint due to shape mismatch: %s (ckpt %s vs model %s)",
                        refine_k,
                        tuple(v.shape),
                        tuple(model_state[refine_k].shape) if refine_k in model_state else "missing",
                    )
                continue
            
            if refine_k in model_state and model_state[refine_k].shape != v.shape:
                if "positional_embedding" in refine_k and len(v.shape) == 2 and len(model_state[refine_k].shape) == 2:
                    logger.info(f"Resizing {refine_k} from {v.shape} to {model_state[refine_k].shape}")
                    new_v = model_state[refine_k].clone()
                    min_len = min(v.shape[0], new_v.shape[0])
                    new_v[:min_len, :] = v[:min_len, :]
                    clean_dict[refine_k] = new_v
                else:
                    logger.info(f"Skipping {refine_k} from checkpoint due to shape mismatch: {v.shape} vs {model_state[refine_k].shape}")
            else:
                clean_dict[refine_k] = v

        missing_keys, unexpected_keys = model.load_state_dict(clean_dict, strict=False)
        logger.info(f"Pretrained model loaded. missing_keys: {len(missing_keys)}, unexpected_keys: {len(unexpected_keys)}")
        
        if args.distributed:
            torch.distributed.barrier()

    if args.distributed:
        model = model.cuda(local_rank)
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
            broadcast_buffers=False,
        )
        torch.distributed.barrier()
    else:
        model = model.cuda()

    optimizer = build_optimizer(args, model)
    scheduler = build_lr_scheduler(args, optimizer)

    is_master = get_rank() == 0
    checkpointer = Checkpointer(model, optimizer, scheduler, args.output_dir, is_master)
    evaluator = Evaluator(val_img_loader, val_txt_loader)

    start_epoch = 1
    best_selection = None
    if args.resume:
        checkpoint = checkpointer.resume(args.resume_ckpt_file)
        saved_epoch = checkpoint.get("epoch", 0)
        start_epoch = saved_epoch + 1
        if start_epoch > args.num_epoch:
            logger.warning(f"Checkpoint at epoch {saved_epoch}, but num_epoch={args.num_epoch}. Training completed.")
            start_epoch = args.num_epoch + 1
        best_selection = checkpoint.get("best_selection", None)
        logger.info(f"Resume from epoch {start_epoch} (saved at {saved_epoch})" + 
                   (f", best_selection: {best_selection}" if best_selection else ""))

    try:
        do_train(start_epoch, args, model, train_loader, evaluator, optimizer, scheduler, checkpointer, best_selection=best_selection)
    except Exception:
        logger.exception("Training failed with exception:")
        raise
    finally:
        try:
            if hasattr(train_loader, '_iterator'):
                del train_loader._iterator
            if hasattr(val_img_loader, '_iterator'):
                del val_img_loader._iterator
            if hasattr(val_txt_loader, '_iterator'):
                del val_txt_loader._iterator
            del train_loader, val_img_loader, val_txt_loader
            gc.collect()
        except Exception:
            pass
        
        if args.distributed:
            try:
                logger.info("Destroying process group and synchronizing ...")
                safe_destroy_process_group()
            except Exception:
                logger.warning("Failed to safely destroy process group (ignored).")
        
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    logger.info("===================> Start testing")
    args.training = False
    test_img_loader, test_txt_loader, _ = build_dataloader(args)
    ckpt_path = op.join(args.output_dir, "best.pth")
    
    if os.path.exists(ckpt_path):
        eval_model = build_model(args, num_classes).cuda().eval()
        checkpointer = Checkpointer(eval_model)
        checkpoint_data = checkpointer.load(f=ckpt_path)
        
        if checkpoint_data and 'model' in checkpoint_data and checkpoint_data['model']:
            epoch_value = checkpoint_data.get('epoch', 0)
            logger.info(f"Checkpoint loaded. Epoch: {epoch_value}, Model keys: {len(checkpoint_data['model'])}")
            
            if hasattr(eval_model, "module"):
                eval_model.module.epoch = epoch_value
            else:
                eval_model.epoch = epoch_value
            
            torch.cuda.empty_cache()
            do_inference(eval_model, test_img_loader, test_txt_loader, 
                        task_name=getattr(args, "task_name", None), args=args)
        else:
            logger.error(f"Checkpoint {ckpt_path} is invalid! Skipping evaluation.")
    
    logger.info("All done. ✅")

