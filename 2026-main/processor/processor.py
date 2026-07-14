import logging
import os
import time
import gc

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture

from datasets.bases import ImageTextSGMDataset
from utils.meter import AverageMeter
from utils.metrics import Evaluator
from utils.comm import get_rank, synchronize
from torch.utils.tensorboard import SummaryWriter


def split_prob(prob, threshld):
    if prob.min() > threshld:
        if get_rank() == 0:
            logger = logging.getLogger("IADP.train")
            logger.info('No estimated noisy data. Enforce the 1/100 data with small probability to be unlabeled.')
        threshld = np.sort(prob)[len(prob)//100]
    return (prob > threshld).astype(int)

def _safe_normalize(loss_tensor: torch.Tensor) -> torch.Tensor:
    if loss_tensor.numel() == 0:
        return loss_tensor
    finite_mask = torch.isfinite(loss_tensor)
    if not finite_mask.any():
        return torch.zeros_like(loss_tensor)
    valid = loss_tensor[finite_mask]
    fill_value = valid.mean()
    cleaned = torch.where(finite_mask, loss_tensor, fill_value)
    cleaned = torch.nan_to_num(cleaned, nan=float(fill_value), posinf=float(valid.max()), neginf=float(valid.min()))
    min_v = cleaned.min()
    max_v = cleaned.max()
    if (max_v - min_v).abs() < 1e-8:
        return torch.zeros_like(cleaned)
    return (cleaned - min_v) / (max_v - min_v + 1e-8)


def _get_loss_gmm(model, data_loader):
    logger = logging.getLogger("IADP.train")
    model_module = model.module if hasattr(model, "module") else model
    model_module.eval()
    
    device = next(model.parameters()).device
    data_size = len(data_loader.dataset)
    lossA, lossB = torch.zeros(data_size), torch.zeros(data_size)
    
    for i, batch in enumerate(data_loader):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        index = batch['index']
        with torch.no_grad(): 
            la, lb, _, _ = model_module.compute_per_loss(batch)
            lossA[index] = la.cpu()
            lossB[index] = lb.cpu()
            if i % 100 == 0 and get_rank() == 0:
                logger.info(f'compute loss batch {i}')

    losses_A = _safe_normalize(lossA)
    losses_B = _safe_normalize(lossB)
    
    input_loss_A = losses_A.reshape(-1, 1) 
    input_loss_B = losses_B.reshape(-1, 1)
 
    if get_rank() == 0:
        logger.info('\nFitting GMM ...')
 
    # 使用epoch相关的随机种子，确保每个epoch的GMM结果可复现
    # 如果模型有epoch属性，使用它；否则使用固定种子
    # 注意：不要重置numpy的随机状态，因为可能已经从checkpoint恢复
    # 使用独立的随机数生成器来确保GMM的可复现性
    if hasattr(model_module, 'epoch'):
        gmm_seed = 321 + model_module.epoch
    else:
        gmm_seed = 321
    
    # 保存当前的numpy随机状态
    old_np_state = np.random.get_state()
    # 临时设置GMM的随机种子（只影响GMM的初始化）
    np.random.seed(gmm_seed)
    
    # 增加 max_iter 和放宽 tol 以避免收敛警告，提高噪声样本检测准确性
    gmm_A = GaussianMixture(n_components=2, max_iter=500, tol=1e-4, reg_covar=1e-7, random_state=gmm_seed, n_init=10)
    gmm_B = GaussianMixture(n_components=2, max_iter=500, tol=1e-4, reg_covar=1e-7, random_state=gmm_seed, n_init=10)
    
    # 恢复numpy的随机状态（保持从checkpoint恢复的状态）
    np.random.set_state(old_np_state)

    gmm_A.fit(input_loss_A.cpu().numpy())
    prob_A = gmm_A.predict_proba(input_loss_A.cpu().numpy())
    prob_A = prob_A[:, gmm_A.means_.argmin()]

    gmm_B.fit(input_loss_B.cpu().numpy())
    prob_B = gmm_B.predict_proba(input_loss_B.cpu().numpy())
    prob_B = prob_B[:, gmm_B.means_.argmin()]
 
    pred_A = split_prob(prob_A, 0.5)
    pred_B = split_prob(prob_B, 0.5)
  
    torch.cuda.empty_cache()
    return torch.Tensor(pred_A), torch.Tensor(pred_B)


def do_train(start_epoch, args, model, train_loader, evaluator, optimizer,
             scheduler, checkpointer, best_selection=None):

    log_period = args.log_period
    eval_period = args.eval_period
    device = next(model.parameters()).device if hasattr(model, "parameters") else torch.device("cuda")
    num_epoch = args.num_epoch
    arguments = {}
    arguments["num_epoch"] = num_epoch
    arguments["iteration"] = 0
    if best_selection is not None:
        arguments["best_selection"] = best_selection

    logger = logging.getLogger("IADP.train")
    logger.info('start training')

    meters = {
        "loss": AverageMeter(),
        "bge_loss": AverageMeter(),
        "tse_loss": AverageMeter(),
        "bge_aug_loss": AverageMeter(),
        "tse_aug_loss": AverageMeter(),
        "sgm_loss": AverageMeter(),
        "id_loss": AverageMeter(),
        "mirm_loss": AverageMeter(),
        "img_acc": AverageMeter(),
        "txt_acc": AverageMeter(),
        "sgm_acc": AverageMeter(),  # 对齐MLLM4Text-ReID-main: 添加SGM accuracy meter
    }

    tb_writer = SummaryWriter(log_dir=args.output_dir)
    for epoch in range(start_epoch, num_epoch + 1):
        start_time = time.time()
        for meter in meters.values():
            meter.reset()

        if hasattr(model, 'module'):
            model.module.epoch = epoch
        else:
            model.epoch = epoch
        
        pred_A, pred_B = _get_loss_gmm(model, train_loader)
        
        # 注意：如果从checkpoint恢复，RNG状态已在checkpointer.resume()中恢复
        # 不要在这里重新设置随机种子，否则会破坏从checkpoint恢复的RNG状态
        # 使用当前RNG状态（可能是从checkpoint恢复的）进行随机分配
        consensus_division = pred_A + pred_B
        uncertain_mask = (consensus_division == 1)
        if uncertain_mask.sum() > 0:
            random_assignment = torch.randint(0, 2, size=(uncertain_mask.sum().item(),))
            consensus_division[uncertain_mask] += random_assignment
        
        label_hat = (consensus_division > 1).long().to(device)
        if args.distributed:
            synchronize()
        
        model.train()
        move_all_tensors = bool(getattr(args, "use_mars_enhanced", False))

        def _move_to_device(batch_dict, device_):
            moved = {}
            for k, v in batch_dict.items():
                if not torch.is_tensor(v):
                    moved[k] = v
                    continue
                # Move frequently-used tensors eagerly to avoid hidden blocking .to() inside model forward
                # Keep 'index' on CPU (used for indexing label_hat on CPU)
                keys_to_move = ("images", "caption_ids", "rcaption_ids", "sgm_ids", "sgm_labels",
                                "masked_pos", "masked_ids", "pids")
                if move_all_tensors or k in keys_to_move:
                    try:
                        moved[k] = v.contiguous().to(device_, non_blocking=True)
                    except RuntimeError:
                        meta = (tuple(v.size()), v.dtype, v.device)
                        logger.error("Move-to-device failed on key '%s' with meta %s", k, meta)
                        try:
                            torch.cuda.synchronize()
                        except Exception:
                            pass
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
                        bs = v.size(0)
                        num_chunks = min(8, max(2, bs // 8))
                        chunks = []
                        ok = True
                        for sub in torch.chunk(v.contiguous(), num_chunks, dim=0):
                            try:
                                chunks.append(sub.to(device_))
                            except RuntimeError:
                                ok = False
                                break
                        if ok:
                            moved[k] = torch.cat(chunks, dim=0)
                        else:
                            logger.error("Chunked move-to-device still failed on 'images'. Skip this batch.")
                            return None
                else:
                    moved[k] = v
            return moved

        use_amp = bool(getattr(args, "amp", False))
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

        accumulation_steps = getattr(args, "gradient_accumulation_steps", 1)
        accumulation_steps = max(1, accumulation_steps)
        
        optimizer.zero_grad()
        last_temperature = 1.0

        for n_iter, batch in enumerate(train_loader):
            moved = _move_to_device(batch, device)
            if moved is None:
                try:
                    meta = {k: (tuple(v.size()), v.dtype, v.device) if torch.is_tensor(v) else type(v).__name__
                            for k, v in batch.items()}
                    logger.error("Batch meta: %s", meta)
                except Exception:
                    pass
                continue
            batch = moved
            index = batch['index']
            batch['label_hat'] = label_hat[index.cpu()]
 
            if use_amp:
                with torch.amp.autocast('cuda', enabled=use_amp):
                    ret = model(batch)
            else:
                ret = model(batch)
            
            # 对齐MARS: 所有loss权重在processor中统一处理
            # MIRM loss权重处理
            mirm_loss_raw = ret.get('mirm_loss', torch.tensor(0.0, device=ret.get('bge_loss', torch.tensor(0.0)).device))
            if torch.is_tensor(mirm_loss_raw):
                mirm_weight = getattr(args, 'mirm_weight', 1.0)
                # 保存原始loss值用于打印（可选）
                ret['mirm_loss_raw'] = mirm_loss_raw
                # 乘以权重用于总loss计算（对齐MARS-main的config['weights'][j] * los方式）
                ret['mirm_loss'] = mirm_loss_raw * mirm_weight
            else:
                ret['mirm_loss_raw'] = mirm_loss_raw
            
            # SGM loss权重处理
            sgm_loss = ret.get('sgm_loss', torch.tensor(0.0, device=ret.get('bge_loss', torch.tensor(0.0)).device))
            if torch.is_tensor(sgm_loss):
                sgm_weight = getattr(args, 'sgm_weight', 1.0)
                ret['sgm_loss'] = sgm_loss * sgm_weight
            
            # Only optimize actual weighted loss terms.
            # NOTE: keys like `mirm_loss_raw` are for logging/debug and must not
            # contribute to backprop, otherwise MIRM gets unintentionally
            # double-counted when mirm_weight > 0.
            total_loss = sum([v for k, v in ret.items() if k.endswith("_loss")])
            
            # SGM: 更新相似度（用于下一轮的masking概率调整）
            # 只在训练时且使用SGM数据集时更新
            if model.training and hasattr(train_loader, 'dataset') and isinstance(train_loader.dataset, ImageTextSGMDataset):
                with torch.no_grad():
                    similarity_matrix = ret.get("sgm_similarity", None)
                    if similarity_matrix is None:
                        images = batch['images']
                        caption_ids = batch['caption_ids']  # 原始未masked文本
                        image_feats, _, text_feats, _ = model.base_model(images, caption_ids.long())
                        text_feats_norm = F.normalize(text_feats.float(), dim=-1)
                        image_feats_norm = F.normalize(image_feats[:, 1:, :].float(), dim=-1)
                        similarity_matrix = torch.einsum('bld,bnd->bln', text_feats_norm, image_feats_norm).max(-1)[0]
                    
                    # 更新数据集中的相似度
                    for idx, sim in zip(batch['index'].cpu().numpy(), similarity_matrix.cpu().numpy()):
                        if idx < len(train_loader.dataset.dataset):
                            # 确保sim的形状正确
                            if len(sim) == train_loader.dataset.text_length:
                                train_loader.dataset.dataset[idx] = train_loader.dataset.dataset[idx][:5] + (sim,)

            batch_size = batch['images'].shape[0]
            loss_for_meter = total_loss.item() / accumulation_steps
            meters['loss'].update(loss_for_meter, n=1)
            for key in ['bge_loss', 'tse_loss', 'bge_aug_loss', 'tse_aug_loss', 'sgm_loss', 'mirm_loss']:
                val = ret.get(key, 0.0)
                if torch.is_tensor(val):
                    val = val.item() / accumulation_steps
                meters[key].update(val, n=1)
            # 对齐MLLM4Text-ReID-main: 更新accuracy meters
            for key in ['img_acc', 'txt_acc', 'sgm_acc']:
                val = ret.get(key, 0.0)
                if torch.is_tensor(val):
                    val = val.item()
                meters[key].update(val, n=1)
            
            if 'temperature' in ret:
                if torch.is_tensor(ret['temperature']):
                    last_temperature = ret['temperature'].item()
                else:
                    last_temperature = float(ret['temperature'])
            
            scaled_loss = total_loss / accumulation_steps
         
            if use_amp:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            
            if (n_iter + 1) % accumulation_steps == 0 or (n_iter + 1) == len(train_loader):
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
            
            del ret, total_loss, scaled_loss, batch
            # Periodic empty_cache/gc is very costly; keep only epoch-level cleanup (already below)
            # and avoid per-iteration barriers (they kill throughput and don't change results).
            if args.distributed and ((n_iter + 1) % log_period == 0 or (n_iter + 1) == len(train_loader)):
                synchronize()

            if (n_iter + 1) % log_period == 0 or (n_iter + 1 == len(train_loader)):
                info_str = f"Epoch[{epoch}] Iteration[{n_iter + 1}/{len(train_loader)}]"
                # Show total loss first
                if 'loss' in meters and meters['loss'].avg is not None:
                    info_str += f", loss: {meters['loss'].avg:.4f}"
                # Show key losses only if they exist and have valid values
                key_losses = ['bge_loss', 'tse_loss', 'bge_aug_loss', 'tse_aug_loss', 'sgm_loss', 'mirm_loss']
                for k in key_losses:
                    if k in meters and meters[k].avg is not None and meters[k].avg > 0:
                        info_str += f", {k}: {meters[k].avg:.4f}"
                # Show other metrics only if > 0
                for k, v in meters.items():
                    if k not in key_losses and k != 'loss' and v.avg is not None and v.avg > 0:
                        info_str += f", {k}: {v.avg:.4f}"
                current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else scheduler.get_lr()[0]
                info_str += f", Base Lr: {current_lr:.2e}"
                logger.info(info_str)
        
 
        current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else scheduler.get_lr()[0]
        tb_writer.add_scalar('lr', current_lr, epoch)
        tb_writer.add_scalar('temperature', last_temperature, epoch)
        for k, v in meters.items():
            if v.avg > 0:
                tb_writer.add_scalar(k, v.avg, epoch)

        scheduler.step()
        torch.cuda.empty_cache()
        gc.collect()
        
        if get_rank() == 0:
            end_time = time.time()
            num_processed_batches = max(1, n_iter + 1)
            time_per_batch = (end_time - start_time) / num_processed_batches
            bj_time = time.strftime(
                "%Y-%m-%d %H:%M:%S",
                time.gmtime(start_time + 8 * 3600)
            )
            if time_per_batch > 0:
                speed = train_loader.batch_size / time_per_batch
            else:
                speed = 0.0
            logger.info(
                "Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s] BJ-Time: {}"
                .format(epoch, time_per_batch, speed, bj_time))
        # 保存latest checkpoint
        if get_rank() == 0:
            latest_arguments = arguments.copy()
            latest_arguments["epoch"] = epoch
            checkpointer.save("latest", **latest_arguments)
            logger.info(f"Latest checkpoint saved at epoch {epoch}")
        
        if epoch % eval_period == 0:
            if get_rank() == 0:
                logger.info("Validation Results - Epoch: {}".format(epoch))
                torch.cuda.empty_cache()
                gc.collect()
                auto_search = getattr(
                    args, "auto_find_best_adf",
                    getattr(args, "auto_find_best_aml", False),
                )
                try:
                    if args.distributed:
                        top1, _, task_r1_values, task_metrics = evaluator.eval(model.module.eval(), auto_search=auto_search)
                    else:
                        top1, _, task_r1_values, task_metrics = evaluator.eval(model.eval(), auto_search=auto_search)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        logger.error(f"OOM during evaluation at epoch {epoch}: {e}")
                        logger.warning("Skipping evaluation for this epoch due to OOM")
                        torch.cuda.empty_cache()
                        gc.collect()
                        continue
                    else:
                        raise
                finally:
                    torch.cuda.empty_cache()
                    gc.collect()
                
                def metric_tuple(m):
                    return (m['R1'], m['R5'], m['R10'], m['mAP'], m['mINP'], m['rSum'])

                target_key = 'BGE+TSE+ADF-t2i' if 'BGE+TSE+ADF-t2i' in task_metrics else 'BGE+TSE-t2i'
                current_metrics = task_metrics.get(target_key, None)
                if current_metrics is None:
                    logger.warning(f"Target metric '{target_key}' not found. Skip saving best this epoch.")
                else:
                    current_tuple = metric_tuple(current_metrics)
                    if 'best_selection' not in arguments or current_tuple > arguments['best_selection']:
                        arguments['best_selection'] = current_tuple
                        arguments["epoch"] = epoch
                        checkpointer.save("best", **arguments)
                        logger.info(
                            f"New best ({target_key}) saved at epoch {epoch}: "
                            f"R1={current_metrics['R1']:.2f}, R5={current_metrics['R5']:.2f}, "
                            f"R10={current_metrics['R10']:.2f}, mAP={current_metrics['mAP']:.2f}, "
                            f"mINP={current_metrics['mINP']:.2f}, rSum={current_metrics['rSum']:.2f}"
                        )
 
    if get_rank() == 0 and 'best_selection' in arguments:
        best_metrics = arguments['best_selection']
        best_epoch = arguments.get('epoch', 'unknown')
        logger.info(
            "best.pth selection tuple (R1,R5,R10,mAP,mINP,rSum): "
            f"{tuple(f'{m:.2f}' for m in best_metrics)} at epoch {best_epoch}"
        )
                    
def do_inference(model, test_img_loader, test_txt_loader, task_name=None, args=None):
    logger = logging.getLogger("IADP.eval")
    logger.info("Enter inferencing")

    evaluator = Evaluator(test_img_loader, test_txt_loader)
    auto_search = (
        getattr(args, "auto_find_best_adf", getattr(args, "auto_find_best_aml", False))
        if args else False
    )
    top1, dict_, task_r1_values, task_metrics = evaluator.eval(model.eval(), auto_search=auto_search)
    
    target_key = 'BGE+TSE+ADF-t2i' if 'BGE+TSE+ADF-t2i' in task_metrics else 'BGE+TSE-t2i'
    if target_key in task_metrics:
        best_metrics = task_metrics[target_key]
        logger.info(
            f"Best model metrics ({target_key}): "
            f"R1={best_metrics['R1']:.2f}, R5={best_metrics['R5']:.2f}, "
            f"R10={best_metrics['R10']:.2f}, mAP={best_metrics['mAP']:.2f}, "
            f"mINP={best_metrics['mINP']:.2f}, rSum={best_metrics['rSum']:.2f}"
        )
    
    return dict_

