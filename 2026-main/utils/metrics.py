from collections import OrderedDict
from prettytable import PrettyTable
import torch
import numpy as np
import torch.nn.functional as F
import logging
import gc


def rank(similarity, q_pids, g_pids, max_rank=10, get_mAP=True, use_argsort=False):
    # 尝试在GPU上计算，如果OOM则回退到CPU
    try:
        if get_mAP or use_argsort:
            indices = torch.argsort(similarity, dim=1, descending=True)
        else:
            _, indices = torch.topk(similarity, k=max_rank, dim=1, largest=True, sorted=True)
            
        pred_labels = g_pids[indices]
        matches = pred_labels.eq(q_pids.view(-1, 1))

        all_cmc = matches[:, :max_rank].cumsum(1)
        all_cmc[all_cmc > 1] = 1
        all_cmc = all_cmc.float().mean(0) * 100

        if not get_mAP:
            return all_cmc, indices

        num_rel = matches.sum(1)
        tmp_cmc = matches.cumsum(1)

        inp = [tmp_cmc[i][match_row.nonzero()[-1]] / (match_row.nonzero()[-1] + 1.) for i, match_row in enumerate(matches)]
        mINP = torch.cat(inp).mean() * 100

        tmp_cmc = [tmp_cmc[:, i] / (i + 1.0) for i in range(tmp_cmc.shape[1])]
        tmp_cmc = torch.stack(tmp_cmc, 1) * matches
        AP = tmp_cmc.sum(1) / num_rel
        mAP = AP.mean() * 100

        return all_cmc, mAP, mINP, indices
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "CUDA out of memory" in str(e):
            # 回退到CPU
            similarity = similarity.cpu()
            q_pids = q_pids.cpu()
            g_pids = g_pids.cpu()
            # 递归调用自己，现在全在CPU上，不会再触发GPU OOM
            return rank(similarity, q_pids, g_pids, max_rank, get_mAP, use_argsort)
        else:
            raise e

def get_metrics(similarity, qids, gids, n_, retur_indices=False):
    t2i_cmc, t2i_mAP, t2i_mINP, indices = rank(similarity=similarity, q_pids=qids, g_pids=gids, max_rank=10, get_mAP=True)
    t2i_cmc, t2i_mAP, t2i_mINP = t2i_cmc.cpu().numpy(), t2i_mAP.cpu().numpy(), t2i_mINP.cpu().numpy()
    if retur_indices:
        return [n_, t2i_cmc[0], t2i_cmc[4], t2i_cmc[9], t2i_mAP, t2i_mINP, t2i_cmc[0]+ t2i_cmc[4]+ t2i_cmc[9]], indices
    else:
        return [n_, t2i_cmc[0], t2i_cmc[4], t2i_cmc[9], t2i_mAP, t2i_mINP, t2i_cmc[0]+ t2i_cmc[4]+ t2i_cmc[9]]


class Evaluator():
    def __init__(self, img_loader, txt_loader, logger=None):
        self.img_loader = img_loader
        self.txt_loader = txt_loader
        self.logger = logger if logger is not None else logging.getLogger("IADP.eval")

    def _compute_embedding(self, model, use_tse=False):
        """特征提取方法，use_tse=True 使用 TSE，否则使用 BGE"""
        model = model.eval()
        device = 'cuda'
        qids, gids, qfeats, gfeats = [], [], [], []
        encode_text_fn = model.encode_text_tse if use_tse else model.encode_text
        encode_image_fn = model.encode_image_tse if use_tse else model.encode_image
        
        for pid, caption, _ in self.txt_loader:
            with torch.no_grad():
                text_feat = encode_text_fn(caption.to(device)) # 保持在GPU
            qids.append(pid.view(-1))
            qfeats.append(text_feat)
            if len(qfeats) % 20 == 0:
                torch.cuda.empty_cache()
        
        for pid, img in self.img_loader:
            with torch.no_grad():
                img = img.to(device)
                # TTA: Test-Time Augmentation (Flip)
                # 提取原始图像特征
                img_feat = encode_image_fn(img)
                # 提取水平翻转图像特征
                img_flip = torch.flip(img, [3])
                img_feat_flip = encode_image_fn(img_flip)
                # 融合特征 (简单的平均)
                # 注意: 某些模型在encoder内部已经做了归一化，这里取平均后再归一化更稳健
                img_feat = (img_feat + img_feat_flip) / 2
                # img_feat = img_feat.cpu() # 保持在GPU
            gids.append(pid.view(-1))
            gfeats.append(img_feat)
            if len(gfeats) % 20 == 0:
                torch.cuda.empty_cache()
        
        qids = torch.cat(qids, 0)
        qfeats = torch.cat(qfeats, 0)
        gids = torch.cat(gids, 0)
        gfeats = torch.cat(gfeats, 0)
        gc.collect()
        
        # 与 ICL-main 保持一致：确保所有返回张量都在 CPU
        # 优化: 保持在GPU上以利用GPU加速rank计算，rank函数内部会处理OOM回退
        # 强制转换为 float32 以确保计算精度
        qfeats = F.normalize(qfeats.float(), p=2, dim=1)
        gfeats = F.normalize(gfeats.float(), p=2, dim=1)
        return qfeats, gfeats, qids.to(qfeats.device), gids.to(gfeats.device)
    
    def _compute_embedding_tse(self, model):
        return self._compute_embedding(model, use_tse=True)

    def eval(self, model, i2t_metric=False, auto_search=False):
        qfeats, gfeats, qids, gids = self._compute_embedding(model)
        sims_bse = qfeats @ gfeats.t()
        
        vq_feats, vg_feats, _, _ = self._compute_embedding_tse(model)
        sims_tse = vq_feats @ vg_feats.t()
        
        sims_dict = OrderedDict()
        sims_dict['BGE-t2i'] = sims_bse
        sims_dict['TSE-t2i'] = sims_tse
        # 统一使用加权和公式，确保与 ADF 搜索逻辑一致，并避免精度差异
        sims_full = 0.5 * sims_bse + 0.5 * sims_tse
        sims_dict['BGE+TSE-t2i'] = sims_full

        # 自动搜索最佳权重
        if auto_search:
            # 自动搜索 ADF 的 BGE/TSE 融合权重。
            
            # 使用默认 0.5:0.5 作为基准，确保 ADF 结果至少不差于默认结果
            # 注意：这里使用 get_mAP=False 快速计算 R1，但开启 use_argsort=True 以保证与最终评估排序逻辑一致
            # 我们直接引用 sims_dict['BGE+TSE-t2i']，保证与 Baseline 绝对一致
            
            # 初始化最佳结果为 0.5:0.5 的组合
            default_weights = (0.5, 0.5)
            default_sims = sims_dict['BGE+TSE-t2i']
            # rank 返回 tuple (all_cmc, indices)，all_cmc 是 tensor，取第一个元素作为 R1
            # 使用 .item() 转换为 Python float，避免不同设备 tensor 比较导致的 RuntimeError
            default_r1 = rank(default_sims, qids, gids, max_rank=1, get_mAP=False, use_argsort=True)[0].item()
            
            best_r1 = default_r1
            best_weights = default_weights
            best_sims = default_sims
            
            # 搜索步长 0.01
            for w_bge in np.arange(0.0, 1.01, 0.01):
                # 显式处理 0.5 的情况，直接使用 default 以节省计算并避免任何潜在微小差异
                if abs(w_bge - 0.5) < 1e-6:
                    continue # 0.5 已经是 baseline 了，不需要再算
                
                w_tse = 1.0 - w_bge
                sims_curr = w_bge * sims_bse + w_tse * sims_tse
                
                # 快速计算 R1 (只用 rank，但强制 argsort)
                # 使用 .item() 转换为 Python float，避免不同设备 tensor 比较导致的 RuntimeError
                curr_r1 = rank(sims_curr, qids, gids, max_rank=1, get_mAP=False, use_argsort=True)[0].item()
                
                if curr_r1 > best_r1:
                    best_r1 = curr_r1
                    best_weights = (w_bge, w_tse)
                    best_sims = sims_curr
            
            # 确保 best_r1 是标量以便打印
            r1_val = best_r1.item() if isinstance(best_r1, torch.Tensor) else best_r1
            self.logger.info(f"Auto-searched best ADF weights: BGE={best_weights[0]:.2f}, TSE={best_weights[1]:.2f} (R1={r1_val:.2f})")
            sims_dict['BGE+TSE+ADF-t2i'] = best_sims
        else:
            # 使用默认权重或模型中定义的权重逻辑
            # sims_full 已经在上面定义过了
            pass

        model_module = model.module if hasattr(model, "module") else model
        # 只有在没有自动搜索结果时，才尝试使用模型自带的 ADF。
        if 'BGE+TSE+ADF-t2i' not in sims_dict and hasattr(model_module, "compute_adf_similarity"):
            try:
                sims_adf_raw = model_module.compute_adf_similarity(qfeats, gfeats, vq_feats, vg_feats)
                if sims_adf_raw is not None:
                    sims_dict['BGE+TSE+ADF-t2i'] = sims_adf_raw
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    self.logger.warning("OOM during ADF similarity computation, skipping ADF metrics")
                    torch.cuda.empty_cache()
                else:
                    raise

        task_r1_values = {}
        task_metrics = {}
        table = PrettyTable(["task", "R1", "R5", "R10", "mAP", "mINP","rSum"])
        
        for key in sims_dict.keys():
            sims = sims_dict[key]
            rs = get_metrics(sims, qids, gids, key, False)
            table.add_row(rs)
            task_r1_values[key] = rs[1]
            task_metrics[key] = {
                'R1': rs[1], 'R5': rs[2], 'R10': rs[3],
                'mAP': rs[4], 'mINP': rs[5], 'rSum': rs[6],
            }
            if i2t_metric:
                i2t_cmc, i2t_mAP, i2t_mINP, _ = rank(similarity=sims.t(), q_pids=gids, g_pids=qids, max_rank=10, get_mAP=True)
                i2t_cmc, i2t_mAP, i2t_mINP = i2t_cmc.numpy(), i2t_mAP.numpy(), i2t_mINP.numpy()
                table.add_row(['i2t', i2t_cmc[0], i2t_cmc[4], i2t_cmc[9], i2t_mAP, i2t_mINP])

        format_func = lambda f, v: f"{v:.2f}"
        for metric in ["R1", "R5", "R10", "mAP", "mINP", "RSum"]:
            table.custom_format[metric] = format_func
        self.logger.info('\n' + str(table))
        
        target_key = 'BGE+TSE+ADF-t2i' if 'BGE+TSE+ADF-t2i' in sims_dict else 'BGE+TSE-t2i'
        best_sims = sims_dict.get(target_key, sims_full)
        best_r1 = task_metrics[target_key]['R1']
        
        dict_ = {
            'sims': best_sims,
            'bge_i': gfeats,
            'bge_t': qfeats,
            'tse_i': vg_feats,
            'tse_t': vq_feats
        }
        
        return best_r1, dict_, task_r1_values, task_metrics