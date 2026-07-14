import torch
import torch.nn as nn
import torch.nn.functional as F

 
def compute_sdm_per(scores, pid, logit_scale, epsilon=1e-8):
    batch_size = scores.shape[0]
    pid = pid.reshape((batch_size, 1))
    pid_dist = pid - pid.t()
    labels = (pid_dist == 0).float()

    t2i_cosine_theta = scores
    i2t_cosine_theta = t2i_cosine_theta.t()

    text_proj_image = logit_scale * t2i_cosine_theta
    image_proj_text = logit_scale * i2t_cosine_theta

    labels_distribute = labels / labels.sum(dim=1, keepdim=True)

    i2t_pred = F.softmax(image_proj_text, dim=1)
    i2t_loss = i2t_pred * (F.log_softmax(image_proj_text, dim=1) - torch.log(labels_distribute + epsilon))
    t2i_pred = F.softmax(text_proj_image, dim=1)
    t2i_loss = t2i_pred * (F.log_softmax(text_proj_image, dim=1) - torch.log(labels_distribute + epsilon))

    loss = torch.sum(i2t_loss, dim=1) + torch.sum(t2i_loss, dim=1)

    return loss

def compute_TRL_per(scores, pid, margin=0.2, tau=0.02):
    batch_size = scores.shape[0]
    pid = pid.reshape((batch_size, 1))
    pid_dist = pid - pid.t()
    labels = (pid_dist == 0).float().to(scores.device)
    mask = 1 - labels

    scores = scores.float()
    scores_div_tau_1 = (scores / tau).clamp(max=80.0)
    scores_div_tau_2 = (scores.t() / tau).clamp(max=80.0)
    alpha_1 = (scores_div_tau_1.exp() * labels / (scores_div_tau_1.exp() * labels).sum(dim=1, keepdim=True)).detach()
    alpha_2 = (scores_div_tau_2.exp() * labels / (scores_div_tau_2.exp() * labels).sum(dim=1, keepdim=True)).detach()

    pos_1 = (alpha_1 * scores).sum(1)
    pos_2 = (alpha_2 * scores.t()).sum(1)

    neg_1 = (mask*scores).max(1)[0]
    neg_2 = (mask*scores.t()).max(1)[0]

    cost_1 = (margin + neg_1 - pos_1).clamp(min=0)
    cost_2 = (margin + neg_2 - pos_2).clamp(min=0)
    return cost_1 + cost_2

 
def compute_InfoNCE_per(scores, logit_scale):
    logits_per_image = logit_scale * scores
    logits_per_text = logits_per_image.t()

    p1 = F.softmax(logits_per_image, dim=1)
    p2 = F.softmax(logits_per_text, dim=1)

    loss = (- p1.diag().log() - p2.diag().log()) / 2
    return loss

def compute_TAL_per(scores, pid, tau, margin, label_smooth=0.0):
    """
    Compute TAL (Triplet-Anchor Loss) with optional label smoothing.
    
    Args:
        scores: similarity scores [B, B]
        pid: person IDs [B]
        tau: temperature parameter
        margin: margin parameter
        label_smooth: label smoothing coefficient (0.0 to disable, default 0.0)
    """
    batch_size = scores.shape[0]
    pid = pid.reshape((batch_size, 1))
    pid_dist = pid - pid.t()
    labels = (pid_dist == 0).float().to(scores.device)
    
    # Label Smoothing (借鉴 MRA)
    if 0 < label_smooth < 1:
        num_classes = labels.shape[1]
        labels = (1 - label_smooth) * labels + label_smooth / num_classes
    
    mask = 1 - labels

    scores = scores.float()
    
    scores_div_tau_i2t = (scores / tau).clamp(max=80.0)
    exp_scores_i2t = scores_div_tau_i2t.exp()
    exp_labels_sum_i2t = (exp_scores_i2t * labels).sum(dim=1, keepdim=True)
    alpha_i2t = (exp_scores_i2t * labels / exp_labels_sum_i2t).detach()
    
    scores_div_tau_t2i = (scores.t() / tau).clamp(max=80.0)
    exp_scores_t2i = scores_div_tau_t2i.exp()
    exp_labels_sum_t2i = (exp_scores_t2i * labels).sum(dim=1, keepdim=True)
    alpha_t2i = (exp_scores_t2i * labels / exp_labels_sum_t2i).detach()

    exp_term_i2t = (exp_scores_i2t * mask).sum(1).clamp(max=10e35)
    log_term_i2t = exp_term_i2t.log()
    
    exp_term_t2i = (exp_scores_t2i * mask).sum(1).clamp(max=10e35)
    log_term_t2i = exp_term_t2i.log()

    loss_i2t = (- (alpha_i2t*scores).sum(1) + tau * log_term_i2t + margin).clamp(min=0)
    loss_t2i = (- (alpha_t2i*scores.t()).sum(1) + tau * log_term_t2i + margin).clamp(min=0)
    
    return loss_i2t + loss_t2i 

def compute_rbs(i_feats, t_feats, i_tse_f, t_tse_f, pid, label_hat=None, tau=0.02, margin=0.1, loss_type='TAL', logit_scale=50, label_smooth=0.0):
    loss_bgm, sims1 = compute_per_loss(i_feats, t_feats, pid, tau, margin, loss_type, logit_scale, label_smooth=label_smooth)
    loss_tse, _ = compute_per_loss(i_tse_f, t_tse_f, pid, tau, margin, loss_type, logit_scale, label_smooth=label_smooth)

    loss_bgm = (label_hat*loss_bgm).sum()
    loss_tse = (label_hat*loss_tse).sum()
    
    if loss_type in ['TAL','TRL']:
        return loss_bgm, loss_tse, sims1
    else:
        return loss_bgm/label_hat.sum(), loss_tse/label_hat.sum(), sims1

def compute_per_loss(image_features, text_features, pid, tau=0.02, margin=0.2, loss_type='TAL', logit_scale=50, label_smooth=0.0):
    image_norm = image_features / image_features.norm(dim=-1, keepdim=True)
    text_norm = text_features / text_features.norm(dim=-1, keepdim=True)
    scores = text_norm @ image_norm.t()

    if 'TAL' in loss_type:
        per_loss = compute_TAL_per(scores, pid, tau, margin=margin, label_smooth=label_smooth)
    elif 'TRL' in loss_type:
        per_loss = compute_TRL_per(scores, pid, tau=tau, margin=margin)
    elif 'InfoNCE' in loss_type:
        per_loss = compute_InfoNCE_per(scores, logit_scale)
    elif 'SDM' in loss_type:
        per_loss = compute_sdm_per(scores, pid, logit_scale)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    return per_loss, scores.diag()

def compute_sgm(scores, labels):
    """
    Compute SGM (Masked Language Modeling) loss
    对齐MLLM4Text-ReID-main的实现
    """
    ce = nn.CrossEntropyLoss(ignore_index=0)
    return ce(scores, labels)
