import os
import os.path as op
import torch
import argparse
import gc

from datasets import build_dataloader
from processor.processor import do_inference
from utils.checkpoint import Checkpointer
from utils.logger import setup_logger
from model import build_model
from utils.iotools import load_train_configs

os.environ['CUDA_VISIBLE_DEVICES'] = '1'

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="TranTextReID Test")
    parser.add_argument("--config_file", type=str, help="Path to configs.yaml file")
    parser.add_argument("--checkpoint_dir", type=str, help="Directory containing best.pth")
    parser.add_argument("--checkpoint_path", type=str, help="Direct path to checkpoint file (e.g., best.pth)")
    parser.add_argument("--root_dir", type=str, default=None, help="Override root directory for dataset (overrides config file)")
    parser.add_argument("--adf_bge_weight", "--aml_bge_weight", dest="adf_bge_weight",
                        type=float, default=None, help="Override BGE weight in ADF")
    parser.add_argument("--adf_tse_weight", "--aml_tse_weight", dest="adf_tse_weight",
                        type=float, default=None, help="Override TSE weight in ADF")
    # 默认开启，可使用新名称或旧名称关闭自动搜索。
    parser.add_argument("--no_auto_find_best_adf", "--no_auto_find_best_aml",
                        dest="no_auto_find_best_adf", action="store_true",
                        help="Disable automatically finding best ADF weights")
    parser.add_argument("--dataset_name", type=str, default=None, help="Override dataset_name for testing cross-dataset generalization")
    args = parser.parse_args()
    
    # 默认开启，除非指定了关闭
    args.auto_find_best_adf = not args.no_auto_find_best_adf
    
    if args.checkpoint_path:
        checkpoint_path = op.abspath(args.checkpoint_path)
        checkpoint_dir = op.dirname(checkpoint_path)
    elif args.checkpoint_dir:
        checkpoint_dir = op.abspath(args.checkpoint_dir)
        checkpoint_path = op.join(checkpoint_dir, 'best.pth')
    else:
        if args.config_file:
            checkpoint_dir = op.dirname(op.abspath(args.config_file))
        else:
            checkpoint_dir = '/app/IADP-main/run_logs/CUHK-PEDES_without_pre/mars_enhanced_CUHK-PEDES/2025-11-29 15-47/'
        checkpoint_path = op.join(checkpoint_dir, 'best.pth')
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    config_file = args.config_file or op.join(checkpoint_dir, 'configs.yaml')
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Config file not found: {config_file}")
    
    train_args = load_train_configs(config_file)
    train_args.training = False
    train_args.output_dir = checkpoint_dir
    
    # 如果提供了dataset_name参数，覆盖配置文件中的数据集名称以进行跨域测试
    if args.dataset_name is not None:
        train_args.dataset_name = args.dataset_name
        logger = setup_logger('IADP', save_dir=checkpoint_dir, if_train=False)
        logger.info(f"Overriding dataset_name with: {args.dataset_name} for cross-dataset evaluation")
    
    # 如果提供了root_dir参数，覆盖配置文件中的路径
    if args.root_dir is not None:
        train_args.root_dir = args.root_dir
        logger = setup_logger('IADP', save_dir=checkpoint_dir, if_train=False)
        logger.info(f"Overriding root_dir with: {args.root_dir}")
    else:
        logger = setup_logger('IADP', save_dir=checkpoint_dir, if_train=False)
    
    logger.info(f"Testing checkpoint: {op.basename(checkpoint_path)}")
    
    if args.adf_bge_weight is not None:
        train_args.adf_bge_weight = args.adf_bge_weight
    if args.adf_tse_weight is not None:
        train_args.adf_tse_weight = args.adf_tse_weight
    
    # 传递自动搜索参数
    train_args.auto_find_best_adf = args.auto_find_best_adf
    
    if any([args.adf_bge_weight is not None, args.adf_tse_weight is not None]):
        logger.info(f"ADF weights overridden: BGE={train_args.adf_bge_weight}, "
                   f"TSE={train_args.adf_tse_weight}")
    
    test_img_loader, test_txt_loader, num_classes = build_dataloader(train_args)
    
    model = build_model(train_args, num_classes)
    model.eval()
    model = model.cuda()
    
    
    checkpointer = Checkpointer(model)
    checkpoint_data = checkpointer.load(f=checkpoint_path)
    model.eval()
    
    if 'epoch' in checkpoint_data:
        epoch_value = checkpoint_data['epoch']
        if hasattr(model, "module"):
            model.module.epoch = epoch_value
        else:
            model.epoch = epoch_value
    
    torch.cuda.empty_cache()
    do_inference(model, test_img_loader, test_txt_loader, task_name=op.basename(checkpoint_path).replace('.pth', ''), args=train_args)
    
    # 清理内存，避免在循环测试时内存泄漏
    del model, test_img_loader, test_txt_loader, checkpointer
    torch.cuda.empty_cache()
    gc.collect()
