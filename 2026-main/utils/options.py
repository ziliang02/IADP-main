import argparse


def _str2bool(v):
    if isinstance(v, bool):
        return v
    v_lower = v.lower()
    if v_lower in ("yes", "true", "t", "1", "y"):
        return True
    if v_lower in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{v}'.")


def get_args():
    parser = argparse.ArgumentParser(description="IRRA Args")
    base_group = parser.add_argument_group("Base")
    base_group.add_argument('--pre_model_root', type=str, default='',
                            help='root folder of pretrained weights (empty = no pretrain)')
    base_group.add_argument("--name", default="mars_enhanced", help="experiment name to save")
    base_group.add_argument("--output_dir", default="logs")
    base_group.add_argument("--training", dest='training', default=True, action='store_true', help=argparse.SUPPRESS)
    base_group.add_argument("--test", dest='training', action='store_false')
    base_group.add_argument("--amp", action="store_true", default=False, help="enable CUDA AMP mixed precision")
    base_group.add_argument("--local_rank", default=0, type=int)
    base_group.add_argument("--log_period", default=100, type=int)
    base_group.add_argument("--eval_period", default=1, type=int)
    base_group.add_argument("--val_dataset", default="test")
    base_group.add_argument("--resume", default=False, action='store_true',
                            help='Resume training from checkpoint')
    base_group.add_argument("--resume_ckpt_file", default="",
                            help='Path to checkpoint file to resume from')
    base_group.add_argument("--clip_cache_dir", type=str, default="", help="override CLIP download cache dir")

    model_group = parser.add_argument_group("Model & Loss")
    model_group.add_argument("--pretrain_choice", default='ViT-B/16')
    model_group.add_argument("--temperature", type=float, default=0.02, help="initial temperature value")
    model_group.add_argument("--loss_names", default='sdm+id+sgm', help="which loss to use ['sgm', 'cmpm', 'id', 'itc', 'sdm']")
    model_group.add_argument("--tau", default=0.015, type=float)
    model_group.add_argument("--margin", default=0.1, type=float)
    model_group.add_argument("--label_smooth", type=float, default=0.0, help="Label smoothing coefficient for contrastive loss")
    model_group.add_argument("--select_ratio", default=0.3, type=float)

    mars_group = parser.add_argument_group("MARS/IADP Modules")
    mars_group.add_argument("--use_mars_enhanced", type=_str2bool, nargs='?', const=True, default=False,
                            help="use MARS enhanced model (True/False, default False)")
    mars_group.add_argument("--mars_warmup_epochs", type=int, default=0, help="freeze MARS-specific losses for the first N epochs")
    mars_group.add_argument("--sgm_weight", type=float, default=1.0, help="loss weight for SGM")
    mars_group.add_argument("--cmt_depth", type=int, default=4, help="depth of cross-modal transformer for SGM")
    mars_group.add_argument("--mask_ratio", type=float, default=0.75, help="mask ratio for MIRM (0.0 to disable)")
    mars_group.add_argument("--mirm_weight", type=float, default=1.0, help="loss weight for MIRM")
    mars_group.add_argument("--decoder_heads", type=int, default=8, help="number of decoder heads for MIRM")
    mars_group.add_argument("--decoder_layers", type=int, default=4, help="number of decoder layers for MIRM")
    mars_group.add_argument("--decoder_dropout", type=float, default=0.1, help="dropout rate in MIRM decoder")
    mars_group.add_argument("--norm_pix_loss", default=False, action='store_true', help="normalize pixel loss for MIRM")
    mars_group.add_argument("--adf_bge_weight", type=float, default=0.5, help="weight for BGE similarity in ADF")
    mars_group.add_argument("--adf_tse_weight", type=float, default=0.5, help="weight for TSE similarity in ADF")
    mars_group.add_argument("--auto_find_best_adf", action="store_true", default=False,
                            help="automatically find best ADF weights during inference")
    # Backward compatibility for existing configs and command lines.
    mars_group.add_argument("--aml_bge_weight", type=float, default=None, help=argparse.SUPPRESS)
    mars_group.add_argument("--aml_tse_weight", type=float, default=None, help=argparse.SUPPRESS)
    mars_group.add_argument("--auto_find_best_aml", action="store_true", default=False, help=argparse.SUPPRESS)

    data_group = parser.add_argument_group("Data")
    data_group.add_argument("--dataset_name", default="CUHK-PEDES", help="[CUHK-PEDES, ICFG-PEDES, RSTPReid]")
    data_group.add_argument("--root_dir", default="/home/qinyang/projects/data")
    data_group.add_argument("--batch_size", type=int, default=64)
    data_group.add_argument("--test_batch_size", type=int, default=512, help="batch size for evaluation.")
    data_group.add_argument("--num_workers", type=int, default=8)
    data_group.add_argument("--sampler", default="random", help="choose sampler from [identity, random]")
    data_group.add_argument("--num_instance", type=int, default=4)
    data_group.add_argument("--img_size", type=tuple, default=(384,128))
    data_group.add_argument("--stride_size", type=int, default=16)
    data_group.add_argument("--text_length", type=int, default=77)
    data_group.add_argument("--vocab_size", type=int, default=49408)
    data_group.add_argument("--img_aug", default=False, action='store_true')
    data_group.add_argument("--txt_aug", default=False, action='store_true')
    data_group.add_argument("--noisy_rate", default=0.2, type=float)
    data_group.add_argument("--noisy_file", default='', type=str)

    optim_group = parser.add_argument_group("Optimization")
    optim_group.add_argument("--optimizer", type=str, default="Adam", help="[SGD, Adam, Adamw]")
    optim_group.add_argument("--lr", type=float, default=1e-5)
    optim_group.add_argument("--lr_factor", type=float, default=5.0, help="lr factor for random init modules")
    optim_group.add_argument("--bias_lr_factor", type=float, default=2.)
    optim_group.add_argument("--momentum", type=float, default=0.9)
    optim_group.add_argument("--weight_decay", type=float, default=4e-5)
    optim_group.add_argument("--weight_decay_bias", type=float, default=0.)
    optim_group.add_argument("--alpha", type=float, default=0.9)
    optim_group.add_argument("--beta", type=float, default=0.999)
    optim_group.add_argument("--gradient_accumulation_steps", type=int, default=1,
                             help="effective batch size = batch_size * gradient_accumulation_steps")
    optim_group.add_argument("--num_epoch", type=int, default=60)
    optim_group.add_argument("--milestones", type=int, nargs='+', default=(20, 50), help="StepLR milestones")
    optim_group.add_argument("--gamma", type=float, default=0.1)
    optim_group.add_argument("--warmup_factor", type=float, default=0.1)
    optim_group.add_argument("--warmup_epochs", type=int, default=5)
    optim_group.add_argument("--warmup_method", type=str, default="linear")
    optim_group.add_argument("--lrscheduler", type=str, default="cosine", help="Learning rate scheduler: 'step' or 'cosine'")
    optim_group.add_argument("--target_lr", type=float, default=0)
    optim_group.add_argument("--power", type=float, default=0.9)

    # Legacy compatibility args: keep parsing old scripts/configs but hide from normal help.
    parser.add_argument("--decoder_dim", type=int, default=512, help=argparse.SUPPRESS)
    parser.add_argument("--num_patches", type=int, default=576, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.aml_bge_weight is not None:
        args.adf_bge_weight = args.aml_bge_weight
    if args.aml_tse_weight is not None:
        args.adf_tse_weight = args.aml_tse_weight
    if args.auto_find_best_aml:
        args.auto_find_best_adf = True
    # Do not persist deprecated AML keys in newly generated configs.
    del args.aml_bge_weight
    del args.aml_tse_weight
    del args.auto_find_best_aml

    # Auto-simplify: when MARS enhancement is off, disable enhancement-only knobs.
    if not args.use_mars_enhanced:
        args.sgm_weight = 0.0
        args.mirm_weight = 0.0
        args.mask_ratio = 0.0
        args.cmt_depth = 0
    return args