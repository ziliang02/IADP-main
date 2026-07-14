import logging
import random
import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader
from datasets.sampler import RandomIdentitySampler
from datasets.sampler_ddp import RandomIdentitySampler_DDP

from utils.comm import get_world_size

from .bases import ImageDataset, TextDataset, ImageTextDataset, ImageTextSGMDataset

from .cuhkpedes import CUHKPEDES
from .icfgpedes import ICFGPEDES
from .rstpreid import RSTPReid
from .ufine import UFine6926

__factory = {'CUHK-PEDES': CUHKPEDES, 'ICFG-PEDES': ICFGPEDES, 'RSTPReid': RSTPReid, 'UFine6926': UFine6926}


def _worker_init_fn(worker_id):
    """设置worker进程的随机种子以确保可复现性"""
    base_seed = 321
    worker_seed = base_seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def build_transforms(img_size=(384, 128), aug=False, is_train=True):
    height, width = img_size

    mean = [0.48145466, 0.4578275, 0.40821073]
    std = [0.26862954, 0.26130258, 0.27577711]

    if not is_train:
        transform = T.Compose([
            T.Resize((height, width)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
        return transform

    if aug:
        transform = T.Compose([
            T.Resize((height, width)),
            T.RandomHorizontalFlip(0.5),
            T.Pad(10),
            T.RandomCrop((height, width)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
            T.RandomErasing(scale=(0.02, 0.3), value=mean),
        ])
    else:
        transform = T.Compose([
            T.Resize((height, width)),
            T.RandomHorizontalFlip(0.5),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
    return transform


def collate(batch):
    """高效的batch collate函数"""
    keys = set().union(*(b.keys() for b in batch))
    dict_batch = {k: [b.get(k) for b in batch] for k in keys}
    
    batch_tensor_dict = {}
    for k, v in dict_batch.items():
        if not v or v[0] is None:
            continue
        if isinstance(v[0], int):
            batch_tensor_dict[k] = torch.tensor(v)
        elif torch.is_tensor(v[0]):
            batch_tensor_dict[k] = torch.stack(v)
        else:
            raise TypeError(f"Unexpected data type: {type(v[0])} in a batch.")
    return batch_tensor_dict

def build_dataloader(args, tranforms=None):
    logger = logging.getLogger("IADP.dataset")

    if args.distributed:
        num_workers = args.num_workers
    else:
        import multiprocessing
        try:
            start_method = multiprocessing.get_start_method()
            if start_method == 'spawn':
                num_workers = min(args.num_workers, 8) if hasattr(args, 'num_workers') and args.num_workers > 0 else 4
                logger.info(f"Non-distributed mode with spawn: using num_workers={num_workers}")
            else:
                num_workers = 0
                logger.info(f"Non-distributed mode with {start_method}: using num_workers=0")
        except RuntimeError:
            num_workers = 0
            logger.info(f"Non-distributed mode: using num_workers=0 (default)")
    dataset = __factory[args.dataset_name](root=args.root_dir)
    num_classes = len(dataset.train_id_container)
    
    if args.training:
        train_transforms = build_transforms(img_size=args.img_size,
                                            aug=args.img_aug,
                                            is_train=True)
        val_transforms = build_transforms(img_size=args.img_size,
                                          is_train=False)

        # 使用SGM数据集（如果启用SGM）或标准数据集
        use_sgm = getattr(args, 'sgm_weight', 0.0) > 0 or getattr(args, 'use_sgm', False)
        if use_sgm:
            train_set = ImageTextSGMDataset(dataset.train, args,
                                    train_transforms,
                                text_length=args.text_length)
        else:
            train_set = ImageTextDataset(dataset.train, args,
                                train_transforms,
                            text_length=args.text_length)

        # 创建generator以确保可复现性
        # 使用当前的torch随机状态（可能已经从checkpoint恢复）
        generator = torch.Generator()
        # 如果torch.initial_seed()为0，说明还没有设置过种子，使用默认值321
        # 否则使用当前的随机状态（从checkpoint恢复的状态）
        current_seed = torch.initial_seed()
        if current_seed == 0:
            generator.manual_seed(321)
        else:
            # 使用当前torch的随机状态来初始化generator
            # 直接使用当前的随机状态
            generator.set_state(torch.random.get_rng_state())
        
        if args.sampler == 'identity':
            if args.distributed:
                logger.info('using ddp random identity sampler')
                mini_batch_size = args.batch_size // get_world_size()
                data_sampler = RandomIdentitySampler_DDP(dataset.train, args.batch_size, args.num_instance)
                batch_sampler = torch.utils.data.sampler.BatchSampler(data_sampler, mini_batch_size, True)
                train_loader = DataLoader(
                    train_set,
                    batch_sampler=batch_sampler,
                    num_workers=num_workers,
                    collate_fn=collate,
                    persistent_workers=(num_workers > 0),
                    pin_memory=True,
                    # prefetch_factor is only valid when num_workers > 0
                    **({"prefetch_factor": 4} if num_workers > 0 else {}),
                    worker_init_fn=_worker_init_fn if num_workers > 0 else None,
                    generator=generator,
                )
            else:
                logger.info(f'using random identity sampler: batch_size: {args.batch_size}, id: {args.batch_size // args.num_instance}, instance: {args.num_instance}')
                train_loader = DataLoader(train_set, batch_size=args.batch_size,
                                          sampler=RandomIdentitySampler(dataset.train, args.batch_size, args.num_instance),
                                          num_workers=num_workers, collate_fn=collate, persistent_workers=False,
                                          pin_memory=True, worker_init_fn=_worker_init_fn if num_workers > 0 else None,
                                          generator=generator)
        elif args.sampler == 'random':
            logger.info('using random sampler')
            train_loader = DataLoader(
                train_set,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=num_workers,
                collate_fn=collate,
                persistent_workers=(num_workers > 0),
                pin_memory=True,
                # prefetch_factor is only valid when num_workers > 0
                **({"prefetch_factor": 4} if num_workers > 0 else {}),
                worker_init_fn=_worker_init_fn if num_workers > 0 else None,
                generator=generator,
            )
        else:
            logger.error('unsupported sampler! expected softmax or triplet but got {}'.format(args.sampler))

        ds = dataset.val if args.val_dataset == 'val' else dataset.test
        val_img_set = ImageDataset(ds['image_pids'], ds['img_paths'], val_transforms)
        val_txt_set = TextDataset(ds['caption_pids'], ds['captions'], ds['dec_captions'],
                                  text_length=args.text_length)

        eval_batch_size = getattr(args, 'test_batch_size', args.batch_size)
        if args.dataset_name == 'ICFG-PEDES':
            eval_batch_size = max(eval_batch_size, 128)
        eval_batch_size = min(eval_batch_size, args.batch_size * 2)
        val_img_loader = DataLoader(val_img_set,
                                    batch_size=eval_batch_size,
                                    shuffle=False,
                                    num_workers=0,
                                    persistent_workers=False,
                                    pin_memory=True)
        val_txt_loader = DataLoader(val_txt_set,
                                    batch_size=eval_batch_size,
                                    shuffle=False,
                                    num_workers=0,
                                    persistent_workers=False,
                                    pin_memory=True)

        return train_loader, val_img_loader, val_txt_loader, num_classes

    else:
        if tranforms:
            test_transforms = tranforms
        else:
            test_transforms = build_transforms(img_size=args.img_size, is_train=False)

        ds = dataset.test
        test_img_set = ImageDataset(ds['image_pids'], ds['img_paths'], test_transforms)
        test_txt_set = TextDataset(ds['caption_pids'], ds['captions'], ds['dec_captions'],
                                   text_length=args.text_length)

        # 使用与训练时验证完全相同的batch size计算逻辑，确保评估结果一致
        test_batch_size = getattr(args, 'test_batch_size', args.batch_size)
        if args.dataset_name == 'ICFG-PEDES':
            test_batch_size = max(test_batch_size, 128)
        test_batch_size = min(test_batch_size, args.batch_size * 2)
        test_img_loader = DataLoader(test_img_set,
                                     batch_size=test_batch_size,
                                     shuffle=False,
                                     num_workers=0,
                                     persistent_workers=False,
                                     pin_memory=False)
        test_txt_loader = DataLoader(test_txt_set,
                                     batch_size=test_batch_size,
                                     shuffle=False,
                                     num_workers=0,
                                     persistent_workers=False,
                                     pin_memory=False)
        return test_img_loader, test_txt_loader, num_classes
