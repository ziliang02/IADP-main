from torch.utils.data import Dataset
import logging
import torch
from utils.iotools import read_image
from utils.simple_tokenizer import SimpleTokenizer
from prettytable import PrettyTable
import random
import numpy as np
import os


def inject_noisy_correspondence(dataset, noisy_rate, noisy_file =None):
    if noisy_rate == 0:
        return dataset, np.array([1 for _ in dataset])
    
    logger = logging.getLogger("IADP.dataset")
    nums = len(dataset)
    dataset_copy = dataset.copy()
    captions  = [i[3] for i in dataset_copy]
    images    = [i[2] for i in dataset_copy]
    image_ids = [i[1] for i in dataset_copy]
    pids      = [i[0] for i in dataset_copy]

    noisy_inx = np.arange(nums)
    if noisy_rate > 0:
        print(noisy_file)
        random.seed(321)  # 对齐项目统一使用321作为随机种子
        if os.path.exists(noisy_file):
            logger.info('=> Load noisy index from {}'.format(noisy_file))
            noisy_inx = np.load(noisy_file)
        else:
            inx = np.arange(nums)
            np.random.shuffle(inx)
            c_noisy_inx = inx[0: int(noisy_rate * nums)]
            shuffle_noisy_inx = np.array(c_noisy_inx)
            np.random.shuffle(shuffle_noisy_inx)
            noisy_inx[c_noisy_inx] = shuffle_noisy_inx
            np.save(noisy_file, noisy_inx)

    real_correspondeces = []
    for i in range(nums):
        if noisy_inx[i]== i:
            real_correspondeces.append(1)
        else:
            real_correspondeces.append(0)
        # pid, real_pid, image_id, image_path, text
        tmp = (pids[i],image_ids[i],images[i],captions[noisy_inx[i]])
        dataset[i] = tmp
    logger.info(real_correspondeces[0:10])
    logger.info('=>Noisy rate: {},  clean pairs: {}, noisy pairs: {}, total pairs: {}'.format(noisy_rate, np.sum(real_correspondeces),nums-np.sum(real_correspondeces), nums))

    return dataset, np.array(real_correspondeces)

class BaseDataset(object):
    """
    Base class of text to image reid dataset
    """
    @property
    def logger(self):
        if getattr(self, "_logger", None) is None:
            self._logger = logging.getLogger("IADP.dataset")
        return self._logger

    def show_dataset_info(self):
        num_train_pids, num_train_imgs, num_train_captions = len(
            self.train_id_container), len(self.train_annos), len(self.train)
        num_test_pids, num_test_imgs, num_test_captions = len(
            self.test_id_container), len(self.test_annos), len(
                self.test['captions'])
        num_val_pids, num_val_imgs, num_val_captions = len(
            self.val_id_container), len(self.val_annos), len(
                self.val['captions'])

        # TODO use prettytable print comand line table

        self.logger.info(f"{self.__class__.__name__} Dataset statistics:")
        table = PrettyTable(['subset', 'ids', 'images', 'captions'])
        table.add_row(
            ['train', num_train_pids, num_train_imgs, num_train_captions])
        table.add_row(
            ['test', num_test_pids, num_test_imgs, num_test_captions])
        table.add_row(['val', num_val_pids, num_val_imgs, num_val_captions])
        self.logger.info('\n' + str(table))


def tokenize(caption: str, tokenizer, text_length=77, truncate=True) -> torch.LongTensor:
    sot_token = tokenizer.encoder["<|startoftext|>"]
    eot_token = tokenizer.encoder["<|endoftext|>"]
    tokens = [sot_token] + tokenizer.encode(caption) + [eot_token]

    result = torch.zeros(text_length, dtype=torch.long)
    if len(tokens) > text_length:
        if truncate:
            tokens = tokens[:text_length]
            tokens[-1] = eot_token
        else:
            raise RuntimeError(
                f"Input {caption} is too long for context length {text_length}"
            )
    result[:len(tokens)] = torch.tensor(tokens)
    return result
 
 

class ImageDataset(Dataset):
    def __init__(self, image_pids, img_paths, transform=None):
        self.image_pids = image_pids
        self.img_paths = img_paths
        self.transform = transform
        
        # add by cross
        from utils.iotools import read_json
        import os.path as op
        self.anno_path = '/app/IADP-main/RDA_data/RDA_data/r_cuhk_1110_dec_1110.json'
        test_annos = [] 
        for anno in read_json(self.anno_path): 
            if anno['split'] == 'test':
                test_annos.append(anno)

    def __len__(self):
        return len(self.image_pids)

    def __getitem__(self, index):
        pid, img_path = self.image_pids[index], self.img_paths[index]
        img = read_image(img_path)
        
 
        if self.transform is not None:
            img = self.transform(img)
        return pid, img

class TextDataset(Dataset):
    def __init__(self,
                 caption_pids,
                 captions,
                 dec_captions = None,
                 text_length: int = 77,
                 truncate: bool = True):
        self.caption_pids = caption_pids
        self.captions = captions
        self.text_length = text_length
        self.truncate = truncate
        self.tokenizer = SimpleTokenizer()
        self.dec_captions = dec_captions
  
    def __len__(self):
        return len(self.caption_pids)

    def __getitem__(self, index):
        pid, caption = self.caption_pids[index], self.captions[index]
        caption = tokenize(caption, tokenizer=self.tokenizer, text_length=self.text_length, truncate=self.truncate)
        return pid, caption, index

class TextPureDataset(Dataset):
    def __init__(self, 
                 captions, 
                 text_length: int = 77,
                 truncate: bool = True): 
        self.captions = captions
        self.text_length = text_length
        self.truncate = truncate
        self.tokenizer = SimpleTokenizer() 
  
    def __len__(self):
        return len(self.captions)

    def __getitem__(self, index): 
        caption = tokenize(self.captions[index], tokenizer=self.tokenizer, text_length=self.text_length, truncate=self.truncate)
        return caption
    
class ImageTextDataset(Dataset):
    def __init__(self,
                 dataset, args,
                 transform=None,
                 text_length: int = 77,
                 truncate: bool = True):
        self.dataset = dataset
        self.transform = transform
        self.text_length = text_length
        self.truncate = truncate
        self.txt_aug = args.txt_aug
        self.img_aug = args.img_aug
       
        self.dataset, self.real_correspondences = inject_noisy_correspondence(dataset,args.noisy_rate,args.noisy_file)
        self.tokenizer = SimpleTokenizer()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        pid, image_id, img_path, caption, dec_caption = self.dataset[index]
        img = read_image(img_path)
        if self.transform is not None:
            img = self.transform(img)
        def get_dev_cap(dec_caps):
            if type(dec_caps) is str:
                return dec_caps
            random.shuffle(dec_caps)
            tmp = ""
            for i, r in enumerate(dec_caps):
                rrr = random.choice(r)  
                tmp += rrr + " " 
            return tmp[:-1]

        caption_tokens = tokenize(caption, tokenizer=self.tokenizer, text_length=self.text_length, truncate=self.truncate)
        rcaption_tokens = tokenize(get_dev_cap(dec_caption), tokenizer=self.tokenizer, text_length=self.text_length, truncate=self.truncate)
        if self.txt_aug: 
            caption_tokens = self.txt_data_aug(caption_tokens.cpu().numpy()) 
            rcaption_tokens = self.txt_data_aug(rcaption_tokens.cpu().numpy()) 
        
        ret = {
            'pids': pid,
            'image_ids': image_id,
            'images': img,
            'caption_ids': caption_tokens,
            'rcaption_ids':rcaption_tokens,
            'index':index,
        }

        return ret

    def txt_data_aug(self, tokens, levels=None):
        mask = self.tokenizer.encoder["<|mask|>"]
        token_range = list(range(1, len(self.tokenizer.encoder)-3)) # 1 ~ 49405
        new_tokens = np.zeros_like(tokens)
        aug_tokens = []
        for i, token in enumerate(tokens): 
            if 0 < token < 49405:
                if levels is not None:
                    p = 0.1 * levels[i]
                else:
                    p = 0.2
                prob = random.random()
                # mask token with 15% probability
                if prob < p:
                    prob /= p
                    # 50% randomly change token to mask token
                    if prob < 0.6:
                        aug_tokens.append(mask) 
                    # 20% randomly change token to random token
                    elif prob < 0.8:
                        aug_tokens.append(random.choice(token_range)) # -> rest 10% randomly keep current token
                    else:
                        None # 20% randomly remove
                else:
                    # no masking token (will be ignored by loss function later)
                    aug_tokens.append(tokens[i])
            else:
                aug_tokens.append(tokens[i])
        new_tokens[0:len(aug_tokens)] = np.array(aug_tokens)
        return torch.tensor(new_tokens)


class ImageTextSGMDataset(Dataset):
    """
    SGM (Noise Augmentation Module) Dataset
    基于相似度调整masking概率，使属性词更容易被mask
    """
    def __init__(self,
                 dataset, args,
                 transform=None,
                 text_length: int = 77,
                 truncate: bool = True):
        self.dataset = dataset
        self.transform = transform
        self.text_length = text_length
        self.truncate = truncate
        self.txt_aug = args.txt_aug
        self.img_aug = args.img_aug
       
        self.dataset, self.real_correspondences = inject_noisy_correspondence(dataset, args.noisy_rate, args.noisy_file)
        self.tokenizer = SimpleTokenizer()
        
        # 初始化相似度：每个样本的每个token初始化为1-0.15=0.85（默认masking概率为0.15）
        # 格式：dataset[index][-1] = sim (numpy array of shape [text_length])
        for i in range(len(self.dataset)):
            if len(self.dataset[i]) == 5:  # (pid, image_id, img_path, caption, dec_caption)
                # 添加相似度数组作为第6个元素
                sim = np.ones(text_length, dtype=np.float32) * (1 - 0.15)
                self.dataset[i] = self.dataset[i] + (sim,)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if len(self.dataset[index]) == 6:
            pid, image_id, img_path, caption, dec_caption, sim = self.dataset[index]
        else:
            # 向后兼容：如果没有sim，使用默认值
            pid, image_id, img_path, caption, dec_caption = self.dataset[index]
            sim = np.ones(self.text_length, dtype=np.float32) * (1 - 0.15)
        
        img = read_image(img_path)
        if self.transform is not None:
            img = self.transform(img)
        
        def get_dev_cap(dec_caps):
            if type(dec_caps) is str:
                return dec_caps
            random.shuffle(dec_caps)
            tmp = ""
            for i, r in enumerate(dec_caps):
                rrr = random.choice(r)  
                tmp += rrr + " " 
            return tmp[:-1]

        caption_tokens = tokenize(caption, tokenizer=self.tokenizer, text_length=self.text_length, truncate=self.truncate)
        rcaption_tokens = tokenize(get_dev_cap(dec_caption), tokenizer=self.tokenizer, text_length=self.text_length, truncate=self.truncate)
        
        # SGM: 基于相似度进行masking
        sgm_tokens, sgm_labels = self._build_sgm_masked_tokens_and_labels(caption_tokens.cpu().numpy(), sim)
        
        if self.txt_aug: 
            rcaption_tokens = self.txt_data_aug(rcaption_tokens.cpu().numpy()) 
        
        ret = {
            'pids': pid,
            'image_ids': image_id,
            'images': img,
            'caption_ids': caption_tokens,
            'rcaption_ids': rcaption_tokens,
            'sgm_ids': sgm_tokens,
            'sgm_labels': sgm_labels,
            'index': index,
        }

        return ret

    def _build_sgm_masked_tokens_and_labels(self, tokens, sim):
        """
        SGM: 基于相似度调整masking概率
        Args:
            tokens: numpy array, tokenized sentence
            sim: numpy array, similarity scores for each token (shape: [text_length])
        Returns:
            (tokens, labels): masked tokens and labels for SGM prediction
        """
        mask = self.tokenizer.encoder["<|mask|>"]
        token_range = list(range(1, len(self.tokenizer.encoder)-3))  # 1 ~ 49405
        
        labels = []
        
        if tokens[-1] == 0:
            valid_token_num = np.where(tokens == 0)[0][0]
        else:
            valid_token_num = len(tokens)
        
        ori_sim = np.array(sim)
        ori_pro = 1 - ori_sim  # 相似度越低，masking概率越高
        
        # 归一化概率，使期望masking概率为0.15
        # 对齐MLLM4Text-ReID-main: 检查最后一个token的概率是否接近0.15
        if abs(ori_pro[-1] - 0.15) > 1e-6 and valid_token_num > 2:
            valid_prob = ori_pro[1:valid_token_num-1]
            mean_prob = np.mean(valid_prob)
            normed_prob = valid_prob - mean_prob
            normalized_prob = normed_prob + 0.15
            normalized_prob = np.clip(normalized_prob, 0, 1)
            ori_pro[1:valid_token_num-1] = normalized_prob
        
        for i, token in enumerate(tokens):
            if 0 < token < 49405:
                prob = random.random()
                # 使用调整后的masking概率
                if prob < ori_pro[i]:
                    prob /= ori_pro[i]

                    # 80% randomly change token to mask token
                    if prob < 0.8:
                        tokens[i] = mask

                    # 10% randomly change token to random token
                    elif prob < 0.9:
                        tokens[i] = random.choice(token_range)

                    # -> rest 10% randomly keep current token

                    # append current token to output (we will predict these later)
                    labels.append(token)
                else:
                    # no masking token (will be ignored by loss function later)
                    labels.append(0)
            else:
                labels.append(0)
        
        if all(l == 0 for l in labels):
            # at least mask 1
            labels[1] = tokens[1]
            tokens[1] = mask

        return torch.tensor(tokens), torch.tensor(labels)

    def txt_data_aug(self, tokens, levels=None):
        mask = self.tokenizer.encoder["<|mask|>"]
        token_range = list(range(1, len(self.tokenizer.encoder)-3)) # 1 ~ 49405
        new_tokens = np.zeros_like(tokens)
        aug_tokens = []
        for i, token in enumerate(tokens): 
            if 0 < token < 49405:
                if levels is not None:
                    p = 0.1 * levels[i]
                else:
                    p = 0.2
                prob = random.random()
                # mask token with 15% probability
                if prob < p:
                    prob /= p
                    # 50% randomly change token to mask token
                    if prob < 0.6:
                        aug_tokens.append(mask) 
                    # 20% randomly change token to random token
                    elif prob < 0.8:
                        aug_tokens.append(random.choice(token_range)) # -> rest 10% randomly keep current token
                    else:
                        None # 20% randomly remove
                else:
                    # no masking token (will be ignored by loss function later)
                    aug_tokens.append(tokens[i])
            else:
                aug_tokens.append(tokens[i])
        new_tokens[0:len(aug_tokens)] = np.array(aug_tokens)
        return torch.tensor(new_tokens)