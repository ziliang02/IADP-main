import logging
import os
import sys
import os.path as op
import time


class BeijingFormatter(logging.Formatter):
    """
    使用北京时间（GMT+8），精确到秒。
    """
    def formatTime(self, record, datefmt=None):
        ts = record.created + 8 * 3600
        t = time.gmtime(ts)
        if datefmt:
            return time.strftime(datefmt, t)
        else:
            return time.strftime("%Y-%m-%d %H:%M:%S", t)


def setup_logger(name, save_dir, if_train, distributed_rank=0, task_subdir="", resume=False):
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # don't log results for the non-master process
    if distributed_rank > 0:
        return logger

    ch = logging.StreamHandler(stream=sys.stdout)
    ch.setLevel(logging.DEBUG)
    formatter = BeijingFormatter("%(asctime)s %(name)s %(levelname)s: %(message)s")
    ch.setFormatter(formatter)
    if ch not in logger.handlers:
        logger.addHandler(ch)

    if not op.exists(save_dir):
        print(f"{save_dir} is not exists, create given directory")
        os.makedirs(save_dir, exist_ok=True)
    log_dir = save_dir
    if task_subdir:
        log_dir = op.join(save_dir, task_subdir)
        os.makedirs(log_dir, exist_ok=True)
    if if_train:
        # 断点续训时使用追加模式，保留之前的日志
        log_mode = 'a' if resume else 'w'
        fh = logging.FileHandler(os.path.join(log_dir, "train_log.txt"), mode=log_mode)
    else:
        fh = logging.FileHandler(os.path.join(log_dir, "test_log.txt"), mode='a')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    if fh not in logger.handlers:
        logger.addHandler(fh)

    return logger