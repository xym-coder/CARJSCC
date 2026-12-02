import os
import time
import json
import random
import argparse
import datetime
import numpy as np

import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist

from timm.utils import accuracy, AverageMeter

from configs.config import get_config

from utils.utils import seed_torch

from fvcore.nn import FlopCountAnalysis, flop_count_str, flop_count

from timm.utils import ModelEma as ModelEma

from run.train import train_MambaJSCC
from run.eval import eval_MambaJSCC

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

class args:
    config_name='DIV2K'
    project_path='/home/wanp/CARJSCC/'
    model_config_path = project_path + 'configs/vssm/vssm_tiny_{}.yaml'.format(config_name)
    train_config_path= project_path + 'configs/train/vssm_tiny_{}.yaml'.format(config_name)
    mode='train'


def main(args):
    config = get_config(args)

    if args.mode=='train':
        seed_torch()
        train_MambaJSCC(config)
        seed_torch()
        eval_MambaJSCC(config)
    elif args.mode=='eval':
        seed_torch()
        eval_MambaJSCC(config)

main(args)
