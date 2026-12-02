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
import torch.optim as optim

from tqdm import tqdm
from timm.utils import accuracy, AverageMeter
from timm.utils import ModelEma as ModelEma

from configs.config import get_config
from utils.utils import seed_torch
from utils.distortion import loss_matrix, eval_matrix

from models.network import Mamba_encoder, Mamba_decoder
from models.channel import Channel
from data.datasets import get_loader

try:
    from warmup_scheduler import GradualWarmupScheduler
except ImportError:
    pass 


def train_CARJSCC(config):
    train_loader, _ = get_loader(config)
    encoder = Mamba_encoder(config).cuda()
    decoder = Mamba_decoder(config).cuda()
    channel = Channel(config)
    
    optimizer_encoder = optim.AdamW(encoder.parameters(), lr=config.TRAIN.BASE_LR, weight_decay=1e-4)

    backbone_params = []
    corrector_params = []
    for name, param in decoder.named_parameters():
        if 'global_corrector' in name:
            corrector_params.append(param)
        else:
            backbone_params.append(param)

    if len(corrector_params) > 0:
        print("=> [Info] Global Attention Corrector found! Applying Two-Stage Finetuning strategy.")
        grouped_decoder_parameters = [
            {"params": backbone_params, "lr": config.TRAIN.BASE_LR * 0.1},
            {"params": corrector_params, "lr": config.TRAIN.BASE_LR * 1.0} 
        ]
        optimizer_decoder = optim.AdamW(grouped_decoder_parameters, weight_decay=1e-4)
    else:
        print("=> [Info] Standard parameter grouping.")
        optimizer_decoder = optim.AdamW(decoder.parameters(), lr=config.TRAIN.BASE_LR, weight_decay=1e-4)

    warmup_epochs = max(1, int(config.TRAIN.EPOCHS * 0.1))

    cosineScheduler_encoder = optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer_encoder, T_max=config.TRAIN.EPOCHS, eta_min=0, last_epoch=-1)
    warmUpScheduler_encoder = GradualWarmupScheduler(
        optimizer=optimizer_encoder, multiplier=2., total_epoch=warmup_epochs,  
        after_scheduler=cosineScheduler_encoder)
    
    cosineScheduler_decoder = optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer_decoder, T_max=config.TRAIN.EPOCHS, eta_min=0, last_epoch=-1)
    warmUpScheduler_decoder = GradualWarmupScheduler(
        optimizer=optimizer_decoder, multiplier=2., total_epoch=warmup_epochs,  
        after_scheduler=cosineScheduler_decoder)
    
    criterion = loss_matrix(config)
    matrix = eval_matrix(config) 

    file_suffix = "OUTCHANS{}_extent{}_loss{}_SCANnum{}_SNR{}_adp{}_type{}_depth{}_embed{}_nums{}_rsl{}".format(
        config.MODEL.VSSM.OUT_CHANS, config.MODEL.VSSM.Extent, config.TRAIN.LOSS,
        config.MODEL.VSSM.SCAN_NUMBER, config.CHANNEL.SNR, config.CHANNEL.ADAPTIVE, 
        config.CHANNEL.TYPE, len(config.MODEL.VSSM.EMBED_DIM), config.MODEL.VSSM.EMBED_DIM,
        config.MODEL.VSSM.DEPTHS, config.DATA.IMG_SIZE)
    
    encoder_save_path = config.TRAIN.ENCODER_PATH + file_suffix + '.pt'
    decoder_save_path = config.TRAIN.DECODER_PATH + file_suffix + '.pt'

    start_epoch = 0
    if os.path.exists(encoder_save_path) and os.path.exists(decoder_save_path):
        print(f"=> [Info] Checkpoints found! Attempting to auto-resume training...")
        try:
            enc_ckpt = torch.load(encoder_save_path, map_location='cpu')
            dec_ckpt = torch.load(decoder_save_path, map_location='cpu')
            
            if isinstance(enc_ckpt, dict) and 'epoch' in enc_ckpt:
                encoder.load_state_dict(enc_ckpt['model_state_dict'])
                optimizer_encoder.load_state_dict(enc_ckpt['optimizer_state_dict'])
                
                decoder.load_state_dict(dec_ckpt['model_state_dict'])
                optimizer_decoder.load_state_dict(dec_ckpt['optimizer_state_dict'])
                
                start_epoch = enc_ckpt['epoch']
                print(f"=> [Success] Resumed model and optimizer perfectly from epoch {start_epoch}.")
            else:
                encoder.load_state_dict(enc_ckpt.state_dict())
                decoder.load_state_dict(dec_ckpt.state_dict())
                start_epoch = config.TRAIN.START_EPOCH
                print(f"=> [Warning] Loaded OLD format checkpoints. Assuming Start Epoch: {start_epoch}")
            
            print(f"=> [Info] Catching up learning rate scheduler to epoch {start_epoch}...")
            for _ in range(start_epoch):
                warmUpScheduler_encoder.step()
                warmUpScheduler_decoder.step()
            print(f"=> [Info] LR scheduler ready.")

        except Exception as e:
            print(f"=> [Error] Resume failed, will train from scratch: {e}")

    encoder.train()
    decoder.train()
    
    print(config.MODEL.VSSM.EMBED_DIM, config.MODEL.VSSM.DEPTHS)
    print("----------training: ls:128---OUTCHANS{}_extent{}_loss{}_SCANnum{}_SNR{}_adp{}_type{}_depth{}_embed{}_nums{}_rsl{}-------".format(config.MODEL.VSSM.OUT_CHANS,config.MODEL.VSSM.Extent,config.TRAIN.LOSS,config.MODEL.VSSM.SCAN_NUMBER,config.CHANNEL.SNR,config.CHANNEL.ADAPTIVE, config.CHANNEL.TYPE,len(config.MODEL.VSSM.EMBED_DIM), config.MODEL.VSSM.EMBED_DIM,config.MODEL.VSSM.DEPTHS,config.DATA.IMG_SIZE))
    
    seed_torch()
    
    for e in range(start_epoch, config.TRAIN.EPOCHS):
        loss_ave = 0
        
        with tqdm(train_loader, dynamic_ncols=False) as tqdmTrainData:
            for i, (input_image, target) in enumerate(tqdmTrainData):
                
                SNR_list = config.CHANNEL.SNR
                SNR_index = torch.randint(0,len(SNR_list),(1,)).item()
                SNR = SNR_list[SNR_index]
                
                input_image = input_image.cuda()
                optimizer_encoder.zero_grad()
                optimizer_decoder.zero_grad()    

                feature = encoder(input_image, SNR)
                CBR = feature.numel() / input_image.numel() / 2
                
                received, pwr, h = channel.forward(feature, SNR)
                if config.CHANNEL.TYPE == 'rayleigh':
                    sigma_square = 1.0 / (10 ** (SNR / 10))
                    received = torch.conj(h) * received / (torch.abs(h) ** 2 + sigma_square)
                    
                elif config.CHANNEL.TYPE == 'awgn':
                    pass
                else:
                    raise ValueError("channel type error")
                
                received = torch.cat((torch.real(received), torch.imag(received)), dim=2) * torch.sqrt(pwr)
                recon_image = decoder(received, SNR)
                
                loss = criterion(recon_image, input_image, feature,opt_idx=0, global_step=e)

                max_snr = max(SNR_list) if isinstance(SNR_list, list) else 20
                min_snr = min(SNR_list) if isinstance(SNR_list, list) else 1
                snr_weight = 1.0 + 3.0 * (SNR - min_snr) / max(1, max_snr - min_snr)
                loss = loss * snr_weight

                loss.backward()
                
                performance = matrix(recon_image, input_image)
                loss_ave = (loss_ave + loss.item())

                torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1)
                torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1)
                
                optimizer_encoder.step()
                optimizer_decoder.step()

                current_lr_backbone = optimizer_decoder.state_dict()['param_groups'][0]["lr"]
                current_lr_corrector = optimizer_decoder.state_dict()['param_groups'][1]["lr"] if len(optimizer_decoder.param_groups) > 1 else current_lr_backbone

                tqdmTrainData.set_postfix({
                    'e': e,
                    'loss': (loss.item(), loss_ave/(i+1)),
                    'matrix': performance,
                    'CBR': CBR,
                    'SNR': SNR,
                    "LR": (current_lr_backbone, current_lr_corrector)
                })

        warmUpScheduler_encoder.step()
        warmUpScheduler_decoder.step()
        loss_ave = loss_ave/(i+1)
        
        if (e + 1) % (config.TRAIN.SAVE_FRE) == 0:
            torch.save({
                'epoch': e + 1,
                'model_state_dict': encoder.state_dict(),
                'optimizer_state_dict': optimizer_encoder.state_dict(),
            }, encoder_save_path)
            
            torch.save({
                'epoch': e + 1,
                'model_state_dict': decoder.state_dict(),
                'optimizer_state_dict': optimizer_decoder.state_dict(),
            }, decoder_save_path)
            print(f"\n=> [Info] State Dictionaries successfully saved at epoch {e + 1}.")
