from models.network import Mamba_encoder, Mamba_decoder
from models.channel import Channel
from data.datasets import get_loader
import torch
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
from torchvision.utils import save_image
import torchvision.transforms.functional as TF
from utils.utils import *
from utils.distortion import *
import time
import numpy as np


@torch.no_grad()
def eval_CARJSCC(config):
    _, test_loader = get_loader(config)

    encoder_path = config.TRAIN.ENCODER_PATH + "OUTCHANS{}_extent{}_loss{}_SCANnum{}_SNR{}_adp{}_type{}_depth{}_embed{}_nums{}_rsl{}.pt".format(
        config.MODEL.VSSM.OUT_CHANS, config.MODEL.VSSM.Extent, config.TRAIN.LOSS,
        config.MODEL.VSSM.SCAN_NUMBER, config.CHANNEL.SNR, config.CHANNEL.ADAPTIVE,
        config.CHANNEL.TYPE, len(config.MODEL.VSSM.EMBED_DIM), config.MODEL.VSSM.EMBED_DIM,
        config.MODEL.VSSM.DEPTHS, config.DATA.IMG_SIZE)
        
    decoder_path = config.TRAIN.DECODER_PATH + "OUTCHANS{}_extent{}_loss{}_SCANnum{}_SNR{}_adp{}_type{}_depth{}_embed{}_nums{}_rsl{}.pt".format(
        config.MODEL.VSSM.OUT_CHANS, config.MODEL.VSSM.Extent, config.TRAIN.LOSS,
        config.MODEL.VSSM.SCAN_NUMBER, config.CHANNEL.SNR, config.CHANNEL.ADAPTIVE,
        config.CHANNEL.TYPE, len(config.MODEL.VSSM.EMBED_DIM), config.MODEL.VSSM.EMBED_DIM,
        config.MODEL.VSSM.DEPTHS, config.DATA.IMG_SIZE)

    encoder = Mamba_encoder(config).cuda()
    decoder = Mamba_decoder(config).cuda()
    
    enc_ckpt = torch.load(encoder_path, map_location='cpu', weights_only=False)
    dec_ckpt = torch.load(decoder_path, map_location='cpu', weights_only=False)

    if isinstance(enc_ckpt, dict) and 'model_state_dict' in enc_ckpt:
        encoder.load_state_dict(enc_ckpt['model_state_dict'], strict=False)
        decoder.load_state_dict(dec_ckpt['model_state_dict'], strict=False)
    else:
        encoder.load_state_dict(enc_ckpt.state_dict() if hasattr(enc_ckpt, 'state_dict') else enc_ckpt, strict=False)
        decoder.load_state_dict(dec_ckpt.state_dict() if hasattr(dec_ckpt, 'state_dict') else dec_ckpt, strict=False)

    channel = Channel(config)
    matrix = eval_matrix(config)
    
    encoder.eval()
    decoder.eval()
    
    performance_all = []
    SNR_list = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,100]
    all_time = 0

    print("----------Evaluating: ls:128--OUTCHANS{}_extent{}_loss{}_SCANnum{}_SNR{}_adp{}_type{}_depth{}_embed{}_nums{}_rsl{}".format(
        config.MODEL.VSSM.OUT_CHANS, config.MODEL.VSSM.Extent, config.TRAIN.LOSS,
        config.MODEL.VSSM.SCAN_NUMBER, config.CHANNEL.SNR, config.CHANNEL.ADAPTIVE,
        config.CHANNEL.TYPE, len(config.MODEL.VSSM.EMBED_DIM), config.MODEL.VSSM.EMBED_DIM,
        config.MODEL.VSSM.DEPTHS, config.DATA.IMG_SIZE))

    for SNR in SNR_list:
        performance_avg = 0
        seed_torch()
        
        with tqdm(test_loader, dynamic_ncols=False) as tqdmTestData:
            for i, (input_image, target) in enumerate(tqdmTestData):
                input_image = input_image.cuda()
                
                target_size = config.DATA.IMG_SIZE
                if input_image.shape[-2] != target_size or input_image.shape[-1] != target_size:
                    input_image = TF.center_crop(input_image, [target_size, target_size])

                start_encoder = time.time()
                
                feature = encoder(input_image, SNR)
                CBR = feature.numel() / 2 / input_image.numel()
                
                received, pwr, h_chan = channel.forward(feature, SNR)
                
                if config.CHANNEL.TYPE == "rayleigh":
                    sigma_square = 1.0 / (10 ** (SNR / 10))
                    received = torch.conj(h_chan) * received / (torch.abs(h_chan) ** 2 + sigma_square)
                elif config.CHANNEL.TYPE != "awgn":
                    raise ValueError("channel type error")
                
                received = torch.cat((torch.real(received), torch.imag(received)), dim=2) * torch.sqrt(pwr)
                recon_image = decoder(received, SNR)
                
                end_decoder = time.time()
                all_time += (end_decoder - start_encoder)

                performance = matrix(recon_image, input_image)
                performance_avg += performance
                
                tqdmTestData.set_postfix({
                    "matrix": performance, "CBR": CBR, "SNR": SNR,
                    "avg_per": performance_avg / (i + 1),
                })
                torch.cuda.empty_cache()

        performance_all.append(performance_avg / (i + 1))

    print(f"平均单张推理时间: {all_time / (len(SNR_list) * len(test_loader) * config.DATA.TEST_BATCH):.4f}s")
    print("SNRs:", SNR_list)
    performance_all_print = [round(v,4) for v in performance_all]
    print("performance:", performance_all_print)

@torch.no_grad()
def eval_CARJSCC_with_SNR_error(config, mode=2):
    _, test_loader = get_loader(config)

    encoder_path = config.TRAIN.ENCODER_PATH + "OUTCHANS{}_extent{}_loss{}_SCANnum{}_SNR{}_adp{}_type{}_depth{}_embed{}_nums{}_rsl{}.pt".format(
        config.MODEL.VSSM.OUT_CHANS, config.MODEL.VSSM.Extent, config.TRAIN.LOSS,
        config.MODEL.VSSM.SCAN_NUMBER, config.CHANNEL.SNR, config.CHANNEL.ADAPTIVE,
        config.CHANNEL.TYPE, len(config.MODEL.VSSM.EMBED_DIM), config.MODEL.VSSM.EMBED_DIM,
        config.MODEL.VSSM.DEPTHS, config.DATA.IMG_SIZE)
        
    decoder_path = config.TRAIN.DECODER_PATH + "OUTCHANS{}_extent{}_loss{}_SCANnum{}_SNR{}_adp{}_type{}_depth{}_embed{}_nums{}_rsl{}.pt".format(
        config.MODEL.VSSM.OUT_CHANS, config.MODEL.VSSM.Extent, config.TRAIN.LOSS,
        config.MODEL.VSSM.SCAN_NUMBER, config.CHANNEL.SNR, config.CHANNEL.ADAPTIVE,
        config.CHANNEL.TYPE, len(config.MODEL.VSSM.EMBED_DIM), config.MODEL.VSSM.EMBED_DIM,
        config.MODEL.VSSM.DEPTHS, config.DATA.IMG_SIZE)

    encoder = Mamba_encoder(config).cuda()
    decoder = Mamba_decoder(config).cuda()
    
    enc_ckpt = torch.load(encoder_path, map_location='cpu', weights_only=False)
    dec_ckpt = torch.load(decoder_path, map_location='cpu', weights_only=False)

    if isinstance(enc_ckpt, dict) and 'model_state_dict' in enc_ckpt:
        encoder.load_state_dict(enc_ckpt['model_state_dict'], strict=False)
        decoder.load_state_dict(dec_ckpt['model_state_dict'], strict=False)
    else:
        encoder.load_state_dict(enc_ckpt.state_dict() if hasattr(enc_ckpt, 'state_dict') else enc_ckpt, strict=False)
        decoder.load_state_dict(dec_ckpt.state_dict() if hasattr(dec_ckpt, 'state_dict') else dec_ckpt, strict=False)

    channel = Channel(config)
    matrix = eval_matrix(config)
    
    encoder.eval()
    decoder.eval()

    SNR_list = [1, 5, 10, 15, 20]
    error_rate = [0.01, 0.1, 0.5, 1, 2]
    
    print("----------Evaluating SNR error :OUTCHANS{}_extent{}_loss{}_SCANnum{}_SNR{}_adp{}_type{}_depth{}_embed{}_nums{}_rsl{}".format(
        config.MODEL.VSSM.OUT_CHANS, config.MODEL.VSSM.Extent, config.TRAIN.LOSS,
        config.MODEL.VSSM.SCAN_NUMBER, config.CHANNEL.SNR, config.CHANNEL.ADAPTIVE,
        config.CHANNEL.TYPE, len(config.MODEL.VSSM.EMBED_DIM), config.MODEL.VSSM.EMBED_DIM,
        config.MODEL.VSSM.DEPTHS, config.DATA.IMG_SIZE))
        
    for error in error_rate:
        performance_all = []
        for SNR in SNR_list:
            performance_avg = 0
            seed_torch()
            with tqdm(test_loader, dynamic_ncols=False) as tqdmTestData:
                for i, (input_image, target) in enumerate(tqdmTestData):
                    input_image = input_image.cuda()
                    
                    target_size = config.DATA.IMG_SIZE
                    if input_image.shape[-2] != target_size or input_image.shape[-1] != target_size:
                        input_image = TF.center_crop(input_image, [target_size, target_size])
                        
                    SNR_error = SNR + np.random.normal(0, error)
                    
                    if mode == 1:
                        feature = encoder(input_image, SNR)
                        received, pwr, h_chan = channel.forward(feature, SNR_error)
                        
                        if config.CHANNEL.TYPE == "rayleigh":
                            sigma_square = 1.0 / (10 ** (SNR / 10)) 
                            received = torch.conj(h_chan) * received / (torch.abs(h_chan) ** 2 + sigma_square)
                        elif config.CHANNEL.TYPE != "awgn":
                            raise ValueError("channel type error")
                            
                        received = torch.cat((torch.real(received), torch.imag(received)), dim=2) * torch.sqrt(pwr)
                        recon_image = decoder(received, SNR)
                        
                    elif mode == 2:
                        feature = encoder(input_image, SNR_error)
                        received, pwr, h_chan = channel.forward(feature, SNR)
                        
                        if config.CHANNEL.TYPE == "rayleigh":
                            sigma_square = 1.0 / (10 ** (SNR_error / 10))
                            received = torch.conj(h_chan) * received / (torch.abs(h_chan) ** 2 + sigma_square)
                        elif config.CHANNEL.TYPE != "awgn":
                            raise ValueError("channel type error")
                            
                        received = torch.cat((torch.real(received), torch.imag(received)), dim=2) * torch.sqrt(pwr)
                        recon_image = decoder(received, SNR_error)
                    
                    CBR = feature.numel() / 2 / input_image.numel()

                    performance = matrix(recon_image, input_image)
                    performance_avg += performance
                    
                    tqdmTestData.set_postfix({
                        "matrix": performance, "CBR": CBR, "SNR": SNR,
                        "SNR_error": SNR_error, "avg_per": performance_avg / (i + 1),
                    })
                    torch.cuda.empty_cache()

            performance_all.append(performance_avg / (i + 1))
        print("SNRs:", SNR_list)
        print(f"performance with {error}:", performance_all)


def test_mem_and_comp(config, encoder, decoder, input_size=(256, 256)):
    from torch_operation_counter import OperationsCounterMode

    class net(torch.nn.Module):
        def __init__(self, encoder, decoder):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder

        def forward(self, input):
            SNR = 20
            x = self.encoder(input, SNR)
            y = self.decoder(x, SNR)
            return y

    network = net(encoder, decoder).cuda()
    input = torch.randn(1, 3, input_size[0], input_size[1]).cuda()
    
    with OperationsCounterMode(network) as ops_counter:
        network(input)
        
    print(
        "MACs:{}G. Paras:{}M.".format(
            ops_counter.total_operations / 1e9,
            sum([p.numel() for p in network.parameters()]) / 1e6,
        )
    )
