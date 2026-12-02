from models.encoder import create_encoder
from models.decoder import create_decoder
import torch.nn as nn


class Mamba_encoder(nn.Module):
    def __init__(self, config):
        super(Mamba_encoder, self).__init__()
        self.config = config
        self.encoder = create_encoder(config)

    def forward(self, input_image, SNR):
        feature = self.encoder(input_image, SNR)
        return feature


class Mamba_decoder(nn.Module):
    def __init__(self, config):
        super(Mamba_decoder, self).__init__()
        self.config = config
        self.decoder = create_decoder(config)

    def forward(self, feature, SNR):
        recon_image = self.decoder(feature, SNR)
        return recon_image

    def get_zamba_x0_proj_parameters(self):
        params = []
        for name, param in self.decoder.named_parameters():
            if 'x0_proj' in name:
                params.append(param)
        return params

    def get_backbone_parameters(self):
        params = []
        for name, param in self.decoder.named_parameters():
            if 'x0_proj' not in name:
                params.append(param)
        return params


class Mamba_classify(nn.Module):
    def __init__(self, config):
        super(Mamba_classify, self).__init__()
        self.config = config
        self.decoder = create_decoder(config)

    def forward(self, feature, SNR):
        recon_image = self.decoder(feature, SNR)
        return recon_image
