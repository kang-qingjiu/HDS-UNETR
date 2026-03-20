# Copyright 2020 - 2022 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn as nn

from monai.networks.nets.swin_unetr import SwinTransformer as SwinViT
from monai.utils import ensure_tuple_rep


class HDS(nn.Module):
    def __init__(self, args, upsample="vae", dim=768):
        super(HDS, self).__init__()
        patch_size = ensure_tuple_rep(2, args.spatial_dims)
        window_size = ensure_tuple_rep(7, args.spatial_dims)
        self.swinViT = SwinViT(
            in_chans=args.in_channels,
            embed_dim=args.feature_size,
            window_size=window_size,
            patch_size=patch_size,
            depths=[2, 2, 2, 2],
            num_heads=[3, 6, 12, 24],
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=args.dropout_path_rate,
            norm_layer=torch.nn.LayerNorm,
            use_checkpoint=args.use_checkpoint,
            spatial_dims=args.spatial_dims,
        )
        self.rotation_pre = nn.Identity()
        self.rotation_head = nn.Linear(dim, 4)
        self.contrastive_pre = nn.Identity()
        self.contrastive_head = nn.Linear(dim, 512)

        # 如果要消融reconstruction的话，
        # 方案1：把conv1 - 4_out都no_requires_grad，输出结果
        # 方案2：把conv1 - 4_out都no_requires_grad，输出结果

        # for p in self.rotation_pre.parameters():
        #     p.requires_grad = False
        # for p in self.rotation_head.parameters():
        #     p.requires_grad = False
        #
        # for p in self.contrastive_pre.parameters():
        #     p.requires_grad = False
        # for p in self.contrastive_head.parameters():
        #     p.requires_grad = False

        self.conv0 = nn.Conv3d(1, 48, kernel_size=3, stride=2, padding=1)  # 从 [1, 96, 96, 96] 到 [48, 48, 48, 48]
        self.conv1 = nn.Conv3d(48, 96, kernel_size=3, stride=2, padding=1)  # 从 [48, 48, 48, 48] 到 [96, 24, 24, 24]
        self.conv2 = nn.Conv3d(96, 192, kernel_size=3, stride=2, padding=1)  # 从 [96, 24, 24, 24] 到 [192, 12, 12, 12]
        self.conv3 = nn.Conv3d(192, 384, kernel_size=3, stride=2, padding=1)  # 从 [192, 12, 12, 12] 到 [384, 6, 6, 6]
        self.conv4 = nn.Conv3d(384, 768, kernel_size=3, stride=2, padding=1)  # 从 [384, 6, 6, 6] 到 [768, 3, 3, 3]

        for conv in [self.conv0, self.conv1, self.conv2, self.conv3, self.conv4]:
            for p in conv.parameters():
                p.requires_grad = False

        def build_decoder(num_upsample_blocks, output_channels=None):
            layers = []
            in_ch = dim
            for i in range(num_upsample_blocks):
                out_ch = dim // (2 ** (i + 1))
                layers.extend([
                    nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=1, padding=1),
                    nn.InstanceNorm3d(out_ch),
                    nn.LeakyReLU(),
                    nn.Dropout3d(p=args.conv_dropout_rate),  # 空间dropout
                    nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
                ])
                in_ch = out_ch
            if output_channels is not None:
                layers.append(nn.Conv3d(in_ch, output_channels, kernel_size=1, stride=1))
            return nn.Sequential(*layers)

        if upsample == "large_kernel_deconv":
            self.conv = nn.ConvTranspose3d(dim, args.in_channels, kernel_size=(32, 32, 32), stride=(32, 32, 32))
        elif upsample == "deconv":
            self.conv = nn.Sequential(
                nn.ConvTranspose3d(dim, dim // 2, kernel_size=(2, 2, 2), stride=(2, 2, 2)),
                nn.ConvTranspose3d(dim // 2, dim // 4, kernel_size=(2, 2, 2), stride=(2, 2, 2)),
                nn.ConvTranspose3d(dim // 4, dim // 8, kernel_size=(2, 2, 2), stride=(2, 2, 2)),
                nn.ConvTranspose3d(dim // 8, dim // 16, kernel_size=(2, 2, 2), stride=(2, 2, 2)),
                nn.ConvTranspose3d(dim // 16, args.in_channels, kernel_size=(2, 2, 2), stride=(2, 2, 2)),
            )
        elif upsample == "vae":
            self.conv0_out = build_decoder(5, args.in_channels)
            self.conv1_out = build_decoder(4)
            self.conv2_out = build_decoder(3)
            self.conv3_out = build_decoder(2)
            self.conv4_out = build_decoder(1)

    def forward(self, x):
        if torch.isnan(x).any():
            print("NaN in input x")
        hidden_states = self.swinViT(x.contiguous())
        x4_out = hidden_states[4]
        if torch.isnan(x4_out).any():
            print("NaN in x4_out")
        # x0_out shape: torch.Size([2, 48, 48, 48, 48])
        # x1_out shape: torch.Size([2, 96, 24, 24, 24])
        # x2_out shape: torch.Size([2, 192, 12, 12, 12])
        # x3_out shape: torch.Size([2, 384, 6, 6, 6])
        # x4_out shape: torch.Size([2, 768, 3, 3, 3])
        x_out = self.conv0_out(x4_out)
        if torch.isnan(x_out).any():
            print("NaN in x_out")
        x0_out = self.conv1_out(x4_out)
        x1_out = self.conv2_out(x4_out)
        x2_out = self.conv3_out(x4_out)
        x3_out = self.conv4_out(x4_out)
        laten = [x_out, x0_out, x1_out, x2_out, x3_out, x4_out]

        # x0_out shape: torch.Size([2, 48, 48, 48, 48])
        # x1_out shape: torch.Size([2, 96, 24, 24, 24])
        # x2_out shape: torch.Size([2, 192, 12, 12, 12])
        # x3_out shape: torch.Size([2, 384, 6, 6, 6])
        # x4_out shape: torch.Size([2, 768, 3, 3, 3])

        x0 = self.conv0(x)  # [2, 48, 48, 48, 48]
        x1 = self.conv1(x0)  # [2, 96, 24, 24, 24]
        x2 = self.conv2(x1)  # [2, 192, 12, 12, 12]
        x3 = self.conv3(x2)  # [2, 384, 6, 6, 6]
        x4 = self.conv4(x3)  # [2, 768, 3, 3, 3]

        conv_out = [x, x0, x1, x2, x3, x4]

        _, c, h, w, d = x4_out.shape
        x4_reshape = x4_out.flatten(start_dim=2, end_dim=4)
        x4_reshape = x4_reshape.transpose(1, 2)
        x_rot = self.rotation_pre(x4_reshape[:, 0])
        x_rot = self.rotation_head(x_rot)
        x_contrastive = self.contrastive_pre(x4_reshape[:, 1])
        x_contrastive = self.contrastive_head(x_contrastive)
        return x_rot, x_contrastive, laten, conv_out
