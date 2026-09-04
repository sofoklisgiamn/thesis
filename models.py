"""
U-Net for Legacy g, r, i, z -> Euclid VIS prediction.

Expected input:
    (batch_size, 4, 128, 128)

Expected output:
    (batch_size, 1, 128, 128)

Important:
    - The four Legacy bands must already be resized to 128 x 128.
    - The final layer has no sigmoid or other activation because
      background-subtracted astronomical images may contain negative values.
    - Batch normalization is deliberately avoided because it can disturb
      absolute and relative flux information.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConvBlock(nn.Module):
    """Two convolutions with a local residual connection."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )
        self.activation1 = nn.SiLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )
        self.activation2 = nn.SiLU(inplace=True)

        if in_channels == out_channels:
            self.residual_projection = nn.Identity()
        else:
            self.residual_projection = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual_projection(x)

        x = self.conv1(x)
        x = self.activation1(x)

        x = self.conv2(x)
        x = x + residual
        x = self.activation2(x)

        return x


class DownBlock(nn.Module):
    """Reduce spatial resolution by two and extract new features."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.downsample = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
        )

        self.feature_block = ResidualConvBlock(
            out_channels,
            out_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample(x)
        x = self.feature_block(x)
        return x


class UpBlock(nn.Module):
    """
    Upsample features, concatenate the corresponding encoder features,
    and refine the result.

    Bilinear interpolation followed by convolution is used instead of
    transposed convolution to reduce checkerboard artifacts.
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ):
        super().__init__()

        self.upsample_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

        self.feature_block = ResidualConvBlock(
            out_channels + skip_channels,
            out_channels,
        )

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        # Explicitly use the skip size so that the model remains robust
        # if an image dimension is not exactly divisible by powers of two.
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        x = self.upsample_conv(x)
        x = torch.cat((x, skip), dim=1)
        x = self.feature_block(x)

        return x


class EuclidUNet(nn.Module):
    """
    Residual U-Net for predicting a Euclid-like VIS image from four
    upscaled Legacy bands.

    The model predicts:

        Euclid prediction = learned band baseline + U-Net correction

    The learned 1x1 baseline combines g, r, i and z independently at
    every pixel. The U-Net then corrects the PSF, morphology, bandpass
    differences and fine-scale structure.
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 1,
        base_channels: int = 32,
        use_global_residual: bool = True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_global_residual = use_global_residual

        # Encoder
        self.encoder_level_1 = ResidualConvBlock(
            in_channels,
            base_channels,
        )

        self.encoder_level_2 = DownBlock(
            base_channels,
            base_channels * 2,
        )

        self.encoder_level_3 = DownBlock(
            base_channels * 2,
            base_channels * 4,
        )

        # Bottleneck: 16 x 16 for a 128 x 128 input
        self.bottleneck = DownBlock(
            base_channels * 4,
            base_channels * 8,
        )

        # Decoder
        self.decoder_level_3 = UpBlock(
            in_channels=base_channels * 8,
            skip_channels=base_channels * 4,
            out_channels=base_channels * 4,
        )

        self.decoder_level_2 = UpBlock(
            in_channels=base_channels * 4,
            skip_channels=base_channels * 2,
            out_channels=base_channels * 2,
        )

        self.decoder_level_1 = UpBlock(
            in_channels=base_channels * 2,
            skip_channels=base_channels,
            out_channels=base_channels,
        )

        # The U-Net predicts a correction image.
        self.output_head = nn.Conv2d(
            base_channels,
            out_channels,
            kernel_size=1,
        )

        if self.use_global_residual:
            # A trainable per-pixel linear combination of g, r, i and z.
            self.band_baseline = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
            )
        else:
            self.band_baseline = None

        self.initialize_weights()

    def initialize_weights(self) -> None:
        """Initialize convolutional layers for stable training."""

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Begin with an approximately equal combination of the four bands.
        if self.band_baseline is not None:
            nn.init.constant_(
                self.band_baseline.weight,
                1.0 / self.in_channels,
            )
            nn.init.zeros_(self.band_baseline.bias)

        # Initially keep the U-Net correction small, allowing the model
        # to begin close to the weighted-band baseline.
        nn.init.normal_(
            self.output_head.weight,
            mean=0.0,
            std=1e-3,
        )
        nn.init.zeros_(self.output_head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                "Expected input shape (batch, 4, height, width), "
                f"but received {tuple(x.shape)}."
            )

        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input bands, "
                f"but received {x.shape[1]}."
            )

        # Encoder and skip connections
        skip_1 = self.encoder_level_1(x)       # 32 x 128 x 128
        skip_2 = self.encoder_level_2(skip_1)  # 64 x 64 x 64
        skip_3 = self.encoder_level_3(skip_2)  # 128 x 32 x 32

        # Lowest-resolution representation
        features = self.bottleneck(skip_3)     # 256 x 16 x 16

        # Decoder
        features = self.decoder_level_3(features, skip_3)
        features = self.decoder_level_2(features, skip_2)
        features = self.decoder_level_1(features, skip_1)

        correction = self.output_head(features)

        if self.band_baseline is not None:
            baseline = self.band_baseline(x)
            prediction = baseline + correction
        else:
            prediction = correction

        return prediction


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Partition a channel-last tensor into non-overlapping square windows."""
    batch, height, width, channels = x.shape
    x = x.view(
        batch,
        height // window_size,
        window_size,
        width // window_size,
        window_size,
        channels,
    )
    return (
        x.permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(-1, window_size * window_size, channels)
    )


def _window_reverse(
    windows: torch.Tensor,
    window_size: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """Reassemble channel-last windows into their original feature map."""
    windows_per_image = (height // window_size) * (width // window_size)
    batch = windows.shape[0] // windows_per_image
    channels = windows.shape[-1]
    x = windows.view(
        batch,
        height // window_size,
        width // window_size,
        window_size,
        window_size,
        channels,
    )
    return (
        x.permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(batch, height, width, channels)
    )


class WindowAttention(nn.Module):
    """Multi-head self-attention with Swin relative-position bias."""

    def __init__(
        self,
        channels: int,
        window_size: int,
        num_heads: int,
        attention_dropout: float = 0.0,
        projection_dropout: float = 0.0,
    ):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")

        self.channels = channels
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_channels = channels // num_heads
        self.scale = self.head_channels**-0.5

        self.qkv = nn.Linear(channels, channels * 3, bias=True)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.projection = nn.Linear(channels, channels)
        self.projection_dropout = nn.Dropout(projection_dropout)

        number_of_offsets = (2 * window_size - 1) ** 2
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(number_of_offsets, num_heads)
        )

        coordinates = torch.stack(
            torch.meshgrid(
                torch.arange(window_size),
                torch.arange(window_size),
                indexing="ij",
            )
        )
        coordinates = coordinates.flatten(1)
        relative_coordinates = coordinates[:, :, None] - coordinates[:, None, :]
        relative_coordinates = relative_coordinates.permute(1, 2, 0).contiguous()
        relative_coordinates[:, :, 0] += window_size - 1
        relative_coordinates[:, :, 1] += window_size - 1
        relative_coordinates[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coordinates.sum(-1)
        self.register_buffer(
            "relative_position_index",
            relative_position_index,
            persistent=False,
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_windows, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch_windows, tokens, 3, self.num_heads, self.head_channels
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        query = query * self.scale
        attention = query @ key.transpose(-2, -1)

        relative_bias = self.relative_position_bias_table[
            self.relative_position_index.reshape(-1)
        ]
        relative_bias = relative_bias.view(
            tokens, tokens, self.num_heads
        ).permute(2, 0, 1)
        attention = attention + relative_bias.unsqueeze(0)

        if attention_mask is not None:
            windows_per_image = attention_mask.shape[0]
            attention = attention.view(
                batch_windows // windows_per_image,
                windows_per_image,
                self.num_heads,
                tokens,
                tokens,
            )
            attention = attention + attention_mask[None, :, None, :, :]
            attention = attention.view(
                batch_windows, self.num_heads, tokens, tokens
            )

        attention = self.attention_dropout(attention.softmax(dim=-1))
        x = (attention @ value).transpose(1, 2).reshape(
            batch_windows, tokens, channels
        )
        x = self.projection_dropout(self.projection(x))
        return x


class SwinTransformerBlock(nn.Module):
    """A pre-normalized window or shifted-window transformer block."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        window_size: int = 4,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not 0 <= shift_size < window_size:
            raise ValueError("shift_size must satisfy 0 <= shift_size < window_size")
        self.channels = channels
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(channels)
        self.attention = WindowAttention(
            channels,
            window_size,
            num_heads,
            attention_dropout=dropout,
            projection_dropout=dropout,
        )
        hidden_channels = int(channels * mlp_ratio)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, channels),
            nn.Dropout(dropout),
        )

    def _attention_mask(
        self,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if self.shift_size == 0:
            return None

        mask = torch.zeros((1, height, width, 1), device=device, dtype=dtype)
        window = self.window_size
        shift = self.shift_size
        height_slices = (
            slice(0, -window),
            slice(-window, -shift),
            slice(-shift, None),
        )
        width_slices = (
            slice(0, -window),
            slice(-window, -shift),
            slice(-shift, None),
        )
        region = 0
        for height_slice in height_slices:
            for width_slice in width_slices:
                mask[:, height_slice, width_slice, :] = region
                region += 1

        mask_windows = _window_partition(mask, window).squeeze(-1)
        attention_mask = mask_windows[:, None, :] - mask_windows[:, :, None]
        return attention_mask.masked_fill(attention_mask != 0, -100.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, original_height, original_width = x.shape
        if channels != self.channels:
            raise ValueError(
                f"Expected {self.channels} channels, received {channels}"
            )

        shortcut = x.permute(0, 2, 3, 1)
        x = self.norm1(shortcut)
        pad_height = (-original_height) % self.window_size
        pad_width = (-original_width) % self.window_size
        if pad_height or pad_width:
            x = F.pad(x, (0, 0, 0, pad_width, 0, pad_height))
        height, width = x.shape[1:3]

        if self.shift_size:
            x = torch.roll(
                x,
                shifts=(-self.shift_size, -self.shift_size),
                dims=(1, 2),
            )

        windows = _window_partition(x, self.window_size)
        attention_mask = self._attention_mask(
            height, width, x.device, x.dtype
        )
        windows = self.attention(windows, attention_mask)
        x = _window_reverse(windows, self.window_size, height, width)

        if self.shift_size:
            x = torch.roll(
                x,
                shifts=(self.shift_size, self.shift_size),
                dims=(1, 2),
            )
        x = x[:, :original_height, :original_width, :]
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x.permute(0, 3, 1, 2).contiguous()


class SwinStage(nn.Module):
    """Alternating regular and shifted-window transformer blocks."""

    def __init__(
        self,
        channels: int,
        depth: int,
        num_heads: int,
        window_size: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                SwinTransformerBlock(
                    channels=channels,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if index % 2 == 0 else window_size // 2,
                    dropout=dropout,
                )
                for index in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class SwinDecoderBlock(nn.Module):
    """Upsample, fuse an encoder skip, then apply a Swin stage."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        depth: int,
        num_heads: int,
        window_size: int,
        dropout: float,
    ):
        super().__init__()
        self.fuse = nn.Conv2d(
            in_channels + skip_channels,
            out_channels,
            kernel_size=1,
        )
        self.stage = SwinStage(
            out_channels,
            depth,
            num_heads,
            window_size,
            dropout,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        x = self.fuse(torch.cat((x, skip), dim=1))
        return self.stage(x)


class EuclidSwinUNet(nn.Module):
    """Compact Swin U-Net for four-band Legacy input to Euclid VIS output."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 1,
        embed_dim: int = 32,
        depths: tuple[int, int, int, int] = (2, 2, 2, 2),
        num_heads: tuple[int, int, int, int] = (2, 4, 8, 8),
        window_size: int = 4,
        patch_size: int = 4,
        dropout: float = 0.0,
        use_global_residual: bool = True,
    ):
        super().__init__()
        if len(depths) != 4 or len(num_heads) != 4:
            raise ValueError("depths and num_heads must each contain four values")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.use_global_residual = use_global_residual
        dimensions = (
            embed_dim,
            embed_dim * 2,
            embed_dim * 4,
            embed_dim * 8,
        )

        self.patch_embed = nn.Conv2d(
            in_channels,
            dimensions[0],
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.encoder_1 = SwinStage(
            dimensions[0], depths[0], num_heads[0], window_size, dropout
        )
        self.down_1 = nn.Conv2d(
            dimensions[0], dimensions[1], kernel_size=2, stride=2
        )
        self.encoder_2 = SwinStage(
            dimensions[1], depths[1], num_heads[1], window_size, dropout
        )
        self.down_2 = nn.Conv2d(
            dimensions[1], dimensions[2], kernel_size=2, stride=2
        )
        self.encoder_3 = SwinStage(
            dimensions[2], depths[2], num_heads[2], window_size, dropout
        )
        self.down_3 = nn.Conv2d(
            dimensions[2], dimensions[3], kernel_size=2, stride=2
        )
        self.bottleneck = SwinStage(
            dimensions[3], depths[3], num_heads[3], window_size, dropout
        )

        self.decoder_3 = SwinDecoderBlock(
            dimensions[3],
            dimensions[2],
            dimensions[2],
            depths[2],
            num_heads[2],
            window_size,
            dropout,
        )
        self.decoder_2 = SwinDecoderBlock(
            dimensions[2],
            dimensions[1],
            dimensions[1],
            depths[1],
            num_heads[1],
            window_size,
            dropout,
        )
        self.decoder_1 = SwinDecoderBlock(
            dimensions[1],
            dimensions[0],
            dimensions[0],
            depths[0],
            num_heads[0],
            window_size,
            dropout,
        )
        self.reconstruction = nn.Sequential(
            nn.Conv2d(dimensions[0], dimensions[0], kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(dimensions[0], out_channels, kernel_size=1),
        )
        self.band_baseline = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if use_global_residual
            else None
        )
        self.initialize_weights()

    def initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        if self.band_baseline is not None:
            nn.init.constant_(self.band_baseline.weight, 1.0 / self.in_channels)
            nn.init.zeros_(self.band_baseline.bias)
        final_layer = self.reconstruction[-1]
        nn.init.normal_(final_layer.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(final_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected (batch, {self.in_channels}, height, width), "
                f"received {tuple(x.shape)}"
            )
        original_size = x.shape[-2:]
        skip_1 = self.encoder_1(self.patch_embed(x))
        skip_2 = self.encoder_2(self.down_1(skip_1))
        skip_3 = self.encoder_3(self.down_2(skip_2))
        features = self.bottleneck(self.down_3(skip_3))
        features = self.decoder_3(features, skip_3)
        features = self.decoder_2(features, skip_2)
        features = self.decoder_1(features, skip_1)
        features = F.interpolate(
            features,
            size=original_size,
            mode="bilinear",
            align_corners=False,
        )
        correction = self.reconstruction(features)
        if self.band_baseline is None:
            return correction
        return self.band_baseline(x) + correction


if __name__ == "__main__":
    # Basic shape check
    model = EuclidUNet(
        in_channels=4,
        out_channels=1,
        base_channels=32,
        use_global_residual=True,
    )

    example_input = torch.randn(2, 4, 128, 128)
    example_output = model(example_input)

    number_of_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("Input shape: ", tuple(example_input.shape))
    print("Output shape:", tuple(example_output.shape))
    print(f"Trainable parameters: {number_of_parameters:,}")

    assert example_output.shape == (2, 1, 128, 128)
