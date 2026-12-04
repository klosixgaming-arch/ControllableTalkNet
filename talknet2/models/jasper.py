"""Plain-PyTorch QuartzNet / Jasper encoder & CTC decoder (100% weight-key compatible with NeMo .nemo)."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import _calculate_correct_fan
from torch.nn.modules.utils import _single


class Swish(nn.SiLU):
    pass


JASPER_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "hardtanh": nn.Hardtanh,
    "relu": nn.ReLU,
    "selu": nn.SELU,
    "swish": Swish,
    "silu": nn.SiLU,
}


def _tds_uniform_(tensor: torch.Tensor, mode: str = "fan_in") -> torch.Tensor:
    fan = _calculate_correct_fan(tensor, mode)
    bound = 2.0 / math.sqrt(fan)
    with torch.no_grad():
        return tensor.uniform_(-bound, bound)


def _tds_normal_(tensor: torch.Tensor, mode: str = "fan_in") -> torch.Tensor:
    fan = _calculate_correct_fan(tensor, mode)
    bound = 2.0 / math.sqrt(fan)
    with torch.no_grad():
        return tensor.normal_(0.0, bound)


def init_weights(m: nn.Module, mode: Optional[str] = "xavier_uniform") -> None:
    if isinstance(m, MaskedConv1d):
        init_weights(m.conv, mode)
    if isinstance(m, (nn.Conv1d, nn.Linear)):
        if mode is not None:
            if mode == "xavier_uniform":
                nn.init.xavier_uniform_(m.weight, gain=1.0)
            elif mode == "xavier_normal":
                nn.init.xavier_normal_(m.weight, gain=1.0)
            elif mode == "kaiming_uniform":
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
            elif mode == "kaiming_normal":
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif mode == "tds_uniform":
                _tds_uniform_(m.weight)
            elif mode == "tds_normal":
                _tds_normal_(m.weight)
    elif isinstance(m, nn.BatchNorm1d):
        if m.track_running_stats:
            m.running_mean.zero_()
            m.running_var.fill_(1)
            m.num_batches_tracked.zero_()
        if m.affine:
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


def compute_new_kernel_size(kernel_size: int, kernel_width: float) -> int:
    new_ks = max(int(kernel_size * kernel_width), 1)
    if new_ks % 2 == 0:
        new_ks += 1
    return new_ks


def get_same_padding(kernel_size: int, stride: int, dilation: int) -> int:
    if stride > 1 and dilation > 1:
        raise ValueError("Only stride OR dilation may be greater than 1")
    return (dilation * (kernel_size - 1)) // 2


def get_asymmetric_padding(kernel_size: int, stride: int, dilation: int, future_context: int):
    if stride > 1 and dilation > 1:
        raise ValueError("Only stride OR dilation may be greater than 1")
    if kernel_size <= future_context:
        return get_same_padding(kernel_size, stride, dilation)
    if dilation > 1:
        return (dilation * kernel_size - 1 - dilation * future_context, dilation * future_context)
    return (kernel_size - 1 - future_context, future_context)


class MaskedConv1d(nn.Module):
    """Exact NeMo MaskedConv1d (preserves `self.conv` weight naming)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        dilation: int | Sequence[int] = 1,
        groups: int = 1,
        heads: int = -1,
        bias: bool = False,
        use_mask: bool = True,
    ):
        super().__init__()
        if not (heads == -1 or groups == in_channels):
            raise ValueError("Only use heads for depthwise convolutions")

        self.real_out_channels = out_channels
        if heads != -1:
            in_channels = heads
            out_channels = heads
            groups = heads

        self._padding = padding
        if isinstance(padding, (tuple, list)):
            self.pad_layer: Optional[nn.Module] = nn.ConstantPad1d(tuple(padding), value=0.0)
            conv_padding: int | Sequence[int] = 0
        else:
            self.pad_layer = None
            conv_padding = padding

        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=conv_padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.use_mask = use_mask
        self.heads = heads

        self.same_padding = (self.conv.stride[0] == 1) and (
            2 * self.conv.padding[0] == self.conv.dilation[0] * (self.conv.kernel_size[0] - 1)
        )
        if self.pad_layer is None:
            self.same_padding_asymmetric = False
        else:
            self.same_padding_asymmetric = (self.conv.stride[0] == 1) and (
                sum(self._padding) == self.conv.dilation[0] * (self.conv.kernel_size[0] - 1)
            )

        if self.use_mask:
            self.max_len = 0
            self.lens: Optional[torch.Tensor] = None

    def get_seq_len(self, lens: torch.Tensor) -> torch.Tensor:
        if self.same_padding or self.same_padding_asymmetric:
            return lens
        if self.pad_layer is None:
            return (
                lens + 2 * self.conv.padding[0] - self.conv.dilation[0] * (self.conv.kernel_size[0] - 1) - 1
            ) // self.conv.stride[0] + 1
        return (
            lens + sum(self._padding) - self.conv.dilation[0] * (self.conv.kernel_size[0] - 1) - 1
        ) // self.conv.stride[0] + 1

    def forward(self, x: torch.Tensor, lens: Optional[torch.Tensor]):
        if self.use_mask and lens is not None:
            max_len = x.size(2)
            if self.lens is None or max_len > self.max_len:
                self.lens = torch.arange(max_len, device=x.device)
                self.max_len = max_len
            if self.lens.device != lens.device:
                self.lens = self.lens.to(lens.device)
            mask = self.lens[:max_len].unsqueeze(0) < lens.unsqueeze(1)
            x = x * mask.unsqueeze(1).to(device=x.device, dtype=x.dtype)
            lens = self.get_seq_len(lens)

        if self.pad_layer is not None:
            x = self.pad_layer(x)

        sh = x.shape
        if self.heads != -1:
            x = x.view(-1, self.heads, sh[-1])

        out = self.conv(x)

        if self.heads != -1:
            out = out.view(sh[0], self.real_out_channels, -1)

        return out, lens


class GroupShuffle(nn.Module):
    def __init__(self, groups: int, channels: int):
        super().__init__()
        self.groups = groups
        self.channels_per_group = channels // groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sh = x.shape
        x = x.view(-1, self.groups, self.channels_per_group, sh[-1])
        x = torch.transpose(x, 1, 2).contiguous()
        return x.view(-1, self.groups * self.channels_per_group, sh[-1])


class SqueezeExcite(nn.Module):
    """Exact NeMo Squeeze-and-Excitation (backend-safe autocast)."""

    def __init__(
        self,
        channels: int,
        reduction_ratio: int,
        context_window: int = -1,
        interpolation_mode: str = "nearest",
        activation: Optional[Callable[[], nn.Module] | nn.Module] = None,
    ):
        super().__init__()
        self.interpolation_mode = interpolation_mode
        self.pool: nn.Module = nn.AdaptiveAvgPool1d(1)
        self.context_window = -1
        self.change_context_window(context_window)

        if activation is None:
            activation = nn.ReLU(inplace=True)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction_ratio, bias=False),
            activation,
            nn.Linear(channels // reduction_ratio, channels, bias=False),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)

    def change_context_window(self, context_window: int) -> None:
        self.context_window = int(context_window)
        if self.context_window <= 0:
            if not isinstance(self.pool, nn.AdaptiveAvgPool1d):
                self.pool = nn.AdaptiveAvgPool1d(1)
        else:
            if not isinstance(self.pool, nn.AvgPool1d):
                self.pool = nn.AvgPool1d(self.context_window, stride=1)
            else:
                self.pool.kernel_size = _single(self.context_window)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        timesteps = x.size(2)
        dev_type = x.device.type if x.device.type in ("cuda", "xpu", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            xf = x.float()
            if timesteps < self.context_window:
                y = self.gap(xf)
            else:
                y = self.pool(xf)
            y = y.transpose(1, -1)
            y = self.fc(y)
            y = y.transpose(1, -1)
            if self.context_window > 0:
                y = F.interpolate(y, size=timesteps, mode=self.interpolation_mode)
            y = torch.sigmoid(y)
            out = xf * y
        return out.to(orig_dtype)


class JasperBlock(nn.Module):
    """Exact NeMo Jasper / QuartzNet / Citrinet block."""

    def __init__(
        self,
        inplanes: int,
        planes: int,
        repeat: int = 3,
        kernel_size: int | Sequence[int] = 11,
        kernel_size_factor: float = 1.0,
        stride: int | Sequence[int] = 1,
        dilation: int | Sequence[int] = 1,
        padding: str = "same",
        dropout: float = 0.2,
        activation: Optional[nn.Module] = None,
        residual: bool = True,
        groups: int = 1,
        separable: bool = False,
        heads: int = -1,
        normalization: str = "batch",
        norm_groups: int = 1,
        residual_mode: str = "add",
        residual_panes: Optional[list[int]] = None,
        conv_mask: bool = False,
        se: bool = False,
        se_reduction_ratio: int = 16,
        se_context_window: int = -1,
        se_interpolation_mode: str = "nearest",
        stride_last: bool = False,
        future_context: int = -1,
    ):
        super().__init__()
        if padding != "same":
            raise ValueError("Only 'same' padding is supported")

        kernel_size_factor = float(kernel_size_factor)
        if isinstance(kernel_size, (list, tuple)):
            kernel_size = [compute_new_kernel_size(k, kernel_size_factor) for k in kernel_size]
        else:
            kernel_size = [compute_new_kernel_size(kernel_size, kernel_size_factor)]

        stride_list = list(stride) if isinstance(stride, (list, tuple)) else [stride]
        dilation_list = list(dilation) if isinstance(dilation, (list, tuple)) else [dilation]

        if future_context < 0:
            padding_val = get_same_padding(kernel_size[0], stride_list[0], dilation_list[0])
        else:
            padding_val = get_asymmetric_padding(kernel_size[0], stride_list[0], dilation_list[0], future_context)

        self.conv_mask = conv_mask
        self.separable = separable
        self.residual_mode = residual_mode
        self.se = se

        inplanes_loop = inplanes
        conv = nn.ModuleList()

        for _ in range(repeat - 1):
            stride_val = [1] if stride_last else stride_list
            conv.extend(
                self._get_conv_bn_layer(
                    inplanes_loop,
                    planes,
                    kernel_size=kernel_size,
                    stride=stride_val,
                    dilation=dilation_list,
                    padding=padding_val,
                    groups=groups,
                    heads=heads,
                    separable=separable,
                    normalization=normalization,
                    norm_groups=norm_groups,
                )
            )
            conv.extend(self._get_act_dropout_layer(drop_prob=dropout, activation=activation))
            inplanes_loop = planes

        conv.extend(
            self._get_conv_bn_layer(
                inplanes_loop,
                planes,
                kernel_size=kernel_size,
                stride=stride_list,
                dilation=dilation_list,
                padding=padding_val,
                groups=groups,
                heads=heads,
                separable=separable,
                normalization=normalization,
                norm_groups=norm_groups,
            )
        )

        if se:
            conv.append(
                SqueezeExcite(
                    planes,
                    reduction_ratio=se_reduction_ratio,
                    context_window=se_context_window,
                    interpolation_mode=se_interpolation_mode,
                    activation=activation,
                )
            )

        self.mconv = conv

        res_panes = list(residual_panes) if residual_panes else []
        self.dense_residual = residual

        if residual:
            res_list = nn.ModuleList()
            stride_val = stride_list if residual_mode == "stride_add" else [1]
            if len(res_panes) == 0:
                res_panes = [inplanes]
                self.dense_residual = False
            for ip in res_panes:
                res = nn.ModuleList(
                    self._get_conv_bn_layer(
                        ip,
                        planes,
                        kernel_size=1,
                        normalization=normalization,
                        norm_groups=norm_groups,
                        stride=stride_val,
                    )
                )
                res_list.append(res)
            self.res: Optional[nn.ModuleList] = res_list
        else:
            self.res = None

        self.mout = nn.Sequential(*self._get_act_dropout_layer(drop_prob=dropout, activation=activation))

    def _get_conv(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size=11,
        stride=1,
        dilation=1,
        padding=0,
        bias: bool = False,
        groups: int = 1,
        heads: int = -1,
    ) -> nn.Module:
        if self.conv_mask:
            return MaskedConv1d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                dilation=dilation,
                padding=padding,
                bias=bias,
                groups=groups,
                heads=heads,
                use_mask=True,
            )
        return nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            padding=padding,
            bias=bias,
            groups=groups,
        )

    def _get_conv_bn_layer(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size=11,
        stride=1,
        dilation=1,
        padding=0,
        bias: bool = False,
        groups: int = 1,
        heads: int = -1,
        separable: bool = False,
        normalization: str = "batch",
        norm_groups: int = 1,
    ) -> list[nn.Module]:
        if norm_groups == -1:
            norm_groups = out_channels

        if separable:
            layers: list[nn.Module] = [
                self._get_conv(
                    in_channels,
                    in_channels,
                    kernel_size,
                    stride=stride,
                    dilation=dilation,
                    padding=padding,
                    bias=bias,
                    groups=in_channels,
                    heads=heads,
                ),
                self._get_conv(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=1,
                    dilation=1,
                    padding=0,
                    bias=bias,
                    groups=groups,
                ),
            ]
        else:
            layers = [
                self._get_conv(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride=stride,
                    dilation=dilation,
                    padding=padding,
                    bias=bias,
                    groups=groups,
                )
            ]

        if normalization == "group":
            layers.append(nn.GroupNorm(num_groups=norm_groups, num_channels=out_channels))
        elif normalization == "instance":
            layers.append(nn.GroupNorm(num_groups=out_channels, num_channels=out_channels))
        elif normalization == "layer":
            layers.append(nn.GroupNorm(num_groups=1, num_channels=out_channels))
        elif normalization == "batch":
            # Exact NeMo BatchNorm1d eps=1e-3 (critical for exact parity!)
            layers.append(nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.1))
        else:
            raise ValueError(f"Unknown normalization: {normalization}")

        if groups > 1:
            layers.append(GroupShuffle(groups, out_channels))
        return layers

    @staticmethod
    def _get_act_dropout_layer(drop_prob: float = 0.2, activation: Optional[nn.Module] = None) -> list[nn.Module]:
        if activation is None:
            activation = nn.Hardtanh(min_val=0.0, max_val=20.0)
        return [activation, nn.Dropout(p=drop_prob)]

    def forward(self, input_: tuple[list[torch.Tensor], Optional[torch.Tensor]]):
        xs, lens_orig = input_
        out = xs[-1]
        lens = lens_orig
        for layer in self.mconv:
            if isinstance(layer, MaskedConv1d):
                out, lens = layer(out, lens)
            else:
                out = layer(out)

        if self.res is not None:
            for i, res_branch in enumerate(self.res):
                res_out = xs[i]
                for res_layer in res_branch:
                    if isinstance(res_layer, MaskedConv1d):
                        res_out, _ = res_layer(res_out, lens_orig)
                    else:
                        res_out = res_layer(res_out)
                if self.residual_mode in ("add", "stride_add"):
                    out = out + res_out
                else:
                    out = torch.max(out, res_out)

        out = self.mout(out)
        if self.res is not None and self.dense_residual:
            return xs + [out], lens
        return [out], lens


class ConvASREncoder(nn.Module):
    """Exact NeMo ConvASREncoder (used by TalkNet Durs/Pitch/Spect/Singer and QuartzNet aligner)."""

    def __init__(
        self,
        jasper: list[dict[str, Any]],
        activation: str,
        feat_in: int,
        normalization_mode: str = "batch",
        residual_mode: str = "add",
        norm_groups: int = -1,
        conv_mask: bool = True,
        frame_splicing: int = 1,
        init_mode: Optional[str] = "xavier_uniform",
        **_ignored: Any,
    ):
        super().__init__()
        act = JASPER_ACTIVATIONS[activation]()
        if hasattr(act, "inplace"):
            act.inplace = True

        feat_in = feat_in * frame_splicing
        self._feat_in = feat_in

        residual_panes: list[int] = []
        encoder_layers: list[nn.Module] = []
        self.dense_residual = False

        for lcfg in jasper:
            dense_res: list[int] = []
            if lcfg.get("residual_dense", False):
                residual_panes.append(feat_in)
                dense_res = residual_panes
                self.dense_residual = True

            encoder_layers.append(
                JasperBlock(
                    feat_in,
                    lcfg["filters"],
                    repeat=lcfg["repeat"],
                    kernel_size=lcfg["kernel"],
                    stride=lcfg["stride"],
                    dilation=lcfg["dilation"],
                    dropout=lcfg["dropout"],
                    residual=lcfg["residual"],
                    groups=lcfg.get("groups", 1),
                    separable=lcfg.get("separable", False),
                    heads=lcfg.get("heads", -1),
                    residual_mode=lcfg.get("residual_mode", residual_mode),
                    normalization=normalization_mode,
                    norm_groups=norm_groups,
                    activation=act,
                    residual_panes=dense_res,
                    conv_mask=conv_mask,
                    se=lcfg.get("se", False),
                    se_reduction_ratio=lcfg.get("se_reduction_ratio", 8),
                    se_context_window=lcfg.get("se_context_size", -1),
                    se_interpolation_mode=lcfg.get("se_interpolation_mode", "nearest"),
                    kernel_size_factor=lcfg.get("kernel_size_factor", 1.0),
                    stride_last=lcfg.get("stride_last", False),
                    future_context=lcfg.get("future_context", -1),
                )
            )
            feat_in = lcfg["filters"]

        self._feat_out = feat_in
        self.encoder = nn.Sequential(*encoder_layers)
        self.apply(lambda m: init_weights(m, mode=init_mode))

    def forward(self, audio_signal: torch.Tensor, length: Optional[torch.Tensor] = None):
        s_input, out_len = self.encoder(([audio_signal], length))
        if out_len is None:
            return s_input[-1]
        return s_input[-1], out_len


class ConvASRDecoder(nn.Module):
    """Exact NeMo ConvASRDecoder for CTC models."""

    def __init__(
        self,
        feat_in: int,
        num_classes: int,
        init_mode: Optional[str] = "xavier_uniform",
        vocabulary: Optional[list[str]] = None,
        **_ignored: Any,
    ):
        super().__init__()
        self.vocabulary = list(vocabulary) if vocabulary is not None else []
        self._feat_in = feat_in
        self._num_classes = num_classes + 1
        self.decoder_layers = nn.Sequential(
            nn.Conv1d(self._feat_in, self._num_classes, kernel_size=1, bias=True)
        )
        self.apply(lambda m: init_weights(m, mode=init_mode))

    @property
    def num_classes_with_blank(self) -> int:
        return self._num_classes

    def forward(self, encoder_output: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.decoder_layers(encoder_output).transpose(1, 2), dim=-1)
