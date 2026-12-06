"""
Real-ESRGAN 分块推理封装（适配 4GB 低显存 tile=128，内置 OOM 自动降级分块与防 NaN 校验）。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch.nn import functional as F


class TiledRealESRGANer:
    """与官方 RealESRGANer 接口完全兼容的分块超分器，支持 enhance(img, outscale=2)。"""

    def __init__(
        self,
        scale: int,
        model_path: str | Path | Sequence[str | Path],
        model: torch.nn.Module,
        tile: int = 128,
        tile_pad: int = 32,
        pre_pad: int = 0,
        half: bool = False,
        device: torch.device | None = None,
        dni_weight: Sequence[float] | None = None,
    ):
        self.scale = scale
        self.tile_size = tile
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad
        self.mod_scale: int | None = None
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.half = bool(half and self.device.type == "cuda")

        def _load_params(p: str | Path) -> dict:
            data = torch.load(str(p), map_location="cpu", weights_only=False)
            return data["params_ema"] if "params_ema" in data else data["params"]

        if isinstance(model_path, (list, tuple)):
            # 官方 DNI 网络插值：在“强降噪”与“弱降噪”两套权重之间按比例混合
            weights = list(dni_weight or [1.0 / len(model_path)] * len(model_path))
            state_dicts = [_load_params(p) for p in model_path]
            merged = {
                k: sum(w * sd[k] for w, sd in zip(weights, state_dicts)) for k in state_dicts[0]
            }
            model.load_state_dict(merged, strict=True)
        else:
            model.load_state_dict(_load_params(model_path), strict=True)
        model.eval()
        self.model = model.to(self.device)
        if self.half:
            self.model = self.model.half()

    def _pre_process(self, img: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
        tensor = tensor.unsqueeze(0).to(self.device)
        if self.half:
            tensor = tensor.half()

        if self.pre_pad != 0:
            tensor = F.pad(tensor, (0, self.pre_pad, 0, self.pre_pad), "reflect")

        if self.scale == 2:
            self.mod_scale = 2
        elif self.scale == 1:
            self.mod_scale = 4
        if self.mod_scale is not None:
            self.mod_pad_h, self.mod_pad_w = 0, 0
            _, _, h, w = tensor.size()
            if h % self.mod_scale != 0:
                self.mod_pad_h = self.mod_scale - h % self.mod_scale
            if w % self.mod_scale != 0:
                self.mod_pad_w = self.mod_scale - w % self.mod_scale
            tensor = F.pad(tensor, (0, self.mod_pad_w, 0, self.mod_pad_h), "reflect")
        return tensor

    def _tile_process(self, img_tensor: torch.Tensor, tile_size: int) -> torch.Tensor:
        batch, channel, height, width = img_tensor.shape
        output_height = height * self.scale
        output_width = width * self.scale
        output = img_tensor.new_zeros((batch, channel, output_height, output_width))
        tiles_x = math.ceil(width / tile_size)
        tiles_y = math.ceil(height / tile_size)

        for y in range(tiles_y):
            for x in range(tiles_x):
                ofs_x = x * tile_size
                ofs_y = y * tile_size
                input_start_x = ofs_x
                input_end_x = min(ofs_x + tile_size, width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + tile_size, height)

                input_start_x_pad = max(input_start_x - self.tile_pad, 0)
                input_end_x_pad = min(input_end_x + self.tile_pad, width)
                input_start_y_pad = max(input_start_y - self.tile_pad, 0)
                input_end_y_pad = min(input_end_y + self.tile_pad, height)

                input_tile_width = input_end_x - input_start_x
                input_tile_height = input_end_y - input_start_y
                input_tile = img_tensor[:, :, input_start_y_pad:input_end_y_pad, input_start_x_pad:input_end_x_pad]

                output_tile = self.model(input_tile)

                output_start_x = input_start_x * self.scale
                output_end_x = input_end_x * self.scale
                output_start_y = input_start_y * self.scale
                output_end_y = input_end_y * self.scale

                output_start_x_tile = (input_start_x - input_start_x_pad) * self.scale
                output_end_x_tile = output_start_x_tile + input_tile_width * self.scale
                output_start_y_tile = (input_start_y - input_start_y_pad) * self.scale
                output_end_y_tile = output_start_y_tile + input_tile_height * self.scale

                output[:, :, output_start_y:output_end_y, output_start_x:output_end_x] = output_tile[
                    :, :, output_start_y_tile:output_end_y_tile, output_start_x_tile:output_end_x_tile
                ]
        return output

    def _post_process(self, output: torch.Tensor) -> torch.Tensor:
        if self.mod_scale is not None:
            _, _, h, w = output.size()
            output = output[:, :, 0 : h - self.mod_pad_h * self.scale, 0 : w - self.mod_pad_w * self.scale]
        if self.pre_pad != 0:
            _, _, h, w = output.size()
            output = output[:, :, 0 : h - self.pre_pad * self.scale, 0 : w - self.pre_pad * self.scale]
        return output

    @torch.no_grad()
    def enhance(self, img: np.ndarray, outscale: float | None = None) -> tuple[np.ndarray, str]:
        h_input, w_input = img.shape[0:2]
        img_f = img.astype(np.float32)
        max_range = 65535.0 if np.max(img_f) > 256 else 255.0
        img_f = img_f / max_range

        if len(img.shape) == 2:
            img_mode = "L"
            img_f = cv2.cvtColor(img_f, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img_mode = "RGBA"
            img_f = img_f[:, :, 0:3]
            img_f = cv2.cvtColor(img_f, cv2.COLOR_BGR2RGB)
        else:
            img_mode = "RGB"
            img_f = cv2.cvtColor(img_f, cv2.COLOR_BGR2RGB)

        inp_tensor = self._pre_process(img_f)

        active_tile = self.tile_size
        while True:
            try:
                if active_tile > 0:
                    out_tensor = self._tile_process(inp_tensor, active_tile)
                else:
                    out_tensor = self.model(inp_tensor)
                break
            except torch.cuda.OutOfMemoryError:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                if active_tile <= 64:
                    raise
                active_tile = max(64, active_tile // 2)
                self.tile_size = active_tile

        # NaN 防黑屏自动救援：若某张卡半精度溢出 NaN，自动切换 FP32 重算当前帧
        if torch.isnan(out_tensor).any():
            if self.half:
                self.half = False
                self.model = self.model.float()
                inp_tensor = inp_tensor.float()
                out_tensor = self._tile_process(inp_tensor, max(active_tile, 64))
            else:
                out_tensor = torch.nan_to_num(out_tensor, nan=0.0, posinf=1.0, neginf=0.0)

        out_tensor = self._post_process(out_tensor)
        output_img = out_tensor.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        output_img = np.transpose(output_img[[2, 1, 0], :, :], (1, 2, 0))

        if img_mode == "L":
            output_img = cv2.cvtColor(output_img, cv2.COLOR_BGR2GRAY)

        if max_range == 65535.0:
            output = (output_img * 65535.0).round().astype(np.uint16)
        else:
            output = (output_img * 255.0).round().astype(np.uint8)

        if outscale is not None and outscale != float(self.scale):
            output = cv2.resize(
                output,
                (int(w_input * outscale), int(h_input * outscale)),
                interpolation=cv2.INTER_LANCZOS4,
            )

        return output, img_mode
