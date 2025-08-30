#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于SWAP分数的逐步网络构建实验（纯GPU单进程·高性能版）
- 仅用 GPU（若 --cuda 且可用）
- 不做 SWAP 归一化；首步用真实 CIFAR-10 batch 探测通道
- 评分 = 原始 SWAP × 高斯参数惩罚（均值/标准差）
- 并列分数采用“更小参数优先”，并加极小抖动
- 性能优化：AMP/TF32、SWAP@out（无hook）、签名唯一计数、预筛Top-K、自适应分桶、可选 torch.compile
"""

from __future__ import annotations
import argparse
import random
import time
from pathlib import Path
import pickle
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from contextlib import nullcontext

# 复用你的工具/组件（保持不变）
from test import (
    set_seed,
    BaseSwap1,
    prepare_batches,
    mbconv_block,
    SEBlock,
)

# -----------------------------
# 基本模块封装
# -----------------------------
class StepBlock(nn.Module):
    """可堆叠的网络块（MBConv 风格，可选 SE）"""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        k: int = 3,
        exp: int = 3,
        se: bool = False,
    ):
        super().__init__()
        self.block = mbconv_block(in_channels, out_channels, k, exp, stride, se)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.k = k
        self.exp = exp
        self.se = se

    def forward(self, x):
        return self.block(x)


class StackedNet(nn.Module):
    """可逐步堆叠的网络"""
    def __init__(self, num_classes: int = 10, sample_input: Optional[torch.Tensor] = None):
        super().__init__()
        self.num_classes = num_classes
        self.base = BaseSwap1()
        self.blocks: nn.ModuleList = nn.ModuleList()

        # 用真实 batch（若提供）探测 BaseSwap1 的输出通道
        with torch.no_grad():
            if sample_input is not None:
                base_dev = next(self.base.parameters()).device
                x_probe = sample_input[:1].to(base_dev, non_blocking=True)
                out = self.base(x_probe)
            else:
                out = self.base(torch.zeros(1, 3, 32, 32))
            assert out.ndim == 4, "BaseSwap1 的输出必须是 NCHW 特征图"
            self.current_channels = int(out.shape[1])

        self.head = None
        self._update_head()

    def _update_head(self):
        self.head = nn.Sequential(
            nn.Conv2d(self.current_channels, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, self.num_classes),
        )

    def add_block(self, block: StepBlock):
        if block.in_channels != self.current_channels:
            raise ValueError(
                f"in_channels={block.in_channels} 与当前通道 {self.current_channels} 不匹配"
            )
        self.blocks.append(block)
        self.current_channels = block.out_channels
        self._update_head()

    def forward(self, x):
        x = self.base(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


# -----------------------------
# 候选规格生成与实例化
# -----------------------------
def calculate_block_params(spec: Dict[str, Any]) -> int:
    """近似参数量：expand 1x1 + depthwise + project 1x1 (+SE)"""
    in_c = spec["in_channels"]; out_c = spec["out_channels"]
    k = spec["k"]; exp = spec["exp"]
    expanded_c = in_c * exp

    params = (
        in_c * expanded_c +          # 1x1 expand
        expanded_c * k * k +         # depthwise（近似）
        expanded_c * out_c           # 1x1 project
    )

    if spec.get("se", False):
        r = max(1, expanded_c // 4)
        params += expanded_c * r + r * expanded_c

    return int(params)


def generate_candidate_specs(n: int, in_channels: int) -> List[Dict[str, Any]]:
    """MobileNetV2 风格随机扰动"""
    mobilenet_configs = [
        (1, 16, 1), (6, 24, 2), (6, 32, 2), (6, 64, 2),
        (6, 96, 1), (6, 160, 2), (6, 320, 1),
    ]
    specs: List[Dict[str, Any]] = []
    for _ in range(n):
        t, c, s = random.choice(mobilenet_configs)
        t = max(1, int(round(t * random.choice([1.0, 1.5, 0.75]))))
        c = max(16, int(round(c * random.uniform(0.75, 1.25))))
        k = random.choice([3, 5])
        se = (random.random() < 0.3)
        specs.append(dict(
            in_channels=in_channels,
            out_channels=c,
            stride=s,
            k=k,
            exp=t,
            se=se,
        ))
    return specs


def instantiate_block(spec: Dict[str, Any]) -> StepBlock:
    return StepBlock(
        in_channels=spec["in_channels"],
        out_channels=spec["out_channels"],
        stride=spec["stride"],
        k=spec["k"],
        exp=spec["exp"],
        se=spec["se"],
    )


# -----------------------------
# SWAP 评估实现
# -----------------------------
class BlockSWAPHooks:
    """原版：对 ReLU/6/SiLU 注册 hook，拼接(N,D)→唯一计数（慢）"""
    def __init__(self, device: torch.device):
        self.device = device
        self.inter_feats: List[torch.Tensor] = []

    @torch.inference_mode()
    def evaluate_batch(self, blocks: List[nn.Module], inputs: torch.Tensor) -> List[float]:
        scores: List[float] = []
        for block in blocks:
            block.eval().to(self.device)
            hooks = []
            for m in block.modules():
                if isinstance(m, (nn.ReLU, nn.ReLU6, nn.SiLU)):
                    hooks.append(m.register_forward_hook(self._hook_fn))
            self.inter_feats = []

            x = inputs
            if self.device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)

            with torch.inference_mode():
                _ = block(x)

            if len(self.inter_feats) == 0:
                scores.append(0.0)
            else:
                feats = torch.cat(self.inter_feats, dim=1)  # (N, D)
                patterns = (feats > 0)
                uniq = torch.unique(patterns, dim=0)
                scores.append(float(uniq.size(0)))

            for h in hooks:
                h.remove()
            self.inter_feats = []

        return scores

    def _hook_fn(self, module, inp, out):
        feats = out.detach().reshape(out.size(0), -1)  # (N, *)
        self.inter_feats.append(feats)


def _bit_weights_64(device: torch.device) -> torch.Tensor:
    """返回 [1,2,4,...,2^63] 的 int64 权重向量"""
    ar = torch.arange(64, device=device, dtype=torch.int64)
    ones = torch.ones_like(ar)
    return torch.bitwise_left_shift(ones, ar)  # (64,)


def count_unique_signatures_bool(patt: torch.Tensor, m: int = 128) -> int:
    """
    近似唯一计数：bool 矩阵(N,C) -> 随机投影到 m 比特 -> 打包成 64/128-bit 键 -> unique 计数
    """
    device = patt.device
    N, C = patt.shape
    # 生成 {-1, +1} 的随机投影矩阵
    W = torch.empty(C, m, device=device, dtype=torch.bfloat16).bernoulli_().mul_(2).sub_(1)
    # bool -> {-1,+1}
    x = patt.to(torch.int8).mul_(2).sub_(1).to(torch.bfloat16)   # (N,C)
    sig = (x @ W) > 0                                            # (N,m)
    m64 = (m + 63) // 64
    weights = _bit_weights_64(device)
    ints = []
    for i in range(m64):
        chunk = sig[:, i*64:(i+1)*64]                            # (N, <=64)
        if chunk.shape[1] < 64:
            pad = torch.zeros(N, 64 - chunk.shape[1], device=device, dtype=torch.bool)
            chunk = torch.cat([chunk, pad], dim=1)
        packed = (chunk.to(torch.int64) * weights).sum(dim=1)    # (N,)
        ints.append(packed)
    keys = ints[0] if len(ints) == 1 else torch.stack(ints, dim=1)  # (N,) or (N,2)
    uniq = torch.unique(keys, dim=0)
    return int(uniq.shape[0])


class BlockSWAPFast:
    """
    快速版：在 block 末端输出（激活后）做 GAP -> 二值化 -> 签名唯一计数
    与全层 hook 的 SWAP 高度相关，但吞吐高许多
    """
    def __init__(self, device: torch.device, sig_bits: int = 128):
        self.device = device
        self.sig_bits = sig_bits

    @torch.inference_mode()
    def evaluate_batch(self, blocks: List[nn.Module], inputs: torch.Tensor) -> List[float]:
        scores: List[float] = []
        amp_ctx = torch.cuda.amp.autocast if self.device.type == 'cuda' else nullcontext
        with amp_ctx(dtype=torch.bfloat16):
            for b in blocks:
                b.eval().to(self.device)
                y = b(inputs)                        # (N,C,H,W)
                y = torch.mean(y, dim=(2, 3))        # GAP -> (N,C)
                patt = (y > 0)                       # bool
                nuniq = count_unique_signatures_bool(patt, m=self.sig_bits)
                scores.append(float(nuniq))
        return scores


@torch.inference_mode()
def get_base_output(net: StackedNet, batches, device: torch.device) -> torch.Tensor:
    """在 GPU 上前向到当前堆叠点，返回特征（保持在 GPU，不下 CPU）"""
    net = net.to(device).eval()
    x = batches[0].to(device, non_blocking=True)
    if device.type == "cuda":
        x = x.contiguous(memory_format=torch.channels_last)
    x = net.base(x)
    for block in net.blocks:
        block.eval()
        x = block(x)
    return x.detach()


@torch.inference_mode()
def cheap_proxy(blocks: List[nn.Module], x: torch.Tensor, device: torch.device) -> List[float]:
    """
    极廉价预筛打分：仅做一次前向 + 激活绝对值均值
    返回 scores，用于选 Top-K 再去做真 SWAP
    """
    scores = []
    amp_ctx = torch.cuda.amp.autocast if device.type == 'cuda' else nullcontext
    with amp_ctx(dtype=torch.bfloat16):
        for b in blocks:
            b.to(device).eval()
            y = b(x)  # (N,C,H,W)
            s = y.abs().mean().item()
            scores.append(float(s))
            # 立刻移回 CPU，避免占用显存
            b.to('cpu')
            del y
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return scores


def _init_block_weights(block: nn.Module):
    for m in block.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.reset_parameters()


@torch.inference_mode()
def evaluate_blocks_swap_batch(
    new_blocks: List[nn.Module],
    base_output: torch.Tensor,
    device: torch.device,
    mu: float,
    sigma: float,
    swap_at: str = "out",
    sig_bits: int = 128,
) -> List[float]:
    """全程 GPU 上的 SWAP + 高斯参数惩罚"""
    x = base_output.to(device, non_blocking=True)
    if device.type == "cuda":
        x = x.contiguous(memory_format=torch.channels_last)

    # 批量初始化并放到 GPU
    for block in new_blocks:
        _init_block_weights(block)
        block.to(device).eval()

    # 选择 SWAP 实现
    if swap_at == "hooks":
        bs = BlockSWAPHooks(device)
    else:  # "out"
        bs = BlockSWAPFast(device, sig_bits=sig_bits)

    swap_scores = bs.evaluate_batch(new_blocks, x)

    # 高斯惩罚
    final_scores = []
    eps = 1e-8
    for block, swap_raw in zip(new_blocks, swap_scores):
        spec = {
            "in_channels": block.in_channels,
            "out_channels": block.out_channels,
            "k": block.k,
            "exp": block.exp,
            "se": block.se,
        }
        params_m = calculate_block_params(spec) / 1e6
        penalty = np.exp(- ((params_m - mu) ** 2) / (2 * (sigma ** 2 + eps)))
        final_scores.append(float(swap_raw * penalty))
    return final_scores


def eval_in_buckets(
    blocks: List[nn.Module],
    base_output: torch.Tensor,
    device: torch.device,
    mu: float,
    sigma: float,
    swap_at: str,
    sig_bits: int,
    start: int = 128,
) -> List[float]:
    """OOM 自适应分桶评估"""
    B = min(start, len(blocks))
    while B >= 1:
        try:
            out: List[float] = []
            for i in range(0, len(blocks), B):
                sub = blocks[i:i + B]
                out.extend(evaluate_blocks_swap_batch(
                    sub, base_output, device, mu, sigma, swap_at=swap_at, sig_bits=sig_bits
                ))
            return out
        except RuntimeError as e:
            if 'CUDA out of memory' in str(e):
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                B //= 2
            else:
                raise
    # 极端退化到逐个评估
    return evaluate_blocks_swap_batch(blocks, base_output, device, mu, sigma, swap_at=swap_at, sig_bits=sig_bits)


# -----------------------------
# 统计 & 主流程（纯 GPU 单进程）
# -----------------------------
def calculate_param_stats(in_channels: int, n_samples: int = 100) -> Tuple[float, float]:
    """采样候选，计算参数量均值/标准差（单位：M）"""
    specs = generate_candidate_specs(n_samples, in_channels)
    arr = np.array([calculate_block_params(s) / 1e6 for s in specs], dtype=np.float64)
    mu = float(arr.mean())
    sigma = float(arr.std() + 1e-6)  # 防 0
    return mu, sigma


def run_experiment(args):
    # 加速开关
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("⚠️ 未启用 CUDA，仍会在 CPU 上运行；要全 GPU 请加 --cuda 且确保有可用 GPU。")

    # 数据与网络
    batches = prepare_batches(args.data_root, args.batches, args.batch_size, device)
    net = StackedNet(num_classes=args.num_classes, sample_input=batches[0]).to(device)

    # 可选：编译 base（首次有编译开销，建议保留默认关闭）
    if args.compile_base and device.type == 'cuda':
        try:
            net.base = torch.compile(net.base)
            print("✅ 已对 base 使用 torch.compile")
        except Exception as e:
            print(f"⚠️ torch.compile 失败，跳过：{e}")

    history = []
    print(f"设备: {device}, 初始通道: {net.current_channels}")

    for step in range(args.max_steps):
        print(f"\n步骤 {step + 1}/{args.max_steps} | 当前通道 = {net.current_channels}")

        # 候选与参数统计
        candidate_specs = generate_candidate_specs(args.n_candidates, net.current_channels)
        mu, sigma = calculate_param_stats(net.current_channels, n_samples=args.stat_samples)
        print(f"参数量统计: mean={mu:.3f}M, std={sigma:.3f}M")

        candidate_blocks = [instantiate_block(s) for s in candidate_specs]

        # 预计算 base_output（保持在 GPU）
        base_output = get_base_output(net, batches, device)

        # —— 预筛 Top-K（超廉价）——
        proxy_scores = cheap_proxy([instantiate_block(s) for s in candidate_specs], base_output, device)
        keep_idx = np.argsort(proxy_scores)[-args.prefilter_topk:]
        candidate_specs = [candidate_specs[i] for i in keep_idx.tolist()]
        candidate_blocks = [instantiate_block(s) for s in candidate_specs]
        print(f"预筛完成：{len(proxy_scores)} -> Top-{len(candidate_blocks)} 做真 SWAP")

        # —— 真 SWAP 评分（自适应分桶 + AMP + 签名唯一计数）——
        all_scores: List[float] = eval_in_buckets(
            candidate_blocks, base_output, device, mu, sigma,
            swap_at=args.swap_at, sig_bits=args.sig_bits, start=args.bucket_start
        )

        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 选择最佳（微抖动 + 参数更小优先）
        best_score = float("-inf")
        best_spec = None
        best_params = None
        for spec, score in zip(candidate_specs, all_scores):
            score += random.uniform(-1e-7, 1e-7)
            params_now = calculate_block_params(spec)
            if abs(score - best_score) < 1e-9:
                if best_spec is None or params_now < best_params:
                    best_score, best_spec, best_params = score, spec, params_now
            elif score > best_score:
                best_score, best_spec, best_params = score, spec, params_now

        assert best_spec is not None
        net.add_block(instantiate_block(best_spec).to(device))

        # 记录 & 保存
        step_info = {
            "step": step + 1,
            "score": float(best_score),
            "chosen_spec": best_spec,
            "params": int(best_params),
            "current_channels_after": net.current_channels,
        }
        history.append(step_info)
        print(f"步骤 {step + 1} | 最佳SWAP: {best_score:.6f} | 规格: {best_spec} | 参数: {best_params}")

        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        torch.save(
            {"step": step + 1, "state_dict": net.state_dict(), "history": history},
            f"{args.output_dir}/checkpoint_step_{step + 1}.pt"
        )

    # 最终结果
    final_results = {
        "history": history,
        "final_score": history[-1]["score"] if history else float("nan"),
    }
    with open(f"{args.output_dir}/final_results.pkl", "wb") as f:
        pickle.dump(final_results, f)

    print("\n实验完成!")
    if len(history) > 0:
        print(f"最终Block SWAP分数: {history[-1]['score']:.6f}")


# -----------------------------
# CLI
# -----------------------------
def build_argparser():
    parser = argparse.ArgumentParser("基于Block SWAP的逐步网络构建（纯GPU单进程·高性能版）")
    # 核心参数
    parser.add_argument("--n_candidates", type=int, default=256, help="每一步的候选块数量（预筛前）")
    parser.add_argument("--prefilter_topk", type=int, default=64, help="预筛后保留的Top-K数量做真SWAP")
    parser.add_argument("--max_steps", type=int, default=5, help="最大堆叠步数")
    parser.add_argument("--batches", type=int, default=1, help="用于SWAP计算的批次数（prepare_batches内部使用）")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./results_gpu_single")

    # SWAP 实现与签名
    parser.add_argument("--swap_at", type=str, default="out", choices=["out", "hooks"],
                        help="SWAP 采样位置：out=块末端输出（快），hooks=逐层hook（慢）")
    parser.add_argument("--sig_bits", type=int, default=128, help="签名位宽（64/128/256），越大越准越慢")

    # 评估与统计
    parser.add_argument("--bucket_start", type=int, default=128, help="自适应分桶的初始桶大小")
    parser.add_argument("--stat_samples", type=int, default=100, help="参数高斯统计的采样候选数")

    # 其他
    parser.add_argument("--cuda", action="store_true", help="使用CUDA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_classes", type=int, default=10, help="分类类别数")
    parser.add_argument("--compile_base", action="store_true", help="对 base 使用 torch.compile（首次有编译开销）")
    return parser


def main():
    parser = build_argparser()
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    tic = time.time()
    run_experiment(args)
    print(f"总用时: {time.time() - tic:.1f} 秒")


if __name__ == "__main__":
    main()
