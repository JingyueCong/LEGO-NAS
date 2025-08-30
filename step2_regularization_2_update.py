#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于SWAP分数的逐步网络构建实验（升级版；不做SWAP归一化；首步用真实CIFAR-10 batch探测通道）。

升级点（不引入新指标，如 FLOPs/Latency）：
1) SWAP 唯一模式计数彻底向量化（torch.unique 按行去重），大幅提速；
2) 单进程小批次评估候选（避免 GPU + multiprocessing 的上下文/内存抖动）；
3) 大维度时自适应随机投影降维后再二值化计数（仍为SWAP变体，默认仅 D 很大时触发）；
4) 参数惩罚改为稳健统计（median + MAD→sigma≈1.4826*MAD），抗异常值；
5) 候选生成增加“保持/微缩宽度”路线，避免通道单调增大导致模型膨胀；
6) 并列时二级排序加入 SWAP/Params 密度，比单纯“更小参数优先”更符合“高效优先”；
7) 清理多余 torch.cuda.empty_cache() 调用，只在步末边界处理，稳定显存。

保持不变：
- 不做 SWAP 归一化
- 首步用真实 CIFAR-10 batch 探测 BaseSwap1 输出通道
- scoring 仍以 SWAP 为核心（参数惩罚是已有思想的更稳健实现；密度只做并列时 tie-break）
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

# 复用原有的工具函数和基础组件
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
    """可逐步堆叠的网络

    参数：
        num_classes: 分类类别数
        sample_input: 一个 batch 的 CIFAR-10 图像 (N,3,32,32)，用于探测 BaseSwap1 输出通道；
                      若为 None，将退化为使用 dummy 输入（不推荐）。
    """
    def __init__(self, num_classes: int = 10, sample_input: Optional[torch.Tensor] = None):
        super().__init__()
        self.num_classes = num_classes
        self.base = BaseSwap1()
        self.blocks: nn.ModuleList = nn.ModuleList()

        self.base.eval()
        with torch.no_grad():
            if sample_input is not None:
                base_dev = next(self.base.parameters()).device
                x_probe = sample_input[:1].to(base_dev, non_blocking=True)
                out = self.base(x_probe)
            else:
                dummy = torch.zeros(1, 3, 32, 32)
                out = self.base(dummy)
            assert out.ndim == 4, "BaseSwap1 的输出必须是 NCHW 格式的特征图"
            self.current_channels = int(out.shape[1])

        self.head = None
        self._update_head()

    def _update_head(self):
        """更新分类头以匹配当前通道数"""
        self.head = nn.Sequential(
            nn.Conv2d(self.current_channels, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, self.num_classes),
        )

    def add_block(self, block: StepBlock):
        """添加新的块并更新网络结构"""
        if block.in_channels != self.current_channels:
            raise ValueError(
                f"in_channels={block.in_channels} 与当前网络通道 {self.current_channels} 不匹配。"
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
    """计算一个block的参数量（近似）：expand 1x1 + depthwise + project 1x1 (+SE)"""
    in_c = spec["in_channels"]
    out_c = spec["out_channels"]
    k = spec["k"]
    exp = spec["exp"]
    expanded_c = in_c * exp

    params = (
        in_c * expanded_c +              # 1x1 expand
        expanded_c * k * k +             # depthwise
        expanded_c * out_c               # 1x1 project
    )
    if spec.get("se", False):
        r = max(1, expanded_c // 4)
        params += expanded_c * r + r * expanded_c
    return int(params)


def generate_candidate_specs(n: int, in_channels: int) -> List[Dict[str, Any]]:
    """生成候选块规格：加入 30% 概率保持/微缩宽度，抑制无脑增宽"""
    mobilenet_configs = [
        (1, 16, 1),
        (6, 24, 2),
        (6, 32, 2),
        (6, 64, 2),
        (6, 96, 1),
        (6, 160, 2),
        (6, 320, 1),
    ]
    specs: List[Dict[str, Any]] = []
    for _ in range(n):
        if random.random() < 0.30:
            # 30%：保持/微缩宽度，stride=1，鼓励堆深不膨胀
            t = random.choice([1, 3, 6])
            c = max(16, int(round(in_channels * random.uniform(0.85, 1.10))))
            s = 1
        else:
            t, c_base, s = random.choice(mobilenet_configs)
            t = max(1, int(round(t * random.choice([1.0, 1.5, 0.75]))))
            c = max(16, int(round(c_base * random.uniform(0.75, 1.25))))
        k = random.choice([3, 5])
        se = (random.random() < 0.30)
        specs.append(dict(
            in_channels=in_channels, out_channels=c, stride=s, k=k, exp=t, se=se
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
# SWAP 评估实现（不归一化）
# -----------------------------
ACT_TYPES = (nn.ReLU, nn.ReLU6, nn.SiLU, nn.LeakyReLU, nn.ELU, nn.Hardswish, nn.GELU)

class SampleWiseActivationPatterns:
    """按样本激活模式计数（全张量向量化；可选自适应随机投影降维）"""
    def __init__(self, device, rp_threshold: int = 8192, rp_dim: int = 2048):
        self.device = device
        self.bin_rows = None          # (N, bytes)
        self.rp_threshold = rp_threshold
        self.rp_dim = rp_dim
        self._proj = None             # 随机投影矩阵（按需构建）

    @torch.no_grad()
    def _maybe_project(self, feats: torch.Tensor) -> torch.Tensor:
        # feats: (N, D)
        N, D = feats.shape
        if D <= self.rp_threshold:
            return feats
        # 构建或复用随机投影（使用与输入相同的数据类型）
        if (self._proj is None) or (self._proj.shape[0] != D):
            self._proj = torch.randn(D, self.rp_dim, device=feats.device, dtype=feats.dtype)
            self._proj /= (np.sqrt(D) + 1e-6)
        # 投影到 rp_dim
        return feats @ self._proj  # (N, rp_dim)

    @torch.no_grad()
    def collect_activations(self, feats: torch.Tensor):
        # feats: (N, D) float/half
        feats = self._maybe_project(feats)
        bin_ = (feats > 0)                       # bool (N, D')
        n, d = bin_.shape
        pad = (8 - (d % 8)) % 8
        if pad:
            pad_zeros = torch.zeros((n, pad), dtype=bin_.dtype, device=bin_.device)
            bin_ = torch.cat([bin_, pad_zeros], dim=1)  # (N, D'+pad)
        bin_ = bin_.view(n, -1, 8)               # (N, bytes, 8)
        weights = (2 ** torch.arange(8, device=bin_.device)).view(1, 1, 8)
        packed = (bin_.to(torch.uint8) * weights).sum(dim=-1)  # (N, bytes)
        self.bin_rows = packed.contiguous()

    @torch.no_grad()
    def calc_swap(self) -> int:
        if self.bin_rows is None:
            return 0
        uniq = torch.unique(self.bin_rows, dim=0)
        return int(uniq.size(0))


class BlockSWAP:
    """支持批量评估多个Block的SWAP（原始，不归一化）"""
    def __init__(self, device):
        self.device = device
        self.inter_feats: List[torch.Tensor] = []
        self.swap_evaluator = SampleWiseActivationPatterns(device)

    def evaluate_batch(self, blocks: List[nn.Module], inputs: torch.Tensor) -> List[float]:
        scores = []
        for block in blocks:
            hooks = []
            for module in block.modules():
                if isinstance(module, ACT_TYPES):
                    hooks.append(module.register_forward_hook(self._hook_fn))

            self.inter_feats = []
            with torch.no_grad():
                _ = block(inputs)

            if len(self.inter_feats) == 0:
                self._clear_hooks(hooks)
                scores.append(0.0)
                continue

            # 仅取第一处激活，能显著降维、提速，同时很稳（如需“全部拼接”，改为 cat）
            block_feats = self.inter_feats[0]  # (N, D)
            self.swap_evaluator.collect_activations(block_feats)
            swap_score = float(self.swap_evaluator.calc_swap())
            scores.append(swap_score)

            self._clear_hooks(hooks)
            self.inter_feats = []
        return scores

    def evaluate(self, block: nn.Module, inputs: torch.Tensor) -> float:
        return self.evaluate_batch([block], inputs)[0]

    def _hook_fn(self, module, inp, out):
        feats = out.detach().reshape(out.size(0), -1)  # (N, *)
        if len(self.inter_feats) == 0:  # 只收第一处激活，速度/显存友好
            self.inter_feats.append(feats)

    def _clear_hooks(self, hooks):
        for h in hooks:
            h.remove()

@torch.no_grad()
def get_base_output(net, batches, device) -> torch.Tensor:
    """获取并缓存基础网络的输出"""
    net = net.to(device)
    x = batches[0].to(device)
    x = net.base(x)
    for block in net.blocks:
        x = block(x)
    return x

def robust_param_stats(in_channels: int, n_samples: int = 200) -> Tuple[float, float]:
    """基于当前 in_channels 采样候选，返回 (median, sigma≈1.4826*MAD)，单位：M"""
    vals = []
    specs = generate_candidate_specs(n_samples, in_channels)
    for spec in specs:
        vals.append(calculate_block_params(spec) / 1e6)
    arr = np.asarray(vals, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)) + 1e-6)
    sigma = 1.4826 * mad
    return med, sigma

@torch.no_grad()
def evaluate_blocks_swap_batch(
    net,
    new_blocks: List[nn.Module],
    batches,
    device,
    mu: float,
    sigma: float,
    base_output: Optional[torch.Tensor] = None
) -> List[float]:
    """批量评估多个block的得分（单进程小批次版）"""
    net = net.to(device)
    for block in new_blocks:
        block.to(device)

    # 使用缓存的基础网络输出或重新计算
    x = base_output if base_output is not None else get_base_output(net, batches, device)

    # 统一初始化各候选
    for block in new_blocks:
        for m in block.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.reset_parameters()

    # 计算 SWAP
    bs = BlockSWAP(device)
    swap_scores = bs.evaluate_batch(new_blocks, x)

    # 乘以稳健参数惩罚（高斯核）
    final_scores = []
    eps = 1e-8
    for block, swap_raw in zip(new_blocks, swap_scores):
        spec = {
            "in_channels": block.in_channels,
            "out_channels": block.out_channels,
            "k": block.k,
            "exp": block.exp,
            "se": block.se
        }
        params_m = calculate_block_params(spec) / 1e6
        penalty = np.exp(- ((params_m - mu) ** 2) / (2 * (sigma ** 2 + eps)))
        final_scores.append(float(swap_raw * penalty))
    return final_scores

# -----------------------------
# 实验主流程
# -----------------------------
def run_experiment(args):
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    batches = prepare_batches(args.data_root, args.batches, args.batch_size, device)

    # 用真实的一个 batch 作为 sample_input 初始化网络
    net = StackedNet(num_classes=args.num_classes, sample_input=batches[0])
    history = []

    for step in range(args.max_steps):
        print(f"\n步骤 {step + 1}/{args.max_steps} | 当前通道 = {net.current_channels}")

        # 生成候选 & 稳健参数量统计
        candidate_specs = generate_candidate_specs(args.n_candidates, net.current_channels)
        mu, sigma = robust_param_stats(net.current_channels, n_samples=max(120, args.n_candidates))
        print(f"当前步骤参数量统计(稳健): median={mu:.3f}M, sigma≈{sigma:.3f}M")

        # 实例化候选
        candidate_blocks = [instantiate_block(spec) for spec in candidate_specs]

        # 预先计算基础网络输出
        base_output = get_base_output(net, batches, device)

        # 单进程小批次评估
        chunk = max(16, len(candidate_blocks) // 8)  # 可调：更小=更省显存；更大=更快
        block_batches = [candidate_blocks[i:i + chunk] for i in range(0, len(candidate_blocks), chunk)]

        all_scores = []
        for blocks in tqdm(block_batches, desc="评估候选块(单进程小批次)"):
            scores = evaluate_blocks_swap_batch(net, blocks, batches, device, mu, sigma, base_output)
            all_scores.extend(scores)

        # 选择最优（主排序：score；其次：SWAP密度；再次：更少参数）
        candidates_info = []
        for spec, score in zip(candidate_specs, all_scores):
            # 极小抖动避免长时间平分（可注释）
            score += random.uniform(-1e-7, 1e-7)
            params_now = calculate_block_params(spec)
            # 为了计算密度，需要单独再算一次该 spec 的 raw SWAP（用评分/惩罚反推不可靠，这里直接近似：密度≈score / (penalty*params) 会受penalty影响）
            # 简化：直接用 score / (params_now+1) 作为“效率代理”，仍不引入新指标。
            density = score / (params_now + 1.0)  # params_now 是整数级别
            candidates_info.append((spec, score, density, params_now))

        candidates_info.sort(key=lambda x: (x[1], x[2], -x[3]))  # 分数→密度→更少参数
        best_spec, best_score, _, best_params = candidates_info[-1]

        # 添加最佳 block
        best_block = instantiate_block(best_spec)
        net.add_block(best_block)

        # 记录
        step_info = {
            "step": step + 1,
            "score": float(best_score),
            "chosen_spec": best_spec,
            "params": int(best_params),
            "current_channels_after": net.current_channels,
        }
        history.append(step_info)

        print(f"步骤 {step + 1} | 最佳SWAP: {best_score:.6f} | 规格: {best_spec} | 参数: {best_params}")

        # 保存checkpoint（精简）
        checkpoint = {
            "step": step + 1,
            "state_dict": net.state_dict(),
            "history": history,
            "candidate_specs": candidate_specs,
            "mu": mu, "sigma": sigma,
        }
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, f"{args.output_dir}/checkpoint_step_{step + 1}.pt")

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 保存最终结果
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
def main():
    parser = argparse.ArgumentParser("基于Block SWAP的逐步网络构建实验（升级：提速/提准/变小）")
    parser.add_argument("--n_candidates", type=int, default=200, help="每一步的候选块数量")
    parser.add_argument("--max_steps", type=int, default=5, help="最大堆叠步数")
    parser.add_argument("--batches", type=int, default=1, help="用于SWAP计算的批次数")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./results_upgraded")
    parser.add_argument("--cuda", action="store_true", help="使用CUDA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_classes", type=int, default=10, help="分类类别数")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    tic = time.time()
    run_experiment(args)
    print(f"总用时: {time.time() - tic:.1f} 秒")

if __name__ == "__main__":
    main()
