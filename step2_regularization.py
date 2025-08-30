#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于SWAP分数的逐步网络构建实验（修复版，不做SWAP归一化；首步用真实CIFAR-10 batch探测通道）。

改动要点：
1) StackedNet __init__ 接受 sample_input（一个 batch 的 CIFAR-10 图像），用它而非 dummy 推理 BaseSwap1 以确定初始通道；
2) 修复 SWAP 采集：Hook 覆盖 ReLU/ReLU6/SiLU，按样本维度去重；
3) 评分 = 原始 SWAP × 高斯参数惩罚（均值/标准差）；
4) 并列分数采用“更小参数优先”，并加极小抖动避免长时间平分。
"""

from __future__ import annotations
import argparse
import random
import time
from pathlib import Path
import pickle
from typing import List, Tuple, Dict, Any, Optional
import multiprocessing as mp
from functools import partial
import torch.multiprocessing
torch.multiprocessing.set_start_method('spawn', force=True)  # 使用spawn方法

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

        # 用真实 batch（若提供）探测 BaseSwap1 的输出通道
        with torch.no_grad():
            if sample_input is not None:
                # 将 sample 放到 base 的当前设备
                base_dev = next(self.base.parameters()).device
                x_probe = sample_input[:1].to(base_dev, non_blocking=True)
                out = self.base(x_probe)
            else:
                # 退化为 dummy（仅当你确实没有 batch 时）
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
                f"待添加块的 in_channels={block.in_channels} 与当前网络通道 "
                f"{self.current_channels} 不匹配。请按当前通道重新生成候选块。"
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
        expanded_c * k * k +             # depthwise（近似足够用于排序）
        expanded_c * out_c               # 1x1 project
    )

    if spec.get("se", False):
        # 典型 SE：C -> C//4 -> C
        r = max(1, expanded_c // 4)
        params += expanded_c * r + r * expanded_c

    return int(params)


def generate_candidate_specs(
    n: int,
    in_channels: int,
) -> List[Dict[str, Any]]:
    """生成 MobileNetV2 风格的候选块规格列表"""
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
        t, c, s = random.choice(mobilenet_configs)

        # 随机扰动
        t = max(1, int(round(t * random.choice([1.0, 1.5, 0.75]))))  # 如 6->9/6/4
        c = max(16, int(round(c * random.uniform(0.75, 1.25))))
        k = random.choice([3, 5])
        se = (random.random() < 0.3)

        spec = dict(
            in_channels=in_channels,
            out_channels=c,
            stride=s,
            k=k,
            exp=t,
            se=se,
        )
        specs.append(spec)
    return specs


def instantiate_block(spec: Dict[str, Any]) -> StepBlock:
    """由规格实例化 StepBlock 模块"""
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
class SampleWiseActivationPatterns:
    """按样本激活模式计数：对 (N, D) 在 dim=0 去重，优化版本"""
    def __init__(self, device):
        self.device = device
        self.activations = None
        self.pattern_cache = {}  # 缓存已计算的模式

    @torch.no_grad()
    def collect_activations(self, feats: torch.Tensor):
        # feats: (N, D)；二值化并转为紧凑表示
        self.activations = (feats > 0).to(torch.int8).to(self.device)
        
        # 对每个样本计算哈希值作为缓存键
        N = self.activations.size(0)
        self.pattern_hashes = []
        for i in range(N):
            pattern = self.activations[i]
            pattern_hash = hash(pattern.cpu().numpy().tobytes())
            self.pattern_hashes.append(pattern_hash)

    @torch.no_grad()
    def calc_swap(self) -> int:
        if self.activations is None:
            return 0
            
        # 使用集合快速去重
        unique_hashes = set(self.pattern_hashes)
        return len(unique_hashes)


class BlockSWAP:
    """支持批量评估多个Block的SWAP（原始，不归一化）"""
    def __init__(self, device):
        self.device = device
        self.inter_feats: List[torch.Tensor] = []
        self.swap_evaluator = SampleWiseActivationPatterns(device)

    def evaluate_batch(self, blocks: List[nn.Module], inputs: torch.Tensor) -> List[float]:
        """批量评估多个block的SWAP分数"""
        scores = []
        for block in blocks:
            hooks = []
            for module in block.modules():
                if isinstance(module, (nn.ReLU, nn.ReLU6, nn.SiLU)):
                    hooks.append(module.register_forward_hook(self._hook_fn))

            self.inter_feats = []
            with torch.no_grad():
                _ = block(inputs)

            if len(self.inter_feats) == 0:
                self._clear_hooks(hooks)
                scores.append(0.0)
                continue

            block_feats = torch.cat(self.inter_feats, dim=1)  # (N, D)
            self.swap_evaluator.collect_activations(block_feats)
            swap_score = float(self.swap_evaluator.calc_swap())
            scores.append(swap_score)

            self._clear_hooks(hooks)
            self.inter_feats = []

        return scores

    def evaluate(self, block: nn.Module, inputs: torch.Tensor) -> float:
        """兼容旧接口：评估单个block"""
        return self.evaluate_batch([block], inputs)[0]

    def _hook_fn(self, module, inp, out):
        feats = out.detach().reshape(out.size(0), -1)  # (N, *)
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

@torch.no_grad()
def evaluate_blocks_swap_batch(net, new_blocks: List[nn.Module], batches, device, mu: float, sigma: float, base_output: Optional[torch.Tensor] = None) -> List[float]:
    """批量评估多个block的得分"""
    net = net.to(device)
    for block in new_blocks:
        block.to(device)

    # 使用缓存的基础网络输出或重新计算
    if base_output is None:
        x = get_base_output(net, batches, device)
    else:
        x = base_output

    # 批量初始化
    for block in new_blocks:
        for m in block.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.reset_parameters()

    # 批量计算SWAP
    bs = BlockSWAP(device)
    swap_scores = bs.evaluate_batch(new_blocks, x)

    # 批量计算参数惩罚
    final_scores = []
    for block, swap_raw in zip(new_blocks, swap_scores):
        spec = {
            "in_channels": block.in_channels,
            "out_channels": block.out_channels,
            "k": block.k,
            "exp": block.exp,
            "se": block.se
        }
        params_m = calculate_block_params(spec) / 1e6
        
        # 正常的高斯惩罚（防止 sigma=0）
        eps = 1e-8
        penalty = np.exp(- ((params_m - mu) ** 2) / (2 * (sigma ** 2 + eps)))
        
        final_scores.append(float(swap_raw * penalty))
    
    return final_scores

@torch.no_grad()
def evaluate_block_swap(net, new_block, batches, device, mu: float, sigma: float) -> float:
    """兼容旧接口：评估单个block"""
    return evaluate_blocks_swap_batch(net, [new_block], batches, device, mu, sigma)[0]


# -----------------------------
# 实验主流程
# -----------------------------
def calculate_param_stats(in_channels: int, n_samples: int = 100) -> Tuple[float, float]:
    """基于当前 in_channels 采样若干候选，计算参数量均值/标准差（单位：M）"""
    param_list = []
    specs = generate_candidate_specs(n_samples, in_channels)
    for spec in specs:
        params = calculate_block_params(spec)
        param_list.append(params / 1e6)

    arr = np.array(param_list, dtype=np.float64)
    mu = float(np.mean(arr))
    sigma = float(np.std(arr) + 1e-6)  # 防 0
    return mu, sigma


def evaluate_worker(args):
    """并行工作进程的评估函数"""
    try:
        net, blocks, batches, device_name, mu, sigma, base_output = args
        
        # 创建新的CUDA设备
        if device_name == 'cuda':
            device = torch.device('cuda:0')  # 使用第一个GPU
        else:
            device = torch.device('cpu')
            
        # 将数据移动到指定设备（GPU/CPU）
        net = net.to(device)
        base_output = base_output.to(device)
        blocks = [b.to(device) for b in blocks]
        batches = [b.to(device) for b in batches]
        
        # 在指定设备上评估
        with torch.cuda.amp.autocast(enabled=device.type=='cuda'):  # 使用混合精度加速
            scores = evaluate_blocks_swap_batch(net, blocks, batches, device, mu, sigma, base_output)
        
        # 清理内存
        del net, base_output, blocks, batches
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        
        return scores
    except Exception as e:
        print(f"Worker进程发生错误: {str(e)}")
        return [0.0] * len(blocks)  # 返回默认分数

def run_experiment(args):
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    batches = prepare_batches(args.data_root, args.batches, args.batch_size, device)

    # 用真实的一个 batch 作为 sample_input 初始化网络
    net = StackedNet(num_classes=args.num_classes, sample_input=batches[0])
    history = []

    # 确定CPU核心数（留一个核心给系统）
    n_workers = max(1, mp.cpu_count() - 1)
    print(f"使用 {n_workers} 个CPU核心进行并行计算")

    for step in range(args.max_steps):
        print(f"\n步骤 {step + 1}/{args.max_steps} | 当前通道 = {net.current_channels}")

        # 生成候选 & 参数量统计
        candidate_specs = generate_candidate_specs(args.n_candidates, net.current_channels)
        mu, sigma = calculate_param_stats(net.current_channels, n_samples=100)
        print(f"当前步骤参数量统计: mean={mu:.3f}M, std={sigma:.3f}M")

        best_score = float("-inf")
        best_spec = None
        best_params = None

        # 批量实例化所有候选块
        candidate_blocks = []
        for spec in candidate_specs:
            candidate_blocks.append(instantiate_block(spec))

        # 预先计算基础网络输出
        base_output = get_base_output(net, batches, device)
        
        # 使用较少的worker以避免GPU内存压力
        n_workers = 4 if device.type == 'cuda' else min(8, mp.cpu_count() - 1)
        print(f"使用 {n_workers} 个进程进行并行计算")
        
        # 根据GPU内存大小调整批次大小
        if device.type == 'cuda':
            # 在GPU上使用较小的批次以避免内存溢出
            batch_size = max(5, len(candidate_blocks) // n_workers)
        else:
            # CPU上可以用更大的批次
            batch_size = max(10, len(candidate_blocks) // n_workers)
            
        block_batches = [candidate_blocks[i:i + batch_size] for i in range(0, len(candidate_blocks), batch_size)]
        
        # 并行评估所有候选
        all_scores = []
        try:
            with mp.Pool(n_workers) as pool:
                # 传递设备名称而不是设备对象
                device_name = 'cuda' if device.type == 'cuda' else 'cpu'
                worker_args = [(net, blocks, batches, device_name, mu, sigma, base_output) 
                             for blocks in block_batches]
                for batch_scores in tqdm(pool.imap(evaluate_worker, worker_args), 
                                       total=len(block_batches), desc="并行评估候选块"):
                    all_scores.extend(batch_scores)
                    # 确保及时清理GPU内存
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                        
        except Exception as e:
            print(f"并行评估过程发生错误: {str(e)}")
            # 如果并行处理失败，回退到串行处理
            print("回退到串行处理...")
            all_scores = []
            device_name = 'cuda' if device.type == 'cuda' else 'cpu'
            for blocks in tqdm(block_batches, desc="串行评估候选块"):
                scores = evaluate_worker((net, blocks, batches, device_name, mu, sigma, base_output))
                all_scores.extend(scores)
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                    
        # 清理内存
        torch.cuda.empty_cache()

        # 评估结果处理
        for spec, score in zip(candidate_specs, all_scores):
            # 极小抖动，避免长时间平分（可注释）
            score += random.uniform(-1e-7, 1e-7)

            # 次级规则：分数相等时，参数更少者优先
            params_now = calculate_block_params(spec)
            if abs(score - best_score) < 1e-9:
                if best_spec is None or params_now < best_params:
                    best_score, best_spec, best_params = score, spec, params_now
            elif score > best_score:
                best_score, best_spec, best_params = score, spec, params_now

        # 添加最佳 block
        assert best_spec is not None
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

        # 保存checkpoint
        checkpoint = {
            "step": step + 1,
            "state_dict": net.state_dict(),
            "history": history,
        }
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, f"{args.output_dir}/checkpoint_step_{step + 1}.pt")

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
    parser = argparse.ArgumentParser("基于Block SWAP的逐步网络构建实验（不做SWAP归一化，首步用真实batch）")
    parser.add_argument("--n_candidates", type=int, default=200, help="每一步的候选块数量")
    parser.add_argument("--max_steps", type=int, default=5, help="最大堆叠步数")
    parser.add_argument("--batches", type=int, default=1, help="用于SWAP计算的批次数")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./results_2")
    parser.add_argument("--cuda", action="store_true", help="使用CUDA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_classes", type=int, default=10, help="分类类别数")
    args = parser.parse_args()

    # 创建输出目录
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # 设置随机种子
    set_seed(args.seed)

    # 运行实验
    tic = time.time()
    run_experiment(args)
    print(f"总用时: {time.time() - tic:.1f} 秒")


if __name__ == "__main__":
    main()
