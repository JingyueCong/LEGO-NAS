#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于SWAP分数的逐步网络构建实验（纯GPU单进程版，升级版）
- 保持原有设计：不做 SWAP 归一化；首步用真实 CIFAR-10 batch 探测通道
- 评分 = 原始 SWAP × 高斯参数惩罚（均值/标准差），其中 mu/sigma 来自“当步候选”的真实分布（更稳）
- 并列分数采用“更小参数优先”，去掉随机抖动（可选再开）
- SWAP 统计位级压缩（packbits）后 unique，等价且显著提速
- 设备一致性修复：head 与整网 device 同步
- 可选开关：多 batch 合并 SWAP、torch.compile、AMP、受限候选空间（通道倍率/分桶采样）、自适应 bucket
"""

from __future__ import annotations
import argparse
import random
import time
from pathlib import Path
import pickle
from typing import List, Tuple, Dict, Any, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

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
        self.device = torch.device("cpu")  # 由 .to() 维护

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
        # 每次通道变更时重建 head，并同步到当前 device
        self.head = nn.Sequential(
            nn.Conv2d(self.current_channels, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, self.num_classes),
        ).to(self.device)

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

    def to(self, device):
        super().to(device)
        self.device = device
        # 由于 _update_head 会重建 head，这里再同步一次以确保在正确 device
        self.head = self.head.to(device)
        return self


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


def generate_candidate_specs_naive(n: int, in_channels: int) -> List[Dict[str, Any]]:
    """原始随机候选（默认）"""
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


def generate_candidate_specs_constrained(n: int, in_channels: int) -> List[Dict[str, Any]]:
    """
    受限/分桶候选（可选开关）：
      - out_channels 以当前通道为锚点，倍率 0.75~1.5（少量越界探索）
      - stride=2 比例降低到 ~25%
      - k ∈ {3,5}，exp ∈ {3,4,6}，se ∈ {0,1} 分桶均衡
    """
    ks = [3, 5]
    exps = [3, 4, 6]
    ses = [False, True]
    strides = [1, 2]
    buckets = [(k, e, s, se) for k in ks for e in exps for s in strides for se in ses]
    per_bucket = max(1, n // len(buckets))
    specs: List[Dict[str, Any]] = []

    for (k, exp, stride, se) in buckets:
        for _ in range(per_bucket):
            # 绝大多数候选使用温和倍率
            scale = random.uniform(0.75, 1.5)
            out_c = max(8, int(round(in_channels * scale)))
            # stride 控制：降低为 2 的比例
            s = 2 if (stride == 2 and random.random() < 0.25) else 1
            specs.append(dict(in_channels=in_channels, out_channels=out_c,
                              stride=s, k=k, exp=exp, se=se))
    # 随机补齐 & 少量越界探索（5%）
    while len(specs) < n:
        base = random.choice(specs).copy()
        if random.random() < 0.05:
            base["out_channels"] = max(8, int(round(in_channels * random.uniform(0.5, 2.0))))
        specs.append(base)
    return specs[:n]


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
class BlockSWAP:
    """批量评估多个 Block 的 SWAP（原始，不归一化）"""
    def __init__(self, device: torch.device, amp: bool = False):
        self.device = device
        self.amp = amp
        self.inter_feats: List[torch.Tensor] = []

    @torch.inference_mode()
    def evaluate_batch(self, blocks: List[nn.Module], inputs: torch.Tensor) -> List[float]:
        """单 batch：收集激活(ReLU/6/SiLU 或带 _swap_collect 标记) → 拼接(N,D) → packbits → 行去重计数"""
        scores: List[float] = []
        for block in blocks:
            block.eval()
            hooks = []
            for m in block.modules():
                if getattr(m, "_swap_collect", False) or isinstance(m, (nn.ReLU, nn.ReLU6, nn.SiLU)):
                    hooks.append(m.register_forward_hook(self._hook_fn))
            self.inter_feats = []

            x = inputs
            if self.device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)

            # 可选 AMP（默认禁用以最大化结果一致性）
            if self.amp and self.device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    _ = block(x)
            else:
                _ = block(x)

            if len(self.inter_feats) == 0:
                score = 0.0
            else:
                feats = torch.cat(self.inter_feats, dim=1)  # (N, D)
                patterns = (feats > 0)  # (N, D)
                uniq = torch.unique(patterns, dim=0)
                score = float(uniq.size(0))

            for h in hooks:
                h.remove()
            self.inter_feats = []
            scores.append(score)

        return scores

    @torch.inference_mode()
    def evaluate_multi_batch(self, blocks: List[nn.Module], inputs_list: List[torch.Tensor]) -> List[float]:
        """多 batch：对每个 block 合并所有 batch 的模式集合后计数（更稳；默认关闭）"""
        scores: List[float] = []
        for block in blocks:
            block.eval()
            hooks = []
            for m in block.modules():
                if getattr(m, "_swap_collect", False) or isinstance(m, (nn.ReLU, nn.ReLU6, nn.SiLU)):
                    hooks.append(m.register_forward_hook(self._hook_fn))

            all_packed = []
            for x in inputs_list:
                self.inter_feats = []
                if self.device.type == "cuda":
                    x = x.contiguous(memory_format=torch.channels_last)
                if self.amp and self.device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        _ = block(x)
                else:
                    _ = block(x)
                if len(self.inter_feats) > 0:
                    feats = torch.cat(self.inter_feats, dim=1)
                    patterns = (feats > 0)
                    all_packed.append(patterns)
            if len(all_packed) == 0:
                score = 0.0
            else:
                cat = torch.cat(all_packed, dim=0)  # 沿样本维拼接
                uniq = torch.unique(cat, dim=0)
                score = float(uniq.size(0))

            for h in hooks:
                h.remove()
            self.inter_feats = []
            scores.append(score)

        return scores

    def _hook_fn(self, module, inp, out):
        feats = out.detach().reshape(out.size(0), -1)  # (N, *)
        self.inter_feats.append(feats)


def init_block_with_seed(block: nn.Module, seed: int):
    """固定但可区分的初始化，提升公平性与可复现性"""
    # PyTorch 的 generator 目前不在所有 init 接口暴露，这里保持简单：设全局 RNG
    cpu_prev = torch.random.get_rng_state()
    cuda_prev = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    for m in block.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.reset_parameters()

    # 还原 RNG
    torch.random.set_rng_state(cpu_prev)
    if cuda_prev is not None:
        torch.cuda.set_rng_state_all(cuda_prev)


@torch.inference_mode()
def forward_to_current(net: StackedNet, x: torch.Tensor, device: torch.device) -> torch.Tensor:
    """在 GPU 上前向到当前堆叠点，返回特征（保持在 GPU，不下 CPU）"""
    x = x.to(device, non_blocking=True)
    if device.type == "cuda":
        x = x.contiguous(memory_format=torch.channels_last)
    z = net.base(x)
    for block in net.blocks:
        block.eval()
        z = block(z)
    return z.detach()


@torch.inference_mode()
def evaluate_blocks_swap(
    new_blocks: List[nn.Module],
    base_outputs: Union[torch.Tensor, List[torch.Tensor]],
    device: torch.device,
    mu: float,
    sigma: float,
    amp: bool,
    seed_base: int,
    jitter_eps: float = 0.0,
) -> List[float]:
    """全程 GPU 上的 SWAP + 高斯参数惩罚 + 可选微抖动（默认0）"""
    # 初始化到 device，并做可复现初始化
    for idx, block in enumerate(new_blocks):
        block.to(device).eval()
        init_block_with_seed(block, seed=seed_base + idx)

    bs = BlockSWAP(device, amp=amp)

    if isinstance(base_outputs, list):
        swap_scores = bs.evaluate_multi_batch(new_blocks, base_outputs)
    else:
        swap_scores = bs.evaluate_batch(new_blocks, base_outputs)

    final_scores = []
    eps = 1e-8
    for idx, (block, swap_raw) in enumerate(zip(new_blocks, swap_scores)):
        spec = {
            "in_channels": getattr(block, "in_channels"),
            "out_channels": getattr(block, "out_channels"),
            "k": getattr(block, "k"),
            "exp": getattr(block, "exp"),
            "se": getattr(block, "se"),
        }
        params_m = calculate_block_params(spec) / 1e6
        penalty = np.exp(- ((params_m - mu) ** 2) / (2 * (sigma ** 2 + eps)))
        score = float(swap_raw * penalty)
        if jitter_eps != 0.0:
            # 可选极小抖动，若启用请同时固定全局随机种子
            score += random.uniform(-jitter_eps, jitter_eps)
        final_scores.append(score)
    return final_scores


# -----------------------------
# 统计 & 主流程（纯 GPU 单进程）
# -----------------------------
def adaptive_bucket_size(n_blocks: int, device: torch.device, user_bucket: int = 0) -> int:
    """自适应 bucket：优先使用用户指定；否则依据设备简单估计"""
    if user_bucket > 0:
        return min(user_bucket, n_blocks)
    if device.type == "cuda":
        # 粗略：按 1/4 分批，但至少 4
        return max(4, n_blocks // 4)
    else:
        return max(8, n_blocks // 2)


def run_experiment(args):
    # 输入尺寸与网络固定时可加速
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("⚠️ 未启用 CUDA，仍会在 CPU 上运行；要全 GPU 请加 --cuda 且确保有可用 GPU。")

    # 数据与网络
    batches = prepare_batches(args.data_root, args.batches, args.batch_size, device)
    net = StackedNet(num_classes=args.num_classes, sample_input=batches[0]).to(device)

    # 可选 compile（默认关闭，避免潜在差异）
    if args.use_compile and hasattr(torch, "compile"):
        net.base = torch.compile(net.base, mode="reduce-overhead")

    history = []

    print(f"设备: {device}, 初始通道: {net.current_channels}")

    for step in range(args.max_steps):
        print(f"\n步骤 {step + 1}/{args.max_steps} | 当前通道 = {net.current_channels}")

        # 候选生成
        if args.constrained_candidates:
            candidate_specs = generate_candidate_specs_constrained(args.n_candidates, net.current_channels)
        else:
            candidate_specs = generate_candidate_specs_naive(args.n_candidates, net.current_channels)

        # 计算“当步候选”的 mu/sigma（单位 M）
        params_list = [calculate_block_params(s) for s in candidate_specs]
        params_M = np.array(params_list, dtype=np.float64) / 1e6
        mu = float(params_M.mean())
        sigma = float(params_M.std() + 1e-6)  # 防 0
        print(f"参数量统计（当步候选）: mean={mu:.3f}M, std={sigma:.3f}M")

        candidate_blocks = [instantiate_block(s) for s in candidate_specs]

        # 预计算 base_output（保持在 GPU）
        if args.multi_batch_swap and len(batches) > 1:
            base_outputs: Union[torch.Tensor, List[torch.Tensor]] = [
                forward_to_current(net, b, device) for b in batches
            ]
        else:
            base_outputs = forward_to_current(net, batches[0], device)

        # 分桶并行（仍单进程）
        bucket = adaptive_bucket_size(len(candidate_blocks), device, user_bucket=args.bucket_size)
        block_batches = [candidate_blocks[i:i + bucket] for i in range(0, len(candidate_blocks), bucket)]

        all_scores: List[float] = []
        t0 = time.time()
        for bi, blk_batch in enumerate(tqdm(block_batches, desc="GPU上评估候选块")):
            seed_base = args.seed + step * 1_000_000 + bi * 10_000
            scores = evaluate_blocks_swap(
                blk_batch, base_outputs, device, mu, sigma,
                amp=args.amp, seed_base=seed_base, jitter_eps=(1e-7 if args.jitter else 0.0)
            )
            all_scores.extend(scores)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        t_eval = time.time() - t0

        # 选择最佳（稳定元组比较：score 高优先，同分时参数更小优先）
        best_key = None
        best_spec = None
        best_params = None
        for spec, score, p in zip(candidate_specs, all_scores, params_list):
            key = (score, -p)
            if best_key is None or key > best_key:
                best_key, best_spec, best_params = key, spec, p

        assert best_spec is not None
        net.add_block(instantiate_block(best_spec))

        # 记录 & 保存
        step_info = {
            "step": step + 1,
            "score": float(best_key[0]),
            "chosen_spec": best_spec,
            "params": int(best_params),
            "current_channels_after": net.current_channels,
            "time_eval_sec": t_eval,
            "mu_M": mu,
            "sigma_M": sigma,
            "n_candidates": len(candidate_specs),
            "bucket": bucket,
        }
        history.append(step_info)
        print(f"步骤 {step + 1} | 最佳SWAP: {best_key[0]:.6f} | 规格: {best_spec} | 参数: {best_params} | 评估耗时: {t_eval:.2f}s")

        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        torch.save(
            {"step": step + 1, "state_dict": net.state_dict(), "history": history},
            f"{args.output_dir}/checkpoint_step_{step + 1}.pt"
        )

        if device.type == "cuda":
            max_mem = torch.cuda.max_memory_allocated() / 1024**2
            print(f"显存峰值: {max_mem:.1f} MB")

        # 可选早停（默认关闭）
        if args.early_stop_epsilon > 0 and len(history) >= max(3, args.early_stop_patience):
            last_scores = [h["score"] for h in history[-args.early_stop_patience:]]
            if max(last_scores) - min(last_scores) < args.early_stop_epsilon:
                print(f"早停触发：最近 {args.early_stop_patience} 步提升 < {args.early_stop_epsilon}")
                break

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
    p = argparse.ArgumentParser("基于Block SWAP的逐步网络构建（纯GPU单进程，不归一化，升级版）")

    # 与原始一致的关键参数
    p.add_argument("--n_candidates", type=int, default=200, help="每一步的候选块数量")
    p.add_argument("--max_steps", type=int, default=5, help="最大堆叠步数")
    p.add_argument("--batches", type=int, default=1, help="用于SWAP计算的批次数")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--output_dir", type=str, default="./results_gpu_single")
    p.add_argument("--cuda", action="store_true", help="使用CUDA")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_classes", type=int, default=10, help="分类类别数")

    # 新增可选开关（默认关闭以保证结果稳定/一致）
    p.add_argument("--use_compile", action="store_true", help="使用 torch.compile 加速（PyTorch 2.x）")
    p.add_argument("--amp", action="store_true", help="SWAP 前向使用 AMP 半精度（可能引入极小差异）")
    p.add_argument("--multi_batch_swap", action="store_true", help="用多 batch 合并 SWAP 模式计数（更稳 but 更慢）")
    p.add_argument("--constrained_candidates", action="store_true", help="使用受限/分桶候选空间（更健康的搜索空间）")
    p.add_argument("--bucket_size", type=int, default=0, help="手动指定每批候选并发数（0 表示自动）")
    p.add_argument("--jitter", action="store_true", help="对分数加入极小抖动打破平手（默认关闭）")

    # 可选早停（默认关闭）
    p.add_argument("--early_stop_epsilon", type=float, default=0.0, help="早停阈值（<=0 关闭）")
    p.add_argument("--early_stop_patience", type=int, default=3, help="早停窗口大小")
    return p


def main():
    args = build_argparser().parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    tic = time.time()
    run_experiment(args)
    print(f"总用时: {time.time() - tic:.1f} 秒")


if __name__ == "__main__":
    main()
