"""
Timestep Sampler for Diffusion Models

提供多种扩散模型时间步采样策略，包括均匀采样、对数正态采样、
区间限制采样、加权采样等。

Usage:
    from ddsa_shared.timestepsampler import UniformSampler, LogNormalSampler, RangeSampler
    
    # 均匀采样
    sampler = UniformSampler()
    t = sampler.sample(batch_size=32, device='cuda')
    
    # 只对特定区间采样 (如只训练早期时间步 t in [0.0, 0.2])
    sampler = RangeSampler(t_min=0.0, t_max=0.2)
    t = sampler.sample(batch_size=32, device='cuda')
    
    # 加权采样 (某些时间步采样概率更高)
    weights = {0.0: 0.5, 0.5: 0.3, 1.0: 0.2}  # 越早概率越高
    sampler = WeightedSampler(weights)
    t = sampler.sample(batch_size=32, device='cuda')
"""

import torch
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Tuple, Optional, Union
import matplotlib.pyplot as plt


class BaseTimestepSampler(ABC):
    """
    时间步采样器的抽象基类。
    
    所有具体采样器都应继承此类并实现 `sample` 方法。
    """
    
    def __init__(self, clamp_range: Tuple[float, float] = (0.0001, 0.9999)):
        """
        Args:
            clamp_range: 采样后裁剪的范围，避免边界值
        """
        self.t_min, self.t_max = clamp_range
    
    @property
    def max_t(self) -> float:
        """返回该采样器支持的最大时间步（用于生成验证时的起始时间步）。"""
        return self.t_max
    
    @abstractmethod
    def sample(self, batch_size: int, device: Union[str, torch.device]) -> torch.Tensor:
        """
        采样时间步。
        
        Args:
            batch_size: 批次大小
            device: 目标设备
            
        Returns:
            时间步张量，形状为 (batch_size,)，值域在 [t_min, t_max] 之间
        """
        pass
    
    def _clamp(self, t: torch.Tensor) -> torch.Tensor:
        """裁剪时间步到有效范围"""
        return t.clamp(self.t_min, self.t_max)
    
    def plot_pdf(self, n_samples: int = 100000, n_bins: int = 100, 
                 figsize: Tuple[int, int] = (10, 6),
                 title: Optional[str] = None,
                 save_path: Optional[str] = None,
                 **plot_kwargs) -> plt.Figure:
        """
        绘制采样时间步的概率密度函数 (PDF) 图。
        
        通过大量采样并绘制直方图来估计 PDF。
        
        Args:
            n_samples: 采样数量，用于估计 PDF
            n_bins: 直方图的 bin 数量
            figsize: 图像大小
            title: 图表标题，默认为类名
            save_path: 保存路径，为 None 则不保存
            **plot_kwargs: 额外的绘图参数，如 color, alpha 等
            
        Returns:
            matplotlib Figure 对象
            
        Example:
            >>> sampler = BetaSampler(alpha=0.5, beta=1.0)
            >>> fig = sampler.plot_pdf(n_samples=50000, save_path='pdf.png')
            >>> plt.show()
        """
        # 采样大量数据
        t_samples = self.sample(n_samples, 'cpu').numpy()
        
        # 创建图形
        fig, ax = plt.subplots(figsize=figsize)
        
        # 绘制直方图（归一化作为 PDF）
        color = plot_kwargs.pop('color', 'steelblue')
        alpha = plot_kwargs.pop('alpha', 0.7)
        edgecolor = plot_kwargs.pop('edgecolor', 'white')
        linewidth = plot_kwargs.pop('linewidth', 0.5)
        
        ax.hist(t_samples, bins=n_bins, density=True, 
                color=color, alpha=alpha, edgecolor=edgecolor, linewidth=linewidth,
                label='Estimated PDF', **plot_kwargs)
        
        # 设置标签和标题
        ax.set_xlabel('Timestep t', fontsize=12)
        ax.set_ylabel('Probability Density', fontsize=12)
        ax.set_title(title or f'{self.__class__.__name__} PDF', fontsize=14)
        
        # 添加网格
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # 添加统计信息
        mean_val = np.mean(t_samples)
        std_val = np.std(t_samples)
        median_val = np.median(t_samples)
        
        stats_text = f'Mean: {mean_val:.4f}\nStd: {std_val:.4f}\nMedian: {median_val:.4f}'
        ax.text(0.98, 0.98, stats_text, transform=ax.transAxes,
                fontsize=10, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # 设置 x 轴范围
        ax.set_xlim(0, 1)
        
        # 添加图例
        ax.legend(loc='upper left')
        
        plt.tight_layout()
        
        # 保存
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"PDF plot saved to: {save_path}")
        
        return fig
    
    def compare_pdfs(self, other_samplers: list, labels: Optional[list] = None,
                     n_samples: int = 100000, n_bins: int = 100,
                     figsize: Tuple[int, int] = (12, 6),
                     title: str = 'Timestep Sampler PDF Comparison',
                     save_path: Optional[str] = None) -> plt.Figure:
        """
        比较多个采样器的 PDF。
        
        Args:
            other_samplers: 其他采样器实例列表
            labels: 每个采样器的标签，为 None 则使用类名
            n_samples: 每个采样器的采样数量
            n_bins: 直方图的 bin 数量
            figsize: 图像大小
            title: 图表标题
            save_path: 保存路径
            
        Returns:
            matplotlib Figure 对象
            
        Example:
            >>> sampler1 = UniformSampler()
            >>> sampler2 = BetaSampler(alpha=0.5, beta=1.0)
            >>> fig = sampler1.compare_pdfs([sampler2], labels=['Uniform', 'Beta(0.5, 1.0)'])
            >>> plt.show()
        """
        all_samplers = [self] + list(other_samplers)
        if labels is None:
            labels = [s.__class__.__name__ for s in all_samplers]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(all_samplers)))
        
        for sampler, label, color in zip(all_samplers, labels, colors):
            t_samples = sampler.sample(n_samples, 'cpu').numpy()
            ax.hist(t_samples, bins=n_bins, density=True, alpha=0.5, 
                    color=color, edgecolor='white', linewidth=0.3,
                    label=label)
        
        ax.set_xlabel('Timestep t', fontsize=12)
        ax.set_ylabel('Probability Density', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(0, 1)
        ax.legend(loc='best')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Comparison plot saved to: {save_path}")
        
        return fig


class UniformSampler(BaseTimestepSampler):
    """
    均匀采样器 - 在 [0, 1] 区间均匀采样（默认行为）
    
    等价于原始的 torch.rand()
    """
    
    def __init__(self, clamp_range: Tuple[float, float] = (0.0001, 0.9999)):
        super().__init__(clamp_range)
    
    def sample(self, batch_size: int, device: Union[str, torch.device]) -> torch.Tensor:
        t = torch.rand(batch_size, device=device)
        return self._clamp(t)


class LogNormalSampler(BaseTimestepSampler):
    """
    对数正态采样器 - 偏向采样较小的时间步（早期噪声）
    
    通过 logistic 变换将对数正态分布映射到 [0, 1] 区间
    """
    
    def __init__(self, 
                 mean: float = 0.0, 
                 std: float = 1.0,
                 clamp_range: Tuple[float, float] = (0.0001, 0.9999)):
        """
        Args:
            mean: 对数正态分布的均值
            std: 对数正态分布的标准差
            clamp_range: 裁剪范围
        """
        super().__init__(clamp_range)
        self.mean = mean
        self.std = std
    
    def sample(self, batch_size: int, device: Union[str, torch.device]) -> torch.Tensor:
        u = torch.normal(mean=self.mean, std=self.std, size=(batch_size,), device=device)
        t = torch.sigmoid(u)  # logistic 函数
        return self._clamp(t)


class RangeSampler(BaseTimestepSampler):
    """
    区间限制采样器 - 只在指定区间内采样
    
    用于只训练特定时间段，如只训练早期去噪阶段
    """
    
    def __init__(self, 
                 t_min: float = 0.0, 
                 t_max: float = 1.0,
                 clamp_range: Tuple[float, float] = None):
        """
        Args:
            t_min: 采样区间下限
            t_max: 采样区间上限
            clamp_range: 最终裁剪范围，默认为 (t_min, t_max)
        """
        if clamp_range is None:
            clamp_range = (t_min, t_max)
        super().__init__(clamp_range)
        self.range_min = t_min
        self.range_max = t_max
    
    @property
    def max_t(self) -> float:
        return min(self.range_max, self.t_max)
    
    def sample(self, batch_size: int, device: Union[str, torch.device]) -> torch.Tensor:
        t = torch.rand(batch_size, device=device)
        # 映射到指定区间
        t = self.range_min + t * (self.range_max - self.range_min)
        return self._clamp(t)


class WeightedSampler(BaseTimestepSampler):
    """
    加权采样器 - 根据权重字典采样时间步
    
    支持离散时间步的加权采样，适用于需要重点训练某些时间步的场景
    """
    
    def __init__(self, 
                 weights: Dict[float, float],
                 num_bins: int = 100,
                 clamp_range: Tuple[float, float] = (0.0001, 0.9999)):
        """
        Args:
            weights: 时间步到权重的映射，如 {0.0: 0.5, 0.5: 0.3, 1.0: 0.2}
            num_bins: 内部离散化的区间数
            clamp_range: 裁剪范围
        """
        super().__init__(clamp_range)
        self.weights = weights
        self.num_bins = num_bins
        
        # 构建概率分布
        self._build_distribution()
    
    def _build_distribution(self):
        """根据权重构建离散概率分布"""
        sorted_items = sorted(self.weights.items())
        self.bin_edges = np.linspace(0, 1, self.num_bins + 1)
        self.bin_probs = np.zeros(self.num_bins)
        
        # 将权重分配到各个 bin
        for t, w in sorted_items:
            bin_idx = min(int(t * self.num_bins), self.num_bins - 1)
            self.bin_probs[bin_idx] += w
        
        # 归一化
        total = self.bin_probs.sum()
        if total > 0:
            self.bin_probs /= total
        else:
            # 如果没有权重，使用均匀分布
            self.bin_probs = np.ones(self.num_bins) / self.num_bins
        
        # 计算累积分布
        self.cum_probs = np.cumsum(self.bin_probs)
        self.cum_probs[-1] = 1.0  # 确保最后一个值为 1
    
    def sample(self, batch_size: int, device: Union[str, torch.device]) -> torch.Tensor:
        # 使用逆变换采样
        u = torch.rand(batch_size, device=device).cpu().numpy()
        bin_indices = np.searchsorted(self.cum_probs, u)
        
        # 在选中的 bin 内均匀采样
        t_vals = self.bin_edges[bin_indices] + torch.rand(batch_size).numpy() * (
            self.bin_edges[bin_indices + 1] - self.bin_edges[bin_indices]
        )
        
        t = torch.from_numpy(t_vals).float().to(device)
        return self._clamp(t)


class BetaSampler(BaseTimestepSampler):
    """
    Beta 分布采样器 - 灵活控制采样偏向
    
    通过调整 alpha 和 beta 参数可以控制采样偏向早期或晚期时间步
    """
    
    def __init__(self, 
                 alpha: float = 1.0, 
                 beta: float = 1.0,
                 clamp_range: Tuple[float, float] = (0.0001, 0.9999)):
        """
        Args:
            alpha: Beta 分布的 alpha 参数
                - alpha < 1: 偏向 t=0（早期）
                - alpha = 1: 均匀
                - alpha > 1: 偏向中间
            beta: Beta 分布的 beta 参数
                - beta < 1: 偏向 t=1（晚期）
                - beta = 1: 均匀
                - beta > 1: 偏向中间
            clamp_range: 裁剪范围
            
        常用组合:
            - alpha=0.5, beta=1.0: 偏向早期 (t 较小)
            - alpha=1.0, beta=0.5: 偏向晚期 (t 较大)
            - alpha=2.0, beta=2.0: 集中在中间
        """
        super().__init__(clamp_range)
        self.alpha = alpha
        self.beta = beta
    
    def sample(self, batch_size: int, device: Union[str, torch.device]) -> torch.Tensor:
        # 使用 numpy 的 beta 分布采样
        t_vals = np.random.beta(self.alpha, self.beta, size=batch_size)
        t = torch.from_numpy(t_vals).float().to(device)
        return self._clamp(t)


class MixtureSampler(BaseTimestepSampler):
    """
    混合采样器 - 组合多种采样策略
    
    例如：80% 概率使用均匀采样，20% 概率使用对数正态采样
    """
    
    def __init__(self, 
                 samplers: list, 
                 probs: list,
                 clamp_range: Tuple[float, float] = (0.0001, 0.9999)):
        """
        Args:
            samplers: 采样器列表
            probs: 每个采样器的使用概率，应和为 1
            clamp_range: 裁剪范围
        """
        super().__init__(clamp_range)
        assert len(samplers) == len(probs), "samplers 和 probs 长度必须相同"
        assert abs(sum(probs) - 1.0) < 1e-6, "probs 应和为 1"
        
        self.samplers = samplers
        self.probs = np.array(probs)
        self.cum_probs = np.cumsum(self.probs)
    
    @property
    def max_t(self) -> float:
        return max(s.max_t for s in self.samplers)
    
    def sample(self, batch_size: int, device: Union[str, torch.device]) -> torch.Tensor:
        # 为每个样本选择采样器
        u = np.random.rand(batch_size)
        sampler_indices = np.searchsorted(self.cum_probs, u)
        
        # 按采样器分组采样
        t_list = []
        for i, sampler in enumerate(self.samplers):
            mask = sampler_indices == i
            n_samples = mask.sum()
            if n_samples > 0:
                t_samples = sampler.sample(n_samples, device)
                t_list.append((t_samples, mask))
        
        # 合并结果
        t = torch.empty(batch_size, device=device)
        for t_samples, mask in t_list:
            t[mask] = t_samples
        
        return self._clamp(t)


class DiscreteSampler(BaseTimestepSampler):
    """
    离散时间步采样器 - 从预定义的时间步集合中采样
    
    适用于 DDPM/DDIM 等需要离散时间步的场景
    """
    
    def __init__(self, 
                 timesteps: Union[int, torch.Tensor] = 1000,
                 clamp_range: Tuple[float, float] = (0.0001, 0.9999)):
        """
        Args:
            timesteps: 时间步数（int）或具体的时间步列表（Tensor）
            clamp_range: 裁剪范围
        """
        super().__init__(clamp_range)
        
        if isinstance(timesteps, int):
            # 均匀离散化
            self.timesteps = torch.linspace(0, 1, timesteps + 1)[:-1] + 0.5 / timesteps
        else:
            self.timesteps = timesteps
        
        self.num_steps = len(self.timesteps)
    
    @property
    def max_t(self) -> float:
        return min(self.timesteps.max().item(), self.t_max)
    
    def sample(self, batch_size: int, device: Union[str, torch.device]) -> torch.Tensor:
        indices = torch.randint(0, self.num_steps, (batch_size,), device=device)
        t = self.timesteps[indices].to(device)
        return self._clamp(t)


class CurriculumSampler(BaseTimestepSampler):
    """
    课程学习采样器 - 随训练进度调整采样策略
    
    早期只采样简单时间步（如 t 较小），后期逐渐增加难度
    """
    
    def __init__(self, 
                 initial_range: Tuple[float, float] = (0.0, 0.3),
                 final_range: Tuple[float, float] = (0.0, 1.0),
                 warmup_epochs: int = 10,
                 clamp_range: Tuple[float, float] = (0.0001, 0.9999)):
        """
        Args:
            initial_range: 初始采样区间
            final_range: 最终采样区间
            warmup_epochs: 预热轮数，之后使用 final_range
            clamp_range: 裁剪范围
        """
        super().__init__(clamp_range)
        self.initial_range = initial_range
        self.final_range = final_range
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
    
    def set_epoch(self, epoch: int):
        """设置当前轮数，应在每轮训练开始时调用"""
        self.current_epoch = epoch
    
    @property
    def max_t(self) -> float:
        progress = min(self.current_epoch / self.warmup_epochs, 1.0)
        t_max = self.initial_range[1] + progress * (self.final_range[1] - self.initial_range[1])
        return min(t_max, self.t_max)
    
    def sample(self, batch_size: int, device: Union[str, torch.device]) -> torch.Tensor:
        # 计算当前进度
        progress = min(self.current_epoch / self.warmup_epochs, 1.0)
        
        # 线性插值得到当前采样区间
        t_min = self.initial_range[0] + progress * (self.final_range[0] - self.initial_range[0])
        t_max = self.initial_range[1] + progress * (self.final_range[1] - self.initial_range[1])
        
        t = torch.rand(batch_size, device=device)
        t = t_min + t * (t_max - t_min)
        return self._clamp(t)


def get_sampler(name: str, **kwargs) -> BaseTimestepSampler:
    """
    工厂函数，根据名称创建采样器
    
    Args:
        name: 采样器名称
        **kwargs: 采样器参数
        
    Returns:
        对应的采样器实例
        
    Examples:
        >>> sampler = get_sampler('uniform')
        >>> sampler = get_sampler('range', t_min=0.0, t_max=0.2)
        >>> sampler = get_sampler('lognormal', mean=0.0, std=1.0)
        >>> sampler = get_sampler('beta', alpha=0.5, beta=1.0)
    """
    samplers = {
        'uniform': UniformSampler,
        'lognormal': LogNormalSampler,
        'range': RangeSampler,
        'weighted': WeightedSampler,
        'beta': BetaSampler,
        'mixture': MixtureSampler,
        'discrete': DiscreteSampler,
        'curriculum': CurriculumSampler,
    }
    
    if name.lower() not in samplers:
        raise ValueError(f"Unknown sampler: {name}. Available: {list(samplers.keys())}")
    
    return samplers[name.lower()](**kwargs)
