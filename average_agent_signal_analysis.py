"""
Average Agent Signal Analysis

"""

from dataclasses import dataclass
from typing import Dict, Tuple, List
import numpy as np
import matplotlib.pyplot as plt

# matplotlib settings
import matplotlib
matplotlib.use('TkAgg')
plt.ion()

# Publication-style settings
plt.rcParams.update({
    # Font settings - use serif fonts for academic publications
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'Georgia'],
    'font.size': 11,

    # Axes settings
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'axes.linewidth': 1.2,
    'axes.spines.top': False,
    'axes.spines.right': False,

    # Tick settings
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'xtick.direction': 'out',
    'ytick.direction': 'out',

    # Legend settings
    'legend.fontsize': 10,
    'legend.frameon': False,

    # Figure settings
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'savefig.edgecolor': 'white',

    # Grid settings
    'axes.grid': False,

    # Math text
    'mathtext.fontset': 'stix',
})

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# [統計関数 - Complex Contagion New.pyからコピー]
# =============================================================================

def _norm_ppf(p: float) -> float:
    """Returns the inverse CDF of standard normal distribution"""
    if not (0.0 < p < 1.0):
        if p == 0.0:
            return -np.inf
        if p == 1.0:
            return np.inf
        raise ValueError("p must be in (0,1)")

    a = [-3.969683028665376e+01,  2.209460984245205e+02,
         -2.759285104469687e+02,  1.383577518672690e+02,
         -3.066479806614716e+01,  2.506628277459239e+00]
    b = [-5.447609879822406e+01,  1.615858368580409e+02,
         -1.556989798598866e+02,  6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
          4.374664141464968e+00,  2.938163982698783e+00]
    d = [ 7.784695709041462e-03,  3.224671290700398e-01,
          2.445134137142996e+00,  3.754408661907416e+00]

    plow  = 0.02425
    phigh = 1 - plow

    if p < plow:
        q = np.sqrt(-2*np.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    elif phigh < p:
        q = np.sqrt(-2*np.log(1-p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                  ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    else:
        q = p - 0.5
        r = q*q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)


def _gamma_ln(z: float) -> float:
    """Log-gamma function"""
    if z <= 0:
        return np.inf
    
    coeffs = [
        0.99999999999980993, 676.5203681218851, -1259.1392167224028,
        771.32342877765313, -176.61502916059, 12.507343278686905,
        -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7
    ]
    
    z -= 1
    x = coeffs[0]
    for i in range(1, 9):
        x += coeffs[i] / (z + i)
    
    t = z + 7.5
    return (z + 0.5) * np.log(t) - t + 0.5 * np.log(2 * np.pi) + np.log(x)


def _t_ppf(p: float, df: float) -> float:
    """Inverse CDF of t-distribution"""
    if p <= 0.0:
        return -np.inf
    if p >= 1.0:
        return np.inf
    if df <= 0:
        return _norm_ppf(p)
    
    if df > 100:
        return _norm_ppf(p)
    
    if abs(p - 0.5) < 1e-10:
        return 0.0
    
    try:
        z = _norm_ppf(p)
    except ValueError:
        if p < 0.5:
            return -10.0
        else:
            return 10.0
    
    try:
        c1 = z**3 + z
        c2 = 5*z**5 + 16*z**3 + 3*z
        c3 = 3*z**7 + 19*z**5 + 17*z**3 - 15*z
        
        correction = c1/(4*df) + c2/(96*df**2) + c3/(384*df**3)
        
        return z + correction
    except:
        return z


# =============================================================================
# [パラメータ設定]
# =============================================================================

# 慎重なエージェントのパラメータ（全員同一）
CAUTIOUS_AGENT_CONFIG = {
    # 真の値とノイズ
    "V": 1.0,                    # 真の技術価値
    "sigma_eps": 0.25,            # シグナルノイズの標準偏差
    "O": 0.0,                    # Old Tech の価値
    
    # Normal-Inverse-Gamma事前分布
    "mu0": 0,                 # 事前平均
    "kappa0": 1.0,               # 事前精度係数
    "alpha0": 2.0,               # 事前形状パラメータ
    "beta0": 2.0,                # 事前スケールパラメータ
    
    # 決定パラメータ
    "k": 0.1,                    # 情報収集コスト
    "eta": 0.15,                  # 確信度パラメータ（慎重・低い）
    
    # シミュレーション設定
    "n_replications": 10000,     # 複製エージェント数（同一パラメータ）
    "max_signals": 50,           # 最大シグナル回数
    "seed": 42,
}

# 楽観的なエージェントのパラメータ（全員同一）
OPTIMISTIC_AGENT_CONFIG = {
    # 真の値とノイズ
    "V": 1.0,                    # 真の技術価値
    "sigma_eps": 0.5,            # シグナルノイズの標準偏差
    "O": 0.0,                    # Old Tech の価値
    
    # Normal-Inverse-Gamma事前分布
    "mu0": 0,                 # 事前平均
    "kappa0": 1.0,               # 事前精度係数
    "alpha0": 2.0,               # 事前形状パラメータ
    "beta0": 2.0,                # 事前スケールパラメータ
    
    # 決定パラメータ
    "k": 0.1,                    # 情報収集コスト
    "eta": 0.4,                  # 確信度パラメータ（楽観的・高い）
    
    # シミュレーション設定
    "n_replications": 10000,     # 複製エージェント数（同一パラメータ）
    "max_signals": 50,           # 最大シグナル回数
    "seed": 42,
}

# リスク回避的（η=0.15）、初期平均mu0＞1.0のエージェントのパラメータ
CAUTIOUS_AGENT_CONFIG_M0_1 = {
    # 真の値とノイズ
    "V": 1.0,                    # 真の技術価値
    "sigma_eps": 0.25,            # シグナルノイズの標準偏差
    "O": 0.0,                    # Old Tech の価値
    
    # Normal-Inverse-Gamma事前分布
    "mu0": 1.75,                 # 事前平均（mu0=1.0）
    "kappa0": 1.0,               # 事前精度係数
    "alpha0": 2.0,               # 事前形状パラメータ
    "beta0": 2.0,                # 事前スケールパラメータ
    
    # 決定パラメータ
    "k": 0.1,                    # 情報収集コスト
    "eta": 0.15,                  # 確信度パラメータ（慎重・低い）
    
    # シミュレーション設定
    "n_replications": 10000,     # 複製エージェント数（同一パラメータ）
    "max_signals": 50,           # 最大シグナル回数
    "seed": 42,
}


@dataclass
class AverageAgentParams:
    """平均的エージェントのパラメータ"""
    V: float
    sigma_eps: float
    O: float
    mu0: float
    kappa0: float
    alpha0: float
    beta0: float
    k: float
    eta: float
    n_replications: int
    max_signals: int
    seed: int


class AverageAgentSimulation:
    """平均的エージェントのシミュレーション（複数の同一エージェント）
    
    シミュレーションロジックは1つ：
    - 各ラウンドで強制シグナルを受信
    - 強制シグナル後に自発的情報収集を行う（VS > k なら継続）
    - 導入判定を行う
    
    トラッキング：
    - 各エージェントが導入時に受けた強制シグナル数
    - 各エージェントが導入時に受けた総シグナル数（強制+自発）
    """
    
    def __init__(self, params: AverageAgentParams):
        self.p = params
        self.rng = np.random.default_rng(self.p.seed)
        
        n = self.p.n_replications
        
        # 全員同一の初期パラメータ
        self.mu = np.full(n, self.p.mu0, dtype=float)
        self.kappa = np.full(n, self.p.kappa0, dtype=float)
        self.alpha_nig = np.full(n, self.p.alpha0, dtype=float)
        self.beta = np.full(n, self.p.beta0, dtype=float)
        
        # 状態
        self.adopted = np.zeros(n, dtype=bool)
        self.gave_up = np.zeros(n, dtype=bool)  # 情報収集を諦めた
        
        # トラッキング用
        self.n_forced_signals = np.zeros(n, dtype=int)    # 強制シグナル数
        self.n_voluntary_signals = np.zeros(n, dtype=int) # 自発シグナル数
        self.n_forced_at_adoption = np.full(n, -1, dtype=int)  # 導入時の強制シグナル数
        self.n_total_at_adoption = np.full(n, -1, dtype=int)   # 導入時の総シグナル数
        
    def _update_beliefs(self, mask: np.ndarray, signals: np.ndarray):
        """ベイズ更新（Normal-Inverse-Gamma）"""
        masked_indices = np.flatnonzero(mask)
        
        for i, signal in enumerate(signals):
            agent_idx = masked_indices[i]
            
            mu_n = self.mu[agent_idx]
            kappa_n = self.kappa[agent_idx]
            alpha_n = self.alpha_nig[agent_idx]
            beta_n = self.beta[agent_idx]
            
            # パラメータ更新
            kappa_new = kappa_n + 1
            mu_new = ((1 - 1 / kappa_new) * mu_n + (1.0 / kappa_new) * signal)
            alpha_new = alpha_n + 0.5
            beta_new = beta_n + (kappa_n / (2 * kappa_new)) * (signal - mu_n)**2
            
            self.mu[agent_idx] = mu_new
            self.kappa[agent_idx] = kappa_new
            self.alpha_nig[agent_idx] = alpha_new
            self.beta[agent_idx] = beta_new
    
    def _check_adoption(self, mask: np.ndarray) -> np.ndarray:
        """導入判定（t分布ベース）- 新規導入者のインデックスを返す"""
        idx = np.flatnonzero(mask)
        newly_adopted_mask = np.zeros(len(idx), dtype=bool)
        
        for j, i in enumerate(idx):
            mu_post = self.mu[i]
            alpha_post = self.alpha_nig[i]
            beta_post = self.beta[i]
            
            if alpha_post > 0 and beta_post > 0:
                # 確信度下限 L_{1-η}
                df = 2 * alpha_post
                t_quantile = _t_ppf(1.0 - self.p.eta, df)
                
                if alpha_post > 1:
                    sigma_post = np.sqrt(beta_post * (self.kappa[i] + 1)/ (alpha_post * self.kappa[i]))
                else:
                    sigma_post = np.sqrt(beta_post)
                
                L_lower = mu_post - t_quantile * sigma_post
                
                # 導入判定: L_{1-η} > O
                if L_lower > self.p.O:
                    newly_adopted_mask[j] = True
                    # 導入時のシグナル数を記録
                    self.n_forced_at_adoption[i] = self.n_forced_signals[i]
                    self.n_total_at_adoption[i] = self.n_forced_signals[i] + self.n_voluntary_signals[i]
        
        return newly_adopted_mask
    
    def _should_collect_more(self, mask: np.ndarray) -> np.ndarray:
        """情報収集価値の判定（簡略版）"""
        idx = np.flatnonzero(mask)
        will_collect = np.zeros(len(idx), dtype=bool)
        
        for j, i in enumerate(idx):
            mu_t = self.mu[i]
            kappa_t = self.kappa[i]
            alpha_t = self.alpha_nig[i]
            beta_t = self.beta[i]
            
            if alpha_t <= 0 or kappa_t <= 0 or beta_t <= 0:
                continue
            
            try:
                # q = t^{-1}_{2α_t+1}(1-η)
                nu_for_q = 2 * alpha_t + 1
                q = _t_ppf(1.0 - self.p.eta, nu_for_q)
                
                O_i = self.p.O
                
                # 二次方程式の係数（式20-22）
                A = 1.0 - (q**2 * (kappa_t + 2) * kappa_t) / (2 * (alpha_t + 0.5))
                B = 2 * (mu_t - O_i) * (kappa_t + 1)
                C = (mu_t - O_i)**2 * (kappa_t + 1)**2 - (q**2 * beta_t * (kappa_t + 1) * (kappa_t + 2)) / (alpha_t + 0.5)
                
                # 判別式
                if abs(A) < 1e-12:
                    if mu_t - O_i > 0 and abs(B) > 1e-12:
                        delta_star = -C / B
                        if (delta_star / (kappa_t + 1) + mu_t - O_i) > 0:
                            # VSの計算（簡略版 - 正の値があるかどうか）
                            will_collect[j] = True
                else:
                    discriminant = B**2 - 4 * A * C
                    if discriminant > 0:
                        sqrt_disc = np.sqrt(discriminant)
                        delta1 = (-B + sqrt_disc) / (2 * A)
                        delta2 = (-B - sqrt_disc) / (2 * A)
                        
                        for delta in [delta1, delta2]:
                            if (delta / (kappa_t + 1) + mu_t - O_i) > 0:
                                # 簡略版：境界が存在すれば情報収集価値あり
                                # 実際にはVS - k > 0の判定が必要
                                nu_t = 2 * alpha_t + 1
                                tau = np.sqrt(beta_t * (kappa_t + 1) * (kappa_t + 2) / ((alpha_t + 0.5) * kappa_t))
                                if tau > 0 and nu_t > 1:
                                    # VS > k の簡易判定
                                    s_star = mu_t + delta
                                    z_star = (s_star - mu_t) / tau
                                    
                                    # 簡易VS推定
                                    vs_approx = abs(mu_t - O_i) * 0.5 + tau / (kappa_t + 1) * 0.3
                                    if vs_approx > self.p.k:
                                        will_collect[j] = True
                                        break
            except:
                continue
        
        return will_collect
    
    def run(self) -> Dict[str, np.ndarray]:
        """
        シミュレーション実行
        
        各ラウンド：
        1. まず自発的情報収集フェーズ（収集意欲がある人は自分で集める）
        2. 諦めた人（自発的に集めていない未導入者）に強制シグナルを送信
        3. 導入判定
        4. 諦め状態をリセット → 次のラウンドへ
        """
        n = self.p.n_replications
        
        # リセット
        self.mu = np.full(n, self.p.mu0, dtype=float)
        self.kappa = np.full(n, self.p.kappa0, dtype=float)
        self.alpha_nig = np.full(n, self.p.alpha0, dtype=float)
        self.beta = np.full(n, self.p.beta0, dtype=float)
        self.adopted = np.zeros(n, dtype=bool)
        self.gave_up = np.zeros(n, dtype=bool)
        self.n_forced_signals = np.zeros(n, dtype=int)
        self.n_voluntary_signals = np.zeros(n, dtype=int)
        self.n_forced_at_adoption = np.full(n, -1, dtype=int)
        self.n_total_at_adoption = np.full(n, -1, dtype=int)
        
        for round_num in range(1, self.p.max_signals + 1):
            # 全員未導入ならストップ
            if self.adopted.all():
                break
            
            # === 自発的情報収集フェーズ ===
            # 未導入かつ諦めていない人が自発的に情報収集
            max_voluntary_rounds = 50
            
            for _ in range(max_voluntary_rounds):
                active = ~(self.adopted | self.gave_up)
                if not np.any(active):
                    break
                
                # 情報収集価値判定
                will_collect = self._should_collect_more(active)
                active_idx = np.flatnonzero(active)
                
                # 収集しない人は諦める
                not_collecting = ~will_collect
                if np.any(not_collecting):
                    self.gave_up[active_idx[not_collecting]] = True
                
                # 収集する人
                collecting_idx = active_idx[will_collect]
                if len(collecting_idx) == 0:
                    break
                
                # シグナル生成と更新
                collect_mask = np.zeros(n, dtype=bool)
                collect_mask[collecting_idx] = True
                
                eps = self.rng.normal(loc=0.0, scale=self.p.sigma_eps, size=len(collecting_idx))
                signals = self.p.V + eps
                
                self._update_beliefs(collect_mask, signals)
                self.n_voluntary_signals[collecting_idx] += 1
                
                # 導入判定
                newly_adopted = self._check_adoption(collect_mask)
                self.adopted[collecting_idx[newly_adopted]] = True
            
            # === 強制シグナルフェーズ ===
            # 未導入かつ諦めた人（自発的に情報収集していない人）に送信
            need_forced = (~self.adopted) & self.gave_up
            if not np.any(need_forced):
                continue
            
            n_need_forced = need_forced.sum()
            eps = self.rng.normal(loc=0.0, scale=self.p.sigma_eps, size=n_need_forced)
            signals = self.p.V + eps
            
            self._update_beliefs(need_forced, signals)
            self.n_forced_signals[need_forced] += 1
            
            # 導入判定
            newly_adopted = self._check_adoption(need_forced)
            need_forced_idx = np.flatnonzero(need_forced)
            self.adopted[need_forced_idx[newly_adopted]] = True
            
            # 強制シグナルを受けたら諦め状態をリセット（次ラウンドで自発的収集可能に）
            self.gave_up[need_forced] = False
        
        # 結果集計
        adopters = self.adopted
        n_adopters = adopters.sum()
        
        # 強制シグナル数ごとの導入者数
        max_forced = self.n_forced_at_adoption[adopters].max() if n_adopters > 0 else 0
        forced_signal_distribution = np.zeros(max_forced + 1)
        for i in range(max_forced + 1):
            forced_signal_distribution[i] = (self.n_forced_at_adoption[adopters] == i).sum()
        
        # 総シグナル数ごとの導入者数
        max_total = self.n_total_at_adoption[adopters].max() if n_adopters > 0 else 0
        total_signal_distribution = np.zeros(max_total + 1)
        for i in range(max_total + 1):
            total_signal_distribution[i] = (self.n_total_at_adoption[adopters] == i).sum()
        
        return {
            "n_adopters": n_adopters,
            "adoption_rate": n_adopters / n,
            "n_forced_at_adoption": self.n_forced_at_adoption.copy(),
            "n_total_at_adoption": self.n_total_at_adoption.copy(),
            "forced_signal_distribution": forced_signal_distribution,
            "total_signal_distribution": total_signal_distribution,
            "mean_forced_signals": self.n_forced_signals.mean(),
            "mean_voluntary_signals": self.n_voluntary_signals.mean(),
            "mean_total_signals": (self.n_forced_signals + self.n_voluntary_signals).mean(),
        }


def run_analysis():
    """メイン分析実行"""
    print("="*70)
    print("慎重・楽観的エージェントのシグナル回数分析（ηで差別化）")
    print("="*70)
    
    # 慎重なエージェントのシミュレーション
    print("\n[慎重なエージェント]")
    params_cautious = AverageAgentParams(**CAUTIOUS_AGENT_CONFIG)
    print(f"  確信度パラメータ η = {params_cautious.eta}")
    
    sim_cautious = AverageAgentSimulation(params_cautious)
    result_cautious = sim_cautious.run()
    
    print(f"  最終導入率: {result_cautious['adoption_rate']*100:.1f}%")
    print(f"  平均総シグナル数: {result_cautious['mean_total_signals']:.2f}")
    
    # 楽観的エージェントのシミュレーション
    print("\n[楽観的エージェント]")
    params_optimistic = AverageAgentParams(**OPTIMISTIC_AGENT_CONFIG)
    print(f"  確信度パラメータ η = {params_optimistic.eta}")
    
    sim_optimistic = AverageAgentSimulation(params_optimistic)
    result_optimistic = sim_optimistic.run()
    
    print(f"  最終導入率: {result_optimistic['adoption_rate']*100:.1f}%")
    print(f"  平均総シグナル数: {result_optimistic['mean_total_signals']:.2f}")
    
    # 可視化 - 2つのサブプロット
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.5))
    
    # 色の定義
    color_beam = '#0072B2'         # 濃い青（BEAM用）
    color_sc = "#E69F00"           # 濃いオレンジ（Simple Contagion用） 
    
    # 慎重なエージェントのデータ処理
    adopters_caut = sim_cautious.adopted
    if adopters_caut.sum() > 0:
        total_at_adoption_caut = sim_cautious.n_total_at_adoption[adopters_caut]
        max_total_caut = int(total_at_adoption_caut.max())
        bins_caut = np.arange(0, max_total_caut + 2) - 0.5
        counts_caut, _ = np.histogram(total_at_adoption_caut, bins=bins_caut)
        probs_caut = counts_caut / params_cautious.n_replications * 100
        cumulative_caut = np.cumsum(probs_caut)
    else:
        cumulative_caut = np.zeros(1)
    
    # 楽観的エージェントのデータ処理
    adopters_opt = sim_optimistic.adopted
    if adopters_opt.sum() > 0:
        total_at_adoption_opt = sim_optimistic.n_total_at_adoption[adopters_opt]
        max_total_opt = int(total_at_adoption_opt.max())
        bins_opt = np.arange(0, max_total_opt + 2) - 0.5
        counts_opt, _ = np.histogram(total_at_adoption_opt, bins=bins_opt)
        probs_opt = counts_opt / params_optimistic.n_replications * 100
        cumulative_opt = np.cumsum(probs_opt)
    else:
        cumulative_opt = np.zeros(1)
    
    # === 左パネル: リスク回避的（η小） ===
    # 99%到達時のシグナル数を見つける
    target_rate = 99.0
    if np.any(cumulative_caut >= target_rate):
        n_99_caut = np.argmax(cumulative_caut >= target_rate)
    else:
        n_99_caut = len(cumulative_caut) - 1
    
    # 幾何分布のパラメータ: 1 - (1-p)^n = 0.99 → p = 1 - 0.01^(1/n)
    p_geometric_caut = 1 - (0.01) ** (1 / n_99_caut) if n_99_caut > 0 else 0.5
    
    x_range_caut = np.arange(0, n_99_caut +5)
    cumulative_geometric_caut = (1 - (1 - p_geometric_caut) ** x_range_caut) * 100
    target_len_caut = len(x_range_caut)
    cumulative_caut_plot = cumulative_caut[:target_len_caut]
    if len(cumulative_caut_plot) < target_len_caut:
        last_val = cumulative_caut_plot[-1] if len(cumulative_caut_plot) > 0 else 0.0
        cumulative_caut_plot = np.concatenate([cumulative_caut_plot, np.full(target_len_caut - len(cumulative_caut_plot), last_val)])
    ax1.plot(x_range_caut, cumulative_caut_plot, color=color_beam, linewidth=3, label='BEAM \n (Risk-Averse)')
    ax1.plot(x_range_caut, cumulative_geometric_caut, color=color_sc, linestyle='--', linewidth=2.5, label='Simple Contagion')
    ax1.set_xlabel('Number of Signals Received', fontsize=14 )
    ax1.set_ylabel('Cumulative Adoption Rate (%)', fontsize=14 )
    ax1.set_ylim(0, 105)
    ax1.set_xlim(0, n_99_caut + 5)
    ax1.tick_params(labelsize=12)
    ax1.legend(fontsize=11, frameon=False, loc='lower right')
    ax1.text(-0.2, 1.05, '(a)', transform=ax1.transAxes, fontsize=18, fontweight='bold')
    
    # === 右パネル: リスク寛容（η大） ===
    # 99%到達時のシグナル数を見つける
    if np.any(cumulative_opt >= target_rate):
        n_99_opt = np.argmax(cumulative_opt >= target_rate)
    else:
        n_99_opt = len(cumulative_opt) - 1
    
    # 幾何分布のパラメータ
    p_geometric_opt = 1 - (0.01) ** (1 / n_99_opt) if n_99_opt > 0 else 0.5
    
    x_range_opt = np.arange(0, n_99_opt + 4)
    cumulative_geometric_opt = (1 - (1 - p_geometric_opt) ** x_range_opt) * 100
    target_len_opt = len(x_range_opt)
    cumulative_opt_plot = cumulative_opt[:target_len_opt]
    if len(cumulative_opt_plot) < target_len_opt:
        last_val = cumulative_opt_plot[-1] if len(cumulative_opt_plot) > 0 else 0.0
        cumulative_opt_plot = np.concatenate([cumulative_opt_plot, np.full(target_len_opt - len(cumulative_opt_plot), last_val)])
    
    ax2.plot(x_range_opt, cumulative_opt_plot, color=color_beam, linewidth=3, label='BEAM(Risk-Tolerant)')
    ax2.plot(x_range_opt, cumulative_geometric_opt, color=color_sc, linestyle='--', linewidth=2.5, label='Simple Contagion')

    ax2.set_xlabel('Number of Signals Received', fontsize=14)
    ax2.set_ylabel('Cumulative Adoption Rate (%)', fontsize=14)
    ax2.set_ylim(0, 105)
    ax2.set_xlim(0, n_99_opt + 3)
    ax2.set_xticks(np.arange(0, n_99_opt + 3, 2))
    ax2.tick_params(labelsize=12)
    ax2.legend(fontsize=11, frameon=False, loc='lower right')
    ax2.text(-0.2, 1.05, '(b)', transform=ax2.transAxes, fontsize=18, fontweight='bold')
    
    plt.subplots_adjust(right=0.85)
    
    print(f"\n[99%到達でマッチング]")
    print(f"  リスク回避的: 99%到達={n_99_caut}回, p={p_geometric_caut:.4f}")
    print(f"  リスク寛容: 99%到達={n_99_opt}回, p={p_geometric_opt:.4f}")
    
    # 保存
    filename = 'average_agent_signal_analysis.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n図を保存しました: {filename}")
    
    plt.show()
    plt.pause(1.0)
    
    # =============================================================================
    # [追加図表] η=0.15, mu0=1.0のケース
    # =============================================================================
    
    # シミュレーション実行
    print("\n[リスク回避的 (η=0.15, μ0=1.0)]")
    params_cautious_m0_1 = AverageAgentParams(**CAUTIOUS_AGENT_CONFIG_M0_1)
    print(f"  確信度パラメータ η = {params_cautious_m0_1.eta}")
    
    sim_cautious_m0_1 = AverageAgentSimulation(params_cautious_m0_1)
    result_cautious_m0_1 = sim_cautious_m0_1.run()
    
    print(f"  最終導入率: {result_cautious_m0_1['adoption_rate']*100:.1f}%")
    print(f"  平均総シグナル数: {result_cautious_m0_1['mean_total_signals']:.2f}")
    
    # 可視化 - 1つのサブプロット
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    
    # 色の定義
    color_beam = '#0072B2'         # 濃い青（BEAM用）
    color_sc = "#E69F00"           # 濃いオレンジ（Simple Contagion用） 
    
    # データ処理
    adopters_m0_1 = sim_cautious_m0_1.adopted
    if adopters_m0_1.sum() > 0:
        total_at_adoption_m0_1 = sim_cautious_m0_1.n_total_at_adoption[adopters_m0_1]
        max_total_m0_1 = int(total_at_adoption_m0_1.max())
        bins_m0_1 = np.arange(0, max_total_m0_1 + 2) - 0.5
        counts_m0_1, _ = np.histogram(total_at_adoption_m0_1, bins=bins_m0_1)
        probs_m0_1 = counts_m0_1 / params_cautious_m0_1.n_replications * 100
        cumulative_m0_1 = np.cumsum(probs_m0_1)
    else:
        cumulative_m0_1 = np.zeros(1)
    
    # 99%到達時のシグナル数を見つける
    target_rate = 99.0
    if np.any(cumulative_m0_1 >= target_rate):
        n_99_m0_1 = np.argmax(cumulative_m0_1 >= target_rate)
    else:
        n_99_m0_1 = len(cumulative_m0_1) - 1
    
    # 幾何分布のパラメータ
    p_geometric_m0_1 = 1 - (0.01) ** (1 / n_99_m0_1) if n_99_m0_1 > 0 else 0.5
    
    x_range_m0_1 = np.arange(0, n_99_m0_1 + 3)
    cumulative_geometric_m0_1 = (1 - (1 - p_geometric_m0_1) ** x_range_m0_1) * 100
    target_len_m0_1 = len(x_range_m0_1)
    cumulative_m0_1_plot = cumulative_m0_1[:target_len_m0_1]
    if len(cumulative_m0_1_plot) < target_len_m0_1:
        last_val = cumulative_m0_1_plot[-1] if len(cumulative_m0_1_plot) > 0 else 0.0
        cumulative_m0_1_plot = np.concatenate([cumulative_m0_1_plot, np.full(target_len_m0_1 - len(cumulative_m0_1_plot), last_val)])
    
    ax.plot(x_range_m0_1, cumulative_m0_1_plot, color=color_beam, linewidth=3, label='BEAM (Risk-Averse)')
    ax.plot(x_range_m0_1, cumulative_geometric_m0_1, color=color_sc, linestyle='--', linewidth=2.5, label='Simple Contagion')
    ax.set_xlabel('Number of Signals Received', fontsize=14)
    ax.set_ylabel('Cumulative Adoption Rate (%)', fontsize=14)
    ax.set_ylim(0, 105)
    ax.set_xlim(0, n_99_m0_1 + 1)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=11, frameon=False, loc='lower right')
    
    plt.subplots_adjust(right=0.85)
    
    print(f"\n[99%到達でマッチング (μ0=1.0)]")
    print(f"  99%到達={n_99_m0_1}回, p={p_geometric_m0_1:.4f}")
    
    # 保存
    filename_m0_1 = 'average_agent_signal_analysis_m0_1.png'
    plt.savefig(filename_m0_1, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n図を保存しました: {filename_m0_1}")
    
    plt.show()
    plt.pause(1.0)
    
    return result_cautious, result_optimistic


if __name__ == "__main__":
    result = run_analysis()
