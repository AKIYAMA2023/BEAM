from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
import matplotlib.pyplot as plt

# matplotlib settings (to ensure figure display)
import matplotlib
matplotlib.use('TkAgg')  # Explicitly set interactive backend
plt.ion()  # Enable interactive mode


# =============================================================================
# [Unified Parameter Settings]
# 
# ★ IMPORTANT: Changing this MAIN_CONFIG will reflect in all simulations ★
# 
# [Usage]
# 1. Change values in MAIN_CONFIG to run the main analysis.
# 2. INDIVIDUAL_CONFIG is for individual agent analysis (automatically inherits from MAIN_CONFIG).
# 
# [Key Settings]
# - kappa0, alpha0, beta0: Normal-Inverse-Gamma prior distribution parameters.
# - eta: Confidence parameter (credible interval level, 0.1 = 90% credible interval).
# - k: Information collection cost (higher values lead to earlier stopping).
# =============================================================================

# [Unified Parameter Settings]
# Changing these settings will reflect in all simulations
MAIN_CONFIG = {
    # [Basic Parameters]
    "V": 1.0,                    # True technological value
    "sigma_eps": 0.5,            # Standard deviation of signal noise
    "O": 0.0,                    # Mean value of Old Tech (individual std = sigma_eps / O_std_coefficient)
    "O_std_coefficient": 2.0,    # Coefficient for O standard deviation (O_std = sigma_eps / O_std_coefficient)
    
    # [Individual Differences - Initial mu heterogeneity]
    "mu0_mean": -0.4,               # Mean of prior mu distribution (average of individual initial beliefs)
    "mu0_std": 0.25,             # Std dev of prior mu distribution (if 0, everyone starts with the same belief)
    
    # [Normal-Inverse-Gamma Prior - For unknown variance model]
    "kappa0": 1.0,               # Prior precision coefficient for the mean
    "alpha0": 2.0,               # Prior shape parameter for variance (must be > 1)
    "beta0": 2.0,                # Prior scale parameter for variance
    
    # [Decision Parameters]
    "k": 0.6,                    # Information collection cost
    "eta": 0.25,                 # Confidence parameter (DEPRECATED, use eta_mean)
    "eta_mean": 0.3,            # Mean of eta distribution (individual differences in confidence parameter)
    "eta_std": 0.05,             # Std dev of eta distribution (if 0, everyone has the same eta)
    
    # [Forced Signal Settings]
    "enable_forced_signals": True,   # Enable forced signal feature
    "force_signal_coefficient": 0.3, # Coefficient relative to diffusion rate (e.g., 0.3 -> 30% diffusion = 9% probability)
    "force_signal_base_prob": 0.001, # Baseline forced signal probability (even when adoption rate is zero)
    
    # [Simulation Settings]
    "n_agents": 10_000,          # Number of agents
    "T": 180,                     # Simulation period
    "seed": 42,                  # Random seed
}

def get_main_params():
    """Create Params object from main settings"""
    return Params(**MAIN_CONFIG)

# =============================================================================
# [Bass Diffusion Model Configuration]
# =============================================================================

BASS_CONFIG = {
    # [Bass Model Parameters]
    "p": 0.00025,                   # Innovation coefficient (external influence)
    "q": 0.064,                   # Imitation coefficient (internal/network effect)
    "m": 10_000,                 # Market size (maximum adopters = total agents)
    
    # [Simulation Settings]
    "T": 180,                     # Simulation period
    "seed": 42,                  # Random seed
}

class BassSimulation:
    """Classic Bass Diffusion Model simulation"""
    
    def __init__(self, p: float, q: float, m: int, T: int, seed: int = 42):
        """
        Args:
            p: Innovation coefficient
            q: Imitation coefficient
            m: Market size
            T: Simulation period
            seed: Random seed
        """
        self.p = p
        self.q = q
        self.m = m
        self.T = T
        self.rng = np.random.default_rng(seed)
    
    def run(self):
        """Run Bass model simulation"""
        # Time steps
        times = np.arange(self.T + 1)
        n_adopt_cum = np.zeros(self.T + 1)
        
        for t in range(self.T):
            # Current cumulative adopters
            N_t = n_adopt_cum[t]

            # Remaining market size
            m_minus_N = self.m - N_t

            if m_minus_N <= 0:
                break

            # Classic Bass model (aggregate form)
            # dN/dt = (p + q * (N/m)) * (m - N)
            adoption_rate = (self.p + self.q * (N_t / self.m))
            new_adopters = adoption_rate * m_minus_N

            n_adopt_cum[t + 1] = min(self.m, N_t + new_adopters)
        
        return {
            "times": times,
            "n_adopt_cum": n_adopt_cum,
            "adoption_rate": n_adopt_cum / self.m,
        }

# =============================================================================


def _rinvgamma(alpha: float, beta: float, size: int = 1, rng=None) -> np.ndarray:
    """Sampling from Inverse-Gamma distribution
    Generates 'size' samples from InvGamma(α, β).
    If Y ~ Gamma(α, scale=1/β), then X=1/Y ~ InvGamma(α, β).
    """
    if rng is None:
        rng = np.random.default_rng()
    y = rng.gamma(shape=alpha, scale=1.0/beta, size=size)
    return 1.0 / y


def _t_ppf(p: float, df: float) -> float:
    """Inverse CDF of t-distribution (approximation)
    Used for calculating credible intervals when variance is unknown.
    """
    # Range check and correction for input values
    if p <= 0.0:
        return -np.inf
    if p >= 1.0:
        return np.inf
    if df <= 0:
        return _norm_ppf(p)  # Approximate with normal distribution if df is invalid
    
    # Approximate with normal distribution if degrees of freedom are large
    if df > 100:
        return _norm_ppf(p)
    
    # Simple t-distribution approximation (practical accuracy)
    if abs(p - 0.5) < 1e-10:
        return 0.0
    
    try:
        z = _norm_ppf(p)
    except ValueError:
        # Error handling for _norm_ppf
        if p < 0.5:
            return -10.0  # Sufficiently small value
        else:
            return 10.0   # Sufficiently large value
    
    # Approximation via Cornish-Fisher expansion
    try:
        c1 = z**3 + z
        c2 = 5*z**5 + 16*z**3 + 3*z
        c3 = 3*z**7 + 19*z**5 + 17*z**3 - 15*z
        
        correction = c1/(4*df) + c2/(96*df**2) + c3/(384*df**3)
        
        return z + correction
    except:
        # Fallback to normal approximation if calculation error occurs
        return z


def _gamma_ln(z: float) -> float:
    """Implementation of log-gamma function (Lanczos approximation)"""
    if z <= 0:
        return np.inf
    
    # Lanczos coefficients (7 terms)
    coeffs = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7
    ]
    
    z -= 1
    x = coeffs[0]
    for i in range(1, 9):
        x += coeffs[i] / (z + i)
    
    t = z + 7.5
    return (z + 0.5) * np.log(t) - t + 0.5 * np.log(2 * np.pi) + np.log(x)


def _beta_inc(a: float, b: float, x: float) -> float:
    """Implementation of incomplete beta function I_x(a,b) (continued fraction expansion)"""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    
    # Log of the beta function
    beta_ln = _gamma_ln(a) + _gamma_ln(b) - _gamma_ln(a + b)
    
    # Pre-processing for continued fraction expansion
    bt = np.exp(-beta_ln + a * np.log(x) + b * np.log(1.0 - x))
    
    if x < (a + 1.0) / (a + b + 2.0):
        # Use continued fraction directly
        cf = _beta_cf(a, b, x)
        return bt * cf / a
    else:
        # Utilize symmetry
        cf = _beta_cf(b, a, 1.0 - x)
        return 1.0 - bt * cf / b


def _beta_cf(a: float, b: float, x: float) -> float:
    """Continued fraction expansion for incomplete beta function"""
    max_iter = 100
    eps = 1e-12
    
    am = 1.0
    bm = 1.0
    az = 1.0
    
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    bz = 1.0 - qab * x / qap
    
    for m in range(1, max_iter + 1):
        em = m
        tem = em + em
        d = em * (b - m) * x / ((qam + tem) * (a + tem))
        ap = az + d * am
        bp = bz + d * bm
        d = -(a + em) * (qab + em) * x / ((a + tem) * (qap + tem))
        app = ap + d * az
        bpp = bp + d * bz
        
        aold = az
        am = ap / bpp
        bm = bp / bpp
        az = app / bpp
        bz = 1.0
        
        if abs(az - aold) < eps * abs(az):
            return az
    
    return az


def _t_pdf(x: float, df: float) -> float:
    """Probability Density Function (PDF) of t-distribution"""
    if df <= 0:
        return 0.0
    
    # Handle extreme values
    if abs(x) > 100:
        return 1e-50
    
    try:
        # Improved numerical stability using log scale
        log_coeff = _gamma_ln((df + 1) / 2) - _gamma_ln(df / 2) - 0.5 * np.log(np.pi * df)
        log_density = log_coeff - 0.5 * (df + 1) * np.log(1 + x**2 / df)
        
        if log_density < -700:
            return 1e-50
        
        result = np.exp(log_density)
        return max(result, 1e-50)
    except:
        return 1e-50


def _t_cdf(x: float, df: float) -> float:
    """Cumulative Distribution Function (CDF) of t-distribution"""
    if df <= 0:
        return 0.5
    
    # Approximate with normal distribution if degrees of freedom are very large
    if df > 1000:
        return 0.5 * (1 + np.erf(x / np.sqrt(2)))
    
    # Case where x = 0
    if abs(x) < 1e-10:
        return 0.5
    
    try:
        # t-distribution CDF can be expressed with the incomplete beta function:
        # F(t) = 1/2 + (t/sqrt(df)) * B(1/2, df/2) * I_{t^2/(df+t^2)}(1/2, df/2)
        # where I_x(a,b) is the regularized incomplete beta function
        
        t_squared = x * x
        beta_arg = t_squared / (df + t_squared)
        
        # Calculate incomplete beta function
        incomplete_beta = _beta_inc(0.5, df/2, beta_arg)
        
        if x >= 0:
            return 0.5 + 0.5 * incomplete_beta
        else:
            return 0.5 - 0.5 * incomplete_beta
            
    except Exception as e:
        # Fallback: Normal distribution approximation
        return 0.5 * (1 + np.erf(x / np.sqrt(2)))


def _norm_ppf(p: float) -> float:
    """Returns the inverse CDF of standard normal distribution Φ^{-1}(p) 
    (Peter J. Acklam's rational function approximation).
    Lightweight implementation to run without SciPy. For p ∈ (0,1).
    Error is sufficiently small for practical use (relative error ~1e-9).
    """
    if not (0.0 < p < 1.0):
        if p == 0.0:
            return -np.inf
        if p == 1.0:
            return np.inf
        raise ValueError("p must be in (0,1)")

    # Coefficients (Acklam, 2003)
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


def _stable_mills_ratio(a: float, nu_t: float, f_a: float, cdf_val: float, debug_mode: bool = False) -> float:
    """Numerically stable calculation of the Mills ratio
    
    Mills Ratio = f(a) / (1 - F(a)) = PDF(a) / (1 - CDF(a))
    
    Args:
        a: Standardized value
        nu_t: Degrees of freedom of t-distribution
        f_a: PDF value f(a)
        cdf_val: CDF value F(a)
        debug_mode: Debug output flag
    
    Returns:
        Numerically stable Mills ratio
    """
    
    # Calculate denominator 1 - F(a)
    denominator = 1.0 - cdf_val
    
    # Case 1: Normal calculation is possible
    if denominator > 1e-15 and f_a > 1e-15:
        mills_ratio = f_a / denominator
        return mills_ratio
    
    # Case 2: Handling extreme cases
    # 2a: Approximation for large 'a' (right tail)
    if a > 5.0:
        # Asymptotic expansion of Mills ratio for t-distribution at large a: M(a) ≈ ν/(ν+a²) * 1/a
        asymptotic_mills = (nu_t / (nu_t + a**2)) * (1.0 / a)
        return asymptotic_mills
    
    # 2b: Handling small 'a' (left tail)
    elif a < -5.0:
        # In the left tail, 1-F(a) ≈ 1, so normal Mills ratio calculation
        if f_a > 1e-50:
            mills_ratio = f_a  # 1-F(a) ≈ 1
            return mills_ratio
        else:
            return 0.01  # Safe default value
    
    # 2c: Log-scale calculation for moderate values
    else:
        try:
            # Attempt calculation in log scale
            log_f = np.log(max(f_a, 1e-50))
            log_1_minus_F = np.log(max(denominator, 1e-50))
            log_mills = log_f - log_1_minus_F
            
            if log_mills > -50:  # exp(-50) is computable
                mills_ratio = np.exp(log_mills)
                return mills_ratio
        except:
            pass
    
    # Case 3: Fallback if all methods fail
    # Rational default value based on adoption probability
    if cdf_val > 0.5:  # High adoption probability
        return 1.0
    else:  # Low adoption probability
        return 0.1

@dataclass
class Params:
    """Parameter class - All values must be set from MAIN_CONFIG or INDIVIDUAL_CONFIG"""
    # True value and noise
    V: float                      # True technological value
    sigma_eps: float              # Standard deviation of signal noise

    # Normal-Inverse-Gamma Prior Distribution Parameters
    kappa0: float                 # Prior precision coefficient of the mean
    alpha0: float                 # Prior shape parameter for variance (must be > 1)
    beta0: float                  # Prior scale parameter for variance
    
    # Individual Differences - Initial mu heterogeneity
    mu0_mean: float               # Mean of prior mu distribution (avg initial belief)
    mu0_std: float                # Std dev of prior mu distribution (0 = identical)

    # Decision Parameters
    k: float                      # Information collection cost
    eta: float                    # Confidence parameter (DEPRECATED - use eta_mean for backward compatibility)
    eta_mean: float               # Mean of eta distribution (individual differences)
    eta_std: float                # Std dev of eta distribution
    O: float                      # Mean value of Old Tech (individual heterogeneity)
    O_std_coefficient: float      # Coefficient for O standard deviation (O_std = sigma_eps / O_std_coefficient)

    # Forced Signal Settings
    enable_forced_signals: bool   # Toggle forced signal feature
    force_signal_coefficient: float # Coefficient for diffusion rate
    force_signal_base_prob: float # Baseline forced signal probability

    # Simulation Settings
    n_agents: int                 # Number of agents
    T: int                        # Simulation period
    seed: int                     # Random seed


class AdoptionSimulation:
    """Simulation of new technology adoption"""

    def __init__(self, params: Params):
        self.p = params
        self.rng = np.random.default_rng(self.p.seed)
        
        n = self.p.n_agents
        
        # Prior distribution (introducing heterogeneity into each individual's mu0)
        if self.p.mu0_std > 0:
            # Sample individual initial mu0 from a normal distribution
            initial_mu_values = self.rng.normal(self.p.mu0_mean, self.p.mu0_std, size=n)
        else:
            # If no heterogeneity, everyone has the same value
            initial_mu_values = np.full(n, self.p.mu0_mean, dtype=float)
        
        # Store initial mu values (for analysis)
        self.initial_mu_values = initial_mu_values.copy()

        # Generate individual O values (value of Old Tech with heterogeneity)
        # O_std = sigma_eps / O_std_coefficient, uncorrelated with other individual differences
        O_std = self.p.sigma_eps / self.p.O_std_coefficient
        if O_std > 0:
            # Use separate random draws to ensure uncorrelated with mu0
            self.O_individual = self.rng.normal(self.p.O, O_std, size=n)
        else:
            self.O_individual = np.full(n, self.p.O, dtype=float)
        
        # Store initial O values (for analysis)
        self.initial_O_values = self.O_individual.copy()

        # Generate individual eta values (confidence parameter with heterogeneity)
        # Uncorrelated with other individual differences
        if self.p.eta_std > 0:
            self.eta_individual = self.rng.normal(self.p.eta_mean, self.p.eta_std, size=n)
            # Clip eta values to valid range (0, 1)
            self.eta_individual = np.clip(self.eta_individual, 0.01, 0.49)
        else:
            self.eta_individual = np.full(n, self.p.eta_mean, dtype=float)
        
        # Store initial eta values (for analysis)
        self.initial_eta_values = self.eta_individual.copy()

        # Normal-Inverse-Gamma Prior Distribution
        self.mu = initial_mu_values.copy()                  # Posterior mean (reflecting individual differences)
        self.kappa = np.full(n, self.p.kappa0, dtype=float) # Posterior precision coefficient of the mean
        self.alpha_nig = np.full(n, self.p.alpha0, dtype=float) # Posterior shape parameter for variance
        self.beta = np.full(n, self.p.beta0, dtype=float)   # Posterior scale parameter for variance
        self.n_obs = np.zeros(n, dtype=int)                 # Number of observations
        self.sum_x = np.zeros(n, dtype=float)               # Sum of signals
        self.sum_x2 = np.zeros(n, dtype=float)              # Sum of squared signals

        # State flags
        self.adopted = np.zeros(n, dtype=bool)
        self.gave_up = np.zeros(n, dtype=bool)  # Ceased collection (stopped considering)
        self.t_adopt = np.full(n, -1, dtype=int)
        self.t_stop = np.full(n, -1, dtype=int)

        # Variables for tracking forced signals
        self.forced_signals_received = np.zeros(n, dtype=int)  # Number of forced signals received per agent
        self.t_last_forced_signal = np.full(n, -1, dtype=int)  # Time of last forced signal reception

        # Log (No initial forced signals, so everyone starts as active)
        self.history = {
            "t": [0],
            "n_active": [int((~(self.adopted | self.gave_up)).sum())],
            "n_adopt_cum": [int(self.adopted.sum())],
            "n_stop_cum": [int(self.gave_up.sum())],
            "n_forced_signals": [0],  # Count of forced signals at each time step
        }
        
        # For individual tracking (none by default)
        self.tracked_agents = []
        self.agent_histories = {}
    
    def track_agents(self, agent_ids):
        """Start tracking specific agents"""
        self.tracked_agents = agent_ids
        for agent_id in agent_ids:
            # For Normal-Inverse-Gamma model
            self.agent_histories[agent_id] = {
                "times": [0],  # Include time 0 (initial state)
                "mu": [self.mu[agent_id]],
                "kappa": [self.kappa[agent_id]],
                "alpha": [self.alpha_nig[agent_id]], 
                "beta": [self.beta[agent_id]],
                "sigma_mean": [np.sqrt(self.beta[agent_id] / (self.alpha_nig[agent_id] - 1)) if self.alpha_nig[agent_id] > 1 else np.inf],
                "mu_credible_width": [2 * _t_ppf(0.975, 2*self.alpha_nig[agent_id]) * np.sqrt(self.beta[agent_id] / (self.alpha_nig[agent_id] * self.kappa[agent_id]))],
                "signals": [],  # List of (time, signal_value) tuples
                "forced_signals": [],  # List of (time, signal_value) tuples for forced signals
                "s_star": [],   # History of boundary signal values
                "expected_benefit": [],  # History of expected benefit
                "VS": [],  # History of Value of Signal
                "collection_decision": [],  # History of information collection decision
                "reactivations": [],  # List of times when reactivated
                "adopted": False,
                "adoption_time": -1,
                "gave_up": False,
                "stop_time": -1
            }

    def _observe_and_update(self, t: int, mask: np.ndarray):
        """Observe signals and perform Bayesian update"""
        if not np.any(mask):
            return
        
        # Generate observed signals
        n_masked = mask.sum()
        eps = self.rng.normal(loc=0.0, scale=self.p.sigma_eps, size=n_masked)
        S = self.p.V + eps
        
        # Record signals for tracked agents
        for agent_id in self.tracked_agents:
            if mask[agent_id]:
                idx_in_masked = np.where(np.flatnonzero(mask) == agent_id)[0]
                if len(idx_in_masked) > 0:
                    signal_value = S[idx_in_masked[0]]
                    self.agent_histories[agent_id]["signals"].append((t, signal_value))
        
        # Normal-Inverse-Gamma update
        self._update_normal_inverse_gamma(mask, S)
        
        # Record belief updates for tracked agents
        self._record_agent_updates(t, mask)

    def _update_normal_inverse_gamma(self, mask: np.ndarray, S: np.ndarray):
        """Update Normal-Inverse-Gamma posterior distribution"""
        masked_indices = np.flatnonzero(mask)
        
        for i, signal in enumerate(S):
            agent_idx = masked_indices[i]
            
            # Current parameters
            mu_n = self.mu[agent_idx]
            kappa_n = self.kappa[agent_idx]
            alpha_n = self.alpha_nig[agent_idx]  
            beta_n = self.beta[agent_idx]
            n = self.n_obs[agent_idx]
            
            # Update cumulative statistics
            self.n_obs[agent_idx] += 1
            self.sum_x[agent_idx] += signal
            self.sum_x2[agent_idx] += signal**2
            
            n_new = n + 1
            x_bar = self.sum_x[agent_idx] / n_new if n_new > 0 else signal
            
            # Update Normal-Inverse-Gamma parameters (corrected according to proposed model equations)
            kappa_new = kappa_n + 1
            mu_new = ((1 - 1 / kappa_new) * mu_n + (1.0 / kappa_new) * signal)
            alpha_new = alpha_n + 0.5
            
            # β update: β_{t,i} = β_{t-1,i} + (κ_{t-1,i})/(2κ_{t,i})(S_{t,i} - μ_{t-1,i})^2
            beta_new = beta_n + (kappa_n / (2 * kappa_new)) * (signal - mu_n)**2
            
            # Update parameters
            self.mu[agent_idx] = mu_new
            self.kappa[agent_idx] = kappa_new
            self.alpha_nig[agent_idx] = alpha_new
            self.beta[agent_idx] = beta_new

    def _record_agent_updates(self, t: int, mask: np.ndarray):
        """Record belief updates for tracked agents"""
        for agent_id in self.tracked_agents:
            if mask[agent_id]:
                self.agent_histories[agent_id]["mu"].append(self.mu[agent_id])
                self.agent_histories[agent_id]["kappa"].append(self.kappa[agent_id])
                self.agent_histories[agent_id]["alpha"].append(self.alpha_nig[agent_id])
                self.agent_histories[agent_id]["beta"].append(self.beta[agent_id])
                
                # Posterior mean of variance
                if self.alpha_nig[agent_id] > 1:
                    sigma_mean = np.sqrt(self.beta[agent_id] / (self.alpha_nig[agent_id] - 1))
                else:
                    sigma_mean = np.inf
                self.agent_histories[agent_id]["sigma_mean"].append(sigma_mean)
                
                # Credible interval width of the mean
                df = 2 * self.alpha_nig[agent_id]
                t_val = _t_ppf(0.975, df) if df > 0 else 1.96
                credible_width = 2 * t_val * np.sqrt(self.beta[agent_id] * (self.kappa[agent_id] + 1)/ (self.alpha_nig[agent_id] * self.kappa[agent_id]))
                self.agent_histories[agent_id]["mu_credible_width"].append(credible_width)
                
                self.agent_histories[agent_id]["times"].append(t)

    def _check_adoption(self, t: int, mask: np.ndarray):
        """Adoption determination"""
        if not np.any(mask):
            return
            
        # For Normal-Inverse-Gamma model: t-distribution based determination
        self._check_adoption_nig(t, mask)

    def _check_adoption_nig(self, t: int, mask: np.ndarray):
        """Adoption determination for N-IG model (t-distribution based per proposed model equations)"""
        idx = np.flatnonzero(mask)
        will_adopt = []
        
        for i in idx:
            # Adoption determination per proposed equations
            mu_now = self.mu[i]
            alpha_now = self.alpha_nig[i]
            beta_now = self.beta[i] 
            kappa_now = self.kappa[i]
            kappa_post = kappa_now + 1
            
            # Validity check for parameters
            if alpha_now > 0 and kappa_post > 0 and beta_now > 0:
                # Use individual eta value
                eta_i = self.eta_individual[i]
                
                # Correction: Use credible interval for the technological value itself
                # L_{1-η,i} = μ_{t,i} - t_{2α_{t,i}}^{-1}(1-η_i) × σ_{t,i} > c
                # Degrees of freedom
                df = 2 * alpha_now
                
                # (1-η_i) quantile of t-distribution (using individual eta)
                t_quantile = _t_ppf(1.0 - eta_i, df) if df > 0 else _norm_ppf(1.0 - eta_i)
                
                # Credible interval lower bound L_{1-η,i} (using standard deviation of the value itself)
                if alpha_now > 1:
                    sigma_post = np.sqrt(beta_now * kappa_post / (alpha_now * kappa_now))  # Std dev of value
                else:
                    sigma_post = np.sqrt(beta_now)  # Fallback
                L_lower = mu_now - t_quantile * sigma_post
                
                # Adoption decision: L_{1-η,i} > O_i (using individual O value)
                if L_lower > self.O_individual[i]:
                    will_adopt.append(i)
            # Do not adopt if parameters are invalid
        
        adopt_idx = np.array(will_adopt)
        if adopt_idx.size > 0:
            self.adopted[adopt_idx] = True
            self.t_adopt[adopt_idx] = t
            
            # Record adoption for tracked agents
            for agent_id in self.tracked_agents:
                if agent_id in adopt_idx:
                    self.agent_histories[agent_id]["adopted"] = True
                    self.agent_histories[agent_id]["adoption_time"] = t

    def _should_collect_more(self, mask: np.ndarray) -> np.ndarray:
        """Determine value of more information collection: N-IG model only"""
        if not np.any(mask):
            return np.zeros(0, dtype=bool)
            
        return self._should_collect_more_nig(mask)

    def _should_collect_more_nig(self, mask: np.ndarray) -> np.ndarray:
        """Information collection value determination for N-IG model (Revised version with debug outputs)"""
        idx = np.flatnonzero(mask)
        will_collect = []
        
        for i in idx:
            # Debug mode (Detailed output for tracked agents only)
            debug_mode = i in self.tracked_agents
            
            # Current parameters
            mu_t = self.mu[i]
            kappa_t = self.kappa[i] 
            alpha_t = self.alpha_nig[i]
            beta_t = self.beta[i]
            
            # Validity check
            if alpha_t <= 0 or kappa_t <= 0 or beta_t <= 0:
                will_collect.append(False)
                continue
                
            try:
                # Use individual eta value
                eta_i = self.eta_individual[i]
                
                # === Step 1: Calculate t-distribution quantile (q-value) ===
                # q = t^{-1}_{2α_t+1}(1-η_i)
                nu_for_q = 2 * alpha_t + 1
                q = _t_ppf(1.0 - eta_i, nu_for_q)
                
                # Get individual O value
                O_i = self.O_individual[i]
                
                # === Step 2: Calculate quadratic equation coefficients per equations (20)-(22) ===
                # A = 1 - (t^2_{2α_t+1}^{-1}(1-η))² × (κ_t + 2) × κ_t / (2(α_t + 0.5))
                A = 1.0 - (q**2 * (kappa_t + 2) * kappa_t) / (2 * (alpha_t + 0.5))
                
                # B = 2(μ_t - O_i)(κ_t + 1)
                B = 2 * (mu_t - O_i) * (kappa_t + 1)
                
                # C = (μ_t - O_i)²(κ_t + 1)² - (t^2_{2α_t+1}^{-1}(1-η))² × β_t × (κ_t + 1) × (κ_t + 2) / (α_t + 0.5)
                C = (mu_t - O_i)**2 * (kappa_t + 1)**2 - (q**2 * beta_t * (kappa_t + 1) * (kappa_t + 2)) / (alpha_t + 0.5)
                
                # === Step 3: Solve quadratic equation Aδ² + Bδ + C = 0 ===
                # where δ = s* - μ_t (equation 18)
                residual_tol = 1e-6  # tolerance for quadratic residual check
                if abs(A) < 1e-12:  # Linear equation (A = 0)
                    # Only proceed if μ_t - O_i > 0 (current belief is positive)
                    if mu_t - O_i > 0 and abs(B) > 1e-12:
                        delta_star = -C / B
                        # Quadratic residual check
                        residual = abs(A * (delta_star**2) + B * delta_star + C)
                        if residual > residual_tol:
                            print(f"[Error] Quadratic check failed (agent {i}): residual={residual:.3e}, delta={delta_star:.6f}, A={A:.3e}, B={B:.3e}, C={C:.3e}")
                        # Check constraint (16): μ_t + δ/(κ_t+1) - O_i > 0
                        if (delta_star / (kappa_t + 1) + mu_t - O_i) <= 0 or residual > residual_tol:
                            will_collect.append(False)
                            continue
                        deltas = [delta_star]
                    else:
                        # μ_t - O_i ≤ 0 or B = 0: no valid solution
                        will_collect.append(False)
                        continue
                else:
                    discriminant = B**2 - 4 * A * C
                    
                    # Discriminant = 0: single boundary solution but no value of information
                    if abs(discriminant) < 1e-12:
                        will_collect.append(False)
                        continue
                    
                    if discriminant < 0:
                        will_collect.append(False)
                        continue
                    
                    sqrt_disc = np.sqrt(discriminant)
                    delta1 = (-B + sqrt_disc) / (2 * A)
                    delta2 = (-B - sqrt_disc) / (2 * A)
                    
                    # Check constraint (16) and residual for both solutions: μ_t + δ/(κ_t+1) - O_i > 0
                    valid_deltas = []
                    for delta in [delta1, delta2]:
                        residual = abs(A * (delta**2) + B * delta + C)
                        if residual > residual_tol:
                            print(f"[Error] Quadratic check failed (agent {i}): residual={residual:.3e}, delta={delta:.6f}, A={A:.3e}, B={B:.3e}, C={C:.3e}")
                            continue
         
                        if (delta / (kappa_t + 1) + mu_t - O_i) > 0:
                            valid_deltas.append(delta)
                    
                    if len(valid_deltas) == 0:
                        will_collect.append(False)
                        continue
                    
                    deltas = valid_deltas
                
                # Convert δ to s* values
                s_stars = [mu_t + delta for delta in deltas]
                # === Step 4: Calculate Value of Signal (VS) using equations (29) or (31) ===
                nu_t = 2 * alpha_t + 1  # Updated to match 2α_t + 1 from new formula
                # τ = sqrt(β_t * (κ_t + 1)  / ((α_t + 0.5) * κ_t))
                tau = np.sqrt(beta_t * (kappa_t + 1)  / ((alpha_t + 0.5) * kappa_t))
                
                if tau <= 0 or nu_t <= 1:
                    will_collect.append(False)
                    continue
                
                # Calculate VS based on number of valid solutions
                if len(s_stars) == 1:
                    # Single solution case: equation (29)
                    s_star = s_stars[0]
                    z_star = (s_star - mu_t) / tau
                    
                    # VS = (μ_t - O_i)(1 - F_ν(z*)) + τ/κ_{t+1} * (ν+(z*)²)/(ν-1) * f_ν(z*)
                    cdf_z_star = _t_cdf(z_star, nu_t)
                    pdf_z_star = _t_pdf(z_star, nu_t)
                    
                    term1 = (mu_t - O_i) * (1.0 - cdf_z_star)
                    term2 = (tau / (kappa_t + 1)) * ((nu_t + z_star**2) / (nu_t - 1)) * pdf_z_star
                    
                    VS = term1 + term2
                    
                elif len(s_stars) == 2:
                    # Two solutions case: equation (31)
                    s1_star, s2_star = sorted(s_stars)  # s1* < s2*
                    z1_star = (s1_star - mu_t) / tau
                    z2_star = (s2_star - mu_t) / tau
                    
                    # VS = (μ_t - O_i)[F_ν(z2*) - F_ν(z1*)] + τ/κ_{t+1} * 1/(ν-1) * [...]
                    cdf_z1 = _t_cdf(z1_star, nu_t)
                    cdf_z2 = _t_cdf(z2_star, nu_t)
                    pdf_z1 = _t_pdf(z1_star, nu_t)
                    pdf_z2 = _t_pdf(z2_star, nu_t)
                    
                    term1 = (mu_t - O_i) * (cdf_z2 - cdf_z1)
                    term2 = (tau / (kappa_t + 1)) * (1.0 / (nu_t - 1)) * (
                        (nu_t + z1_star**2) * pdf_z1 - (nu_t + z2_star**2) * pdf_z2
                    )
                    
                    VS = term1 + term2
                    s_star = (s1_star + s2_star) / 2  # For recording purposes
                else:
                    will_collect.append(False)
                    continue
                
                # === Step 5: Calculate Value of Information ===
                # Value of Information = VS - info collection cost
                information_value = VS - self.p.k
                
                collect_decision = information_value > 0
                will_collect.append(collect_decision)
                
                # Record in history for tracked agents
                if i in self.tracked_agents:
                    if "s_star" not in self.agent_histories[i]:
                        self.agent_histories[i]["s_star"] = []
                        self.agent_histories[i]["expected_benefit"] = []
                        self.agent_histories[i]["collection_decision"] = []
                    if "VS" not in self.agent_histories[i]:
                        self.agent_histories[i]["VS"] = []
                    self.agent_histories[i]["s_star"].append(s_star)
                    self.agent_histories[i]["expected_benefit"].append(VS)
                    self.agent_histories[i]["VS"].append(VS)
                    self.agent_histories[i]["collection_decision"].append(collect_decision)
                    
            except (ValueError, ZeroDivisionError, OverflowError) as e:
                will_collect.append(False)
        
        result = np.zeros(mask.sum(), dtype=bool)
        for j, i in enumerate(idx):
            result[j] = will_collect[j] if j < len(will_collect) else False
        
        return result

    def step(self, t: int):
        """Execute one step at time t"""
        # Step 1: Reactivate stopped agents via forced signals
        received_forced_signal = np.zeros(self.p.n_agents, dtype=bool)
        if self.p.enable_forced_signals and t > 0:
            received_forced_signal = self._send_forced_signals(t)

        # People who haven't adopted yet and are still considering
        alive = ~(self.adopted | self.gave_up)
        if not np.any(alive):
            self._log(t)
            return

        # Adoption determination
        self._check_adoption(t, alive)

        # "Still alive" people, excluding those who just adopted
        alive = ~(self.adopted | self.gave_up)
        if not np.any(alive):
            self._log(t)
            return

        # Collect additional info?
        # Exclude agents who received forced signals this timestep from voluntary collection
        alive_for_voluntary = alive & (~received_forced_signal)
        collect_mask = np.zeros_like(alive)
        alive_idx = np.flatnonzero(alive_for_voluntary)
        will_collect = self._should_collect_more(alive_for_voluntary)
        if will_collect.size:
            collect_idx = alive_idx[will_collect]
            collect_mask[collect_idx] = True

        # Collectors observe and update, non-collectors stop considering
        if np.any(collect_mask):
            self._observe_and_update(t, collect_mask)

        stop_mask = alive & (~collect_mask) & (~received_forced_signal)
        if np.any(stop_mask):
            self.gave_up[stop_mask] = True
            self.t_stop[stop_mask] = t
            
            # Record stop for tracked agents
            for agent_id in self.tracked_agents:
                if stop_mask[agent_id]:
                    self.agent_histories[agent_id]["gave_up"] = True
                    self.agent_histories[agent_id]["stop_time"] = t

        self._log(t)

    def _send_forced_signals(self, t: int) -> np.ndarray:
        """Send forced signals to stopped agents with probability proportional to diffusion rate
        
        Returns:
            np.ndarray: Boolean mask indicating which agents received forced signals this timestep
        """
        # Initialize return mask
        received_forced_signal = np.zeros(self.p.n_agents, dtype=bool)
        
        # Calculate current diffusion rate
        adoption_rate = self.adopted.sum() / self.p.n_agents
        
        # Forced signal probability = baseline + diffusion rate × coefficient
        force_signal_prob = self.p.force_signal_base_prob + adoption_rate * self.p.force_signal_coefficient
        force_signal_prob = min(max(force_signal_prob, 0.0), 1.0)
        
        # Identify agents currently in "stopped consideration" state
        stopped_agents = self.gave_up & (~self.adopted)
        
        if not np.any(stopped_agents):
            return received_forced_signal  # Return empty mask if no stopped agents
        
        stopped_indices = np.flatnonzero(stopped_agents)
        n_stopped = len(stopped_indices)
        
        # Decide randomly whether each stopped agent receives a forced signal
        random_draws = self.rng.random(size=n_stopped)
        receive_signal_mask = random_draws < force_signal_prob
        
        if not np.any(receive_signal_mask):
            return received_forced_signal  # Return empty mask if no one receives a forced signal
        
        # Indices of agents receiving forced signals
        reactivated_indices = stopped_indices[receive_signal_mask]
        n_reactivated = len(reactivated_indices)
        
        # Mark agents who received forced signals
        received_forced_signal[reactivated_indices] = True
        
        # Generate forced signals (same as normal signals)
        eps = self.rng.normal(loc=0.0, scale=self.p.sigma_eps, size=n_reactivated)
        forced_signals = self.p.V + eps
        
        # Reactivate agents receiving forced signals
        self.gave_up[reactivated_indices] = False
        self.t_stop[reactivated_indices] = -1  # Reset stop time
        
        # Update forced signal reception history
        self.forced_signals_received[reactivated_indices] += 1
        self.t_last_forced_signal[reactivated_indices] = t
        
        # Signal observation and Bayesian update
        for i, signal in enumerate(forced_signals):
            agent_idx = reactivated_indices[i]
            
            # Record forced signal for tracked agents
            if agent_idx in self.tracked_agents:
                self.agent_histories[agent_idx]["forced_signals"].append((t, signal))
                self.agent_histories[agent_idx]["reactivations"].append(t)
                # Reset stop state
                self.agent_histories[agent_idx]["gave_up"] = False
                self.agent_histories[agent_idx]["stop_time"] = -1
            
            # Perform Bayesian update (individually)
            # Only Normal-Inverse-Gamma update
            self._update_single_agent_nig(agent_idx, signal)
        
        return received_forced_signal

    def _update_single_agent_nig(self, agent_idx: int, signal: float):
        """Perform Normal-Inverse-Gamma update for a single agent"""
        # Current parameters
        mu_n = self.mu[agent_idx]
        kappa_n = self.kappa[agent_idx]
        alpha_n = self.alpha_nig[agent_idx]  
        beta_n = self.beta[agent_idx]
        n = self.n_obs[agent_idx]
        
        # Update cumulative statistics
        self.n_obs[agent_idx] += 1
        self.sum_x[agent_idx] += signal
        self.sum_x2[agent_idx] += signal**2
        
        n_new = n + 1
        
        # Normal-Inverse-Gamma parameter updates
        kappa_new = kappa_n + 1
        mu_new = ((1 - 1 / kappa_new) * mu_n + (1.0 / kappa_new) * signal)
        alpha_new = alpha_n + 0.5
        beta_new = beta_n + (kappa_n / (2 * kappa_new)) * (signal - mu_n)**2
        
        # Update parameters
        self.mu[agent_idx] = mu_new
        self.kappa[agent_idx] = kappa_new
        self.alpha_nig[agent_idx] = alpha_new
        self.beta[agent_idx] = beta_new

    def _log(self, t: int):
        # Record forced signals
        n_forced_this_period = 0
        if hasattr(self, 'forced_signals_received'):
            # Count agents receiving forced signals this period
            forced_this_period = (self.t_last_forced_signal == t)
            n_forced_this_period = int(forced_this_period.sum())
        
        self.history["t"].append(t)
        self.history["n_active"].append(int((~(self.adopted | self.gave_up)).sum()))
        self.history["n_adopt_cum"].append(int(self.adopted.sum()))
        self.history["n_stop_cum"].append(int(self.gave_up.sum()))
        self.history["n_forced_signals"].append(n_forced_this_period)

    def run(self) -> Dict[str, np.ndarray]:
        for t in range(1, self.p.T + 1):
            # Early exit if everyone has finalized (adopted or stopped)
            if not np.any(~(self.adopted | self.gave_up)):
                break
            self.step(t)

        # Output of Normal-Inverse-Gamma model
        # Calculate posterior mean of variance
        sigma_means = np.where(self.alpha_nig > 1, 
                             np.sqrt(self.beta / (self.alpha_nig - 1)), 
                             np.inf)
        return {
            "mu": self.mu.copy(),
            "kappa": self.kappa.copy(),
            "alpha_nig": self.alpha_nig.copy(),  # N-IG alpha parameter
            "beta": self.beta.copy(),
            "sigma_mean": sigma_means,  # Posterior mean of variance
            "adopted": self.adopted.copy(),
            "gave_up": self.gave_up.copy(),
            "t_adopt": self.t_adopt.copy(),
            "t_stop": self.t_stop.copy(),
            "history": {k: np.array(v) for k, v in self.history.items()},
            "model_type": "normal_inverse_gamma"
        }


# =============================================================================
# [Visualization Functions]
# =============================================================================

def setup_plot_style():
    """Configure matplotlib for beautiful scientific plots"""
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans', 'Calibri']
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 9
    plt.rcParams['figure.titlesize'] = 14
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['figure.facecolor'] = 'white'


def visualize_adoption_dynamics():
    """Visualize technology adoption dynamics - Publication quality figure"""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, FuncFormatter
    
    print("Analyzing time-series adoption dynamics (Rational Inattention Model)...")
    
    # =========================================================================
    # Publication-quality plot style settings
    # =========================================================================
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
    
    # Run simulations (average over multiple runs)
    analysis_config = MAIN_CONFIG.copy()
    params = Params(**analysis_config)
    total_agents = params.n_agents
    n_runs = 3
    
    adoption_rate_runs = []
    instantaneous_rate_runs = []
    times = None
    
    for run_idx in range(n_runs):
        run_params = Params(**analysis_config)
        run_params.seed = params.seed + run_idx
        sim = AdoptionSimulation(run_params)
        out = sim.run()
        
        hist = out["history"]
        run_times = np.array(hist["t"])
        n_adopt_cum = np.array(hist["n_adopt_cum"])
        
        if times is None:
            times = run_times
        else:
            min_len = min(len(times), len(run_times))
            times = times[:min_len]
            run_times = run_times[:min_len]
            n_adopt_cum = n_adopt_cum[:min_len]
        
        # Adoption rate (fraction)
        adoption_rate = n_adopt_cum / total_agents
        
        # Instantaneous adoption rate (new adopters per period)
        new_adopters = np.diff(n_adopt_cum, prepend=0)
        instantaneous_rate = new_adopters / total_agents
        
        adoption_rate_runs.append(adoption_rate[:len(times)])
        instantaneous_rate_runs.append(instantaneous_rate[:len(times)])
    
    adoption_rate_avg = np.mean(np.vstack(adoption_rate_runs), axis=0)
    instantaneous_rate_avg = np.mean(np.vstack(instantaneous_rate_runs), axis=0)
    
    # =========================================================================
    # Create publication-quality figure (single panel)
    # =========================================================================
    fig, ax1 = plt.subplots(1, 1, figsize=(6.5, 4.2))
    
    # Color scheme - professional grayscale with accent
    color_main = '#2c3e50'      # Dark blue-gray
    color_fill = '#3498db'      # Professional blue
    color_accent = '#e74c3c'    # Accent red for markers
    
    # -------------------------------------------------------------------------
    # Panel (a): Cumulative Adoption Rate (S-curve)
    # -------------------------------------------------------------------------
    
    # Main S-curve line
    ax1.plot(times, adoption_rate_avg * 100, 
             color=color_main, linewidth=2.0, solid_capstyle='round')
    
    # Light fill under curve
    ax1.fill_between(times, 0, adoption_rate_avg * 100, 
                     color=color_fill, alpha=0.15)
    
    # Mark peak adoption time on cumulative curve
    peak_idx = int(np.argmax(instantaneous_rate_avg))
    peak_time = times[peak_idx]
    peak_rate_cum = adoption_rate_avg[peak_idx] * 100
    
    # Horizontal/vertical guide lines to peak point
    ax1.hlines(peak_rate_cum, 0, peak_time,
              colors='gray', linestyles=':', linewidth=0.8, alpha=0.7)
    ax1.vlines(peak_time, 0, peak_rate_cum,
              colors='gray', linestyles=':', linewidth=0.8, alpha=0.7)
    
    # Peak marker
    ax1.scatter([peak_time], [peak_rate_cum],
               color=color_accent, s=50, zorder=5, edgecolors='white', linewidths=0.5)
    
    # Annotate peak
    ax1.annotate(f'Peak adoption rate: {peak_rate_cum:.1f}%',
                xy=(peak_time, peak_rate_cum),
                xytext=(peak_time + times[-1]*0.12, min(peak_rate_cum + 12, 98)),
                fontsize=10,
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.8),
                ha='left', va='top')
    
    # Axis labels
    ax1.set_xlabel('Time Period ($t$)', fontsize=13)
    ax1.set_ylabel('Cumulative Adoption Rate (%)', fontsize=13)
    
    # Axis limits and ticks
    ax1.set_xlim(0, times[-1])
    ax1.set_ylim(0, 105)
    ax1.yaxis.set_major_locator(MultipleLocator(20))
    
    # Panel label
    ax1.text(-0.12, 1.05, '(a)', transform=ax1.transAxes, 
             fontsize=14, fontweight='bold', va='top')
    
    # =========================================================================
    # Final adjustments
    # =========================================================================
    plt.tight_layout()
    plt.subplots_adjust()
    
    # Save figure in multiple formats for publication
    for fmt in ['png', 'pdf', 'eps']:
        filename = f'adoption_dynamics.{fmt}'
        dpi = 600 if fmt == 'png' else None
        plt.savefig(filename, dpi=dpi, bbox_inches='tight', 
                   facecolor='white', edgecolor='none', format=fmt)
    print(f"\nFigures saved: adoption_dynamics.png, .pdf, .eps")
    
    plt.show()
    plt.pause(0.1)
    
    # =========================================================================
    # Statistical summary
    # =========================================================================
    total_agents = params.n_agents
    final_adoption_rate = adoption_rate_avg[-1]
    
    # Find time to reach key milestones (average curve)
    t_10 = times[np.where(adoption_rate_avg >= 0.10)[0][0]] if adoption_rate_avg[-1] >= 0.10 else None
    t_50 = times[np.where(adoption_rate_avg >= 0.50)[0][0]] if adoption_rate_avg[-1] >= 0.50 else None
    t_90 = times[np.where(adoption_rate_avg >= 0.90)[0][0]] if adoption_rate_avg[-1] >= 0.90 else None
    
    print("\n" + "="*60)
    print("ADOPTION DYNAMICS SUMMARY (Rational Inattention Model)")
    print("="*60)
    print(f"  Simulation period: T = {params.T}")
    print(f"  Number of agents: N = {total_agents:,}")
    print(f"  Runs averaged: {n_runs}")
    print(f"  Final adoption rate (avg): {final_adoption_rate:.1%}")
    print(f"  Peak adoption rate: {peak_rate_cum:.1f}%")
    if t_10: print(f"  Time to 10% adoption: t = {t_10}")
    if t_50: print(f"  Time to 50% adoption: t = {t_50}")
    if t_90: print(f"  Time to 90% adoption: t = {t_90}")
    print("="*60)


def visualize_adoption_dynamics_bass():
    """Visualize Bass Model adoption dynamics - Publication quality figure"""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    
    print("Analyzing time-series adoption dynamics (Bass Model)...")
    
    # =========================================================================
    # Publication-quality plot style settings
    # =========================================================================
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
    
    # Run simulations (average over multiple runs)
    n_runs = 10
    bass_p = BASS_CONFIG["p"]
    bass_q = BASS_CONFIG["q"]
    bass_m = BASS_CONFIG["m"]
    bass_T = BASS_CONFIG["T"]
    
    adoption_rate_runs = []
    instantaneous_rate_runs = []
    times = None
    
    for run_idx in range(n_runs):
        sim = BassSimulation(p=bass_p, q=bass_q, m=bass_m, T=bass_T, 
                            seed=BASS_CONFIG["seed"] + run_idx)
        out = sim.run()
        
        run_times = np.array(out["times"])
        n_adopt_cum = np.array(out["n_adopt_cum"])
        adoption_rate = np.array(out["adoption_rate"])
        
        if times is None:
            times = run_times
        else:
            min_len = min(len(times), len(run_times))
            times = times[:min_len]
            n_adopt_cum = n_adopt_cum[:min_len]
            adoption_rate = adoption_rate[:min_len]
        
        # Instantaneous adoption rate (new adopters per period)
        new_adopters = np.diff(n_adopt_cum, prepend=0)
        instantaneous_rate = new_adopters / bass_m
        
        adoption_rate_runs.append(adoption_rate[:len(times)])
        instantaneous_rate_runs.append(instantaneous_rate[:len(times)])
    
    adoption_rate_avg = np.mean(np.vstack(adoption_rate_runs), axis=0)
    instantaneous_rate_avg = np.mean(np.vstack(instantaneous_rate_runs), axis=0)
    
    # =========================================================================
    # Create publication-quality figure (single panel)
    # =========================================================================
    fig, ax1 = plt.subplots(1, 1, figsize=(6.5, 4.2))
    
    # Color scheme - professional grayscale with accent
    color_main = '#2c3e50'      # Dark blue-gray
    color_fill = '#3498db'      # Professional blue
    color_accent = '#e74c3c'    # Accent red for markers
    
    # -------------------------------------------------------------------------
    # Panel (a): Cumulative Adoption Rate (S-curve)
    # -------------------------------------------------------------------------
    
    # Main S-curve line
    ax1.plot(times, adoption_rate_avg * 100, 
             color=color_main, linewidth=2.0, solid_capstyle='round')
    
    # Light fill under curve
    ax1.fill_between(times, 0, adoption_rate_avg * 100, 
                     color=color_fill, alpha=0.15)
    
    # Mark peak adoption time on cumulative curve
    peak_idx = int(np.argmax(instantaneous_rate_avg))
    peak_time = times[peak_idx]
    peak_rate_cum = adoption_rate_avg[peak_idx] * 100
    
    # Horizontal/vertical guide lines to peak point
    ax1.hlines(peak_rate_cum, 0, peak_time,
              colors='gray', linestyles=':', linewidth=0.8, alpha=0.7)
    ax1.vlines(peak_time, 0, peak_rate_cum,
              colors='gray', linestyles=':', linewidth=0.8, alpha=0.7)
    
    # Peak marker
    ax1.scatter([peak_time], [peak_rate_cum],
               color=color_accent, s=50, zorder=5, edgecolors='white', linewidths=0.5)
    
    # Annotate peak
    ax1.annotate(f'Peak adoption rate: {peak_rate_cum:.1f}%',
                xy=(peak_time, peak_rate_cum),
                xytext=(peak_time + times[-1]*0.12, min(peak_rate_cum + 12, 98)),
                fontsize=10,
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.8),
                ha='left', va='top')
    
    # Axis labels
    ax1.set_xlabel('Time Period ($t$)', fontsize=13)
    ax1.set_ylabel('Cumulative Adoption Rate (%)', fontsize=13)
    
    # Axis limits and ticks
    ax1.set_xlim(0, times[-1])
    ax1.set_ylim(0, 105)
    ax1.yaxis.set_major_locator(MultipleLocator(20))
    
    # Panel label
    ax1.text(-0.12, 1.05, '(a)', transform=ax1.transAxes, 
             fontsize=14, fontweight='bold', va='top')
    
    # =========================================================================
    # Final adjustments
    # =========================================================================
    plt.tight_layout()
    plt.subplots_adjust()
    
    # Save figure in multiple formats for publication
    for fmt in ['png', 'pdf', 'eps']:
        filename = f'adoption_dynamics_bass.{fmt}'
        dpi = 600 if fmt == 'png' else None
        plt.savefig(filename, dpi=dpi, bbox_inches='tight', 
                   facecolor='white', edgecolor='none', format=fmt)
    print(f"\nFigures saved: adoption_dynamics_bass.png, .pdf, .eps")
    
    plt.show()
    plt.pause(0.1)
    
    # =========================================================================
    # Statistical summary
    # =========================================================================
    final_adoption_rate = adoption_rate_avg[-1]
    
    # Find time to reach key milestones (average curve)
    t_10 = times[np.where(adoption_rate_avg >= 0.10)[0][0]] if adoption_rate_avg[-1] >= 0.10 else None
    t_50 = times[np.where(adoption_rate_avg >= 0.50)[0][0]] if adoption_rate_avg[-1] >= 0.50 else None
    t_90 = times[np.where(adoption_rate_avg >= 0.90)[0][0]] if adoption_rate_avg[-1] >= 0.90 else None
    
    print("\n" + "="*60)
    print("ADOPTION DYNAMICS SUMMARY (Bass Model)")
    print("="*60)
    print(f"  Simulation period: T = {bass_T}")
    print(f"  Market size: m = {bass_m:,}")
    print(f"  Innovation coefficient: p = {bass_p}")
    print(f"  Imitation coefficient: q = {bass_q}")
    print(f"  Runs averaged: {n_runs}")
    print(f"  Final adoption rate (avg): {final_adoption_rate:.1%}")
    print(f"  Peak adoption rate: {peak_rate_cum:.1f}%")
    if t_10: print(f"  Time to 10% adoption: t = {t_10}")
    if t_50: print(f"  Time to 50% adoption: t = {t_50}")
    if t_90: print(f"  Time to 90% adoption: t = {t_90}")
    print("="*60)


def visualize_adoption_dynamics_comparison():
    """Visualize technology adoption dynamics - Side-by-side comparison of both models"""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, FuncFormatter
    
    print("Creating side-by-side comparison figure...")
    
    # =========================================================================
    # Publication-quality plot style settings
    # =========================================================================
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
    
    # Color scheme - professional grayscale with accent
    color_main = '#2c3e50'      # Dark blue-gray
    color_fill = '#3498db'      # Professional blue
    color_accent = '#e74c3c'    # Accent red for markers
    
    # =========================================================================
    # BEAM data
    # =========================================================================
    print("  Calculating BEAM...")
    analysis_config = MAIN_CONFIG.copy()
    params = Params(**analysis_config)
    total_agents = params.n_agents
    n_runs = 100############################################################################################
    
    ri_adoption_rate_runs = []
    ri_instantaneous_rate_runs = []
    ri_times = None
    
    for run_idx in range(n_runs):
        run_params = Params(**analysis_config)
        run_params.seed = params.seed + run_idx
        sim = AdoptionSimulation(run_params)
        out = sim.run()
        
        hist = out["history"]
        run_times = np.array(hist["t"])
        n_adopt_cum = np.array(hist["n_adopt_cum"])
        
        if ri_times is None:
            ri_times = run_times
        else:
            min_len = min(len(ri_times), len(run_times))
            ri_times = ri_times[:min_len]
            run_times = run_times[:min_len]
            n_adopt_cum = n_adopt_cum[:min_len]
        
        # Adoption rate (fraction)
        adoption_rate = n_adopt_cum / total_agents
        
        # Instantaneous adoption rate (new adopters per period)
        new_adopters = np.diff(n_adopt_cum, prepend=0)
        instantaneous_rate = new_adopters / total_agents
        
        ri_adoption_rate_runs.append(adoption_rate[:len(ri_times)])
        ri_instantaneous_rate_runs.append(instantaneous_rate[:len(ri_times)])
    
    ri_adoption_rate_avg = np.mean(np.vstack(ri_adoption_rate_runs), axis=0)
    ri_instantaneous_rate_avg = np.mean(np.vstack(ri_instantaneous_rate_runs), axis=0)
    
    # =========================================================================
    # Bass Model data
    # =========================================================================
    print("  Calculating Bass Model...")
    bass_p = BASS_CONFIG["p"]
    bass_q = BASS_CONFIG["q"]
    bass_m = BASS_CONFIG["m"]
    bass_T = BASS_CONFIG["T"]
    
    bass_adoption_rate_runs = []
    bass_instantaneous_rate_runs = []
    bass_times = None
    
    for run_idx in range(n_runs):
        sim = BassSimulation(p=bass_p, q=bass_q, m=bass_m, T=bass_T, 
                            seed=BASS_CONFIG["seed"] + run_idx)
        out = sim.run()
        
        run_times = np.array(out["times"])
        n_adopt_cum = np.array(out["n_adopt_cum"])
        adoption_rate = np.array(out["adoption_rate"])
        
        if bass_times is None:
            bass_times = run_times
        else:
            min_len = min(len(bass_times), len(run_times))
            bass_times = bass_times[:min_len]
            n_adopt_cum = n_adopt_cum[:min_len]
            adoption_rate = adoption_rate[:min_len]
        
        # Instantaneous adoption rate (new adopters per period)
        new_adopters = np.diff(n_adopt_cum, prepend=0)
        instantaneous_rate = new_adopters / bass_m
        
        bass_adoption_rate_runs.append(adoption_rate[:len(bass_times)])
        bass_instantaneous_rate_runs.append(instantaneous_rate[:len(bass_times)])
    
    bass_adoption_rate_avg = np.mean(np.vstack(bass_adoption_rate_runs), axis=0)
    bass_instantaneous_rate_avg = np.mean(np.vstack(bass_instantaneous_rate_runs), axis=0)
    
    # =========================================================================
    # Create side-by-side comparison figure
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # =========================================================================
    # Left panel (a): BEAM
    # =========================================================================
    
    # Main S-curve line
    ax1.plot(ri_times, ri_adoption_rate_avg * 100, 
             color=color_main, linewidth=2.0, solid_capstyle='round')
    
    # Light fill under curve
    ax1.fill_between(ri_times, 0, ri_adoption_rate_avg * 100, 
                     color=color_fill, alpha=0.15)
    
    # Mark peak adoption time
    ri_peak_idx = int(np.argmax(ri_instantaneous_rate_avg))
    ri_peak_time = ri_times[ri_peak_idx]
    ri_peak_rate_cum = ri_adoption_rate_avg[ri_peak_idx] * 100
    
    # Horizontal/vertical guide lines to peak point
    ax1.hlines(ri_peak_rate_cum, 0, ri_peak_time,
              colors='gray', linestyles=':', linewidth=0.8, alpha=0.7)
    ax1.vlines(ri_peak_time, 0, ri_peak_rate_cum,
              colors='gray', linestyles=':', linewidth=0.8, alpha=0.7)
    
    # Peak marker
    ax1.scatter([ri_peak_time], [ri_peak_rate_cum],
               color=color_accent, s=50, zorder=5, edgecolors='white', linewidths=0.5)
    
    # Annotate peak
    ax1.annotate(f'Peak: {ri_peak_rate_cum:.1f}%',
                xy=(ri_peak_time, ri_peak_rate_cum),
                xytext=(ri_peak_time + ri_times[-1]*0.12, min(ri_peak_rate_cum + 12, 98)),
                fontsize=10,
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.8),
                ha='left', va='top')
    
    # Axis labels and formatting
    ax1.set_xlabel('Time Step ($t$)', fontsize=13)
    ax1.set_ylabel('Cumulative Adoption Rate (%)', fontsize=13)
    ax1.set_title('BEAM', fontsize=16, fontweight='bold')
    ax1.set_xlim(0, ri_times[-1])
    ax1.set_ylim(0, 105)
    ax1.yaxis.set_major_locator(MultipleLocator(20))
    
    # Panel label
    ax1.text(-0.13, 1.05, '(a)', transform=ax1.transAxes, 
             fontsize=18, fontweight='bold', va='top')
    
    # =========================================================================
    # Right panel (b): Bass Model
    # =========================================================================
    
    # Main S-curve line
    ax2.plot(bass_times, bass_adoption_rate_avg * 100, 
             color=color_main, linewidth=2.0, solid_capstyle='round')
    
    # Light fill under curve
    ax2.fill_between(bass_times, 0, bass_adoption_rate_avg * 100, 
                     color=color_fill, alpha=0.15)
    
    # Mark peak adoption time
    bass_peak_idx = int(np.argmax(bass_instantaneous_rate_avg))
    bass_peak_time = bass_times[bass_peak_idx]
    bass_peak_rate_cum = bass_adoption_rate_avg[bass_peak_idx] * 100
    
    # Horizontal/vertical guide lines to peak point
    ax2.hlines(bass_peak_rate_cum, 0, bass_peak_time,
              colors='gray', linestyles=':', linewidth=0.8, alpha=0.7)
    ax2.vlines(bass_peak_time, 0, bass_peak_rate_cum,
              colors='gray', linestyles=':', linewidth=0.8, alpha=0.7)
    
    # Peak marker
    ax2.scatter([bass_peak_time], [bass_peak_rate_cum],
               color=color_accent, s=50, zorder=5, edgecolors='white', linewidths=0.5)
    
    # Annotate peak
    ax2.annotate(f'Peak: {bass_peak_rate_cum:.1f}%',
                xy=(bass_peak_time, bass_peak_rate_cum),
                xytext=(bass_peak_time + bass_times[-1]*0.12, min(bass_peak_rate_cum + 12, 98)),
                fontsize=10,
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.8),
                ha='left', va='top')
    
    # Axis labels and formatting
    ax2.set_xlabel('Time Step ($t$)', fontsize=13)
    ax2.set_ylabel('Cumulative Adoption Rate (%)', fontsize=13)
    ax2.set_title('Bass Model', fontsize=16, fontweight='bold')
    ax2.set_xlim(0, bass_times[-1])
    ax2.set_ylim(0, 105)
    ax2.yaxis.set_major_locator(MultipleLocator(20))
    
    # Panel label
    ax2.text(-0.13, 1.05, '(b)', transform=ax2.transAxes, 
             fontsize=18, fontweight='bold', va='top')
    
    # =========================================================================
    # Final adjustments
    # =========================================================================
    plt.tight_layout()
    
    # Save figure in multiple formats for publication
    for fmt in ['png', 'pdf', 'eps']:
        filename = f'adoption_dynamics_comparison.{fmt}'
        dpi = 600 if fmt == 'png' else None
        plt.savefig(filename, dpi=dpi, bbox_inches='tight', 
                   facecolor='white', edgecolor='none', format=fmt)
    print(f"\nComparison figure saved: adoption_dynamics_comparison.png, .pdf, .eps")
    
    plt.show()
    plt.pause(0.1)
    
    # =========================================================================
    # Comparison summary
    # =========================================================================
    print("\n" + "="*80)
    print("MODEL COMPARISON SUMMARY")
    print("="*80)
    print("\nBEAM:")
    print(f"  Final adoption rate: {ri_adoption_rate_avg[-1]:.1%}")
    print(f"  Peak adoption rate: {ri_peak_rate_cum:.1f}% (at t={ri_peak_time})")
    print(f"  Runs averaged: {n_runs}")
    
    print("\nBASS MODEL:")
    print(f"  Final adoption rate: {bass_adoption_rate_avg[-1]:.1%}")
    print(f"  Peak adoption rate: {bass_peak_rate_cum:.1f}% (at t={bass_peak_time})")
    print(f"  Innovation coeff (p): {bass_p}, Imitation coeff (q): {bass_q}")
    print(f"  Runs averaged: {n_runs}")
    
    print("\nDIFFERENCES:")
    peak_diff = ri_peak_rate_cum - bass_peak_rate_cum
    peak_time_diff = ri_peak_time - bass_peak_time
    print(f"  Peak rate difference: {peak_diff:+.1f}% (RI vs Bass)")
    print(f"  Peak time difference: {peak_time_diff:+.0f} periods (RI vs Bass)")
    print("="*80)


# =============================================================================
# [Main Execution Function]
# =============================================================================

def visualize_adoption_dynamics_overlay():
    """Visualize both models overlaid on the same graph - No peak markers"""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    
    print("Creating overlay comparison figure...")
    
    # =========================================================================
    # Publication-quality plot style settings
    # =========================================================================
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif', 'Georgia'],
        'font.size': 11,
        'axes.labelsize': 13,
        'axes.titlesize': 14,
        'axes.linewidth': 1.2,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.major.size': 5,
        'ytick.major.size': 5,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'legend.fontsize': 11,
        'legend.frameon': True,
        'legend.fancybox': False,
        'legend.edgecolor': 'gray',
        'legend.framealpha': 0.9,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'savefig.edgecolor': 'white',
        'axes.grid': False,
        'mathtext.fontset': 'stix',
    })
    
    # Color scheme
    color_beam = '#e74c3c'      # Red for BEAM
    color_bass = '#3498db'      # Blue for Bass
    
    # =========================================================================
    # BEAM data
    # =========================================================================
    print("  Calculating BEAM...")
    analysis_config = MAIN_CONFIG.copy()
    params = Params(**analysis_config)
    total_agents = params.n_agents
    n_runs = 100
    
    ri_adoption_rate_runs = []
    ri_instantaneous_rate_runs = []
    ri_times = None
    
    for run_idx in range(n_runs):
        run_params = Params(**analysis_config)
        run_params.seed = params.seed + run_idx
        sim = AdoptionSimulation(run_params)
        out = sim.run()
        
        hist = out["history"]
        run_times = np.array(hist["t"])
        n_adopt_cum = np.array(hist["n_adopt_cum"])
        
        if ri_times is None:
            ri_times = run_times
        else:
            min_len = min(len(ri_times), len(run_times))
            ri_times = ri_times[:min_len]
        
        adoption_rate = n_adopt_cum / total_agents
        ri_adoption_rate_runs.append(adoption_rate[:len(ri_times)])
        
        # Instantaneous adoption rate (new adopters per period)
        new_adopters = np.diff(n_adopt_cum, prepend=0)
        instantaneous_rate = new_adopters / total_agents
        ri_instantaneous_rate_runs.append(instantaneous_rate[:len(ri_times)])
    
    ri_adoption_rate_avg = np.mean(np.vstack(ri_adoption_rate_runs), axis=0)
    ri_instantaneous_rate_avg = np.mean(np.vstack(ri_instantaneous_rate_runs), axis=0)
    
    # =========================================================================
    # Bass Model data
    # =========================================================================
    print("  Calculating Bass Model...")
    bass_p = BASS_CONFIG["p"]
    bass_q = BASS_CONFIG["q"]
    bass_m = BASS_CONFIG["m"]
    bass_T = BASS_CONFIG["T"]
    
    bass_adoption_rate_runs = []
    bass_instantaneous_rate_runs = []
    bass_times = None
    
    for run_idx in range(n_runs):
        sim = BassSimulation(p=bass_p, q=bass_q, m=bass_m, T=bass_T, 
                            seed=BASS_CONFIG["seed"] + run_idx)
        out = sim.run()
        
        run_times = np.array(out["times"])
        n_adopt_cum = np.array(out["n_adopt_cum"])
        adoption_rate = np.array(out["adoption_rate"])
        
        if bass_times is None:
            bass_times = run_times
        else:
            min_len = min(len(bass_times), len(run_times))
            bass_times = bass_times[:min_len]
        
        bass_adoption_rate_runs.append(adoption_rate[:len(bass_times)])
        
        # Instantaneous adoption rate (new adopters per period)
        new_adopters = np.diff(n_adopt_cum, prepend=0)
        instantaneous_rate = new_adopters / bass_m
        bass_instantaneous_rate_runs.append(instantaneous_rate[:len(bass_times)])
    
    bass_adoption_rate_avg = np.mean(np.vstack(bass_adoption_rate_runs), axis=0)
    bass_instantaneous_rate_avg = np.mean(np.vstack(bass_instantaneous_rate_runs), axis=0)
    
    # =========================================================================
    # Create overlay figure
    # =========================================================================
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    
    # Plot BEAM
    ax.plot(ri_times, ri_adoption_rate_avg * 100, 
            color=color_beam, linewidth=2.5, solid_capstyle='round',
            label='BEAM', alpha=0.9)
    
    # Plot Bass Model
    ax.plot(bass_times, bass_adoption_rate_avg * 100, 
            color=color_bass, linewidth=2.5, solid_capstyle='round',
            label='Bass Model', alpha=0.9)
    
    # Axis labels and formatting
    ax.set_xlabel('Time Step ($t$)', fontsize=14)
    ax.set_ylabel('Cumulative Adoption Rate (%)', fontsize=14)

    # Determine common x-axis range
    max_time = max(ri_times[-1], bass_times[-1])
    ax.set_xlim(0, max_time)
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    
    # Legend
    ax.legend(loc='lower right', fontsize=12)
    
    # =========================================================================
    # Save figure
    # =========================================================================
    plt.tight_layout()
    
    for fmt in ['png', 'pdf', 'eps']:
        filename = f'adoption_dynamics_overlay.{fmt}'
        dpi = 600 if fmt == 'png' else None
        plt.savefig(filename, dpi=dpi, bbox_inches='tight', 
                   facecolor='white', edgecolor='none', format=fmt)
    print(f"\nOverlay figure saved: adoption_dynamics_overlay.png, .pdf, .eps")
    
    plt.show()
    plt.pause(0.1)
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "="*80)
    print("OVERLAY COMPARISON SUMMARY")
    print("="*80)
    print(f"\nBEAM - Final adoption rate: {ri_adoption_rate_avg[-1]:.1%}")
    print(f"Bass Model - Final adoption rate: {bass_adoption_rate_avg[-1]:.1%}")
    print(f"Runs averaged: {n_runs}")
    print("="*80)


def main():
    """Main execution function - performs various analyses sequentially"""
    print("="*80)
    print("[Rational Inattention Analysis using Normal-Inverse-Gamma Model]")
    print("="*80)
    
    # Parameter display
    params = get_main_params()
    print(f"\n[Used Parameters]")
    print(f"  Model: Normal-Inverse-Gamma (Unknown Variance)")
    print(f"  True Value V = {params.V}")
    print(f"  Signal Noise σ_ε = {params.sigma_eps}")
    print(f"  Value of Old Tech O = {params.O}")
    print(f"  Info Collection Cost k = {params.k}")
    print(f"  Confidence Parameter η = {params.eta} (Credible Interval: {(1-params.eta)*100:.0f}%)")
    
    print(f"  Prior Distribution: μ₀={params.mu0_mean}, κ₀={params.kappa0}, α₀={params.alpha0}, β₀={params.beta0}")
    
    print(f"  Simulation: {params.n_agents} agents × {params.T} periods")
    
    try:
        # 1. Execute main simulation
        print(f"\n" + "="*60)
        print("[1. Executing Main Simulation]")
        print("="*60)
        
        sim = AdoptionSimulation(params)
        out = sim.run()
        
        print(f"Simulation Complete!")
        print(f"  Final Adoption Rate: {out['adopted'].mean():.1%} ({out['adopted'].sum()} agents)")
        print(f"  Final Attrition Rate: {out['gave_up'].mean():.1%} ({out['gave_up'].sum()} agents)")
        print(f"  Ongoing Consideration: {(~(out['adopted'] | out['gave_up'])).mean():.1%} ({(~(out['adopted'] | out['gave_up'])).sum()} agents)")
        
        # 2. Overlay Comparison Figure
        print("\nCreating overlay comparison figure...")
        visualize_adoption_dynamics_overlay()
        input("Overlay figure displayed. Press Enter to close...")
        
        print("\nAnalysis Complete!")
        
        # Keep figure windows open
        print("\nPlease close the figure windows or press Ctrl+C in this terminal to exit.")
        try:
            plt.show(block=True)  # Keep all figures displayed
        except KeyboardInterrupt:
            print("Terminating program.")
        
    except KeyboardInterrupt:
        print("\n\nInterrupted.")
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()


# =============================================================================
# [Entry Point]
# =============================================================================

if __name__ == "__main__":
    main()