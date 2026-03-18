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
    "mu0_mean": 0,               # Mean of prior mu distribution (average of individual initial beliefs)
    "mu0_std": 0.25,             # Std dev of prior mu distribution (if 0, everyone starts with the same belief)
    
    # [Normal-Inverse-Gamma Prior - For unknown variance model]
    "kappa0": 1.0,               # Prior precision coefficient for the mean
    "alpha0": 2.0,               # Prior shape parameter for variance (must be > 1)
    "beta0": 2.0,                # Prior scale parameter for variance
    
    # [Decision Parameters]
    "k": 0.1,                  # Information collection cost
    "eta_mean": 0.3,             # Mean of eta distribution (individual differences)
    "eta_std": 0.05,              # Std dev of eta distribution (if 0, everyone has the same eta)
    
    # [Forced Signal Settings]
    "enable_forced_signals": True,   # Enable forced signal feature
    "force_signal_coefficient": 0.3, # Coefficient relative to diffusion rate (e.g., 0.3 -> 30% diffusion = 9% probability)
    "force_signal_min_prob": 0.001,    # Minimum forced signal probability (floor), even if adoption rate is low
    
    # [Simulation Settings]
    "n_agents": 10_000,          # Number of agents
    "T": 50,                     # Simulation period
    "seed": 42,                  # Random seed
}

# Settings for individual analysis (small scale for fast execution)
INDIVIDUAL_CONFIG = MAIN_CONFIG.copy()
INDIVIDUAL_CONFIG.update({
    "n_agents": 2000,             # Fewer agents
    "T": 50,                     # Shorter period
})

def get_individual_params():
    """Create Params object from individual analysis settings"""
    return Params(**INDIVIDUAL_CONFIG)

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
    eta_mean: float               # Mean of eta distribution (individual differences)
    eta_std: float                # Std dev of eta distribution
    O: float                      # Mean value of Old Tech (individual heterogeneity)
    O_std_coefficient: float      # Coefficient for O standard deviation (O_std = sigma_eps / O_std_coefficient)

    # Forced Signal Settings
    enable_forced_signals: bool   # Toggle forced signal feature
    force_signal_coefficient: float # Coefficient for diffusion rate
    force_signal_min_prob: float  # Minimum forced signal probability (floor)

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
            # Clip eta values to valid range (0, 0.5)
            self.eta_individual = np.clip(self.eta_individual, 0.001, 0.499)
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
                credible_width = 2 * t_val * np.sqrt(self.beta[agent_id] / (self.alpha_nig[agent_id] * self.kappa[agent_id]))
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
            mu_post = self.mu[i]
            alpha_post = self.alpha_nig[i]
            beta_post = self.beta[i] 
            kappa_post = self.kappa[i]
            
            # Validity check for parameters
            if alpha_post > 0 and kappa_post > 0 and beta_post > 0:
                # Correction: Use credible interval for the technological value itself
                # L_{1-η,i} = μ_{t,i} - t_{2α_{t,i}}^{-1}(1-η) × σ_{t,i} > c
                # Degrees of freedom
                df = 2 * alpha_post
                
                # (1-η) quantile of t-distribution
                eta_i = self.eta_individual[i]
                t_quantile = _t_ppf(1.0 - eta_i, df) if df > 0 else _norm_ppf(1.0 - eta_i)
                
                # Credible interval lower bound L_{1-η,i} (using standard deviation of the value itself)
                if alpha_post > 1:
                    sigma_post = np.sqrt(beta_post * (kappa_post + 1) / (alpha_post * kappa_post))  # Std dev of value
                else:
                    sigma_post = np.sqrt(beta_post)  # Fallback
                L_lower = mu_post - t_quantile * sigma_post
                
                # Adoption decision: L_{1-η,i} > O_i (individual Old Tech value)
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
                # === Step 1: Calculate t-distribution quantile (q-value) ===
                # q = t^{-1}_{2α_t+1}(1-η)
                nu_for_q = 2 * alpha_t + 1
                eta_i = self.eta_individual[i]
                q = _t_ppf(1.0 - eta_i, nu_for_q)

                # Get individual O value
                O_i = self.O_individual[i]
                
                # === Step 2: Calculate quadratic equation coefficients per equations (20)-(22) ===
                # A = 1 - (t^2_{2α_t+1}^{-1}(1-η))² × (κ_t + 2) × κ_t / (2(α_t + 0.5))
                A = 1.0 - (q**2 * (kappa_t + 2) * kappa_t) / (2 * (alpha_t + 0.5))
                
                # B = 2(μ_t - O)(κ_t + 1)
                B = 2 * (mu_t - O_i) * (kappa_t + 1)
                
                # C = (μ_t - O)²(κ_t + 1)² - (t^2_{2α_t+1}^{-1}(1-η))² × β_t × (κ_t + 1) × (κ_t + 2) / (α_t + 0.5)
                C = (mu_t - O_i)**2 * (kappa_t + 1)**2 - (q**2 * beta_t * (kappa_t + 1) * (kappa_t + 2)) / (alpha_t + 0.5)
                
                # === Step 3: Solve quadratic equation Aδ² + Bδ + C = 0 ===
                # where δ = s* - μ_t (equation 18)
                residual_tol = 1e-6  # tolerance for quadratic residual check
                if abs(A) < 1e-12:  # Linear equation (A = 0)
                    # Only proceed if μ_t - O > 0 (current belief is positive)
                    if mu_t - O_i > 0 and abs(B) > 1e-12:
                        delta_star = -C / B
                        # Quadratic residual check
                        residual = abs(A * (delta_star**2) + B * delta_star + C)
                        if residual > residual_tol:
                            print(f"[Error] Quadratic check failed (agent {i}): residual={residual:.3e}, delta={delta_star:.6f}, A={A:.3e}, B={B:.3e}, C={C:.3e}")
                        # Check constraint (16): μ_t + δ/(κ_t+1) - O > 0
                        if (delta_star / (kappa_t + 1) + mu_t - O_i) <= 0 or residual > residual_tol:
                            will_collect.append(False)
                            continue
                        deltas = [delta_star]
                    else:
                        # μ_t - O ≤ 0 or B = 0: no valid solution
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
                    
                    # Check constraint (16) and residual for both solutions: μ_t + δ/(κ_t+1) - O > 0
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
                tau = np.sqrt(beta_t * (kappa_t + 1) / ((alpha_t + 0.5) * kappa_t))
                
                if tau <= 0 or nu_t <= 1:
                    will_collect.append(False)
                    continue
                
                # Calculate VS based on number of valid solutions
                if len(s_stars) == 1:
                    # Single solution case: equation (29)
                    s_star = s_stars[0]
                    z_star = (s_star - mu_t) / tau
                    
                    # VS = (μ_t - O)(1 - F_ν(z*)) + τ/κ_{t+1} * (ν+(z*)²)/(ν-1) * f_ν(z*)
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
                    
                    # VS = (μ_t - O)[F_ν(z2*) - F_ν(z1*)] + τ/κ_{t+1} * 1/(ν-1) * [...]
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
        
        # Forced signal probability = max(minimum floor, diffusion rate × coefficient)
        force_signal_prob = max(self.p.force_signal_min_prob, adoption_rate * self.p.force_signal_coefficient)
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
            
            # IMPORTANT: Record the updated belief distribution at forced signal time
            if agent_idx in self.tracked_agents:
                self.agent_histories[agent_idx]["times"].append(t)
                self.agent_histories[agent_idx]["mu"].append(self.mu[agent_idx])
                self.agent_histories[agent_idx]["kappa"].append(self.kappa[agent_idx])
                self.agent_histories[agent_idx]["alpha"].append(self.alpha_nig[agent_idx])
                self.agent_histories[agent_idx]["beta"].append(self.beta[agent_idx])
                
                # Calculate sigma_mean for the updated belief
                alpha_n = self.alpha_nig[agent_idx]
                beta_n = self.beta[agent_idx]
                sigma2_mean = beta_n / (alpha_n - 1) if alpha_n > 1 else np.inf
                sigma_mean = np.sqrt(sigma2_mean)
                self.agent_histories[agent_idx]["sigma_mean"].append(sigma_mean)
                
                # Calculate credible width
                df = 2 * alpha_n
                kappa_n = self.kappa[agent_idx]
                scale = np.sqrt(beta_n / (alpha_n * kappa_n)) if alpha_n > 0 and kappa_n > 0 else np.inf
                eta_i = self.eta_individual[agent_idx]
                t_alpha = _t_ppf(1 - eta_i, df)
                credible_width = 2 * t_alpha * scale
                self.agent_histories[agent_idx]["mu_credible_width"].append(credible_width)
        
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
    plt.rcParams['font.size'] = 20
    plt.rcParams['axes.labelsize'] = 13
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['xtick.labelsize'] = 14
    plt.rcParams['ytick.labelsize'] = 14
    plt.rcParams['legend.fontsize'] = 14
    plt.rcParams['figure.titlesize'] = 18
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['figure.facecolor'] = 'white'


def visualize_two_agents_comparison(params=None, agent_right=None):
    """Compare belief evolution of two agents side-by-side: agent with mu0~1.0 (left) and agent selected by agent_right (right)"""
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, HPacker
    
    # Configure plot style
    setup_plot_style()
    
    if params is None:
        params = get_individual_params()
    
    print("Running two-agent comparison...")
    
    # Run simulation once to find agents with specific characteristics
    sim = AdoptionSimulation(params)
    
    # First, run simulation tracking all agents to find one with exactly 1 forced signal who adopted
    all_agent_ids = list(range(params.n_agents))
    sim.track_agents(all_agent_ids)
    out = sim.run()
    
    # Select left agent: mu0 near -0.5 and eta closest to 0.35 (balanced)
    # Find agent who adopted WITHOUT forced signals
    left_target_eta = 0.32
    left_target_mu = -0.5
    
    # Filter candidates: 
    # 1. Adopted
    # 2. No forced signals
    # 3. mu0 in range
    left_candidates = []
    
    for agent_id in all_agent_ids:
        history = sim.agent_histories[agent_id]
        n_forced = len(history.get("forced_signals", []))
        is_adopted = history.get("adopted", False)
        
        if is_adopted and n_forced == 0:
             if  -1.0 <= sim.initial_mu_values[agent_id] <= 0.5:
                 left_candidates.append(agent_id)
                 
    left_candidates = np.array(left_candidates)

    if len(left_candidates) > 0:
        eta_diffs = np.abs(sim.eta_individual[left_candidates] - left_target_eta)
        mu_diffs = np.abs(sim.initial_mu_values[left_candidates] - left_target_mu)
        # Normalize to balance mu and eta
        eta_diffs_norm = eta_diffs / (np.max(eta_diffs) + 1e-6)
        mu_diffs_norm = mu_diffs / (np.max(mu_diffs) + 1e-6)
        combined_score = 0.5 * mu_diffs_norm + 0.5 * eta_diffs_norm
        agent_left = left_candidates[np.argmin(combined_score)]
        print(f"Agent left: id={agent_left}, mu0={sim.initial_mu_values[agent_left]:.2f}, eta={sim.eta_individual[agent_left]:.2f}, forced={len(sim.agent_histories[agent_left].get('forced_signals', []))}")
    else:
        # Fallback if no such agent exists (though unlikely with N=2000)
        print("Warning: No agent found who adopted without forced signals in the target range. Using fallback.")
        diffs_left = np.abs(sim.initial_mu_values - 0.0)
        agent_left = np.argmin(diffs_left)
        print(f"Agent left (fallback): id={agent_left}, mu0={sim.initial_mu_values[agent_left]:.2f}, eta={sim.eta_individual[agent_left]:.2f}")
    
    # Select target agent for right panel
    if agent_right is not None:
        agent_target = agent_right
    else:
        # Find agent who received exactly 1 forced signal and adopted
        adopted_with_one_forced = []
        for agent_id in all_agent_ids:
            history = sim.agent_histories[agent_id]
            n_forced = len(history.get("forced_signals", []))
            if history.get("adopted", False) and n_forced == 1:
                adopted_with_one_forced.append(agent_id)
        
        if len(adopted_with_one_forced) > 0:
            # Among those, prefer one with eta second-closest to 0
            eta_diffs = np.abs(sim.eta_individual[adopted_with_one_forced] - 0.0)
            sorted_idx = np.argsort(eta_diffs)
            if len(sorted_idx) >= 2:
                agent_target = adopted_with_one_forced[sorted_idx[0]]
            else:
                # Fallback when only one candidate exists
                agent_target = adopted_with_one_forced[sorted_idx[0]]
            print(f"Found {len(adopted_with_one_forced)} agents who adopted with exactly 1 forced signal")
        else:
            # Fallback: any agent who adopted with forced signals
            adopted_with_forced = []
            for agent_id in all_agent_ids:
                history = sim.agent_histories[agent_id]
                n_forced = len(history.get("forced_signals", []))
                if history.get("adopted", False) and n_forced >= 1:
                    adopted_with_forced.append((agent_id, n_forced))
            
            if len(adopted_with_forced) > 0:
                # Sort by number of forced signals (prefer fewer)
                adopted_with_forced.sort(key=lambda x: x[1])
                agent_target = adopted_with_forced[0][0]
                print(f"Fallback: using agent with {adopted_with_forced[0][1]} forced signal(s)")
            else:
                # Fallback 2: any agent who adopted (even without forced signals)
                adopted_any = []
                for agent_id in all_agent_ids:
                    if sim.agent_histories[agent_id].get("adopted", False):
                        adopted_any.append(agent_id)
                
                if len(adopted_any) > 0:
                    # Prefer one with mu0 near 0
                    mu_diffs = np.abs(sim.initial_mu_values[adopted_any] - 0.0)
                    agent_target = adopted_any[np.argmin(mu_diffs)]
                    print(f"Fallback 2: using agent who adopted without specific forced signal criteria")
                else:
                    # Final fallback: closest to mu0 = 0
                    diffs = np.abs(sim.initial_mu_values - 0.0)
                    agent_target = np.argmin(diffs)
                    print("Warning: No agent who adopted found, using fallback")
    
    # Helper function to extract agent data
    def get_agent_data(agent_id, use_fixed_times=False):
        history = sim.agent_histories[agent_id]
        times = np.array(history["times"])
        mu_values = np.array(history["mu"])
        kappa_values = np.array(history["kappa"])
        alpha_values = np.array(history["alpha"])
        beta_values = np.array(history["beta"])
        
        df_values = 2 * alpha_values
        # Use predictive distribution std dev: sqrt(β(κ+1)/(ακ))
        # This matches the adoption condition in _check_adoption_nig exactly,
        # so the green-shaded % in the graph = P_pred(V < O_i) < η_i triggers adoption.
        kappa_safe = np.where(kappa_values > 0, kappa_values, 1.0)
        alpha_safe = np.where(alpha_values > 0, alpha_values, 1.0)
        sigma_values = np.sqrt(beta_values * (kappa_safe + 1) / (alpha_safe * kappa_safe))
        
        signals = history["signals"]
        forced_signals_hist = history.get("forced_signals", [])
        first_stop_time = history.get("first_stop_time", -1)
        
        # Select 4 time points with appropriate labels
        selected_times = []
        selected_labels = []
        
        # If use_fixed_times is True (for agent_right when specified), use fixed timesteps
        if use_fixed_times:
            # Use fixed times: t=0, stopped (last acquired before passive), passive_time (when passive signal received), and after
            forced_signals_hist = history.get("forced_signals", [])
            
            # t=0: Initial
            if 0 in times:
                selected_times.append(0)
                selected_labels.append("Initial distribution")
            
            # Find "Information seeking stopped" time (last acquired signal before passive signal)
            if forced_signals_hist:
                forced_time = forced_signals_hist[0][0]
                voluntary_before_forced = [t for t, _ in signals if t < forced_time]
                
                if voluntary_before_forced:
                    last_voluntary_t = max(voluntary_before_forced)
                    if last_voluntary_t in times and last_voluntary_t != 0:
                        selected_times.append(last_voluntary_t)
                        selected_labels.append("Information seeking stopped")
                
                # Add the forced signal receipt time itself
                if forced_time in times and forced_time not in selected_times:
                    selected_times.append(forced_time)
                    selected_labels.append("Passive signal received")
                elif forced_time not in times:
                    # Find closest time to forced signal
                    diffs = np.abs(times - forced_time)
                    closest_idx = np.argmin(diffs)
                    closest_time = times[closest_idx]
                    if closest_time not in selected_times:
                        selected_times.append(closest_time)
                        selected_labels.append("Passive signal received")
                
                # Add times after forced signal
                # t = forced_time + 1
                target_t1 = forced_time + 1
                diffs = np.abs(times - target_t1)
                closest_idx = np.argmin(diffs)
                closest_time1 = times[closest_idx]
                if closest_time1 not in selected_times:
                    selected_times.append(closest_time1)
                    selected_labels.append("Information seeking resumed")
                
                # t = forced_time + 3
                target_t2 = forced_time + 3
                diffs = np.abs(times - target_t2)
                closest_idx = np.argmin(diffs)
                closest_time2 = times[closest_idx]
                if closest_time2 not in selected_times:
                    selected_times.append(closest_time2)
                    selected_labels.append("Adoption")
            
            # Convert to indices immediately and return early
            selected_indices = [np.where(times == t)[0][0] for t in selected_times]
            
            return {
                'history': history,
                'times': times,
                'mu_values': mu_values,
                'kappa_values': kappa_values,
                'alpha_values': alpha_values,
                'beta_values': beta_values,
                'df_values': df_values,
                'sigma_values': sigma_values,
                'signals': signals,
                'forced_signals_hist': forced_signals_hist,
                'first_stop_time': first_stop_time,
                'selected_indices': selected_indices,
                'selected_labels': selected_labels,
                'initial_mu': sim.initial_mu_values[agent_id],
                'eta_value': sim.eta_individual[agent_id]
            }
        else:
            # Original logic for automatic selection
            initial_time = 0 if 0 in times else times[0]
            selected_times.append(initial_time)
            selected_labels.append("Initial distribution")
            
            forced_time = None
            has_forced_signal = len(forced_signals_hist) > 0
            
            if has_forced_signal:
                # Agent with forced signal: show stop, forced, resumed, adoption
                forced_time = forced_signals_hist[0][0]
                
                # Find first stop time (before forced signal)
                if first_stop_time >= 0 and first_stop_time < forced_time and first_stop_time in times:
                    selected_times.append(first_stop_time)
                    selected_labels.append("Information seeking stopped")
                
                # Forced signal received
                if forced_time in times:
                    selected_times.append(forced_time)
                    selected_labels.append("Passive information received")
                
                # After forced signal
                post_forced_candidates = [t for t in times if t > forced_time]
                if post_forced_candidates:
                    selected_times.append(post_forced_candidates[0])
                    selected_labels.append("Information seeking resumed")
            else:
                # Agent without forced signal: show progression of belief updates
                # Select intermediate time points - use t=1 for active seeking
                if len(times) > 1:
                    t1_candidates = [t for t in times if t == 1]
                    if t1_candidates and t1_candidates[0] not in selected_times:
                        selected_times.append(t1_candidates[0])
                        selected_labels.append("Active information seeking")
            
            # Final time (adoption or end)
            if history.get("adopted"):
                adoption_t = history.get("adoption_time", times[-1])
                adoption_time = adoption_t if adoption_t in times else times[-1]
                final_label = "Adoption"
            else:
                adoption_time = times[-1]
                final_label = "Final distribution"
            
            if adoption_time not in selected_times:
                selected_times.append(adoption_time)
                selected_labels.append(final_label)
            
            seen = set()
            filtered_times = []
            filtered_labels = []
            for t, label in zip(selected_times, selected_labels):
                if t not in seen:
                    seen.add(t)
                    filtered_times.append(t)
                    filtered_labels.append(label)
            
            # Pad to 4 panels if needed
            if len(filtered_times) < 4:
                available_times = [t for t in times if t not in seen]
                for t in available_times:
                    if len(filtered_times) >= 4:
                        break
                    filtered_times.append(t)
                    if has_forced_signal:
                        filtered_labels.append("Information seeking resumed")
                    else:
                        filtered_labels.append("Active information seeking")
                    seen.add(t)
            
            ordered_pairs = sorted(zip(filtered_times, filtered_labels), key=lambda x: x[0])
            ordered_pairs = ordered_pairs[:4]
            selected_times = [t for t, _ in ordered_pairs]
            selected_labels = [lbl for _, lbl in ordered_pairs]
        selected_indices = [np.where(times == t)[0][0] for t in selected_times]
        
        return {
            'history': history,
            'times': times,
            'mu_values': mu_values,
            'kappa_values': kappa_values,
            'alpha_values': alpha_values,
            'beta_values': beta_values,
            'df_values': df_values,
            'sigma_values': sigma_values,
            'signals': signals,
            'forced_signals_hist': forced_signals_hist,
            'first_stop_time': first_stop_time,
            'selected_indices': selected_indices,
            'selected_labels': selected_labels,
            'initial_mu': sim.initial_mu_values[agent_id],
            'eta_value': sim.eta_individual[agent_id]
        }
    
    # Get data for both agents
    data_left = get_agent_data(agent_left, use_fixed_times=False)
    data_target = get_agent_data(agent_target, use_fixed_times=False)
    
    # === Fix left side: select Initial, one Active, and Adoption ===
    left_times = data_left['times']
    left_history = data_left['history']
    
    left_selected_times = []
    left_selected_labels = []
    
    # 1. Initial (t=0)
    left_selected_times.append(0)
    left_selected_labels.append("Initial distribution")
    
    # 2. Active information seeking at t=1
    if 1 in left_times:
        left_selected_times.append(1)
        left_selected_labels.append("Active information seeking")
    
    # 3. Adoption time
    if left_history.get("adopted"):
        # Use the last recorded time (the belief state when adoption was decided)
        last_recorded_t = left_times[-1]
        if last_recorded_t not in left_selected_times:
            left_selected_times.append(last_recorded_t)
            left_selected_labels.append("Adoption")
    else:
        # If not adopted, use the last recorded time
        last_t = left_times[-1]
        if last_t not in left_selected_times:
            left_selected_times.append(last_t)
            left_selected_labels.append("Final distribution")
    
    # Convert times to indices (all times should now be in left_times)
    left_selected_indices = []
    for t in left_selected_times:
        if t in left_times:
            left_selected_indices.append(np.where(left_times == t)[0][0])
        else:
            # This shouldn't happen now, but keep as fallback
            left_selected_indices.append(np.argmin(np.abs(left_times - t)))
    
    data_left['selected_indices'] = left_selected_indices
    data_left['selected_labels'] = left_selected_labels
    
    # === Fix right side: Initial, Passive signal, Resumed, Adoption ===
    right_times = data_target['times']
    right_history = data_target['history']
    right_forced_signals = right_history.get("forced_signals", [])
    
    right_selected_times = []
    right_selected_labels = []
    
    # 1. Initial (t=0)
    right_selected_times.append(0)
    right_selected_labels.append("Initial distribution")
    
    if len(right_forced_signals) > 0:
        forced_time = right_forced_signals[0][0]
        
        # 2. Forced signal received time
        if forced_time not in right_selected_times:
            right_selected_times.append(forced_time)
            right_selected_labels.append("Passive information received")
        
        # 3. After forced signal (resumed) - find first voluntary signal after forced
        right_signals = right_history["signals"]
        resumed_candidates = [t for t, _ in right_signals if t > forced_time]
        if resumed_candidates:
            resumed_t = resumed_candidates[0]
            if resumed_t not in right_selected_times:
                right_selected_times.append(resumed_t)
                right_selected_labels.append("Active information seeking")
        
        # 4. Adoption or Final state
        last_recorded_t = right_times[-1]
        if right_history.get("adopted"):
            if last_recorded_t not in right_selected_times:
                right_selected_times.append(last_recorded_t)
                right_selected_labels.append("Adoption")
        else:
            # If not adopted, still show the final state
            if last_recorded_t not in right_selected_times:
                right_selected_times.append(last_recorded_t)
                right_selected_labels.append("Final distribution")
    else:
        # No forced signal - use similar logic as left
        right_signals = right_history["signals"]
        if len(right_signals) > 1:
            mid_signal_idx = len(right_signals) // 2
            mid_signal_t = right_signals[mid_signal_idx][0]
            if mid_signal_t not in right_selected_times:
                right_selected_times.append(mid_signal_t)
                right_selected_labels.append("Active information seeking")
        
        if right_history.get("adopted"):
            last_recorded_t = right_times[-1]
            adoption_t = right_history.get("adoption_time")
            if last_recorded_t not in right_selected_times:
                right_selected_times.append(last_recorded_t)
                right_selected_labels.append(f"Adoption")
    
    # Convert times to indices
    right_selected_indices = []
    for t in right_selected_times:
        if t in right_times:
            right_selected_indices.append(np.where(right_times == t)[0][0])
        else:
            right_selected_indices.append(np.argmin(np.abs(right_times - t)))
    
    data_target['selected_indices'] = right_selected_indices
    data_target['selected_labels'] = right_selected_labels
    
    # Print individual eta, O values and adoption condition for each agent
    print(f"\n{'='*60}")
    print(f"Agent {agent_left} (initial μ₀ = {sim.initial_mu_values[agent_left]:.3f})")
    print(f"η = {data_left['eta_value']:.4f}")
    print(f"  O (Old Tech value) = {sim.O_individual[agent_left]:.4f}")
    # Calculate and show final L_{1-η}
    left_final_mu = data_left['mu_values'][-1]
    left_final_sigma = data_left['sigma_values'][-1]
    left_final_df = data_left['df_values'][-1]
    left_t_quantile = _t_ppf(1.0 - data_left['eta_value'], left_final_df)
    left_L_lower = left_final_mu - left_t_quantile * left_final_sigma
    print(f"  Final L_{{1-η}} = {left_L_lower:.4f} (must be > O for adoption)")
    print(f"  Adoption condition: {left_L_lower:.4f} > {sim.O_individual[agent_left]:.4f} → {left_L_lower > sim.O_individual[agent_left]}")
    
    print(f"\nAgent {agent_target} (initial μ₀ = {sim.initial_mu_values[agent_target]:.3f})")
    print(f"  η = {data_target['eta_value']:.4f}")
    print(f"  O (Old Tech value) = {sim.O_individual[agent_target]:.4f}")
    # Calculate and show final L_{1-η}
    right_final_mu = data_target['mu_values'][-1]
    right_final_sigma = data_target['sigma_values'][-1]
    right_final_df = data_target['df_values'][-1]
    right_t_quantile = _t_ppf(1.0 - data_target['eta_value'], right_final_df)
    right_L_lower = right_final_mu - right_t_quantile * right_final_sigma
    print(f"  Final L_{{1-η}} = {right_L_lower:.4f} (must be > O for adoption)")
    print(f"  Adoption condition: {right_L_lower:.4f} > {sim.O_individual[agent_target]:.4f} → {right_L_lower > sim.O_individual[agent_target]}")
    print(f"{'='*60}\n")
    
    # === Create Combined Figure ===
    # Publication-ready settings
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['mathtext.fontset'] = 'cm'
    
    fig = plt.figure(figsize=(14, 13))
    gs = gridspec.GridSpec(5, 2, figure=fig, wspace=0.18, hspace=0.3, top=0.96, bottom=0.02)
    
    V_range = np.linspace(params.V - 5, params.V + 4, 240)
    # Use agent-specific eta for confidence intervals
    
    # Draw both agents side-by-side with different layouts
    for col_idx, (agent_id, data) in enumerate([(agent_left, data_left), (agent_target, data_target)]):
        if col_idx == 0:
            # Left column: agent with mu0~1.0, 3 plots at rows 0, 1, 2
            for plot_idx, time_idx in enumerate(data['selected_indices']):
                ax = fig.add_subplot(gs[plot_idx, col_idx])
                
                t = data['times'][time_idx]
                mu = data['mu_values'][time_idx]
                sigma = data['sigma_values'][time_idx]
                df = data['df_values'][time_idx] if time_idx < len(data['df_values']) else 1
                
                pdf = np.array([_t_pdf((v - mu) / sigma, df) / sigma for v in V_range])
                
                ax.fill_between(V_range, pdf, alpha=0.25, color='#B8D4E8')
                ax.plot(V_range, pdf, color='#2E5F8A', linewidth=2.0)
                # Add O (Old Tech value) as dotted line (ymax=0.88 to stay below the in-axes label)
                O_val = sim.O_individual[agent_id]
                ax.axvline(O_val, color='#6C5CE7', linestyle=':', linewidth=2.0, alpha=0.9, ymax=0.88)
                
                sigma_for_prob = data['sigma_values'][time_idx]
                df = data['df_values'][time_idx] if time_idx < len(data['df_values']) else 1
                O_val = sim.O_individual[agent_id]
                z_O = (O_val - mu) / sigma_for_prob
                prob_below_O = _t_cdf(z_O, df)
                
                below_mask = V_range <= O_val
                if np.any(below_mask):
                    ax.fill_between(V_range[below_mask], 0, pdf[below_mask], alpha=0.35, color='#A8D5BA')
                    x_mid = -0.7
                    y_mid = 0.03
                    ax.text(x_mid, y_mid,
                            f"{prob_below_O*100:.1f}%",
                            ha='center', va='center', fontsize=14,
                            color='#1A3D5C', fontweight='bold')
                
                current_signals = [s for time_s, s in data['signals'] if time_s == t]
                forced_signals = [s for time_s, s in data['forced_signals_hist'] if time_s == t]
                if current_signals:
                    for signal_val in current_signals:
                        ax.scatter([signal_val], [0.04], marker='*', s=250, color='#FFD700', alpha=0.9, edgecolor='#FFA500', linewidth=2)
                if forced_signals:
                    for signal_val in forced_signals:
                        ax.scatter([signal_val], [0.06], marker='D', s=120, color='#2FB3AA', alpha=0.9, edgecolor='#0F6B63', linewidth=1.5)
                        ax.text(signal_val, 0.085, f"{signal_val:.2f}", ha='center', va='bottom', fontsize=11, color='#0F6B63', fontweight='bold')
        
                ax.set_ylabel('Probability', fontsize=13)
                if plot_idx == len(data['selected_indices']) - 1:
                    ax.set_xlabel('Perceived Benefit of New Technology $P_{t,i}$', fontsize=14, fontweight='bold')
                else:
                    ax.set_xlabel('')
                
                event_label = data['selected_labels'][plot_idx] if data['selected_labels'][plot_idx] else None
                if event_label:
                    label_area = TextArea(event_label, textprops=dict(size=16, weight='bold', color='#1A3D5C'))
                    rest_area = TextArea(f" $t={t}$",
                                         textprops=dict(size=14, color='#222222'))
                    title_box = HPacker(children=[label_area, rest_area], align="center", pad=0, sep=4)
                    anchored_box = AnchoredOffsetbox(loc='upper left', child=title_box, frameon=True,
                                                     bbox_to_anchor=(0.01,0.95), bbox_transform=ax.transAxes,
                                                     borderpad=0.0, pad=0.0)
                    anchored_box.set_clip_on(False)
                    anchored_box.patch.set_facecolor('white')
                    anchored_box.patch.set_edgecolor('none')
                    anchored_box.patch.set_alpha(0.95)
                    ax.add_artist(anchored_box)
                else:
                    title_text = f'$t={t}$'
                    ax.set_title(title_text, fontsize=14, loc="left")

                
                ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
                ax.set_ylim(0, 0.49)
                ax.set_yticks([0, 0.2, 0.4])
                ax.set_xlim(-4, 4)
                ax.tick_params(axis='both', labelsize=11)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
        
        else:
            # Right column (Agent target): 4 plots with "stopped" text element
            # Layout: row 0 = Initial, row 1 = Text element, 
            #         row 2 = Passive signal received, row 3 = After passive, row 4 = Before adoption
            
            # Right column: Always show text "Information seeking stopped" between first and second plots
            if col_idx == 1:
                ax_text = fig.add_subplot(gs[1, col_idx])
                ax_text.text(0.5, 0.5, "Information seeking stopped", 
                           ha='center', va='center', fontsize=18, fontweight='bold',
                           fontstyle='italic', color='#555555',
                           transform=ax_text.transAxes)
                ax_text.axis('off')
            
            for i, time_idx in enumerate(data['selected_indices']):
                if i == 0:
                    # Initial distribution at row 0
                    ax = fig.add_subplot(gs[0, col_idx])
                elif i == 1:
                    # Passive signal received at row 2
                    ax = fig.add_subplot(gs[2, col_idx])
                elif i == 2:
                    # After forced signal at row 3
                    ax = fig.add_subplot(gs[3, col_idx])
                elif i == 3:
                    # Before adoption at row 4
                    ax = fig.add_subplot(gs[4, col_idx])
                else:
                    continue
                
                t = data['times'][time_idx]
                mu = data['mu_values'][time_idx]
                sigma = data['sigma_values'][time_idx]
                df = data['df_values'][time_idx] if time_idx < len(data['df_values']) else 1
                
                pdf = np.array([_t_pdf((v - mu) / sigma, df) / sigma for v in V_range])
                
                ax.fill_between(V_range, pdf, alpha=0.25, color='#B8D4E8')
                ax.plot(V_range, pdf, color='#2E5F8A', linewidth=2.0)
                O_val = sim.O_individual[agent_id]
                ax.axvline(O_val, color='#6C5CE7', linestyle=':', linewidth=2.0, alpha=0.9, ymax=0.88)
                
                sigma_for_prob = data['sigma_values'][time_idx]
                df = data['df_values'][time_idx] if time_idx < len(data['df_values']) else 1
                O_val = sim.O_individual[agent_id]
                z_O = (O_val - mu) / sigma_for_prob
                prob_below_O = _t_cdf(z_O, df)
                
                below_mask = V_range <= O_val
                if np.any(below_mask):
                    ax.fill_between(V_range[below_mask], 0, pdf[below_mask], alpha=0.35, color='#A8D5BA')
                    x_mid = -0.6
                    y_mid = 0.03
                    ax.text(x_mid, y_mid,
                            f"{prob_below_O*100:.1f}%",
                            ha='center', va='center', fontsize=14,
                            color='#1A3D5C', fontweight='bold')
                
                current_signals = [s for time_s, s in data['signals'] if time_s == t]
                forced_signals = [s for time_s, s in data['forced_signals_hist'] if time_s == t]
                if current_signals:
                    for signal_val in current_signals:
                        ax.scatter([signal_val], [0.04], marker='*', s=250, color='#FFD700', alpha=0.9, edgecolor='#FFA500', linewidth=2)
                if forced_signals:
                    for signal_val in forced_signals:
                        ax.scatter([signal_val], [0.05], marker='D', s=120, color='#2FB3AA', alpha=0.9, edgecolor='#0F6B63', linewidth=1.5)                
                ax.set_ylabel('Probability', fontsize=13)
                if i == len(data['selected_indices']) - 1:
                    ax.set_xlabel('Perceived Benefit of New Technology $P_{t,i}$', fontsize=14, fontweight='bold')
                else:
                    ax.set_xlabel('')
                
                event_label = data['selected_labels'][i] if i < len(data['selected_labels']) else None
                if event_label:
                    label_area = TextArea(event_label, textprops=dict(size=16, weight='bold', color='#1A3D5C'))
                    rest_area = TextArea(f" $t={t}$",
                                         textprops=dict(size=14, color='#222222'))
                    title_box = HPacker(children=[label_area, rest_area], align="center", pad=0, sep=4)
                    anchored_box = AnchoredOffsetbox(loc='upper left', child=title_box, frameon=True,
                                                     bbox_to_anchor=(0.01, 0.95), bbox_transform=ax.transAxes,
                                                     borderpad=0.0, pad=0.0)
                    anchored_box.set_clip_on(False)
                    anchored_box.patch.set_facecolor('white')
                    anchored_box.patch.set_edgecolor('none')
                    anchored_box.patch.set_alpha(0.95)
                    ax.add_artist(anchored_box)
                else:
                    title_text = f'$t={t}$'
                    ax.set_title(title_text, fontsize=13, loc="left")

                
                ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
                ax.set_ylim(0, 0.49)
                ax.set_yticks([0, 0.2, 0.4])
                ax.set_xlim(-4, 4)
                ax.tick_params(axis='both', labelsize=11)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
        
        # Column title  -------------------------------------------------
        history = data['history']
        if history["adopted"]:
            result_text = f"Adoption (t={history['adoption_time']})"
        elif history["gave_up"]:
            result_text = f"Stopped (t={history['stop_time']})"
        else:
            result_text = "Still Considering"

        if data['first_stop_time'] is not None and data['first_stop_time'] >= 0:
            result_text += f" | First stop t={data['first_stop_time']}"
        
        eta_note = rf"$\eta_i={data['eta_value']:.2f}$"
        panel_label = "(a) Smooth adoption" if col_idx == 0 else "(b) Suspension–resumption"

        # Adjusted positions for column titles
        x_pos = 0.01 if col_idx == 0 else 0.51
        y_pos = 1.0
        fig.text(x_pos, y_pos,
             f"{panel_label} {eta_note}",
                 fontsize=20, ha="left", va='top', fontweight='bold')

    # Add legend at bottom-left (below Agent 0's plots)
    legend_elements = [
        plt.Line2D([0], [0], color='#2E5F8A', linewidth=2.0, label='Belief Distribution (Student t)'),
        plt.Line2D([0], [0], color='#6C5CE7', linestyle=':', linewidth=2.0, label='Baseline Utility from Old Technology $O_i$'),
        plt.Rectangle((0,0),1,1, fc='#A8D5BA', alpha=0.35, ec='#6B8E6B', linewidth=0.5, label='Subjective Risk of Adoption'),
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='#FFD700', markersize=12, 
                  markeredgecolor='#FFA500', markeredgewidth=1.5, label='Actively Acquired Signal'),
        plt.Line2D([0], [0], marker='D', color='w', markerfacecolor='#2FB3AA', markersize=8, 
                  markeredgecolor='#0F6B63', markeredgewidth=1.2, label='Passively Received Signal'),
    ]
    
    # Place legend in the space below Agent 0's plots (rows 2-4, column 0)
    ax_legend = fig.add_subplot(gs[2:5, 0])
    ax_legend.axis('off')
    legend = ax_legend.legend(handles=legend_elements, fontsize=14,
                    loc='center', bbox_to_anchor=(0.5, 0.5),
                    framealpha=0.95, edgecolor='#CCCCCC', fancybox=False)
    legend.get_frame().set_linewidth(1.0)

    # Tighten / loosen margins a bit
    plt.subplots_adjust(left=0.06, right=0.97, top=0.97, bottom=0.02)
    
    # Save combined figure (publication quality)
    filename = 'two_agents_comparison.png'
    plt.savefig(filename, dpi=400, bbox_inches='tight', facecolor='white', 
                edgecolor='none', pad_inches=0.1)
    # Also save as PDF for publication
    plt.savefig('two_agents_comparison.pdf', dpi=400, bbox_inches='tight', 
                facecolor='white', edgecolor='none', pad_inches=0.1)
    print(f"\nTwo-agent comparison figure saved: {filename} and PDF")
    
    plt.show()
    #plt.pause(0.1)
    
    return data_left['history'], data_target['history']


# =============================================================================
# [Main Execution Function]
# =============================================================================

def main():
    """Main execution - visualize two agents comparison"""
    print("="*60)
    print("[Two Agents Comparison Visualization]")
    print("="*60)
    
    params = get_individual_params()
    print(f"\n[Parameters]")
    print(f"  V={params.V}, σ_ε={params.sigma_eps}, O={params.O}, k={params.k}")
    print(f"  η_mean={params.eta_mean}, n_agents={params.n_agents}, T={params.T}")
    
    visualize_two_agents_comparison(params=params)
    
    print("\nDone!")
    plt.show(block=True)


# =============================================================================
# [Entry Point]
# =============================================================================

if __name__ == "__main__":
    main()