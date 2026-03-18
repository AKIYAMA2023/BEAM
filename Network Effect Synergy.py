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
    "V": 0.25,                    # True technological value (base, before network effect)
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
    "k": 0.1,                    # Information collection cost
    "eta": 0.3,                  # Confidence parameter (for backward compatibility)
    "eta_mean": 0.3,             # Mean of eta distribution (confidence parameter)
    "eta_std": 0.05,             # Std dev of eta distribution (if 0, everyone has the same eta)
    
    # [Forced Signal Settings]
    "enable_forced_signals": True,   # Enable forced signal feature
    "force_signal_coefficient": 0.3, # Coefficient relative to diffusion rate (e.g., 0.3 -> 30% diffusion = 9% probability)
    "force_signal_min_prob": 0.001,    # Minimum forced signal probability (floor), even if adoption rate is low

    # [Network Effect on V]
    "V_network_coefficient": 0.0,    # How much V increases per unit adoption rate
                                      # V_effective(t) = V + V_network_coefficient * adoption_rate(t)
    
    # [Simulation Settings]
    "n_agents": 10_000,          # Number of agents
    "T": 50,                     # Simulation period
    "seed": 42,                  # Random seed
}

def get_main_params():
    """Create Params object from main settings"""
    return Params(**MAIN_CONFIG)

# Settings for individual analysis (small scale for fast execution)
INDIVIDUAL_CONFIG = MAIN_CONFIG.copy()
INDIVIDUAL_CONFIG.update({
    "n_agents": 100,             # Fewer agents
    "T": 15,                     # Shorter period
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
    eta: float                    # Confidence parameter (DEPRECATED - use eta_mean for backward compatibility)
    eta_mean: float               # Mean of eta distribution (individual differences)
    eta_std: float                # Std dev of eta distribution
    O: float                      # Mean value of Old Tech (individual heterogeneity)
    O_std_coefficient: float      # Coefficient for O standard deviation (O_std = sigma_eps / O_std_coefficient)

    # Forced Signal Settings
    enable_forced_signals: bool   # Toggle forced signal feature
    force_signal_coefficient: float # Coefficient for diffusion rate
    force_signal_min_prob: float  # Minimum forced signal probability (floor)

    # Network Effect on V
    V_network_coefficient: float  # V_eff = V + V_network_coefficient * adoption_rate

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

        # Dynamic V tracking (network effect)
        self.V_effective = self.p.V  # current effective V (updated each step)
        self.V_history = [self.p.V]  # track V over time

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
        
        # Generate observed signals (use dynamic V_effective for network effect)
        n_masked = mask.sum()
        eps = self.rng.normal(loc=0.0, scale=self.p.sigma_eps, size=n_masked)
        S = self.V_effective + eps
        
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
            mu_post = self.mu[i]
            alpha_post = self.alpha_nig[i]
            beta_post = self.beta[i] 
            kappa_post = self.kappa[i]
            
            # Validity check for parameters
            if alpha_post > 0 and kappa_post > 0 and beta_post > 0:
                # Use individual eta value
                eta_i = self.eta_individual[i]
                
                # Correction: Use credible interval for the technological value itself
                # L_{1-η,i} = μ_{t,i} - t_{2α_{t,i}}^{-1}(1-η_i) × σ_{t,i} > c
                # Degrees of freedom
                df = 2 * alpha_post
                
                # (1-η_i) quantile of t-distribution (using individual eta)
                t_quantile = _t_ppf(1.0 - eta_i, df) if df > 0 else _norm_ppf(1.0 - eta_i)
                
                # Credible interval lower bound L_{1-η,i} (using standard deviation of the value itself)
                if alpha_post > 1:
                    sigma_post = np.sqrt(beta_post / (alpha_post - 1))  # Std dev of value
                else:
                    sigma_post = np.sqrt(beta_post)  # Fallback
                L_lower = mu_post - t_quantile * sigma_post
                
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
        # Step 0: Update effective V based on current adoption rate (network effect)
        adoption_rate = self.adopted.sum() / self.p.n_agents
        self.V_effective = self.p.V + self.p.V_network_coefficient * adoption_rate
        self.V_history.append(self.V_effective)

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
        
        # Generate forced signals (use dynamic V_effective for network effect)
        eps = self.rng.normal(loc=0.0, scale=self.p.sigma_eps, size=n_reactivated)
        forced_signals = self.V_effective + eps
        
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
# [Visualization Functions]  —  V increase vs Forced-signal increase synergy
# =============================================================================

def setup_plot_style():
    """Configure matplotlib for publication-ready plots"""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 9,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'axes.unicode_minus': False,
        'axes.grid': False,
        'axes.linewidth': 0.8,
        'axes.facecolor': 'white',
        'figure.facecolor': 'white',
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.pad': 4,
        'ytick.major.pad': 4,
        'savefig.dpi': 600,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
    })


def _run_scenario(V_base, V_net_coeff, fs_coeff,
                   n_agents=5000, T=50, n_seeds=5):
    """Run simulation for a given (V_base, V_network_coefficient, fs_coeff)
    and return mean adoption rate, mean adoption curve, and mean V curve.
    """
    adoption_rates = []
    adoption_curves = []
    V_curves = []

    for seed_offset in range(n_seeds):
        cfg = MAIN_CONFIG.copy()
        cfg.update({
            "V": V_base,
            "V_network_coefficient": V_net_coeff,
            "force_signal_coefficient": fs_coeff,
            "n_agents": n_agents,
            "T": T,
            "seed": MAIN_CONFIG["seed"] + seed_offset,
        })
        params = Params(**cfg)
        sim = AdoptionSimulation(params)
        out = sim.run()

        final_rate = out["adopted"].mean()
        adoption_rates.append(final_rate)

        # Adoption curve (normalised)
        hist = out["history"]
        curve = np.array(hist["n_adopt_cum"]) / n_agents
        if len(curve) < T + 1:
            curve = np.concatenate([curve, np.full(T + 1 - len(curve), curve[-1])])
        adoption_curves.append(curve[:T + 1])

        # V effective curve
        v_curve = np.array(sim.V_history)
        if len(v_curve) < T + 1:
            v_curve = np.concatenate([v_curve, np.full(T + 1 - len(v_curve), v_curve[-1])])
        V_curves.append(v_curve[:T + 1])

    mean_rate = np.mean(adoption_rates)
    mean_curve = np.mean(adoption_curves, axis=0)
    mean_V_curve = np.mean(V_curves, axis=0)
    return mean_rate, mean_curve, mean_V_curve


def run_synergy_analysis():
    """Compare 4 scenarios (2×2 factorial only) - LOW BASELINE scenario:
      1. Baseline         — no network V, FS at baseline level
      2. Network V only   — V rises with adoption rate
      3. FS↑ only         — forced signals increased
      4. Both             — network V + forced signals increased
    """
    V_base = MAIN_CONFIG["V"]

    n_agents = 10000
    T = 50
    n_seeds = 100  # 100回の平均

    # Factorial parameters
    fs_baseline = 0.1    # baseline forced-signal level
    vc_rep = 1.0          # V_network_coefficient for "V↑" scenarios
    fc_rep = 0.4         # forced-signal coefficient for "FS↑" scenarios

    # ---- Run the 4 factorial scenarios ----
    print(f"Running 4 factorial scenarios - BASELINE SCENARIO (n_seeds={n_seeds}) ...")
    print(f"  Baseline: V_net=0, FS={fs_baseline}")
    bl_rate, bl_curve, bl_v = _run_scenario(V_base, 0.0, fs_baseline,
                                             n_agents=n_agents, T=T, n_seeds=n_seeds)
    print(f"    → {bl_rate:.1%}")

    print(f"  V↑ only:  V_net={vc_rep}, FS={fs_baseline}")
    v_rate, v_curve, v_v = _run_scenario(V_base, vc_rep, fs_baseline,
                                          n_agents=n_agents, T=T, n_seeds=n_seeds)
    print(f"    → {v_rate:.1%}")

    print(f"  FS↑ only: V_net=0, FS={fc_rep}")
    fs_rate, fs_curve, fs_v = _run_scenario(V_base, 0.0, fc_rep,
                                             n_agents=n_agents, T=T, n_seeds=n_seeds)
    print(f"    → {fs_rate:.1%}")

    print(f"  Both:     V_net={vc_rep}, FS={fc_rep}")
    both_rate, both_curve, both_v = _run_scenario(V_base, vc_rep, fc_rep,
                                                   n_agents=n_agents, T=T, n_seeds=n_seeds)
    print(f"    → {both_rate:.1%}")

    factorial = {
        "Baseline":           bl_rate,
        "V↑ only\n(network)": v_rate,
        "FS↑ only":           fs_rate,
        "Both":               both_rate,
    }

    return {
        "V_base": V_base,
        "baseline_rate": bl_rate,
        "factorial": factorial,
        "vc_rep": vc_rep,
        "fc_rep": fc_rep,
        "T": T,
        "scenario": "Low Baseline",
    }


def run_synergy_analysis_high_baseline():
    """Compare 4 scenarios - HIGH BASELINE scenario (for Supplementary Information):
      Examines synergy effects when baseline adoption is already substantial.
      Uses higher V value and lower cost parameter.
    """
    V_base = MAIN_CONFIG["V"] * 4.0  # 2x higher baseline V

    n_agents = 10000
    T = 50
    n_seeds = 100  # 100回の平均

    # Factorial parameters
    fs_baseline = 0.15    # baseline forced-signal level
    vc_rep = 1.0         # Smaller network effect coefficient (already high baseline)
    fc_rep = 0.3         # forced-signal coefficient

    # ---- Run the 4 factorial scenarios ----
    print(f"\nRunning 4 factorial scenarios - HIGH BASELINE SCENARIO (SI) (n_seeds={n_seeds}) ...")
    print(f"  Baseline: V_net=0, FS={fs_baseline}")
    bl_rate, bl_curve, bl_v = _run_scenario(V_base, 0.0, fs_baseline,
                                             n_agents=n_agents, T=T, n_seeds=n_seeds)
    print(f"    → {bl_rate:.1%}")

    print(f"  V↑ only:  V_net={vc_rep}, FS={fs_baseline}")
    v_rate, v_curve, v_v = _run_scenario(V_base, vc_rep, fs_baseline,
                                          n_agents=n_agents, T=T, n_seeds=n_seeds)
    print(f"    → {v_rate:.1%}")

    print(f"  FS↑ only: V_net=0, FS={fc_rep}")
    fs_rate, fs_curve, fs_v = _run_scenario(V_base, 0.0, fc_rep,
                                             n_agents=n_agents, T=T, n_seeds=n_seeds)
    print(f"    → {fs_rate:.1%}")

    print(f"  Both:     V_net={vc_rep}, FS={fc_rep}")
    both_rate, both_curve, both_v = _run_scenario(V_base, vc_rep, fc_rep,
                                                   n_agents=n_agents, T=T, n_seeds=n_seeds)
    print(f"    → {both_rate:.1%}")

    factorial = {
        "Baseline":           bl_rate,
        "V↑ only\n(network)": v_rate,
        "FS↑ only":           fs_rate,
        "Both":               both_rate,
    }

    return {
        "V_base": V_base,
        "baseline_rate": bl_rate,
        "factorial": factorial,
        "vc_rep": vc_rep,
        "fc_rep": fc_rep,
        "T": T,
        "scenario": "High Baseline (SI)",
    }

    return {
        "V_base": V_base,
        "baseline_rate": bl_rate,
        "factorial": factorial,
        "vc_rep": vc_rep,
        "fc_rep": fc_rep,
        "T": T,
    }


def plot_synergy(results):
    """Create publication-ready waterfall chart for effect decomposition."""
    setup_plot_style()

    factorial = results["factorial"]

    baseline = factorial["Baseline"]
    v_only   = factorial["V↑ only\n(network)"]
    fs_only  = factorial["FS↑ only"]
    both     = factorial["Both"]

    effect_V    = v_only  - baseline
    effect_FS   = fs_only - baseline
    synergy_val = both - baseline - effect_V - effect_FS
    combined    = both - baseline

    # --- Convert to percentage points ---
    bl_pp  = baseline * 100
    eV_pp  = effect_V * 100
    eFS_pp = effect_FS * 100
    syn_pp = synergy_val * 100
    tot_pp = both * 100

    # --- Waterfall structure ---
    #   Bar 0: Baseline (starts at 0, height = bl_pp)  – "total" bar
    #   Bar 1: Network effect (starts at bl_pp, height = eV_pp)
    #   Bar 2: Forced-signal effect (starts at bl_pp + eV_pp, height = eFS_pp)
    #   Bar 3: Interaction (starts at bl_pp + eV_pp + eFS_pp, height = syn_pp)
    #   Bar 4: Combined (starts at 0, height = tot_pp)  – "total" bar
    labels = [
        'Baseline',
        'Network effect',
        'Peer effect',
        'Synergy',
        'Total effect',
    ]
    increments = [bl_pp, eV_pp, eFS_pp, syn_pp, tot_pp]

    # Bottom positions for each bar
    bottoms = [0.0] * 5
    bottoms[1] = bl_pp
    bottoms[2] = bl_pp + eV_pp
    bottoms[3] = bl_pp + eV_pp + eFS_pp
    bottoms[4] = 0.0  # total bar starts at zero

    # Heights
    heights = list(increments)

    # Colours — calm multi-hue gradient (less saturated than hsv)
    gradient = plt.cm.viridis(np.linspace(0.2, 0.8, len(labels)))
    colors = [tuple(c) for c in gradient]

    # --- Figure ---
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    x = np.arange(len(labels))
    bar_width = 0.7  # Slightly wider for better visual weight

    # Alpha 0.9 for slight transparency without losing solidity
    bars = ax.bar(x, heights, bottom=bottoms, width=bar_width,
                  color=colors, edgecolor='#2c3e50', linewidth=0.8,
                  alpha=0.7, zorder=3)

    # --- Connector lines between waterfall steps ---
    for i in range(3):                       # connect bars 0→1, 1→2, 2→3
        top_i = bottoms[i] + heights[i]      # top of current bar
        ax.plot([x[i] + bar_width/2, x[i+1] - bar_width/2],
                [top_i, top_i],
                color='#333333', linewidth=1.5, linestyle=':', zorder=2)
    # Connector: Interaction top → Combined top
    top_interaction = bottoms[3] + heights[3]
    ax.plot([x[3] + bar_width/2, x[4] - bar_width/2],
            [top_interaction, top_interaction],
            color='#333333', linewidth=1.5, linestyle=':', zorder=2)

    # --- Value annotations ---
    for i, (bar, h, b) in enumerate(zip(bars, heights, bottoms)):
        top = b + h
        # For incremental bars show "+X.X pp"; for totals show "XX.X%"
        if i == 0:
            label_text = f'{h:.1f}%'
            y_pos = top + 0.5
            va = 'bottom'
        elif i == 4:
            label_text = f'{h:.1f}%'
            y_pos = top + 0.5
            va = 'bottom'
        else:
            label_text = f'{h:+.1f} pp'
            if h >= 0:
                y_pos = top + 0.5
                va = 'bottom'
            else:
                y_pos = top - 0.5
                va = 'top'
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                label_text, ha='center', va=va,
                fontsize=10, fontweight='bold')

    additive_pp = bl_pp + eV_pp + eFS_pp

    # --- Axes ---
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('Adoption rate (%)')

    # Light horizontal grid behind bars
    ax.yaxis.grid(True, linewidth=0.3, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    # Remove top & right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # y-axis range
    y_max = max(tot_pp, additive_pp) * 1.18
    ax.set_ylim(0, y_max)

    fig.tight_layout()
    
    # Generate filename based on scenario
    scenario = results.get("scenario", "default")
    if "High Baseline" in scenario or "SI" in scenario:
        filename_base = "synergy_decomposition_si_high_baseline"
    else:
        filename_base = "synergy_decomposition_main"
    
    for fmt in ('pdf', 'png'):
        fig.savefig(f'{filename_base}.{fmt}', facecolor='white')
    print(f"Figure saved: {filename_base}.pdf / .png")

    plt.show()
    plt.pause(0.1)


# =============================================================================
# [Main Execution Function]
# =============================================================================

def main():
    """Main: Network-effect V vs Forced-signal — synergy analysis"""
    print("=" * 80)
    print("[Synergy Analysis: Network-Effect V  vs  Forced-Signal]")
    print("=" * 80)

    params = get_main_params()
    print(f"\n[Baseline Parameters]")
    print(f"  V_base = {params.V},  σ_ε = {params.sigma_eps},  O = {params.O}")
    print(f"  k = {params.k},  η = {params.eta}")
    print(f"  Forced-Signal coeff = {params.force_signal_coefficient}")
    print(f"  V_network_coefficient = {params.V_network_coefficient}")
    print(f"  Prior: μ₀={params.mu0_mean}, κ₀={params.kappa0}, "
          f"α₀={params.alpha0}, β₀={params.beta0}")

    try:
        # Run main scenario
        results_main = run_synergy_analysis()
        plot_synergy(results_main)

        # Print summary for main scenario
        factorial = results_main["factorial"]
        baseline = factorial["Baseline"]
        print(f"\n{'='*60}")
        print(f"[MAIN SCENARIO RESULTS]")
        print(f"{'='*60}")
        print(f"{'Scenario':<22} {'Adoption':>10} {'Δ from BL':>12}")
        print(f"{'-'*60}")
        for label in ["Baseline", "V↑ only\n(network)", "FS↑ only", "Both"]:
            rate = factorial[label]
            delta = rate - baseline
            disp = label.replace('\n', ' ')
            print(f"  {disp:<20} {rate*100:>9.1f}%  {delta*100:>+10.1f}pp")

        v_only = factorial["V↑ only\n(network)"]
        fs_only = factorial["FS↑ only"]
        both = factorial["Both"]
        effect_V  = v_only - baseline
        effect_FS = fs_only - baseline
        synergy   = both - baseline - effect_V - effect_FS
        print(f"\n  V↑ (network) effect:  {effect_V*100:+.1f}pp")
        print(f"  FS↑ effect         :  {effect_FS*100:+.1f}pp")
        print(f"  Synergy (interact.):  {synergy*100:+.1f}pp")
        if synergy > 0.005:
            print("  → Complementary (positive synergy)")
        elif synergy < -0.005:
            print("  → Substitutes (negative interaction)")
        else:
            print("  → Approximately additive (no significant synergy)")

        # Run SI scenario (high baseline)
        results_si = run_synergy_analysis_high_baseline()
        plot_synergy(results_si)

        # Print summary for SI scenario
        factorial_si = results_si["factorial"]
        baseline_si = factorial_si["Baseline"]
        print(f"\n{'='*60}")
        print(f"[SUPPLEMENTARY INFORMATION - HIGH BASELINE SCENARIO]")
        print(f"{'='*60}")
        print(f"{'Scenario':<22} {'Adoption':>10} {'Δ from BL':>12}")
        print(f"{'-'*60}")
        for label in ["Baseline", "V↑ only\n(network)", "FS↑ only", "Both"]:
            rate = factorial_si[label]
            delta = rate - baseline_si
            disp = label.replace('\n', ' ')
            print(f"  {disp:<20} {rate*100:>9.1f}%  {delta*100:>+10.1f}pp")

        v_only_si = factorial_si["V↑ only\n(network)"]
        fs_only_si = factorial_si["FS↑ only"]
        both_si = factorial_si["Both"]
        effect_V_si  = v_only_si - baseline_si
        effect_FS_si = fs_only_si - baseline_si
        synergy_si   = both_si - baseline_si - effect_V_si - effect_FS_si
        print(f"\n  V↑ (network) effect:  {effect_V_si*100:+.1f}pp")
        print(f"  FS↑ effect         :  {effect_FS_si*100:+.1f}pp")
        print(f"  Synergy (interact.):  {synergy_si*100:+.1f}pp")
        if synergy_si > 0.005:
            print("  → Complementary (positive synergy)")
        elif synergy_si < -0.005:
            print("  → Substitutes (negative interaction)")
        else:
            print("  → Approximately additive (no significant synergy)")
        print(f"{'='*60}")
        print(f"{'Scenario':<22} {'Adoption':>10} {'Δ from BL':>12}")
        print(f"{'-'*60}")
        for label in ["Baseline", "V↑ only\n(network)", "FS↑ only", "Both"]:
            rate = factorial[label]
            delta = rate - baseline
            disp = label.replace('\n', ' ')
            print(f"  {disp:<20} {rate*100:>9.1f}%  {delta*100:>+10.1f}pp")
        print(f"{'='*60}")

        v_only = factorial["V↑ only\n(network)"]
        fs_only = factorial["FS↑ only"]
        both = factorial["Both"]
        effect_V  = v_only - baseline
        effect_FS = fs_only - baseline
        synergy   = both - baseline - effect_V - effect_FS
        print(f"\n  V↑ (network) effect:  {effect_V*100:+.1f}pp")
        print(f"  FS↑ effect         :  {effect_FS*100:+.1f}pp")
        print(f"  Synergy (interact.):  {synergy*100:+.1f}pp")
        if synergy > 0.005:
            print("  → Complementary (positive synergy)")
        elif synergy < -0.005:
            print("  → Substitutes (negative interaction)")
        else:
            print("  → Approximately additive (no significant synergy)")

        print("\nPlease close the figure windows or press Ctrl+C to exit.")
        try:
            plt.show(block=True)
        except KeyboardInterrupt:
            print("Terminating.")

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