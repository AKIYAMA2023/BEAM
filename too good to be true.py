import numpy as np
import matplotlib.pyplot as plt

# matplotlib settings (to ensure figure display)
import matplotlib
matplotlib.use('TkAgg')  # Explicitly set interactive backend
plt.ion()  # Enable interactive mode


# =============================================================================
# [Math Utility Functions]
# =============================================================================

def _t_ppf(p: float, df: float) -> float:
    """Inverse CDF of t-distribution (approximation)"""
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


def _gamma_ln(z: float) -> float:
    """Log-gamma function (Lanczos approximation)"""
    if z <= 0:
        return np.inf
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
    """Incomplete beta function I_x(a,b) (continued fraction expansion)"""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    beta_ln = _gamma_ln(a) + _gamma_ln(b) - _gamma_ln(a + b)
    bt = np.exp(-beta_ln + a * np.log(x) + b * np.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        cf = _beta_cf(a, b, x)
        return bt * cf / a
    else:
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
    """PDF of t-distribution"""
    if df <= 0:
        return 0.0
    if abs(x) > 100:
        return 1e-50
    try:
        log_coeff = _gamma_ln((df + 1) / 2) - _gamma_ln(df / 2) - 0.5 * np.log(np.pi * df)
        log_density = log_coeff - 0.5 * (df + 1) * np.log(1 + x**2 / df)
        if log_density < -700:
            return 1e-50
        result = np.exp(log_density)
        return max(result, 1e-50)
    except:
        return 1e-50


def _t_cdf(x: float, df: float) -> float:
    """CDF of t-distribution"""
    if df <= 0:
        return 0.5
    if df > 1000:
        return 0.5 * (1 + np.erf(x / np.sqrt(2)))
    if abs(x) < 1e-10:
        return 0.5
    try:
        t_squared = x * x
        beta_arg = t_squared / (df + t_squared)
        incomplete_beta = _beta_inc(0.5, df/2, beta_arg)
        if x >= 0:
            return 0.5 + 0.5 * incomplete_beta
        else:
            return 0.5 - 0.5 * incomplete_beta
    except Exception:
        return 0.5 * (1 + np.erf(x / np.sqrt(2)))


def _norm_ppf(p: float) -> float:
    """Inverse CDF of standard normal distribution (Acklam approximation)"""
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


# =============================================================================
# [Visualization]
# =============================================================================

def setup_plot_style():
    """Configure matplotlib for scientific plots"""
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


def visualize_too_good_to_be_true():
    """Compare belief updates for moderate vs extreme signals
    to illustrate the 'too good to be true' effect in the Normal-Inverse-Gamma model.

    With fixed prior parameters, a signal far from the current mean increases beta
    (variance estimate) disproportionately. Despite a higher posterior mean, the
    credible interval lower bound L_{1-eta} can actually be WORSE for a larger signal.
    """
    from matplotlib import gridspec

    setup_plot_style()
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['mathtext.fontset'] = 'cm'

    # === Fixed agent parameters (before signal) ===
    mu_t = 0.7
    O_val = 0.0
    kappa_t = 7.0
    alpha_t = 5.0
    beta_t = 3.5
    eta = 0.2

    signal_values = [2.0, 4.0]

    # === Before-signal quantities ===
    df_before = 2 * alpha_t
    sigma_before = np.sqrt(beta_t * (kappa_t + 1) / (alpha_t * (kappa_t)))
    t_q_before = _t_ppf(1.0 - eta, df_before)
    L_lower_before = mu_t - t_q_before * sigma_before

    # === After-signal quantities for each signal value ===
    after_data = []
    for S in signal_values:
        kappa_new = kappa_t + 1
        mu_new = (1 - 1 / kappa_new) * mu_t + (1 / kappa_new) * S
        alpha_new = alpha_t + 0.5
        beta_new = beta_t + (kappa_t / (2 * kappa_new)) * (S - mu_t) ** 2

        df_new = 2 * alpha_new
        sigma_new = np.sqrt(beta_new * (kappa_new + 1) / (alpha_new *kappa_new))
        t_q_new = _t_ppf(1.0 - eta, df_new)
        L_lower_new = mu_new - t_q_new * sigma_new

        after_data.append({
            'S': S,
            'mu': mu_new,
            'kappa': kappa_new,
            'alpha': alpha_new,
            'beta': beta_new,
            'df': df_new,
            'sigma': sigma_new,
            'L_lower': L_lower_new,
            'delta_beta': beta_new - beta_t,
            'adopts': L_lower_new > O_val,
        })

    # === Print summary ===
    print(f"\n{'='*60}")
    print(f"Too Good to Be True \u2014 Signal Comparison")
    print(f"{'='*60}")
    print(f"Prior: \u03bc={mu_t}, \u03ba={kappa_t}, \u03b1={alpha_t}, \u03b2={beta_t}, \u03b7={eta}, O={O_val}")
    print(f"  \u03c3 = {sigma_before:.4f}, df = {df_before}, t_q = {t_q_before:.4f}")
    print(f"  L_{{1-\u03b7}} = {L_lower_before:.4f} \u2192 {'Adopt' if L_lower_before > O_val else 'No adoption'}")
    for d in after_data:
        print(f"\nAfter S = {d['S']}:")
        print(f"  \u03bc = {d['mu']:.4f}, \u03b2 = {d['beta']:.4f} (\u0394\u03b2 = +{d['delta_beta']:.4f})")
        print(f"  \u03c3 = {d['sigma']:.4f}")
        print(f"  L_{{1-\u03b7}} = {d['L_lower']:.4f} \u2192 {'Adopt' if d['adopts'] else 'No adoption'}")
    print(f"{'='*60}\n")

    # === Create figure (2 rows x 2 columns) ===
    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.18, hspace=0.40,
                           top=0.88, bottom=0.15)

    V_range = np.linspace(-4, 5, 300)

    for col_idx, S_val in enumerate(signal_values):
        d = after_data[col_idx]

        for row_idx in range(2):
            ax = fig.add_subplot(gs[row_idx, col_idx])

            if row_idx == 0:
                mu_p = mu_t
                sigma_p = sigma_before
                df_p = df_before
                event_label = "Before signal"
            else:
                mu_p = d['mu']
                sigma_p = d['sigma']
                df_p = d['df']
                event_label = f"After signal $S = {S_val}$"

            # t-distribution PDF
            pdf = np.array([_t_pdf((v - mu_p) / sigma_p, df_p) / sigma_p
                            for v in V_range])

            # Distribution fill + line
            ax.fill_between(V_range, pdf, alpha=0.25, color='#B8D4E8')
            ax.plot(V_range, pdf, color='#2E5F8A', linewidth=2.0)

            # Shade area below O (subjective risk of adoption)
            z_O = (O_val - mu_p) / sigma_p
            prob_below_O = _t_cdf(z_O, df_p)
            below_mask = V_range <= O_val
            if np.any(below_mask):
                ax.fill_between(V_range[below_mask], 0, pdf[below_mask],
                                alpha=0.35, color='#A8D5BA')
                ax.text(-0.8, 0.03,
                        f"{prob_below_O*100:.1f}%",
                        ha='center', va='center', fontsize=14,
                        color='#1A3D5C', fontweight='bold')

            # Signal marker (after-signal row only)
            if row_idx == 1:
                ax.scatter([S_val], [0.02], marker='*', s=250, color='#FFD700',
                           alpha=0.9, edgecolor='#FFA500', linewidth=2)

            # Axis labels
            ax.set_ylabel('Density', fontsize=13)
            if row_idx == 1:
                ax.set_xlabel(
                    'Perceived Benefit of New Technology $P_{t,i}$',
                    fontsize=14, fontweight='bold')

            # Panel title
            ax.set_title(event_label, fontsize=14, loc='left',
                         fontweight='bold', color='#1A3D5C')

            # Formatting
            ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
            ax.set_ylim(0, 0.45)
            ax.set_yticks([0, 0.2, 0.4])
            ax.set_xlim(-4, 5)
            ax.tick_params(axis='both', labelsize=11)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        # Column header
        panel_label = (f"(a) Favorable Signal" if col_idx == 0
                       else f"(b) Overly Favorable Signal")
        x_pos = 0.01 if col_idx == 0 else 0.51
        fig.text(x_pos, 0.95, panel_label,
                 fontsize=20, ha='left', va='top', fontweight='bold')

    # Legend (compact)
    legend_elements = [
        plt.Line2D([0], [0], color='#2E5F8A', linewidth=2.0,
                   label='Belief Distribution'),
        plt.Rectangle((0, 0), 1, 1, fc='#A8D5BA', alpha=0.35,
                      ec='#6B8E6B', linewidth=0.5,
                      label='Subjective Risk of Adoption'),
        plt.Line2D([0], [0], marker='*', color='w',
                   markerfacecolor='#FFD700', markersize=12,
                   markeredgecolor='#FFA500', markeredgewidth=1.5,
                   label='Signal'),
    ]
    fig.legend(handles=legend_elements, fontsize=12, loc='lower center',
              ncol=3, bbox_to_anchor=(0.5, 0.0),
              framealpha=0.95, edgecolor='#CCCCCC', fancybox=False)

    plt.subplots_adjust(left=0.06, right=0.97, top=0.93, bottom=0.12)

    # Save
    filename = 'too_good_to_be_true_comparison.png'
    plt.savefig(filename, dpi=400, bbox_inches='tight', facecolor='white',
                edgecolor='none', pad_inches=0.1)
    plt.savefig('too_good_to_be_true_comparison.pdf', dpi=400,
                bbox_inches='tight', facecolor='white',
                edgecolor='none', pad_inches=0.1)
    print(f"\nFigure saved: {filename} and PDF")

    plt.show()


# =============================================================================
# [Main]
# =============================================================================

def main():
    """Main execution - visualize too good to be true effect"""
    print("="*60)
    print("[Too Good to Be True \u2014 Signal Comparison]")
    print("="*60)

    visualize_too_good_to_be_true()

    print("\nDone!")
    plt.show(block=True)


if __name__ == "__main__":
    main()
