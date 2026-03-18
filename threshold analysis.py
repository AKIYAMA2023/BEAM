import numpy as np
import matplotlib.pyplot as plt


def q_from_eta(alpha_t, eta):
    """
    q_{t,i} := t^{-1}_{2*alpha_t}(1 - eta)
    requires scipy; if not available, raise and you can pass q directly.
    """
    try:
        from scipy.stats import t
    except ImportError as e:
        raise ImportError("scipy が無いので q を計算できません。q を直接渡してください。") from e

    df = 2.0 * alpha_t
    p = 1.0 - eta
    return float(t.ppf(p, df))

def mu_update(mu_t, s, kappa_t):
    kappa_t1 = kappa_t + 1.0  # = kappa_{t+1}
    return mu_t + (s - mu_t) / kappa_t1

def beta_update(beta_t, mu_t, s, kappa_t):
    kappa_t1 = kappa_t + 1.0  # = kappa_{t+1}
    return beta_t + (kappa_t / (2.0 * kappa_t1)) * (s - mu_t)**2

def Psi_ti(s, mu_t, O, kappa_t, alpha_t, beta_t, eta=None, q=None):
    """
    Psi_{t,i}(s) = mu_{t+1,i}(s) - O - q_{t,i} * sqrt( beta_{t+1,i}(s) * kappa_{t+2,i} / (L * kappa_{t+1,i}) )
    where:
      kappa_{t+1,i} = kappa_t + 1 (=K)
      kappa_{t+2,i} = kappa_t + 2 (=K+1)
      L = alpha_t + 1/2
    q_{t,i} = t^{-1}_{2*alpha_t}(1-eta)
    """
    s = np.asarray(s, dtype=float)

    kappa_t1 = kappa_t + 1.0                 # kappa_{t+1}
    kappa_t2 = kappa_t + 2.0          # kappa_{t+2} = K+1
    alpha_t1 = alpha_t + 0.5

    if q is None:
        if eta is None:
            raise ValueError("eta か q のどちらかを指定してください。")
        q = q_from_eta(alpha_t, eta)

    mu_t1 = mu_update(mu_t, s, kappa_t)
    beta_t1 = beta_update(beta_t, mu_t, s, kappa_t)

    # penalty term:
    penalty = q * np.sqrt(beta_t1 * kappa_t2 / (alpha_t1 * kappa_t1))


    return mu_t1 - O - penalty


# ---- 例（ここを自分の値に）----
mu_t   = 0.0
O      = 0.2
kappa_t = 10.0
alpha_t = 5.0
beta_t  = 1.0
eta     = 0.1   # 例: 10%

s = 0.5
print("Psi(s) =", Psi_ti(s, mu_t, O, kappa_t, alpha_t, beta_t, eta=eta))


# 上で定義した Psi_ti をそのまま使います

def plot_Psi(mu_t, O, kappa_t, alpha_t, beta_t, eta=None, q=None,
             s_min=-5, s_max=5, n=2001):
    s_grid = np.linspace(s_min, s_max, n)
    psi_vals = Psi_ti(s_grid, mu_t, O, kappa_t, alpha_t, beta_t, eta=eta, q=q)

    plt.figure()
    plt.plot(s_grid, psi_vals, label=r'$\Psi_{t,i}(s)$')
    plt.axhline(0, linewidth=1)
    plt.xlabel(r'$s$')
    plt.ylabel(r'$\Psi_{t,i}(s)$')
    plt.legend()
    plt.show()

    # 参考：どこで Psi>0 か（近似）
    mask = psi_vals > 0
    if not mask.any():
        print("この描画範囲では Psi(s)>0 は見つかりませんでした。")
    else:
        idx = np.where(mask)[0]
        # 連続ブロックを区間として表示
        breaks = np.where(np.diff(idx) > 1)[0]
        starts = np.r_[idx[0], idx[breaks + 1]]
        ends   = np.r_[idx[breaks], idx[-1]]
        print("Psi(s)>0 の近似区間（このグリッド上）:")
        for a, b in zip(starts, ends):
            print(f"  s in ({s_grid[a]:.6g}, {s_grid[b]:.6g})")

# ---- 例（ここを自分の値に）----
plot_Psi(mu_t=0.7, O=0, kappa_t=7.0, alpha_t=5.0, beta_t=3.5, eta=0.2,
         s_min=1, s_max=5, n = 201)
