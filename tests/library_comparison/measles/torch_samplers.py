"""Pure-PyTorch port of pypomp's GPU inverse-CDF samplers and measles log_ndtr_diff.

Matches pypomp 1.4.0's `pypomp.models.measles._samplers` (Giles 2016 inverse Poisson CDF,
Giles & Beentjes 2024 inverse Binomial CDF, Temme 1992 inverse Gamma CDF with 3-step
adjustment) and `pypomp.models.measles._dmeas.log_ndtr_diff`.

All operations are branch-free elementwise tensor ops (`torch.where`), so they execute
with zero GPU-CPU synchronisations and compose cleanly with `torch.compile`.
"""

import math

import numpy as np
import torch

GAMMA_ADJ = 3
N_GAMMA_UNIFORMS = 1 + GAMMA_ADJ
LOG_HALF = math.log(0.5)
SQRT2 = math.sqrt(2.0)

# --------------------------------------------------------------------------- helpers


def _polyval(coeffs: tuple[float, ...], x: torch.Tensor) -> torch.Tensor:
    """Unrolled Horner polynomial evaluation (highest degree first)."""
    res = torch.full_like(x, coeffs[0])
    for c in coeffs[1:]:
        res = res * x + c
    return res


def _u_max(dtype: torch.dtype) -> float:
    if dtype == torch.float64:
        return float(np.nextafter(np.float64(1.0), np.float64(0.0)))
    return float(np.nextafter(np.float32(1.0), np.float32(0.0)))


# --------------------------------------------------------------------------- dmeas


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """log(1 - exp(x)) for x < 0, accurate near 0 and for large -x (Maechler 2012)."""
    near_zero = x > LOG_HALF
    a = torch.log(-torch.expm1(torch.where(near_zero, x, -1.0)))
    b = torch.log1p(-torch.exp(torch.where(near_zero, -1.0, x)))
    return torch.where(near_zero, a, b)


def log_ndtr_diff(z_hi: torch.Tensor, z_lo: torch.Tensor) -> torch.Tensor:
    """log(Phi(z_hi) - Phi(z_lo)) for z_hi >= z_lo, accurate in both tails."""
    flip = (z_hi + z_lo) > 0.0
    hi = torch.where(flip, -z_lo, z_hi)
    lo = torch.where(flip, -z_hi, z_lo)
    log_hi = torch.special.log_ndtr(hi)
    d = torch.special.log_ndtr(lo) - log_hi
    ok = d < 0.0
    return torch.where(ok, log_hi + _log1mexp(torch.where(ok, d, -1.0)), float("-inf"))


# --------------------------------------------------------------------------- gamma (Temme 1992)

_LAM_GUESS_COEFFS: tuple[float, ...] = (
    -1.0 / 270.0,
    1.0 / 36.0,
    1.0 / 3.0,
    1.0,
    1.0,
)

_E1_COEFFS: tuple[float, ...] = (
    -3224618478943.0 / 170264214140233973760000.0,
    12699400547.0 / 153146779782796800000.0,
    -756882301459.0 / 44551790482268160000.0,
    -449.0 / 1595917323000.0,
    119937661.0 / 30505427656704000.0,
    -2152217.0 / 127673385840000.0,
    2745493.0 / 84737299046400.0,
    1231.0 / 15913705500.0,
    -454973.0 / 498845952000.0,
    37.0 / 9797760.0,
    -101.0 / 16329600.0,
    -11.0 / 382725.0,
    5.0 / 18144.0,
    -7.0 / 6480.0,
    1.0 / 1620.0,
    1.0 / 36.0,
    -1.0 / 3.0,
)

_E2_COEFFS: tuple[float, ...] = (
    52310527831.0 / 343186061137920000.0,
    -311266223.0 / 899963447040000.0,
    -100824673.0 / 571976768563200.0,
    919081.0 / 185177664000.0,
    -9281803.0 / 436490208000.0,
    10217.0 / 251942400.0,
    109.0 / 1749600.0,
    -1579.0 / 2099520.0,
    533.0 / 204120.0,
    -7.0 / 2592.0,
    -7.0 / 405.0,
)

_E3_COEFFS: tuple[float, ...] = (
    987512909021.0 / 514779091706880000.0,
    -69980826653.0 / 39598391669760000.0,
    -1359578327.0 / 129994720128000.0,
    14408797.0 / 246903552000.0,
    -18442139.0 / 130947062400.0,
    346793.0 / 5290790400.0,
    29233.0 / 36741600.0,
    -63149.0 / 20995200.0,
    449.0 / 102060.0,
)

_E4_COEFFS: tuple[float, ...] = (
    636178018081.0 / 48260539847520000.0,
    -16004851139.0 / 26398927779840000.0,
    -16968489929.0 / 194992080192000.0,
    1981235233.0 / 6666395904000.0,
    -449882243.0 / 982102968000.0,
    -269383.0 / 4232632320.0,
    319.0 / 183708.0,
)


def gammainv(
    u: torch.Tensor, alpha: torch.Tensor, newton_steps: int = 3
) -> torch.Tensor:
    """Approximate inverse Gamma(alpha, 1) CDF (Temme 1992)."""
    alpha_invalid = alpha <= 0.0
    alpha_safe = torch.where(alpha_invalid, 1.0, alpha)

    eta_0 = torch.special.ndtri(u) * torch.rsqrt(alpha_safe)
    e1 = _polyval(_E1_COEFFS, eta_0)
    e2 = _polyval(_E2_COEFFS, eta_0)
    e3 = _polyval(_E3_COEFFS, eta_0)
    e4 = _polyval(_E4_COEFFS, eta_0)

    inv_a = 1.0 / alpha_safe
    inv_a2 = inv_a * inv_a
    eta = (
        eta_0
        + e1 * inv_a
        + e2 * inv_a2
        + e3 * (inv_a2 * inv_a)
        + e4 * (inv_a2 * inv_a2)
    )

    eta2 = eta * eta
    lam_guess = _polyval(_LAM_GUESS_COEFFS, eta)
    z = torch.where(
        lam_guess <= 0.01,
        -0.5 * eta2,
        torch.log(torch.clamp(lam_guess, min=1e-10)),
    )
    for _ in range(newton_steps):
        expm1_z = torch.expm1(z)
        val = expm1_z - z - 0.5 * eta2
        grad_small = expm1_z.abs() < 1e-6
        safe_grad = torch.where(grad_small, 1.0, expm1_z)
        step = torch.where(grad_small, 0.0, val / safe_grad)
        z = z - step

    x = alpha_safe * torch.exp(z)
    x = torch.where(u == 0.0, 0.0, x)
    x = torch.where(u == 1.0, float("inf"), x)
    x = torch.where((u < 0.0) | (u > 1.0) | alpha_invalid, float("nan"), x)
    return torch.clamp(x, min=0.0)


def gamma(u: torch.Tensor, alpha: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """fast_gamma from `N_GAMMA_UNIFORMS` leading slices of uniforms `u`.

    `idx` is `torch.arange(GAMMA_ADJ - 1, -1, -1)` reshaped for broadcasting with `alpha`.
    """
    u = u.clamp(1e-7, 1.0 - 1e-7)
    x = gammainv(u[0], alpha + GAMMA_ADJ)
    adj = torch.pow(u[1:], 1.0 / (alpha.unsqueeze(0) + idx))
    return x * adj.prod(dim=0)


# --------------------------------------------------------------------------- poisson (Giles 2016)

_RM_COEFFS: tuple[float, ...] = (
    2.82298751e-07,
    -2.58136133e-06,
    1.02118025e-05,
    -2.37996199e-05,
    4.05347462e-05,
    -6.63730967e-05,
    1.24762566e-04,
    -2.56970731e-04,
    5.58953132e-04,
    -1.33129194e-03,
    3.70367937e-03,
    -1.38888706e-02,
    1.66666667e-01,
)

_T_COEFFS: tuple[float, ...] = (
    1.86386867e-05,
    -2.07319499e-04,
    9.68945100e-04,
    -2.47340054e-03,
    3.79952985e-03,
    -3.86717047e-03,
    3.46960934e-03,
    -4.14125511e-03,
    5.86752093e-03,
    -8.38583787e-03,
    1.32793933e-02,
    -2.77755360e-02,
    3.33333333e-01,
)

_X_COEFFS: tuple[float, ...] = (
    -1.45852240e-04,
    1.46121529e-03,
    -6.10328845e-03,
    1.38117964e-02,
    -1.86988746e-02,
    1.68155118e-02,
    -1.33947970e-02,
    1.35698573e-02,
    -1.55377333e-02,
    1.74065334e-02,
    -1.98011178e-02,
)


def poissoninv(
    u: torch.Tensor,
    lam: torch.Tensor,
    max_newton_loops: int = 5,
    max_inverse_cdf_loops: int = 20,
) -> torch.Tensor:
    """Approximate inverse Poisson CDF (Giles 2016)."""
    u, lam = torch.broadcast_tensors(u, lam)
    tiny = torch.finfo(u.dtype).tiny

    lam_invalid = lam <= 0.0
    lam_safe = torch.where(lam_invalid, 1.0, lam)

    large_lambda = lam_safe > 4.0
    s = torch.special.ndtri(u.clamp(tiny, _u_max(u.dtype))) * torch.rsqrt(lam_safe)

    # Central region
    rm = _polyval(_RM_COEFFS, s)
    rm = s + s * (rm * s)
    t_c = _polyval(_T_COEFFS, rm)
    x_c = _polyval(_X_COEFFS, rm) / lam_safe
    x_central = torch.floor(lam_safe + (x_c + t_c) + lam_safe * rm)

    # Newton region (guard s so inactive lanes stay finite)
    in_central = (s > -0.6833501) & (s < 1.777993)
    use_newton = large_lambda & (~in_central) & (s > -SQRT2)
    s_n = torch.where(use_newton, s, 2.0)
    r = torch.clamp(1.0 + s_n, min=0.1)
    r_prev = r
    for it in range(max_newton_loops):
        keep = (
            torch.ones_like(r, dtype=torch.bool)
            if it == 0
            else ((r - r_prev).abs() > 1e-5)
        )
        t_n = torch.log(r)
        s2 = torch.sqrt(torch.clamp(2.0 * ((1.0 - r) + r * t_n), min=0.0))
        s2 = torch.where(r < 1.0, -s2, s2)
        t_safe = torch.where(t_n.abs() < tiny, 1.0, t_n)
        next_r = torch.clamp(r - (s2 - s_n) * s2 / t_safe, min=0.1 * r)
        r_prev = torch.where(keep, r, r_prev)
        r = torch.where(keep, next_r, r)

    t_n = torch.log(r)
    t_safe = torch.where(t_n.abs() < tiny, 1.0, t_n)
    sqrt_term = torch.sqrt(torch.clamp(2.0 * r * ((1.0 - r) + r * t_n), min=0.0))
    log_corr = torch.log(
        torch.clamp(sqrt_term / torch.clamp((r - 1.0).abs(), min=tiny), min=tiny)
    )
    x_n = lam_safe * r + log_corr / t_safe
    x_n = torch.floor(x_n - 0.0218 / (x_n + 0.065 * lam_safe))

    x_non_central = torch.where(s > -SQRT2, x_n, 0.0)
    x_large = torch.where(
        large_lambda, torch.where(in_central, x_central, x_non_central), 0.0
    )

    # Bottom-up (+ top-down refinement) when x_large <= 10.
    # Clamp lam_bu on inactive lanes so exp(0.5 * lam_bu) never overflows on huge cohort bursts.
    bottom_up = x_large <= 10.0
    lam_bu = torch.where(bottom_up, torch.clamp(lam_safe, max=40.0), 1.0)
    lami = 1.0 / lam_bu
    t0 = torch.exp(0.5 * lam_bu)
    del0 = torch.where(u > 0.5, t0 * (1e-6 * t0), 0.0)
    s_bu = 1.0 - t0 * (u * t0) + del0
    x_bu = torch.zeros_like(u)
    delta = del0
    for _ in range(max_inverse_cdf_loops):
        keep = s_bu < 0.0
        x_next = x_bu + 1.0
        t_next = x_next * lami
        x_bu = torch.where(keep, x_next, x_bu)
        s_bu = torch.where(keep, t_next * s_bu + 1.0, s_bu)
        delta = torch.where(keep, t_next * delta, delta)

    need_td = bottom_up & (s_bu < 2.0 * delta)
    delta_scaled = 1e6 * delta
    t_thresh = 1e7 * delta_scaled
    delta_hi = (1.0 - u) * delta_scaled
    x_hi = x_bu
    for _ in range(max_inverse_cdf_loops):
        cond = delta_hi < t_thresh
        x_next = x_hi + 1.0
        x_hi = torch.where(cond, x_next, x_hi)
        delta_hi = torch.where(cond, delta_hi * (x_next * lami), delta_hi)

    x_lo = x_hi
    s_lo = delta_hi
    t_lo = torch.ones_like(u)
    for _ in range(max_inverse_cdf_loops):
        cond = s_lo > 0.0
        t_next = t_lo * (x_lo * lami)
        x_lo = torch.where(cond, x_lo - 1.0, x_lo)
        s_lo = torch.where(cond, s_lo - t_next, s_lo)
        t_lo = torch.where(cond, t_next, t_lo)

    x_bu_final = torch.where(need_td, x_lo, x_bu)
    x = torch.where(bottom_up, x_bu_final, x_large)

    x = torch.where(u == 0.0, 0.0, x)
    x = torch.where(u == 1.0, float("inf"), x)
    x = torch.where((u < 0.0) | (u > 1.0) | lam_invalid, float("nan"), x)
    return torch.clamp(x, min=0.0)


def poisson(u: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """fast_poisson from pre-drawn uniforms, matching pypomp's `_samplers.poisson`."""
    x = poissoninv(torch.clamp(u, max=_u_max(u.dtype)), lam)
    return torch.minimum(x, lam + 10.0 * torch.sqrt(torch.clamp(lam, min=1.0)))


# --------------------------------------------------------------------------- binomial (Giles & Beentjes 2024)


def binominv(
    u: torch.Tensor,
    n: torch.Tensor,
    p: torch.Tensor,
    exact_max: int = 8,
) -> torch.Tensor:
    """Approximate inverse Binomial CDF (Giles & Beentjes 2024, order=2)."""
    u, n, p = torch.broadcast_tensors(u, n, p)
    finfo = torch.finfo(u.dtype)
    tiny, eps = finfo.tiny, finfo.eps

    invalid_n = n < 0.0
    invalid = invalid_n | (p < 0.0) | (p > 1.0) | (u < 0.0) | (u > 1.0)

    flip = p > 0.5
    p_safe = torch.where(flip, 1.0 - p, p).clamp(0.0, 1.0)
    u_flipped = torch.where(flip, 1.0 - u, u)
    n_safe = torch.where(invalid_n, 1.0, n)

    q = 1.0 - p_safe
    np_ = n_safe * p_safe

    # Asymptotic Q_N2 approximation
    u_safe = u_flipped.clamp(eps, 1.0 - eps)
    w = torch.special.ndtri(u_safe)
    w2 = w * w
    w3 = w2 * w
    w4 = w3 * w
    npq = np_ * q
    sqrt_npq = torch.sqrt(torch.clamp(npq, min=tiny))
    pq = p_safe * q

    q_n0 = np_ + sqrt_npq * w + (2.0 + 2.0 * p_safe + (q - p_safe) * w2) / 6.0
    term2 = ((-2.0 + 14.0 * pq) * w + (-1.0 - 2.0 * pq) * w3) / torch.clamp(
        72.0 * sqrt_npq, min=tiny
    )
    term3 = ((p_safe - q) * (2.0 + pq) * (16.0 - 7.0 * w2 - 3.0 * w4)) / torch.clamp(
        1620.0 * npq, min=tiny
    )
    ok_corr = npq >= 1.0
    q_u = q_n0 + torch.where(ok_corr, term2 + term3, 0.0)

    k_large = torch.minimum(torch.clamp(torch.floor(q_u), min=0.0), n_safe)
    k_large = torch.floor(torch.minimum(k_large, np_ + 6.0 * sqrt_npq + 5.0))

    # Bottom-up exact CDF for small means / small quantiles
    u_exact = u_flipped.clamp(0.0, 1.0)
    q_safe = q.clamp(tiny, 1.0)
    ratio_mult = p_safe / q_safe
    pmf = torch.where(n_safe == 0.0, 1.0, torch.exp(n_safe * torch.log1p(-p_safe)))
    cdf = pmf
    found = cdf >= u_exact
    res = torch.zeros_like(u_exact)
    stall_thresh = 1.0 - eps * 10.0
    for i in range(1, exact_max):
        num = torch.clamp(n_safe - (i - 1), min=0.0)
        pmf = pmf * (num / i) * ratio_mult
        cdf = cdf + pmf
        found_now = (cdf >= u_exact) | ((cdf > stall_thresh) & (pmf < eps))
        res = torch.where((~found) & found_now, float(i), res)
        found = found | found_now

    k_exact = torch.minimum(
        torch.clamp(torch.where(found, res, k_large), min=0.0), n_safe
    )
    use_exact = (np_ < 4.0) | (k_large < 10.0)
    k_approx = torch.where(use_exact, k_exact, k_large)
    k_res = torch.where(flip, n_safe - k_approx, k_approx)

    k_res = torch.where((n == 0.0) | (u == 0.0) | (p == 0.0), 0.0, k_res)
    k_res = torch.where((u == 1.0) | (p == 1.0), n_safe, k_res)
    k_res = torch.where((n == 0.0) | (u == 0.0) | (p == 0.0), 0.0, k_res)
    k_res = torch.minimum(torch.clamp(k_res, min=0.0), n_safe)
    return torch.where(invalid, float("nan"), k_res)


def binom(u: torch.Tensor, n: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """fast_binomial from pre-drawn uniforms, matching pypomp's `_samplers.binom`."""
    tiny = torch.finfo(u.dtype).tiny
    return binominv(u.clamp(tiny, _u_max(u.dtype)), n, p.clamp(0.0, 1.0))


def euler_probs(
    r0: torch.Tensor, r1: float, dt: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exit probabilities for rates (r0, r1) over step dt."""
    r_sum = r0 + r1
    scale = (1.0 - torch.exp(-r_sum * dt)) / r_sum
    return r0 * scale, r1 * scale


def multinom_exits(
    u0: torch.Tensor,
    u1: torch.Tensor,
    n: torch.Tensor,
    p0: torch.Tensor,
    p1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Counts leaving a class of size n with exit probabilities p0 and p1."""
    x0 = binom(u0, n, p0)
    p_rem = 1.0 - p0
    x1 = binom(u1, n - x0, p1 / torch.where(p_rem > 0.0, p_rem, 1.0))
    return x0, x1


def euler_exits(
    u0: torch.Tensor,
    u1: torch.Tensor,
    n: torch.Tensor,
    r0: torch.Tensor,
    r1: float,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Euler-multinomial counts leaving a class via rates r0 and r1 over one step."""
    p0, p1 = euler_probs(r0, r1, dt)
    return multinom_exits(u0, u1, n, p0, p1)
