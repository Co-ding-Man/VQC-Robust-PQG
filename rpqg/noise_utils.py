import numpy as np

__all__ = [
    "lorentzian_psd",
    "white_noise_psd",
    "white_noise_with_limit_psd",
    "pink_noise_psd",
    "pink_noise_with_limit_psd",
    "generate_noise_from_psd",
    "generate_noise_trigonometric",
    "normalize_psd",
]


# 常用噪声 PSD（均为单边谱，采用角频率，单位为 rad/s）
def lorentzian_psd(sigma: float, gamma: float, f0: float = 0.0):
    """Generate a Lorentzian power spectral density (PSD) function.

    The returned function computes the Lorentzian PSD
    S (f) = 2 * sigma^2 * gamma / ((f - f0)^2 + gamma^2)
    for a given frequency or array of frequencies.

    Parameters
    ----------
    sigma : float
        Amplitude parameter (standard deviation) of the underlying noise process.
        Should be non-negative.
    gamma : float
        Half-width at half-maximum (HWHM) of the Lorentzian peak. Must be positive
        to avoid division by zero and to produce a valid Lorentzian shape.
    f0 : float, optional
        Center frequency of the Lorentzian peak. Default is 0.0.
    Returns
    -------
    callable
        A function psd_func(freqs) that accepts a scalar or array-like of
        frequencies (same units as f0) and returns the PSD evaluated at those
        frequencies. The returned values will be of the same shape as the input.
    Notes
    -----
    - The formula above is written as a function of frequency f. If you work with
      angular frequency ω, convert consistently (ω = 2πf) or adjust f0 and freqs.
    - The implementation is compatible with NumPy arrays (vectorized operations)
      if NumPy is used when calling the returned function.
    - Physically, the integral of the Lorentzian PSD over frequency is finite:
      it integrates to 2π * sigma**2 (when interpreted appropriately depending on
      whether frequency or angular frequency is used).
    Examples
    --------
    >>> psd = lorentzian_psd(sigma=0.5, gamma=1.0, f0=0.2)
    >>> import numpy as np
    >>> freqs = np.linspace(-5, 5, 101)
    >>> S = psd(freqs)  # S has shape (101,)
    """

    def psd_func(freqs):
        return 2 * sigma**2 * gamma / ((freqs - f0) ** 2 + gamma**2)

    return psd_func


# lorentzian noise with multiple peaks
def lorentzian_multi_psd(peaks):
    """
    Create a PSD function that is a sum of multiple Lorentzian peaks.

    Parameters
    ----------
    peaks : iterable
        Each element can be either
          - a tuple/list (sigma, gamma, f0)
          - a dict with keys 'sigma', 'gamma' and optional 'f0' (default 0.0)
        sigma must be non-negative, gamma must be positive, f0 is the center frequency.

    Returns
    -------
    callable
        psd_func(freqs) that returns the summed Lorentzian PSD evaluated at freqs.
    """
    parsed = []
    for p in peaks:
        if isinstance(p, dict):
            sigma = p.get("sigma")
            gamma = p.get("gamma")
            f0 = p.get("f0", 0.0)
        else:
            try:
                sigma, gamma, f0 = p
            except Exception:
                raise ValueError(
                    "Each peak must be a (sigma, gamma, f0) tuple or a dict with keys 'sigma','gamma','f0'."
                )
        if sigma is None or gamma is None:
            raise ValueError("sigma and gamma must be provided for each peak")
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        parsed.append((float(sigma), float(gamma), float(f0)))

    def psd_func(freqs):
        freqs = np.asarray(freqs)
        S = np.zeros_like(freqs, dtype=float)
        for sigma, gamma, f0 in parsed:
            S += 2 * sigma**2 * gamma / ((freqs - f0) ** 2 + gamma**2)
        return S

    return psd_func


def white_noise_psd(sigma: float):
    """
    Generate white noise power spectral density function.

    S(ω) = 2σ²
    """

    def psd_func(freqs):
        return 2 * sigma**2 * np.ones_like(freqs)

    return psd_func


# 带限白噪声
def white_noise_with_limit_psd(
    sigma: float, freq_low: float = 1e-3, freq_high: float = 1e3
):
    """
    Generate white noise power spectral density function with a band limit.

    S(ω) = 2σ² / (freq_high - freq_low)  (for freq_low < ω < freq_high)
    S(ω) = 0  (for ω < freq_low or ω > freq_high)
    """

    # 检验参数合法性
    # 频率都要大于0
    if freq_low < 0 or freq_high < 0:
        raise ValueError("freq_low and freq_high must be non-negative")
    if freq_low >= freq_high:
        raise ValueError("freq_low must be less than freq_high")
    if sigma <= 0:  # 检验参数合法性
        raise ValueError("sigma must be positive")

    def psd_func(freqs):
        return np.where(
            (freqs > freq_low) & (freqs < freq_high),
            2 * sigma**2 / (freq_high - freq_low),
            0,
        )

    return psd_func


def pink_noise_psd(sigma: float, alpha: float = 1.0):
    """
    Generate 1/f^α noise power spectral density function.

    S(ω) = 2σ² / ω^α  (for ω > 0)
    """

    def psd_func(freqs):
        # Avoid division by zero at DC
        freqs_safe = np.where(freqs == 0, 1e-10, freqs)
        return 2 * sigma**2 / (freqs_safe**alpha)

    return psd_func


# 带限粉噪声
def pink_noise_with_limit_psd(
    sigma: float, alpha: float = 1.0, freq_low: float = 1e-3, freq_high: float = 1e3
):
    """
    Generate pink noise power spectral density function with a band limit.

    S(ω) = 2σ² / ω^α  (for freq_low < ω < freq_high)
    S(ω) = 0  (for ω < freq_low or ω > freq_high)

    TODO: 带限会影响总功率，或许需要调整sigma以保证总功率不变，目前仅简单截断频谱。
    """
    # 检验参数合法性
    # 频率都要大于0
    if freq_low < 0 or freq_high < 0:
        raise ValueError("freq_low and freq_high must be non-negative")
    if freq_low >= freq_high:
        raise ValueError("freq_low must be less than freq_high")
    if sigma <= 0:  # 检验参数合法性
        raise ValueError("sigma must be positive")

    def psd_func(freqs):
        # Avoid division by zero at DC
        freqs_safe = np.where(freqs == 0, 1e-10, freqs)
        return np.where(
            (freqs > freq_low) & (freqs < freq_high),
            2 * sigma**2 / (freqs_safe**alpha),
            0,
        )

    return psd_func


# TODO: 需要设置 ws_scale，用于调节频率范围
# TODO:
def generate_noise_from_psd(
    target_psd_func, freqs, freq_scale, fs, duration, nfft=None, seed=42
):
    """
    根据自定义PSD生成实值噪声信号

    参数:
    -----------
    target_psd_func : callable
        目标PSD函数，输入频率数组(Hz)，返回PSD值(V^2/Hz)
    freqs : ndarray
        频率数组 (rad/s)：带入 target_psd_func 计算 PSD
    freq_scale : int
        频率缩放因子：用于调整频率分辨率
    fs : float
        采样频率 (Hz)：用来确定生成信号点数
    duration : float
        信号时长 (秒)
    nfft : int, optional
        FFT点数（默认为大于信号长度的最小2的幂）
    seed : int, optional
        随机种子（保证可重复性）

    返回:
    -----------
    t : ndarray
        时间数组 (秒)
    x : ndarray
        生成的噪声信号 (V)
    """
    if seed is not None:
        np.random.seed(seed)

    # fs_Hz = fs / (2 * np.pi)  # 将采样频率转换为Hz (已经转为Hz单位)

    # 1. 构建时域和频域参数
    n_samples = int(fs * duration)
    print("n_samples:", n_samples)
    nfft = n_samples * int(freq_scale)  # 初始估计FFT点数
    if nfft is None:
        nfft = (
            2 ** int(np.ceil(np.log2(n_samples / freq_scale)))  # * 16
        )  # 下一个2的幂的16倍，增加频率分辨率

    # 时间轴
    t = np.arange(n_samples) / fs

    # 频率轴（单边）(rad/s)
    # freqs = np.fft.rfftfreq(nfft, 1 / fs)  # 0, fs/nfft, ..., fs/2

    # 2. 计算目标PSD在对应频率点的值
    valid = freqs > 0
    psd_target = target_psd_func(freqs)  # V^2/Hz
    psd_target[valid] = target_psd_func(freqs[valid])
    psd_target[~valid] = 0  # 将无效频率的PSD设为0 （如f=0处）

    # 3. 构建频谱幅度（关键步骤！）
    # 幅度 = sqrt(PSD * N * fs / 2)  # 考虑Parseval定理归一化
    # 更精确的幅度（考虑rfft的频率映射关系）:
    spectrum_magnitude = np.sqrt(psd_target * nfft * fs / 2)

    # 对于rfft，除了DC和Nyquist外的频率点需要额外的√2因子
    # 因为它们代表正负频率的合并能量
    # spectrum_magnitude[1:-1] = spectrum_magnitude[1:-1] / np.sqrt(2)
    # spectrum_magnitude[1:-1] = spectrum_magnitude[1:-1] / 2

    # 处理直流和奈奎斯特点（这两个点不翻倍）
    # spectrum_magnitude[0] = np.sqrt(psd_target[0] * nfft * fs)
    # if nfft % 2 == 0:  # 当nfft为偶数时，Nyquist点存在
    #     spectrum_magnitude[-1] = np.sqrt(psd_target[-1] * nfft * fs)

    # 4. 生成随机相位并构建复数频谱
    # 对于rfft，需要处理DC和Nyquist为实数
    random_phases = np.random.uniform(0, 2 * np.pi, len(freqs) - 2)

    # 构建复数频谱（rfft格式）
    spectrum = np.zeros_like(spectrum_magnitude, dtype=complex)
    spectrum[0] = spectrum_magnitude[0]  # DC分量（实数）
    if nfft % 2 == 0:
        spectrum[-1] = spectrum_magnitude[-1]  # Nyquist分量（实数）
        spectrum[1:-1] = spectrum_magnitude[1:-1] * np.exp(1j * random_phases)
    else:
        spectrum[1:] = spectrum_magnitude[1:] * np.exp(1j * random_phases)

    # 5. 逆傅里叶变换得到时域信号
    x = np.fft.irfft(spectrum, n=nfft)
    print("Generated signal length:", len(x))

    # 6. 截断到实际时长
    noise = x[:n_samples]

    return t, x, noise


def generate_noise_trigonometric(
    target_psd_func, freq_range, fs, duration, num_freqs=1000, seed=42
):
    """
    使用三角函数直接生成噪声信号（不使用FFT）

    根据公式: β(t) = Σ F_i * cos(ω_i * t + φ_i)
    其中: F_i² = (2/π) * ∫[ω_i - δω/2 to ω_i + δω/2] S(ω) dω
          δω = ω_i - ω_{i-1}
          φ_i ~ Uniform[0, 2π]

    参数:
    -----------
    target_psd_func : callable
        目标功率谱密度函数（归一化），输入角频率 (rad/s)，返回 PSD 值
    freq_range : tuple of float
        频率范围 (ω_min, ω_max) in rad/s
    fs : float
        采样频率 (Hz)
    duration : float
        信号时长 (秒)
    num_freqs : int, optional
        离散化的频率点数量，默认 1000
    seed : int, optional
        随机种子（保证可重复性），默认 42

    返回:
    -----------
    t : ndarray
        时间数组 (秒)
    noise : ndarray
        生成的噪声信号

    示例:
    -----------
    >>> # 生成白噪声
    >>> psd = white_noise_psd(sigma=0.1)
    >>> t, noise = generate_noise_trigonometric(psd, (0.1, 100), fs=1000, duration=10)
    >>>
    >>> # 生成洛伦兹噪声
    >>> psd = lorentzian_psd(sigma=0.5, gamma=1.0, f0=10.0)
    >>> t, noise = generate_noise_trigonometric(psd, (0.1, 100), fs=1000, duration=10)
    """
    if seed is not None:
        np.random.seed(seed)

    # 1. 构建时间轴
    n_samples = int(fs * duration)
    t = np.linspace(0, duration, n_samples + 1, endpoint=True)

    # 2. 生成离散频率点（均匀分布在 freq_range 内）
    omega_min, omega_max = freq_range
    omegas = np.linspace(omega_min, omega_max, num_freqs + 1, endpoint=True)  # rad/s
    delta_omega = omegas[1] - omegas[0] if num_freqs > 1 else omega_max - omega_min

    # 3. 计算每个频率对应的振幅 F_i（使用梯形积分）
    # 原公式: F_i² = ∫_{ω_i-Δω/2}^{ω_i+Δω/2} S(ω) dω
    # 这里 omegas 是 num_freqs+1 个区间边界点，区间宽度为 delta_omega
    edges = omegas  # 边界点，长度为 num_freqs+1
    delta_omega = edges[1] - edges[0]
    psd_edges = target_psd_func(edges)  # 在边界点处采样 PSD
    # 对每个区间 [edges[i], edges[i+1]] 使用梯形法近似积分
    integrals = 0.5 * (psd_edges[:-1] + psd_edges[1:]) * delta_omega
    F_squared = np.maximum(integrals, 0.0)
    F_i = np.sqrt(F_squared)
    # 使用每个区间的中心频率作为三角项的角频率，覆盖 num_freqs 个频点
    omegas = 0.5 * (edges[:-1] + edges[1:])

    # 4. 生成随机相位 φ_i ~ Uniform[0, 2π]
    phi_i = np.random.uniform(0, 2 * np.pi, num_freqs)

    # 5. 使用三角函数生成噪声
    # β(t) = Σ F_i * cos(ω_i * t + φ_i)
    noise = np.zeros(n_samples + 1)

    for i in range(num_freqs):
        noise += F_i[i] * np.cos(omegas[i] * t + phi_i[i])

    return t, noise


def normalize_psd(psd_func, freq_range=(1e-6, 1e6), method="numerical", **kwargs):
    """
    归一化任意 PSD 函数，使其在指定频率范围的积分等于 1。

    Parameters
    ----------
    psd_func : callable
        待归一化的 PSD 函数，输入频率 (rad/s)，返回 PSD 值。
    freq_range : tuple of float, optional
        积分的频率范围 (ω_min, ω_max) in rad/s，默认 (1e-6, 1e6)。
        对于理论上积分到无穷的情况，使用足够大的范围近似。
    method : str, optional
        积分方法:
        - 'numerical': 使用数值积分（scipy.integrate.quad）
        - 'simpson': 使用辛普森法则（适用于离散点）
        - 'trapz': 使用梯形法则（适用于离散点）
        默认 'numerical'。
    **kwargs : dict
        传递给积分方法的额外参数。
        对于 'numerical': 可传递 scipy.integrate.quad 的参数（如 limit, epsabs, epsrel）
        对于 'simpson'/'trapz': 可传递 'num_points' 指定采样点数（默认 10000）

    Returns
    -------
    callable
        归一化的 PSD 函数，其在指定范围的积分约等于 1。

    Raises
    ------
    ValueError
        如果积分结果为 0 或负数。
    ImportError
        如果选择 'numerical' 方法但未安装 scipy。

    Notes
    -----
    - 对于带限 PSD（在某些频率外为 0），freq_range 应覆盖非零区域。
    - 对于发散的 PSD（如无限带宽的白噪声），必须使用有限 freq_range。
    - 数值积分方法更精确但较慢，离散方法更快但精度取决于采样点数。

    Examples
    --------
    >>> # 归一化白噪声（需要指定有限频率范围）
    >>> psd = white_noise_psd(sigma=0.1)
    >>> psd_norm = normalize_psd(psd, freq_range=(0.1, 100))
    >>>
    >>> # 归一化粉噪声
    >>> psd = pink_noise_psd(sigma=0.1, alpha=1.0)
    >>> psd_norm = normalize_psd(psd, freq_range=(0.1, 100))
    >>>
    >>> # 使用辛普森法则（更快）
    >>> psd_norm = normalize_psd(psd, freq_range=(0.1, 100),
    ...                          method='simpson', num_points=5000)
    """
    omega_min, omega_max = freq_range

    if omega_min < 0:
        raise ValueError("freq_range must have non-negative frequencies")
    if omega_min >= omega_max:
        raise ValueError(
            "freq_range must be (omega_min, omega_max) with omega_min < omega_max"
        )

    # 计算积分
    if method == "numerical":
        try:
            from scipy.integrate import quad
        except ImportError:
            raise ImportError(
                "scipy is required for numerical integration. "
                "Install it with: pip install scipy"
            )

        # 提取 quad 的参数
        quad_kwargs = {
            k: v for k, v in kwargs.items() if k in ["limit", "epsabs", "epsrel"]
        }
        if "limit" not in quad_kwargs:
            quad_kwargs["limit"] = 100

        integral, error = quad(psd_func, omega_min, omega_max, **quad_kwargs)

    elif method in ["simpson", "trapz"]:
        num_points = kwargs.get("num_points", 10000)

        # 对于可能在低频发散的 PSD（如粉噪声），使用对数采样
        if omega_min > 0:
            omegas = np.logspace(np.log10(omega_min), np.log10(omega_max), num_points)
        else:
            # 如果 omega_min = 0，使用线性采样并从一个小值开始
            omegas = np.linspace(max(omega_min, 1e-10), omega_max, num_points)

        psd_values = psd_func(omegas)

        if method == "simpson":
            try:
                from scipy.integrate import simpson

                integral = simpson(psd_values, x=omegas)
            except ImportError:
                raise ImportError(
                    "scipy is required for Simpson integration. "
                    "Install it with: pip install scipy"
                )
        else:  # trapz
            trapz_fn = getattr(np, "trapezoid", np.trapz)
            integral = trapz_fn(psd_values, x=omegas)

    else:
        raise ValueError(
            f"Unknown method '{method}'. Choose from 'numerical', 'simpson', 'trapz'."
        )

    # 确保 integral 是标量
    if isinstance(integral, np.ndarray):
        integral = float(integral.item())
    else:
        integral = float(integral)

    if integral <= 0:
        raise ValueError(
            f"Integral of PSD is {integral:.6e} (must be positive). "
            "Check your PSD function and freq_range."
        )

    # 创建归一化的 PSD 函数
    normalization_factor = 1.0 / integral

    def psd_func_normalized(freqs):
        return psd_func(freqs) * normalization_factor

    return psd_func_normalized
