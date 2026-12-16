import sys
import time
import numpy as np
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

var = 15


def get_term(val, k, m, n):
    """Один доданок суми ДПФ: 2 множення (val*cos, val*sin)."""
    w = 2.0 * np.pi * k * m / n
    re = val * np.cos(w)
    im = -val * np.sin(w)
    return complex(re, im), 2


def get_ck(x, k, n):
    """Коефіцієнт C_k. Додавань 2 на кожен доданок, окрім першого (m = 0)."""
    res = complex(0.0, 0.0)
    mults = 0
    adds = 0
    for m in range(n):
        t, m_ops = get_term(x[m], k, m, n)
        res += t
        mults += m_ops
        if m > 0:
            adds += 2
    return res, mults, adds


def dft(x):
    n = len(x)
    y = np.zeros(n, dtype=complex)
    m_count = 0
    a_count = 0
    t0 = time.perf_counter()
    for k in range(n):
        ck, m_ops, a_ops = get_ck(x, k, n)
        y[k] = ck
        m_count += m_ops
        a_count += a_ops
    dt = (time.perf_counter() - t0) * 1000.0
    return y, dt, m_count, a_count


def idft(y):
    n = len(y)
    x = np.zeros(n, dtype=complex)
    for m in range(n):
        s = complex(0.0, 0.0)
        for k in range(n):
            w = 2.0 * np.pi * k * m / n
            s += y[k] * complex(np.cos(w), np.sin(w))
        x[m] = s / n
    return x


if __name__ == "__main__":
    n1 = 10 + var
    np.random.seed(42)
    x1 = np.random.uniform(0.5, 10.0, n1)

    y1, dt1, mults1, adds1 = dft(x1)
    mag1 = np.abs(y1)
    phase1 = np.angle(y1)

    print(f"N: {n1}")
    print(f"Time (ms): {dt1:.4f}")
    print(f"Mults: {mults1}")
    print(f"Adds: {adds1}\n")

    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6))
    k_vals = np.arange(n1)
    ax1.stem(k_vals, mag1, basefmt=" ")
    ax1.set_title("Amplitude Spectrum |C_k|")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Magnitude")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax2.stem(k_vals, phase1, basefmt=" ", linefmt="orange", markerfmt="C1o")
    ax2.set_title("Phase Spectrum arg(C_k)")
    ax2.set_xlabel("k")
    ax2.set_ylabel("Phase (rad)")
    ax2.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show(block=False)

    raw_val = 96 + var
    b_bits = list(format(raw_val, "08b"))
    b_bits[0] = "1" if (var % 2 != 0) else "0"
    x2 = np.array([float(b) for b in b_bits])
    print("s(n):", [int(v) for v in x2])
    print()

    y2, _, _, _ = dft(x2)
    print(f"{'k':>2} | {'Re':>10} | {'Im':>10} | {'|C_k|':>10} | {'arg (rad)':>10}")
    print("-" * 52)
    for k in range(len(y2)):
        c = y2[k]
        print(f"{k:2d} | {c.real:10.4f} | {c.imag:10.4f} | {np.abs(c):10.4f} | {np.angle(c):10.4f}")
    print()

    m = 8
    t_period = 1.0
    w0 = 2.0 * np.pi / t_period
    t = np.linspace(0, t_period, 1000)
    st = y2[0].real / m
    for k in range(1, m // 2):
        st += (2.0 * np.abs(y2[k]) / m) * np.cos(k * w0 * t + np.angle(y2[k]))
    st += (y2[m // 2].real / m) * np.cos((m // 2) * w0 * t)
    t_dots = np.linspace(0, t_period * (m - 1) / m, m)

    plt.figure(figsize=(9, 4.5))
    plt.plot(t, st, label="s(t)", color="blue")
    plt.stem(t_dots, x2, linefmt="red", markerfmt="ro", basefmt=" ", label="s(n)")
    plt.title("Restored Signal s(t)")
    plt.xlabel("t")
    plt.ylabel("s(t)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show(block=False)

    rec_x = idft(y2)
    print(f"{'n':>2} | {'Original':>10} | {'Restored Re':>12} | {'Restored Im':>14}")
    print("-" * 45)
    for i in range(len(x2)):
        print(f"{i:2d} | {x2[i]:10.1f} | {rec_x[i].real:12.4f} | {rec_x[i].imag:14.4e}")
    print()
    print(f"s(0): {rec_x[0].real:.4f}")
    print(f"s(1): {rec_x[1].real:.4f}")

    plt.show()