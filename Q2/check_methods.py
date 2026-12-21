"""Check of the method definitions, without training:  python check_methods.py

For every trained method it reports the step at which the SNR of the low, middle and high
band falls below 1, and checks by simulation that the noised data have the power in each
bin that the tables a and s promise. Expected: M3, M3w and M5 bury the high band at the
step of M1 with gamma = 3; M4 and M6 bury every bin at the same step.
"""
import argparse
import json
import os

import numpy as np

import q2_common as c

CHECK_FRACTIONS = (0.1, 0.26, 0.5, 1.0)     # of the number of steps: 100, 260, 500, 1000 of 1000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_setting_argument(p)
    c.use_setting(p.parse_args().setting)
    check_steps = tuple(round(f * c.N) for f in CHECK_FRACTIONS)
    x0, rho, info = c.load_training()
    rng = np.random.default_rng(1)
    eps = rng.standard_normal(x0.shape)
    rows = {}
    print(f"training windows {x0.shape}, bins {c.K}, inflated bins {c.KAPPA} "
          f"(bins {c.K - c.KAPPA}-{c.K - 1})")
    print("method     step at which the SNR falls below 1                 largest error of the")
    print("           low      middle   high     per bin: min     max     simulated bin power")
    for name in c.TRAIN_METHODS:
        m = c.make_method(name, rho)
        assert np.allclose(m.a[0], 1.0) and np.allclose(m.s[0], 0.0)
        assert np.all(np.diff(m.a, axis=0) < 0) and np.all(np.diff(m.s, axis=0) > 0)
        coefs = c.reverse_coefficients(m)
        assert all(np.all(np.isfinite(v)) for v in coefs) and np.allclose(coefs[2][1], 0.0)
        cross = {b: c.crossing_step(c.band_snr(m, rho, sl)) for b, sl in c.BANDS.items()}
        per_bin = [c.crossing_step(c.band_snr(m, rho, slice(k, k + 1))) for k in range(c.K)]
        data = c.gain(x0, m.pre_gain)
        rho_eff = rho * m.pre_gain ** 2
        worst = 0.0
        for n in check_steps:
            xn = c.gain(data, m.a[n]) + c.gain(eps, m.s[n])
            expected = m.a[n] ** 2 * rho_eff + m.s[n] ** 2
            worst = max(worst, float(np.max(np.abs(c.bin_power(xn) / expected - 1.0))))
        assert worst < 0.05, (name, worst)
        rows[name] = {"crossing_step": cross, "per_bin_min": min(per_bin), "per_bin_max": max(per_bin),
                      "max_relative_error_of_simulated_bin_power": worst,
                      "noise_power_at_last_step": {b: float((m.s[c.N, sl] ** 2).mean()) for b, sl in c.BANDS.items()}}
        print(f"{name:9s} {cross['low']:7.1f}  {cross['middle']:7.1f}  {cross['high']:7.1f}"
              f"          {min(per_bin):7.1f} {max(per_bin):7.1f}     {100 * worst:5.2f}%")

    high = {k: v["crossing_step"]["high"] for k, v in rows.items()}
    assert abs(high["M3"] - high["M1_g3"]) < 1e-6 and abs(high["M3w"] - high["M1_g3"]) < 1e-6
    assert abs(high["M5"] - high["M1_g3"]) < 1e-6
    for name in ("M4", "M6"):
        assert rows[name]["per_bin_max"] - rows[name]["per_bin_min"] < 1e-6
    m4 = c.make_method("M4", rho)
    assert np.allclose(m4.a ** 2 * rho + m4.s ** 2, rho)          # M4 keeps the power of every bin
    print("\nM3, M3w and M5 bury the high band at the step of M1 with gamma = 3: yes")
    print("M4 and M6 bury every bin at the same step: yes")
    print("M4 keeps the power of every bin at every step (the noised data look like the data): yes")

    os.makedirs(os.path.join(c.HERE, "results"), exist_ok=True)
    with open(c.result_file("check_methods"), "w", encoding="utf-8") as fh:
        json.dump({"data": info, "rho": rho.tolist(), "check_steps": check_steps, "methods": rows}, fh, indent=2)
    print("saved results/" + os.path.basename(c.result_file("check_methods")))


if __name__ == "__main__":
    main()
