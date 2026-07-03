"""
run_all.py -- WyNDA Benchmark Validation Manifest
==================================================
Sequentially executes all four verification examples and prints a
high-level execution manifest summarising results.

Usage:
    cd examples
    python run_all.py

    OR from repo root:
    python examples/run_all.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
import importlib.util

# Force UTF-8 stdout so mathematical Unicode (theta, sigma, epsilon, etc.)
# renders correctly on Windows terminals that default to CP1252.
sys.stdout.reconfigure(encoding="utf-8")


_EXAMPLES_DIR = Path(__file__).resolve().parent


def _import_example(name: str):
    """Dynamically import an example module by file name."""
    path = _EXAMPLES_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    print("\n" + "=" * 68)
    print("  pywynda  --  WyNDA Verification Examples")
    print("  Reference: MethodsX 12 (2024) 102625")
    print("=" * 68)

    examples = [
        ("ex1_msd",        "Linear MSD -- Over-Parameterised Library"),
        ("ex2_nonlinear",   "Nonlinear / Chaotic / Biological Systems"),
        ("ex3_control_pe",  "Control Systems & PE Comparison"),
        ("ex4_maglev",      "Magnetic Levitation Parameter Estimation"),
    ]

    manifest = []
    total_t0 = time.perf_counter()

    for module_name, description in examples:
        print(f"\n{'-'*68}")
        print(f"  Running: {description}")
        print(f"{'-'*68}")
        t0 = time.perf_counter()
        try:
            mod    = _import_example(module_name)
            result = mod.run_example()
            elapsed = time.perf_counter() - t0
            manifest.append({
                "module":      module_name,
                "description": description,
                "status":      "PASS",
                "elapsed_s":   elapsed,
                "result":      result,
            })
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            manifest.append({
                "module":      module_name,
                "description": description,
                "status":      f"FAIL -- {exc}",
                "elapsed_s":   elapsed,
                "result":      None,
            })
            print(f"\n  !! EXCEPTION in {module_name}: {exc}")
            import traceback
            traceback.print_exc()

    total_elapsed = time.perf_counter() - total_t0

    # ---- Print Manifest --------------------------------------------------
    print("\n\n" + "=" * 68)
    print("  EXECUTION MANIFEST -- Summary")
    print("=" * 68)

    for entry in manifest:
        print(f"\n  [{entry['status']}]  {entry['description']}")
        print(f"     Module : {entry['module']}.py")
        print(f"     Time   : {entry['elapsed_s']:.2f} s")
        if entry["result"] is not None:
            r = entry["result"]
            if entry["module"] == "ex1_msd":
                print(f"     k/m est.         : {r.get('k_m_hat', 0.0):.4f}  (true 84.0)")
                print(f"     b/m est.         : {r.get('b_m_hat', 0.0):.4f}  (true  0.9)")
                print(f"     eps_theta(final) : {r.get('eps_theta_final', 0.0):.4f}")

            elif entry["module"] == "ex2_nonlinear":
                for sys_name, eps_key in [
                    ("Lorenz",        "eps_theta_2000"),
                    ("Rossler",       "eps_theta_11000"),
                    ("LotkaVolterra", "eps_theta_1400"),
                    ("VanDerPol",     "eps_theta_1200"),
                ]:
                    if eps_key in r:
                        print(f"     {sys_name:15s}: eps_theta @ criterion = {r[eps_key]:.4f}")

            elif entry["module"] == "ex3_control_pe":
                print(f"     No-PE   eps_theta(final) : {r.get('no_pe_eps_theta', 0.0):.4f}")
                print(f"     With-PE eps_theta(final) : {r.get('pe_eps_theta', 0.0):.4f}")

            elif entry["module"] == "ex4_maglev":
                print(
                    f"     L_hat(0.2s) = {r.get('L_hat_200ms', 0.0):.4f}  "
                    f"R_hat(0.2s) = {r.get('R_hat_200ms', 0.0):.4f}  "
                    f"C_hat(0.2s) = {r.get('C_hat_200ms', 0.0):.4f}"
                )

    plots_dir  = _EXAMPLES_DIR / "plots"
    plot_files = sorted(plots_dir.glob("*.png")) if plots_dir.exists() else []

    print(f"\n{'-'*68}")
    print(f"  Total wall-clock time : {total_elapsed:.2f} s")
    print(f"  Plots generated       : {len(plot_files)}")
    for pf in plot_files:
        print(f"    * {pf.name}")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    main()
