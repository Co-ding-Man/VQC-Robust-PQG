"""
Run full workflow for single-qubit robust pulse optimization and validation.

This script orchestrates the complete pipeline:
1. Initial optimization (if not already done)
2. Pulse family generation (if not already done)
3. Monte Carlo validation
4. Filter function analysis

Usage:
    python -m examples.example1.run_full_workflow [--skip-optimize] [--skip-generate] [--quick]
"""

import argparse
import os
from pathlib import Path

# Configure environment
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


def main():
    parser = argparse.ArgumentParser(
        description="Run full single-qubit robust pulse workflow"
    )
    parser.add_argument(
        "--skip-optimize", action="store_true", help="Skip initial optimization step"
    )
    parser.add_argument(
        "--skip-generate", action="store_true", help="Skip pulse family generation step"
    )
    parser.add_argument(
        "--skip-validate", action="store_true", help="Skip validation step"
    )
    parser.add_argument(
        "--skip-analyze", action="store_true", help="Skip filter function analysis step"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run with reduced parameters for quick testing",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Don't display plots (still saves figures)",
    )
    args = parser.parse_args()

    output_dir = Path(__file__).parent

    print("=" * 70)
    print("Single-Qubit Robust Pulse Optimization: Full Workflow")
    print("=" * 70)

    # Enable JAX 64-bit
    import jax

    jax.config.update("jax_enable_x64", True)

    # =========================================================================
    # Step 1: Initial Optimization
    # =========================================================================
    if not args.skip_optimize:
        params_file = output_dir / "Rx_robust_params.npy"
        if params_file.exists():
            print("\n[Step 1] Initial parameters already exist, skipping optimization.")
            print(f"  File: {params_file}")
        else:
            print("\n[Step 1] Running initial optimization...")
            from .optimize_initial import optimize_pulse

            optimize_pulse(
                n_iterations=500 if args.quick else 1500,
                show_plots=not args.no_plots,
            )
    else:
        print("\n[Step 1] Skipping initial optimization (--skip-optimize)")

    # =========================================================================
    # Step 2: Generate Pulse Family
    # =========================================================================
    if not args.skip_generate:
        thetas_file = output_dir / "thetas.npy"
        cparams_file = output_dir / "cparams.npy"
        if thetas_file.exists() and cparams_file.exists():
            print("\n[Step 2] Pulse family already exists, skipping generation.")
            print(f"  Files: {thetas_file}, {cparams_file}")
        else:
            print("\n[Step 2] Generating pulse family...")
            from .generate_pulse_family import generate_pulse_family

            generate_pulse_family(
                dtheta=0.01 if args.quick else 0.002,
                show_plots=not args.no_plots,
            )
    else:
        print("\n[Step 2] Skipping pulse family generation (--skip-generate)")

    # =========================================================================
    # Step 3: Monte Carlo Validation
    # =========================================================================
    if not args.skip_validate:
        print("\n[Step 3] Running Monte Carlo validation...")
        from .validate_pulses import main as validate_main

        if args.quick:
            validate_main(
                n_noise_samples=50,
                n_noise_strengths=8,
                n_thetas=15,
                max_noise_strength=0.25,
                save_results=True,
                show_plots=not args.no_plots,
            )
        else:
            validate_main(
                n_noise_samples=200,
                n_noise_strengths=20,
                n_thetas=50,
                max_noise_strength=0.3,
                save_results=True,
                show_plots=not args.no_plots,
            )
    else:
        print("\n[Step 3] Skipping validation (--skip-validate)")

    # =========================================================================
    # Step 4: Filter Function Analysis
    # =========================================================================
    if not args.skip_analyze:
        print("\n[Step 4] Running filter function analysis...")
        from .analyze_filter_function import main as analyze_main

        analyze_main(
            save_figs=True,
            show_plots=not args.no_plots,
        )
    else:
        print("\n[Step 4] Skipping filter function analysis (--skip-analyze)")

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("Workflow Complete!")
    print("=" * 70)

    print("\nGenerated files:")
    for pattern in ["*.npy", "*.npz"]:
        for f in output_dir.glob(pattern):
            print(f"  - {f.name}")

    figs_dir = output_dir / "figs"
    if figs_dir.exists():
        print("\nGenerated figures:")
        for f in figs_dir.glob("*.png"):
            print(f"  - figs/{f.name}")

    print("\nNext steps:")
    print("  - Review figures in examples/example1/figs/")
    print("  - Run interactive visualization:")
    print("    python -m examples.example1.visualize")
    print("  - Run animated visualization:")
    print("    python -m examples.example1.visualize_anime")


if __name__ == "__main__":
    main()
