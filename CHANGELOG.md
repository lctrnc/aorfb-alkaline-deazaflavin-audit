# Changelog — 10.5281/zenodo.24850176

## Version 2.0 (December 5, 2026)
- Completed four-tier quantum audit integrating converged multi-conformer Boltzmann ensembles (up to 300 raw ETKDGv3/MMFF94 conformers per species, relaxed in GFN2-xTB/ALPB and scored at B3LYP-D3BJ/def2-TZVPD/C-PCM on NVIDIA A100/H100 GPUs) plus harmonic thermal/ZPE corrections (`xtb --hess`).
- Demonstrated that ΔE_red converges within 0.3–2.1 mV between E_min and Boltzmann averaging (−114.3 mV for 7,8-diMe, −212.7 mV for 7,8-diNMe2, and −314.8 mV for 7,8-diOMe), establishing a 4.0–5.9x non-additive cathodic amplification in 5-deazaflavins vs. flavins, while ΔΔE_OH collapses to ≲ +2 kcal/mol in the rigid parent and ~0 kcal/mol (ΔΔG ≈ −0.14 to −0.25 kcal/mol) in substituted 7,8-donors.
- Added verified literature benchmarks: Stankovich & Massey (1976), Zhang et al. (2022), and Šimková et al. (2025).
- Updated manuscript license to CC BY-NC 4.0; code and datasets remain source-available under PolyForm Noncommercial 1.0.0.
