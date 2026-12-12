Created by **Marinus Pennings** (TAMU HPRC).

Job scripts for the CPU and GPU steps created by **Michael Dickens** (TAMU HPRC).

The **Fast (GPU)** MSA search is based on the AlphaFast installation by **Michael Dickens** (TAMU HPRC):

- the AlphaFast module (`AlphaFast/1.0.0-CUDA-12.8.0`) and MMseqs2-GPU on ACES;
- the AlphaFast Singularity image;
- the AlphaFast databases, including the MMseqs2-GPU databases (`/scratch/data/bio/alphafast/`);
- adaptations of the AlphaFast scripts to the HPRC software stack.

The Fast job script builds on this installation and on his AlphaFold 3 job scripts.

## Software used by the Fast option

Please cite these when you publish results from the Fast option:

- **AlphaFast**: Perry, B. C., Kim, J., Romero, P. A. *AlphaFast: High-throughput AlphaFold 3 via
  GPU-accelerated MSA construction.* bioRxiv (2026). doi:10.64898/2026.02.17.706409.
  https://github.com/RomeroLab/alphafast
- **AlphaFold 3**: Abramson, J. et al. *Accurate structure prediction of biomolecular interactions with
  AlphaFold 3.* Nature 630, 493–500 (2024). doi:10.1038/s41586-024-07487-w
- **MMseqs2-GPU**: Kallenborn, F. et al. *GPU-accelerated homology search with MMseqs2.* Nat. Methods 22,
  2024–2027 (2025).

AlphaFast is licensed CC-BY-NC-SA 4.0 (non-commercial). This environment only calls the installed image;
it contains no AlphaFast code. Outputs are subject to the AlphaFold 3 Output Terms of Use.
