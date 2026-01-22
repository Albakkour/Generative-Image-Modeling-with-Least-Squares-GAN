#!/bin/bash
#SBATCH -t 01:30:00                # Max time
#SBATCH -p gpua100                 # Use GPU partition
#SBATCH -J transfer-lab3-part2          # Job name
#SBATCH -o transfer-lab3_part2%j.out   # Output log
#SBATCH -e transfer-lab3_part2%j.err   # Error log
# SBATCH -A lu2025-7-52           # May cause error – comment out if not working

module load Anaconda3/2024.02-1
conda activate /sw/pkg/edap30

# Run your training script
python newPart2Batch40Ep.py
