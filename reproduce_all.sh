#!/usr/bin/env bash
set -euo pipefail

# Exact end-to-end reproduction script for ML Assignment 3 (Ayush Pundir, M26CSE001, seed=26001)
PYTHON="${PYTHON:-.venv/bin/python}"

echo "[1/6] Creating/verifying deterministic CIFAR-10 stratified split (seed=26001)..."
"$PYTHON" -m src.data_setup

echo "[2/6] Running Q1: MLP Diagnostic Comparison & Memorisation Trajectory..."
"$PYTHON" -u -m src.run_q1

echo "[3/6] Running Q2: Fair CNN vs MLP, Pixel Permutation & 8x8 Patch Shuffling..."
"$PYTHON" -u -m src.run_q2

echo "[4/6] Running Q3: Convolutional Autoencoders, Denoising & Frozen Probes..."
"$PYTHON" -u -m src.run_q3

echo "[5/6] Running Q4 (Bonus): SVM C x Kernel Sweep, SVs/Boundary & Unsupervised Clustering..."
"$PYTHON" -u -m src.run_q4

echo "[6/6] Generating all CVPR figures and compiling CVPR report..."
PYTHONPATH=. "$PYTHON" -u scripts/generate_figures.py
PYTHONPATH=. "$PYTHON" -u scripts/build_report.py
PYTHONPATH=. "$PYTHON" -u scripts/verify_deliverables.py

echo "Reproduction complete! Results in results/, figures in figures/, report in report/."
