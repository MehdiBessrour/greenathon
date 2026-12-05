#!/bin/bash
# run_speed.sh — compare sur la Pi : séquentiel (masques image entière) / masques rapides / pipeline (300 images).
cd "$(dirname "$0")"
PY=${PY:-$HOME/grn/venv/bin/python}
C="--model model_ncnn --images images_test --n 300 --idle 15"
$PY bench_pi.py $C --threads 4 --pipeline 0 --fastmask 0 --name v_seq_full_t4
$PY bench_pi.py $C --threads 4 --pipeline 0 --fastmask 1 --name v_seq_fast_t4
$PY bench_pi.py $C --threads 4 --pipeline 1 --fastmask 1 --qdepth 1 --name v_pipe_fast_t4_q1
$PY bench_pi.py $C --threads 3 --pipeline 1 --fastmask 1 --qdepth 1 --name v_pipe_fast_t3_q1
$PY bench_pi.py $C --threads 4 --pipeline 1 --fastmask 1 --qdepth 2 --name v_pipe_fast_t4_q2
echo SPEED_DONE
