#!/bin/zsh
export PYTHONPATH=../src:.
PY=/opt/miniconda3/envs/py313/bin/python
$PY -u exp04_evolution.py  > ../results/exp04.log 2>&1
$PY -u exp05_correlation.py > ../results/exp05.log 2>&1
$PY -u exp03_potential.py  > ../results/exp03.log 2>&1
$PY -u exp14_async_epps.py > ../results/exp14.log 2>&1
$PY -u exp15_epps_empirical.py > ../results/exp15.log 2>&1
$PY -u exp16_epps_pathwise.py > ../results/exp16.log 2>&1
echo "ALL DONE"
