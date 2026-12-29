#!/usr/bin/env bash
# Chạy gói 1 đến 3 (results/q1/PLAN_G1.md đến PLAN_G3.md). Ngắt rồi chạy lại thì việc đã xong được bỏ qua.
set -euo pipefail
cd "$(dirname "$0")"
W=${W:-5}
say() { echo "[$(date -Iseconds)] $*"; }
say "gói 3, phủ nhãn thật"; python3 -m experiments.q1_inject oracle --workers "$W"
say "gói 1"; python3 -m experiments.q1_dotccm check --workers "$W"
python3 -m experiments.q1_dotccm run --workers "$W"
say "gói 2"; python3 -m experiments.q1_fn_nr run --workers "$W"
say "gói 3, phủ thuật toán"; python3 -m experiments.q1_inject detector --workers "$W"
say "đo thời gian, một luồng"; sleep 15; python3 -m experiments.q1_dotccm timing
for m in q1_dotccm q1_fn_nr q1_inject; do say "chấm $m"; python3 -m experiments.$m score --workers "$W"; python3 -m experiments.$m report; done
say "XONG"
