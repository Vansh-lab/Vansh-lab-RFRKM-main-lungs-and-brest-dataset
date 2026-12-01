#!/usr/bin/env bash
# After run_breakhis_all.sh has finished (BREAKHIS_CHAIN_DONE in results/run_breakhis_all.log). One heavy job at a time.
cd "$(dirname "$0")"
python src/ablation_breakhis.py            # kernel-part ablation on BreakHis (~1 h)
python src/timing_breakhis.py              # controlled timing (nothing else running)
python src/stats_breakhis.py
python src/make_tables_breakhis.py
python src/figures_breakhis.py
