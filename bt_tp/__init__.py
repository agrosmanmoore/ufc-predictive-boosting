# paquete betting: backtest y analisis de valor para apuestas de ufc.
# diseno: el modelo predice P(gana f1) SIN ver odds; las odds se usan afuera como
# payout y referencia de mercado para detectar valor. compartimentado en modulos.
#
# uso tipico:
#   import betting as bt
#   sel = bt.search_strategies(p_test, Xte, y_real, mask=sel_mask)
#   best = bt.select_best(sel, by="pnl", min_bets=30)
#   bt.evaluate_confirmation(best, p_test, Xte, y_real, conf_mask, boot="block")

from .core import run_strategy, summarize, max_drawdown, reliability, _effective_implied
from .bootstrap import (bootstrap_iid, bootstrap_block, bootstrap_event,
                        bootstrap_mean, verdict)
from .selection import (GRID, CRITERIA, search_strategies, select_best,
                        evaluate_confirmation)
from .clv import (bet_table, clv_summary, clv_breakdown, beat_close_test, clv_prob_test)
from .baseline import universe, baseline_vs_model, print_verdict
from .walkforward import (walk_forward_predict, date_mask, run_pnl, pnl_by_block, run_clv)
from .diagnostics import (placebo_control, slippage_sweep, seed_stability, oos_calibration)
from .plots import (plot_betting_analysis, plot_clv, plot_slippage_curve,
                    plot_pnl_by_block, plot_placebo)

SEED = 67

__all__ = [
    "run_strategy", "summarize", "max_drawdown", "reliability",
    "bootstrap_iid", "bootstrap_block", "bootstrap_event", "bootstrap_mean", "verdict",
    "GRID", "CRITERIA", "search_strategies", "select_best", "evaluate_confirmation",
    "bet_table", "clv_summary", "clv_breakdown", "beat_close_test", "clv_prob_test",
    "universe", "baseline_vs_model", "print_verdict",
    "walk_forward_predict", "date_mask", "run_pnl", "pnl_by_block", "run_clv",
    "placebo_control", "slippage_sweep", "seed_stability", "oos_calibration",
    "plot_betting_analysis", "plot_clv", "plot_slippage_curve", "plot_pnl_by_block", "plot_placebo",
    "SEED",
]
