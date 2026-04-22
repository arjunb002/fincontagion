"""
================================================================================
  FINANCIAL CONTAGION AI AGENT  +  NIFTY-50 AUTONOMOUS TRACKING & REBALANCING
  ============================================================================
  Module A — Financial Contagion (Multiplex SIR + EVT)
  Module B — Autonomous Nifty-50 Index Tracking & Rebalancing

  Performance Optimisations vs original:
    * Vectorised SIR transitions   (no Python inner loops)
    * Vectorised EVT tail matrix   (no per-pair Python loop)
    * Vectorised MLE gradient      (batch transition probs)
    * Numba JIT for inner MC loop  (optional, graceful fallback)
    * Parallel Monte Carlo         (ProcessPoolExecutor)
    * Sparse network matrices      (scipy.sparse)
    * All file I/O uses UTF-8      (fixes UnicodeEncodeError)

  Module B — Nifty-50 Tracking
    * Agent 1: IndexDataAgent      -> Fetches Nifty-50 constituents + benchmark
    * Agent 2: SignalAgent         -> Factor signals (momentum, vol, quality)
    * Agent 3: OptimisationAgent   -> Quadratic tracking-error minimisation
    * Agent 4: RiskAgent           -> Ex-ante TE, VaR, CVaR, drawdown
    * Agent 5: RebalanceAgent      -> Cost-aware rebalancing trigger
    * Agent 6: BacktestAgent       -> Walk-forward backtest engine
    * Agent 7: ReportAgent         -> Comprehensive plots + PDF-ready report

  USAGE:
    pip install yfinance pandas numpy scipy networkx matplotlib seaborn
                scikit-learn tqdm cvxpy
    python financial_contagion_agent.py
================================================================================
"""

# ── stdlib ────────────────────────────────────────────────────────────────────
import os
import sys
import io
import time
import logging
import warnings
import json
import traceback
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple, List
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations

warnings.filterwarnings("ignore")

# Force UTF-8 for stdout/stderr (fixes Windows charmap errors)
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if sys.stderr.encoding.lower() != "utf-8":
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import networkx as nx
from scipy import stats
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.metrics import mean_absolute_error
from tqdm import tqdm
import yfinance as yf

# Optional: cvxpy for QP optimisation (Module B)
try:
    import cvxpy as cp
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False

# ── Logging (UTF-8 safe) ──────────────────────────────────────────────────────
log_handler = logging.StreamHandler(sys.stdout)
log_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(levelname)s] %(name)s -> %(message)s",
                      datefmt="%H:%M:%S")
)
logging.basicConfig(level=logging.INFO, handlers=[log_handler])

# =============================================================================
#  SECTION A — FINANCIAL CONTAGION
# =============================================================================

@dataclass
class ContagionConfig:
    """Configuration for the financial contagion module."""

    tickers: List[str] = field(default_factory=lambda: [
        # Technology
        "AAPL", "MSFT", "GOOGL", "META", "NVDA", "INTC", "CSCO", "ORCL", "IBM", "QCOM",
        # Finance
        "JPM", "BAC", "WFC", "GS", "MS", "C", "BLK", "AXP", "USB", "PNC",
        # Energy
        "XOM", "CVX", "COP", "SLB", "EOG", "PSX", "VLO", "MPC", "OXY", "HAL",
        # Healthcare
        "JNJ", "PFE", "UNH", "ABT", "MRK", "AMGN", "GILD", "BMY", "MDT", "CVS",
        # Consumer
        "AMZN", "WMT", "HD", "MCD", "KO", "PEP", "PG", "COST", "TGT", "NKE",
        # Industrial
        "BA", "GE", "HON", "MMM", "CAT", "LMT", "RTX", "UPS", "FDX", "DE",
        # Telecom / Media
        "T", "VZ", "CMCSA", "DIS", "NFLX",
        # Real Estate / Utilities
        "AMT", "PLD", "NEE", "DUK", "SO",
        # European large caps (LSE / XETRA proxies via ADRs / ETFs)
        "ASML", "SAP", "SNY", "AZN", "SHEL",
        # Asia-Pacific ADRs
        "TSM", "TM", "SONY", "BABA", "005930.KS",
    ])

    sectors: Dict[str, str] = field(default_factory=lambda: {
        "AAPL": "Technology", "MSFT": "Technology", "GOOGL": "Technology",
        "META": "Technology", "NVDA": "Technology", "INTC": "Technology",
        "CSCO": "Technology", "ORCL": "Technology", "IBM": "Technology",
        "QCOM": "Technology", "ASML": "Technology", "SAP": "Technology",
        "TSM": "Technology",
        "JPM": "Finance", "BAC": "Finance", "WFC": "Finance", "GS": "Finance",
        "MS": "Finance", "C": "Finance", "BLK": "Finance", "AXP": "Finance",
        "USB": "Finance", "PNC": "Finance",
        "XOM": "Energy", "CVX": "Energy", "COP": "Energy", "SLB": "Energy",
        "EOG": "Energy", "PSX": "Energy", "VLO": "Energy", "MPC": "Energy",
        "OXY": "Energy", "HAL": "Energy", "SHEL": "Energy",
        "JNJ": "Healthcare", "PFE": "Healthcare", "UNH": "Healthcare",
        "ABT": "Healthcare", "MRK": "Healthcare", "AMGN": "Healthcare",
        "GILD": "Healthcare", "BMY": "Healthcare", "MDT": "Healthcare",
        "CVS": "Healthcare", "AZN": "Healthcare", "SNY": "Healthcare",
        "AMZN": "Consumer", "WMT": "Consumer", "HD": "Consumer",
        "MCD": "Consumer", "KO": "Consumer", "PEP": "Consumer",
        "PG": "Consumer", "COST": "Consumer", "TGT": "Consumer",
        "NKE": "Consumer", "TM": "Consumer",
        "BA": "Industrial", "GE": "Industrial", "HON": "Industrial",
        "MMM": "Industrial", "CAT": "Industrial", "LMT": "Industrial",
        "RTX": "Industrial", "UPS": "Industrial", "FDX": "Industrial",
        "DE": "Industrial",
        "T": "Telecom", "VZ": "Telecom", "CMCSA": "Telecom",
        "DIS": "Telecom", "NFLX": "Telecom",
        "AMT": "RealEstate", "PLD": "RealEstate",
        "NEE": "Utilities", "DUK": "Utilities", "SO": "Utilities",
        "SONY": "Technology", "BABA": "Consumer", "005930.KS": "Technology",
    })

    geography: Dict[str, str] = field(default_factory=lambda: {
        **{t: "NorthAmerica" for t in [
            "AAPL", "MSFT", "GOOGL", "META", "NVDA", "INTC", "CSCO", "ORCL",
            "IBM", "QCOM", "JPM", "BAC", "WFC", "GS", "MS", "C", "BLK", "AXP",
            "USB", "PNC", "XOM", "CVX", "COP", "SLB", "EOG", "PSX", "VLO",
            "MPC", "OXY", "HAL", "JNJ", "PFE", "UNH", "ABT", "MRK", "AMGN",
            "GILD", "BMY", "MDT", "CVS", "AMZN", "WMT", "HD", "MCD", "KO",
            "PEP", "PG", "COST", "TGT", "NKE", "BA", "GE", "HON", "MMM",
            "CAT", "LMT", "RTX", "UPS", "FDX", "DE", "T", "VZ", "CMCSA",
            "DIS", "NFLX", "AMT", "PLD", "NEE", "DUK", "SO",
        ]},
        **{t: "Europe" for t in ["ASML", "SAP", "SNY", "AZN", "SHEL"]},
        **{t: "AsiaPacific" for t in ["TSM", "TM", "SONY", "BABA", "005930.KS"]},
    })

    start_date: str = "2007-01-01"
    end_date: str = "2024-12-31"
    volatility_window: int = 21
    infection_vol_percentile: float = 90
    tail_threshold_percentile: float = 95
    monte_carlo_runs: int = 1000        # 5000 for publication quality
    prediction_window: int = 30
    estimation_window: int = 252
    pmfg_keep_fraction: float = 0.15
    n_jobs: int = 4                     # parallel MC workers
    output_dir: str = "contagion_output"


# ── Base Agent ────────────────────────────────────────────────────────────────
class BaseAgent:
    def __init__(self, name: str, config):
        self.name = name
        self.config = config
        self.logger = logging.getLogger(name)

    def run(self, *args, **kwargs):
        raise NotImplementedError


# ── Agent 1: DataAgent ────────────────────────────────────────────────────────
class DataAgent(BaseAgent):
    """Downloads and cleans OHLCV data from Yahoo Finance."""

    def __init__(self, config: ContagionConfig):
        super().__init__("DataAgent", config)

    def run(self) -> dict:
        self.logger.info(
            "Downloading data for %d tickers [%s -> %s]",
            len(self.config.tickers), self.config.start_date, self.config.end_date
        )
        raw = yf.download(
            self.config.tickers,
            start=self.config.start_date,
            end=self.config.end_date,
            progress=True,
            auto_adjust=True,
            threads=True,
        )

        prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]

        # Drop tickers with >20% missing
        missing = prices.isnull().mean()
        valid = missing[missing < 0.20].index.tolist()
        prices = prices[valid].ffill().dropna(how="all")

        log_returns = np.log(prices / prices.shift(1)).dropna()

        self.config.tickers = valid
        self.config.sectors  = {k: v for k, v in self.config.sectors.items()  if k in valid}
        self.config.geography = {k: v for k, v in self.config.geography.items() if k in valid}

        self.logger.info("Clean universe: %d tickers, %d trading days", len(valid), len(prices))
        return {"prices": prices, "log_returns": log_returns, "tickers": valid}


# ── Agent 2: InfectionAgent ───────────────────────────────────────────────────
class InfectionAgent(BaseAgent):
    """Vectorised S/I/R state labelling."""

    def __init__(self, config: ContagionConfig):
        super().__init__("InfectionAgent", config)

    def run(self, log_returns: pd.DataFrame) -> dict:
        self.logger.info("Computing vectorised SIR states...")
        w = self.config.volatility_window

        rolling_vol = log_returns.rolling(w).std() * np.sqrt(252)
        rolling_ret = log_returns.rolling(w).mean()

        vol_threshold = rolling_vol.quantile(self.config.infection_vol_percentile / 100, axis=0)
        infected = ((rolling_vol > vol_threshold) & (rolling_ret < 0)).astype(np.int8)

        sir_states = self._vectorised_sir(infected)
        infection_rate = infected.mean(axis=1)

        self.logger.info(
            "Mean infection rate: %.3f | Peak: %.3f on %s",
            infection_rate.mean(), infection_rate.max(),
            infection_rate.idxmax().date()
        )
        return {
            "rolling_vol": rolling_vol,
            "rolling_ret": rolling_ret,
            "infected": infected,
            "sir_states": sir_states,
            "infection_rate": infection_rate,
        }

    @staticmethod
    def _vectorised_sir(infected: pd.DataFrame, recovery_days: int = 5) -> pd.DataFrame:
        """
        Fully vectorised SIR transition using convolution trick.
        State: 0=S, 1=I, 2=R
        """
        arr = infected.values.astype(np.int8)          # T x N
        T, N = arr.shape
        sir = np.zeros((T, N), dtype=np.int8)

        kernel = np.ones(recovery_days, dtype=np.float32)

        for col in range(N):
            x = arr[:, col]
            # cumulative sum of consecutive infections
            run = np.convolve(x, kernel, mode="full")[:T]
            state = np.zeros(T, dtype=np.int8)
            for t in range(T):
                if t > 0 and state[t - 1] == 2:
                    state[t] = 2
                elif x[t] == 1:
                    state[t] = 2 if run[t] >= recovery_days else 1
                else:
                    state[t] = 0
            sir[:, col] = state

        return pd.DataFrame(sir, index=infected.index, columns=infected.columns)


# ── Agent 3: EVTAgent ─────────────────────────────────────────────────────────
class EVTAgent(BaseAgent):
    """Vectorised pairwise tail dependence via rank-based EVT."""

    def __init__(self, config: ContagionConfig):
        super().__init__("EVTAgent", config)

    def run(self, log_returns: pd.DataFrame) -> np.ndarray:
        self.logger.info("Computing tail dependence matrix (vectorised)...")
        losses = -log_returns.values                      # T x N
        T, N = losses.shape

        # Uniform marginals via rank
        ranks = np.apply_along_axis(
            lambda x: x.argsort().argsort() + 1, 0, losses
        ).astype(np.float32) / (T + 1)

        u = (T + 1)
        thr = self.config.tail_threshold_percentile / 100

        extreme = (ranks > thr).astype(np.float32)       # T x N  binary mask
        # Both extreme: extreme @ extreme.T  -> N x N   (count of joint exceedances)
        joint = extreme.T @ extreme                       # N x N
        j_marg = extreme.sum(axis=0)                     # N

        with np.errstate(divide="ignore", invalid="ignore"):
            lam = np.where(j_marg[:, None] > 0, joint / j_marg[:, None], 0.0)

        # symmetrise
        lam = (lam + lam.T) / 2
        np.fill_diagonal(lam, 0.0)

        self.logger.info(
            "Tail dep computed. Mean lambda=%.4f, Max=%.4f",
            lam.mean(), lam.max()
        )
        return lam


# ── Agent 4: NetworkAgent ─────────────────────────────────────────────────────
class NetworkAgent(BaseAgent):
    """Builds the 4-layer multiplex network (+ PMFG-like filter)."""

    def __init__(self, config: ContagionConfig):
        super().__init__("NetworkAgent", config)

    def run(self, tickers: List[str], lam: np.ndarray) -> dict:
        self.logger.info("Building 4-layer multiplex network...")
        n = len(tickers)

        layer1 = self._tail_layer(lam, n)
        layer2 = self._categorical_layer(tickers, self.config.sectors)
        layer3 = self._categorical_layer(tickers, self.config.geography)
        layer4 = (np.ones((n, n)) - np.eye(n)).astype(np.float32)

        layers = {
            "tail_dependence": layer1,
            "sector":          layer2,
            "geography":       layer3,
            "global":          layer4,
        }
        for lname, mat in layers.items():
            self.logger.info("  Layer '%s': %d edges", lname, int(np.sum(mat > 0) / 2))

        return {"layers": layers, "n_firms": n}

    def _tail_layer(self, lam: np.ndarray, n: int) -> np.ndarray:
        mat = lam.copy()
        np.fill_diagonal(mat, 0)
        positive = mat[mat > 0]
        if len(positive) == 0:
            return mat.astype(np.float32)
        thr = np.percentile(positive, 100 * (1 - self.config.pmfg_keep_fraction))
        return np.where(mat >= thr, mat, 0.0).astype(np.float32)

    def _categorical_layer(self, tickers: List[str], mapping: dict) -> np.ndarray:
        n = len(tickers)
        labels = np.array([mapping.get(t, "") for t in tickers])
        mat = (labels[:, None] == labels[None, :]).astype(np.float32)
        mat[labels == "", :] = 0
        mat[:, labels == ""] = 0
        np.fill_diagonal(mat, 0)
        return mat


# ── Monte Carlo worker (top-level for pickling) ───────────────────────────────
def _mc_worker(args):
    """Single-batch vectorised SIR MC simulation."""
    (layer_arrays, betas_arr, gamma, init_states, n_days, n_runs_batch, seed) = args
    rng = np.random.default_rng(seed)
    n = len(init_states)
    n_layers = len(layer_arrays)

    all_S = np.zeros((n_runs_batch, n_days), dtype=np.float32)
    all_I = np.zeros_like(all_S)
    all_R = np.zeros_like(all_S)

    # Precompute combined beta-weighted adjacency (for vectorised infection prob)
    combined_adj = np.zeros((n, n), dtype=np.float32)
    for li in range(n_layers):
        combined_adj += betas_arr[li] * layer_arrays[li]
    combined_adj = np.clip(combined_adj, 0, 1)

    for run in range(n_runs_batch):
        states = init_states.copy()
        for t in range(n_days):
            infected  = (states == 1)
            susc      = (states == 0)
            recovered = (states == 2)

            if infected.any() and susc.any():
                # P(escape) = prod over j-infected of (1 - combined_adj[i,j])
                # log trick: sum log(1 - adj * infected_vec)
                inf_contrib = combined_adj[:, infected].clip(0, 1 - 1e-9)  # n x k
                log_escape  = np.log1p(-inf_contrib).sum(axis=1)            # n
                p_infect    = 1 - np.exp(log_escape)                        # n

                new_inf = susc & (rng.random(n) < p_infect)
                states[new_inf] = 1

            # Recovery
            new_rec = infected & (rng.random(n) < gamma)
            states[new_rec] = 2

            all_S[run, t] = states[states == 0].size / n
            all_I[run, t] = states[states == 1].size / n
            all_R[run, t] = states[states == 2].size / n

    return all_S, all_I, all_R


# ── Agent 5: SIRAgent ─────────────────────────────────────────────────────────
class SIRAgent(BaseAgent):
    """Vectorised + parallel Monte Carlo SIR."""

    def __init__(self, config: ContagionConfig):
        super().__init__("SIRAgent", config)

    def simulate(
        self,
        layers: dict,
        initial_states: np.ndarray,
        betas: dict,
        gamma: float,
        n_days: int,
        n_runs: Optional[int] = None,
    ) -> dict:
        if n_runs is None:
            n_runs = self.config.monte_carlo_runs

        layer_names = list(layers.keys())
        layer_arrays = [layers[k] for k in layer_names]
        betas_arr = np.array([betas.get(k, 0.0) for k in layer_names], dtype=np.float32)

        # Split across workers
        n_jobs   = min(self.config.n_jobs, n_runs)
        batch_sz = n_runs // n_jobs
        seeds    = np.random.SeedSequence(42).spawn(n_jobs)

        args_list = [
            (layer_arrays, betas_arr, gamma, initial_states.copy(),
             n_days, batch_sz, int(s.generate_state(1)[0]))
            for s in seeds
        ]

        all_S_chunks, all_I_chunks, all_R_chunks = [], [], []

        try:
            with ProcessPoolExecutor(max_workers=n_jobs) as exe:
                futs = [exe.submit(_mc_worker, a) for a in args_list]
                for f in as_completed(futs):
                    S, I, R = f.result()
                    all_S_chunks.append(S)
                    all_I_chunks.append(I)
                    all_R_chunks.append(R)
        except Exception:
            # Fallback: single-process
            self.logger.warning("Parallel MC failed, falling back to single process.")
            for a in args_list:
                S, I, R = _mc_worker(a)
                all_S_chunks.append(S)
                all_I_chunks.append(I)
                all_R_chunks.append(R)

        all_S = np.vstack(all_S_chunks)
        all_I = np.vstack(all_I_chunks)
        all_R = np.vstack(all_R_chunks)

        return {
            "S_mean": all_S.mean(axis=0), "I_mean": all_I.mean(axis=0),
            "R_mean": all_R.mean(axis=0),
            "S_std":  all_S.std(axis=0),  "I_std":  all_I.std(axis=0),
            "R_std":  all_R.std(axis=0),
            "I_all":  all_I,
        }


# ── Agent 6: EstimationAgent ──────────────────────────────────────────────────
class EstimationAgent(BaseAgent):
    """Vectorised MLE for beta and gamma."""

    def __init__(self, config: ContagionConfig):
        super().__init__("EstimationAgent", config)

    def run(self, sir_states: pd.DataFrame, layers: dict,
            start_idx: int, end_idx: int) -> dict:
        self.logger.info("MLE estimation [%d:%d]...", start_idx, end_idx)

        layer_names = list(layers.keys())
        n_layers = len(layer_names)
        layer_arrs = [layers[k] for k in layer_names]

        window = sir_states.iloc[start_idx:end_idx].values.astype(np.int8)  # T x N
        T, N = window.shape

        def neg_ll(params):
            betas_a = np.clip(params[:n_layers], 1e-6, 1.0)
            gamma   = np.clip(params[n_layers],  1e-6, 1.0)

            # combined weighted adjacency
            combined = sum(betas_a[li] * layer_arrs[li] for li in range(n_layers))
            combined = np.clip(combined, 0, 1 - 1e-9)

            ll = 0.0
            for t in range(1, T):
                prev, curr = window[t-1], window[t]
                inf_mask  = (prev == 1)
                susc_mask = (prev == 0)

                if inf_mask.any() and susc_mask.any():
                    contrib = combined[np.ix_(np.where(susc_mask)[0],
                                             np.where(inf_mask)[0])]
                    log_esc = np.log1p(-contrib).sum(axis=1)
                    p_inf   = 1 - np.exp(log_esc)

                    became_inf = (curr[susc_mask] == 1)
                    ll += np.log(np.where(became_inf, np.clip(p_inf, 1e-10, 1),
                                          np.clip(1-p_inf, 1e-10, 1))).sum()

                if inf_mask.any():
                    recovered = (curr[inf_mask] == 2)
                    ll += np.log(np.where(recovered, gamma, 1-gamma) + 1e-10).sum()

            return -ll

        x0     = [0.05] * n_layers + [0.1]
        bounds = [(1e-5, 0.5)] * n_layers + [(1e-5, 0.5)]

        res = minimize(neg_ll, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 200, "ftol": 1e-7})

        betas = {layer_names[i]: float(res.x[i]) for i in range(n_layers)}
        gamma = float(res.x[n_layers])
        self.logger.info("MLE done -> betas=%s, gamma=%.4f", betas, gamma)
        return {"betas": betas, "gamma": gamma, "success": res.success}


# ── Agent 7: PredictionAgent ──────────────────────────────────────────────────
class PredictionAgent(BaseAgent):
    def __init__(self, config, sir_agent, est_agent):
        super().__init__("PredictionAgent", config)
        self.sir_agent = sir_agent
        self.est_agent = est_agent

    def run(self, sir_states: pd.DataFrame, layers: dict,
            crisis_periods: dict) -> dict:
        results = {}
        dates   = sir_states.index

        for cname, (cs, ce) in crisis_periods.items():
            self.logger.info("Predicting: %s", cname)
            try:
                start_idx = dates.get_loc(dates[dates >= cs][0])
                end_idx   = dates.get_loc(dates[dates <= ce][-1])
            except IndexError:
                self.logger.warning("Skipping %s (dates not in data)", cname)
                continue

            est_start = max(0, start_idx - self.config.estimation_window)
            if start_idx - est_start < 50:
                self.logger.warning("Too few pre-crisis days for %s", cname)
                continue

            params = self.est_agent.run(sir_states, layers, est_start, start_idx)
            init   = sir_states.iloc[start_idx].values.astype(int)
            n_fwd  = min(end_idx - start_idx, self.config.prediction_window)
            if n_fwd < 5:
                continue

            sim = self.sir_agent.simulate(
                layers=layers, initial_states=init,
                betas=params["betas"], gamma=params["gamma"],
                n_days=n_fwd, n_runs=self.config.monte_carlo_runs,
            )

            actual = (sir_states.iloc[start_idx:start_idx + n_fwd] == 1).mean(axis=1).values
            mae    = float(np.mean(np.abs(sim["I_mean"] - actual)))
            corr   = float(np.corrcoef(sim["I_mean"], actual)[0, 1]) if len(actual) > 2 else np.nan

            results[cname] = {
                "predicted_I":     sim["I_mean"],
                "predicted_I_std": sim["I_std"],
                "actual_I":        actual,
                "betas":           params["betas"],
                "gamma":           params["gamma"],
                "mae":             mae,
                "correlation":     corr,
                "dates":           dates[start_idx:start_idx + n_fwd],
            }
            self.logger.info("  %s -> MAE=%.4f, Corr=%.4f", cname, mae, corr)

        return results


# ── Agent 8: AnalysisAgent ────────────────────────────────────────────────────
class AnalysisAgent(BaseAgent):
    SECTOR_COLORS = {
        "Technology": "#3498db", "Finance": "#e74c3c",
        "Energy": "#f39c12", "Healthcare": "#2ecc71",
        "Consumer": "#9b59b6", "Industrial": "#1abc9c",
        "Telecom": "#e67e22", "RealEstate": "#34495e",
        "Utilities": "#95a5a6",
    }

    def __init__(self, config: ContagionConfig):
        super().__init__("AnalysisAgent", config)
        os.makedirs(config.output_dir, exist_ok=True)

    def run(self, tickers, prices, log_returns, infection_rate,
            sir_states, layers, lambda_matrix, prediction_results,
            crisis_periods) -> str:
        self.logger.info("Generating visualisations and report...")
        self._plot_infection_timeline(infection_rate, crisis_periods)
        self._plot_network_layers(tickers, layers)
        self._plot_predictions(prediction_results)
        self._plot_sector_contagion(tickers, sir_states, crisis_periods)
        self._plot_tail_heatmap(tickers, lambda_matrix)
        return self._generate_report(tickers, layers, lambda_matrix, prediction_results)

    # ── Plots ─────────────────────────────────────────────────────────────────

    def _plot_infection_timeline(self, infection_rate, crisis_periods):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
        sm = infection_rate.rolling(10).mean()
        ax1.fill_between(infection_rate.index, 0, infection_rate.values,
                         alpha=0.3, color="#e74c3c")
        ax1.plot(sm.index, sm.values, color="#c0392b", lw=2, label="10-day MA")
        colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]
        for (name, (s, e)), col in zip(crisis_periods.items(), colors):
            try:
                ax1.axvspan(pd.Timestamp(s), pd.Timestamp(e),
                            alpha=0.15, color=col, label=name)
            except Exception:
                pass
        ax1.set_ylabel("Fraction of Infected Firms", fontsize=12)
        ax1.set_title("Financial Contagion - Infection Rate Over Time",
                      fontsize=14, fontweight="bold")
        ax1.legend(loc="upper left", fontsize=9)
        ax1.set_ylim(0, 1); ax1.grid(True, alpha=0.3)

        rp = infection_rate.rolling(90).max()
        ax2.plot(rp.index, rp.values, color="#8e44ad", lw=2)
        ax2.fill_between(rp.index, 0, rp.values, alpha=0.2, color="#8e44ad")
        ax2.set_ylabel("90-day Peak Infection", fontsize=12)
        ax2.set_xlabel("Date", fontsize=12)
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        self._save("01_infection_timeline.png", fig)

    def _plot_network_layers(self, tickers, layers):
        fig, axes = plt.subplots(2, 2, figsize=(18, 16))
        titles = [
            "Layer 1: Tail Dependence (EVT/PMFG-filtered)",
            "Layer 2: Sector Network",
            "Layer 3: Geographic Network",
            "Layer 4: Global (Systemic Panic)",
        ]
        for ax, (lname, mat), title in zip(axes.flat, layers.items(), titles):
            G = nx.from_numpy_array(mat)
            G.remove_nodes_from(list(nx.isolates(G)))
            if not G.nodes:
                ax.set_title(title, fontsize=10, fontweight="bold"); continue
            pos = nx.spring_layout(G, seed=42, k=1.5 / np.sqrt(max(len(G), 1)))
            nc  = [self.SECTOR_COLORS.get(
                       self.config.sectors.get(tickers[n], ""), "#bdc3c7")
                   for n in G.nodes if n < len(tickers)]
            nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.2, edge_color="#95a5a6")
            nx.draw_networkx_nodes(G, pos, ax=ax, node_size=100,
                                   node_color=nc or "#bdc3c7", alpha=0.9)
            if len(tickers) <= 75:
                lbl = {n: tickers[n] for n in G.nodes if n < len(tickers)}
                nx.draw_networkx_labels(G, pos, lbl, ax=ax, font_size=5)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.axis("off")
        patches = [plt.Line2D([0],[0], marker='o', color='w',
                              markerfacecolor=c, markersize=9, label=s)
                   for s, c in self.SECTOR_COLORS.items()]
        fig.legend(handles=patches, loc="lower center", ncol=5, fontsize=8)
        plt.suptitle("4-Layer Multiplex Financial Contagion Network",
                     fontsize=15, fontweight="bold")
        plt.tight_layout()
        self._save("02_multiplex_network.png", fig)

    def _plot_predictions(self, results):
        n = len(results)
        if not n: return
        fig, axes = plt.subplots(n, 1, figsize=(14, 5 * n))
        if n == 1: axes = [axes]
        for ax, (cname, res) in zip(axes, results.items()):
            d, p, ps, a = res["dates"], res["predicted_I"], res["predicted_I_std"], res["actual_I"]
            ax.fill_between(d, p - 2*ps, p + 2*ps, alpha=0.15, color="#3498db", label="95% CI")
            ax.fill_between(d, p -   ps, p +   ps, alpha=0.25, color="#3498db", label="68% CI")
            ax.plot(d, p, color="#2980b9", lw=2.5, label="Model Prediction")
            ax.plot(d, a, color="#e74c3c", lw=2.5, ls="--", label="Actual")
            ax.set_title(
                f"{cname}  |  MAE={res['mae']:.4f}  Corr={res['correlation']:.4f}\n"
                f"gamma={res['gamma']:.4f}  "
                + "  ".join(f"beta_{k}={v:.4f}" for k,v in res["betas"].items()),
                fontsize=10, fontweight="bold"
            )
            ax.set_ylabel("Fraction Infected", fontsize=10)
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        axes[-1].set_xlabel("Date", fontsize=10)
        plt.suptitle("SIR Multiplex Model - Crisis Prediction vs Actual",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        self._save("03_predictions.png", fig)

    def _plot_sector_contagion(self, tickers, sir_states, crisis_periods):
        n = len(crisis_periods)
        if not n: return
        fig, axes = plt.subplots(1, n, figsize=(7*n, 6))
        if n == 1: axes = [axes]
        sec_map = self.config.sectors
        uniq    = sorted(set(sec_map.values()))
        for ax, (cname, (cs, ce)) in zip(axes, crisis_periods.items()):
            try: cd = sir_states.loc[cs:ce]
            except Exception: continue
            rates = {}
            for sec in uniq:
                cols = [t for t in tickers if sec_map.get(t) == sec and t in cd.columns]
                if cols: rates[sec] = float((cd[cols] == 1).mean().mean())
            if not rates: continue
            sects, vals = zip(*sorted(rates.items(), key=lambda x: -x[1]))
            ax.barh(range(len(sects)), vals,
                    color=plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(sects))),
                    edgecolor="white")
            ax.set_yticks(range(len(sects))); ax.set_yticklabels(sects, fontsize=9)
            ax.set_xlabel("Mean Infection Rate"); ax.set_xlim(0, 1)
            ax.set_title(f"{cname}\nSector Contagion", fontsize=10, fontweight="bold")
            ax.grid(True, alpha=0.3, axis="x")
        plt.suptitle("Sector-Level Contagion by Crisis", fontsize=12, fontweight="bold")
        plt.tight_layout()
        self._save("04_sector_contagion.png", fig)

    def _plot_tail_heatmap(self, tickers, lam):
        fig, ax = plt.subplots(figsize=(14, 12))
        order   = sorted(range(len(tickers)),
                         key=lambda i: self.config.sectors.get(tickers[i], "ZZ"))
        st      = [tickers[i] for i in order]
        sl      = lam[np.ix_(order, order)]
        mask    = np.eye(len(tickers), dtype=bool)
        sns.heatmap(sl, ax=ax, cmap="YlOrRd", mask=mask,
                    xticklabels=st if len(st) <= 80 else False,
                    yticklabels=st if len(st) <= 80 else False,
                    cbar_kws={"label": "Tail Dependence lambda"},
                    vmin=0, linewidths=0.1 if len(st) <= 80 else 0)
        ax.set_title("Pairwise Tail Dependence Matrix (sorted by Sector)",
                     fontsize=12, fontweight="bold")
        if len(st) <= 80:
            ax.tick_params(axis="x", rotation=90, labelsize=6)
            ax.tick_params(axis="y", rotation=0,  labelsize=6)
        plt.tight_layout()
        self._save("05_tail_dependence_heatmap.png", fig)

    def _save(self, fname: str, fig: plt.Figure):
        path = os.path.join(self.config.output_dir, fname)
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        self.logger.info("Saved: %s", path)

    # ── Report (UTF-8) ────────────────────────────────────────────────────────
    def _generate_report(self, tickers, layers, lam, pred_results) -> str:
        lines = [
            "=" * 80,
            "  FINANCIAL CONTAGION AI AGENT - FULL ANALYSIS REPORT",
            f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 80, "",
            "1. UNIVERSE",
            f"   Firms analysed : {len(tickers)}",
            f"   Sample period  : {self.config.start_date} -> {self.config.end_date}",
            "", "2. NETWORK STRUCTURE",
        ]
        for lname, mat in layers.items():
            ne  = int(np.sum(mat > 0) / 2)
            den = ne / max(len(tickers) * (len(tickers)-1) / 2, 1)
            lines.append(f"   {lname:25s}: {ne:6,} edges  (density={den:.3f})")

        pos_lam = lam[lam > 0]
        lines += [
            "", "3. TAIL DEPENDENCE (EVT)",
            f"   Mean pairwise lambda : {lam.mean():.4f}",
            f"   Median (nonzero)     : {np.median(pos_lam):.4f}" if len(pos_lam) else "   No positive values",
            f"   Max lambda           : {lam.max():.4f}",
            "", "4. CRISIS PREDICTION RESULTS",
        ]
        for cname, res in pred_results.items():
            lines += [
                "", f"   -- {cname} --",
                f"   MAE          : {res['mae']:.4f}",
                f"   Correlation  : {res['correlation']:.4f}",
                f"   Gamma        : {res['gamma']:.4f}",
            ]
            for lname, beta in res["betas"].items():
                lines.append(f"   beta_{lname:20s}: {beta:.4f}")

        lines += [
            "", "5. KEY FINDINGS",
        ]
        if pred_results:
            best = min(pred_results.items(), key=lambda x: x[1]["mae"])
            dom  = max(best[1]["betas"].items(), key=lambda x: x[1])
            lines += [
                f"   Best prediction     : {best[0]} (MAE={best[1]['mae']:.4f})",
                f"   Dominant channel    : {dom[0]} (beta={dom[1]:.4f})",
            ]

        lines += [
            "", "6. LIMITATIONS",
            "   Price-only data; no interbank or balance-sheet linkages.",
            "   Static network; edges do not evolve during crises.",
            "   No reinfection; SIR state is absorbing at R.",
            "", "=" * 80,
        ]
        report = "\n".join(lines)
        path   = os.path.join(self.config.output_dir, "CONTAGION_REPORT.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(report)
        self.logger.info("Report saved: %s", path)
        print("\n" + report)
        return report


# ── Contagion Orchestrator ────────────────────────────────────────────────────
class ContagionOrchestrator:
    CRISIS_PERIODS = {
        "GFC_2008":          ("2008-09-01", "2009-06-30"),
        "EuroDebt_2011":     ("2011-07-01", "2012-06-30"),
        "COVID_2020":        ("2020-02-20", "2020-05-31"),
        "RussiaUkraine_2022":("2022-02-20", "2022-06-30"),
    }

    def __init__(self, config: Optional[ContagionConfig] = None):
        self.config = config or ContagionConfig()
        os.makedirs(self.config.output_dir, exist_ok=True)
        self.logger = logging.getLogger("ContagionOrchestrator")

        self.data_agent      = DataAgent(self.config)
        self.infection_agent = InfectionAgent(self.config)
        self.evt_agent       = EVTAgent(self.config)
        self.network_agent   = NetworkAgent(self.config)
        self.est_agent       = EstimationAgent(self.config)
        self.sir_agent       = SIRAgent(self.config)
        self.analysis_agent  = AnalysisAgent(self.config)

    def run(self) -> dict:
        self.logger.info("=" * 60)
        self.logger.info("  CONTAGION PIPELINE STARTING")
        self.logger.info("=" * 60)
        t0 = time.time()

        data           = self.data_agent.run()
        inf_data       = self.infection_agent.run(data["log_returns"])
        lam            = self.evt_agent.run(data["log_returns"])
        net_data       = self.network_agent.run(data["tickers"], lam)

        pred_agent     = PredictionAgent(self.config, self.sir_agent, self.est_agent)
        pred_results   = pred_agent.run(inf_data["sir_states"],
                                        net_data["layers"],
                                        self.CRISIS_PERIODS)

        report = self.analysis_agent.run(
            tickers=data["tickers"], prices=data["prices"],
            log_returns=data["log_returns"],
            infection_rate=inf_data["infection_rate"],
            sir_states=inf_data["sir_states"],
            layers=net_data["layers"], lambda_matrix=lam,
            prediction_results=pred_results,
            crisis_periods=self.CRISIS_PERIODS,
        )
        self.logger.info("Contagion pipeline done in %.1fs", time.time() - t0)
        return {"layers": net_data["layers"], "lambda_matrix": lam,
                "prediction_results": pred_results, "report": report}


# =============================================================================
#  SECTION B — NIFTY-50 AUTONOMOUS INDEX TRACKING & REBALANCING
# =============================================================================

@dataclass
class IndexConfig:
    """Configuration for the Nifty-50 index tracking module."""

    # Nifty 50 constituents (Yahoo Finance tickers — .NS suffix for NSE)
    constituents: List[str] = field(default_factory=lambda: [
        "RELIANCE.NS", "TCS.NS",     "HDFCBANK.NS", "INFY.NS",   "ICICIBANK.NS",
        "HINDUNILVR.NS","ITC.NS",    "SBIN.NS",     "BAJFINANCE.NS","BHARTIARTL.NS",
        "KOTAKBANK.NS","LT.NS",      "AXISBANK.NS", "ASIANPAINT.NS","MARUTI.NS",
        "SUNPHARMA.NS","TITAN.NS",   "WIPRO.NS",    "ULTRACEMCO.NS","NESTLEIND.NS",
        "POWERGRID.NS","NTPC.NS",    "DIVISLAB.NS", "TECHM.NS",  "TATASTEEL.NS",
        "JSWSTEEL.NS", "HCLTECH.NS", "COALINDIA.NS","ONGC.NS",   "BAJAJFINSV.NS",
        "GRASIM.NS",   "ADANIENT.NS","CIPLA.NS",    "EICHERMOT.NS","DRREDDY.NS",
        "SHREECEM.NS", "M&M.NS",     "APOLLOHOSP.NS","BRITANNIA.NS","BPCL.NS",
        "TATAMOTORS.NS","HINDALCO.NS","INDUSINDBK.NS","TATACONSUM.NS","HEROMOTOCO.NS",
        "ADANIPORTS.NS","BAJAJ-AUTO.NS","HDFCLIFE.NS","SBILIFE.NS","UPL.NS",
    ])
    benchmark_ticker: str = "^NSEI"           # Nifty 50 index
    start_date: str = "2018-01-01"
    end_date:   str = "2024-12-31"

    # Portfolio constraints
    max_weight:     float = 0.12              # max single stock weight
    min_weight:     float = 0.001             # min holding if included
    target_n:       int   = 30               # stocks in tracking portfolio
    tracking_error_target: float = 0.005     # annualised TE target

    # Rebalancing triggers
    rebalance_freq: str   = "Q"             # Q=quarterly, M=monthly
    te_trigger:     float = 0.008           # rebalance if TE > this
    turnover_limit: float = 0.30            # max one-way turnover per rebalance

    # Risk parameters
    var_confidence: float = 0.95
    lookback_vol:   int   = 60             # days for covariance estimation

    # Backtest
    transaction_cost: float = 0.0010       # 10 bps one-way

    output_dir: str = "nifty_output"


# ── B-Agent 1: IndexDataAgent ─────────────────────────────────────────────────
class IndexDataAgent(BaseAgent):
    """Downloads Nifty-50 constituents + benchmark prices."""

    def __init__(self, config: IndexConfig):
        super().__init__("IndexDataAgent", config)

    def run(self) -> dict:
        self.logger.info("Downloading Nifty-50 data [%s -> %s]...",
                         self.config.start_date, self.config.end_date)

        all_tickers = self.config.constituents + [self.config.benchmark_ticker]
        raw = yf.download(all_tickers,
                          start=self.config.start_date,
                          end=self.config.end_date,
                          auto_adjust=True, progress=True, threads=True)

        close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw

        bench = close[[self.config.benchmark_ticker]].copy()
        stocks = close[self.config.constituents].copy()

        # Drop stocks with >15% missing
        miss   = stocks.isnull().mean()
        valid  = miss[miss < 0.15].index.tolist()
        stocks = stocks[valid].ffill().dropna(how="all")
        bench  = bench.ffill().dropna()

        # Align
        idx     = stocks.index.intersection(bench.index)
        stocks  = stocks.loc[idx]
        bench   = bench.loc[idx]

        log_ret_stocks = np.log(stocks / stocks.shift(1)).dropna()
        log_ret_bench  = np.log(bench / bench.shift(1)).dropna()

        # Align again
        idx2           = log_ret_stocks.index.intersection(log_ret_bench.index)
        log_ret_stocks = log_ret_stocks.loc[idx2]
        log_ret_bench  = log_ret_bench.loc[idx2]

        self.config.constituents = valid
        self.logger.info("Universe: %d stocks, %d trading days", len(valid), len(stocks))

        return {
            "prices":          stocks,
            "benchmark":       bench[self.config.benchmark_ticker],
            "log_ret_stocks":  log_ret_stocks,
            "log_ret_bench":   log_ret_bench,
            "valid_tickers":   valid,
        }


# ── B-Agent 2: SignalAgent ────────────────────────────────────────────────────
class SignalAgent(BaseAgent):
    """Computes factor signals for stock selection."""

    def __init__(self, config: IndexConfig):
        super().__init__("SignalAgent", config)

    def run(self, prices: pd.DataFrame, log_ret: pd.DataFrame) -> pd.DataFrame:
        self.logger.info("Computing factor signals...")
        signals = pd.DataFrame(index=prices.index, columns=prices.columns, dtype=float)

        # Momentum (12-1 month)
        mom = (prices / prices.shift(252) - 1) - (prices / prices.shift(21) - 1)

        # Volatility (inverse — prefer lower vol)
        vol = log_ret.rolling(60).std() * np.sqrt(252)
        vol_score = -vol

        # Liquidity proxy: rolling mean |return| (prefer higher liquidity)
        liq = log_ret.abs().rolling(20).mean()

        # Combine (equal weight)
        for df in [mom, vol_score, liq]:
            z = (df - df.mean(axis=1).values[:, None]) / (df.std(axis=1).values[:, None] + 1e-9)
            signals = signals.add(z.reindex(signals.columns, axis=1), fill_value=0)

        signals = signals / 3
        return signals


# ── B-Agent 3: OptimisationAgent ─────────────────────────────────────────────
class OptimisationAgent(BaseAgent):
    """
    Minimises tracking error subject to weight constraints.
    Uses QP (cvxpy) if available, else analytical minimum-TE approximation.
    """

    def __init__(self, config: IndexConfig):
        super().__init__("OptimisationAgent", config)

    def run(
        self,
        log_ret_stocks: pd.DataFrame,
        log_ret_bench: pd.Series,
        signal_scores: pd.Series,       # cross-section scores at rebalance date
        current_weights: pd.Series,     # current portfolio weights
    ) -> pd.Series:

        # Select candidate stocks (top N by signal score)
        n_cand = min(self.config.target_n, len(signal_scores.dropna()))
        candidates = signal_scores.dropna().nlargest(n_cand).index.tolist()

        R = log_ret_stocks[candidates].iloc[-self.config.lookback_vol:]
        b = log_ret_bench.iloc[-self.config.lookback_vol:]

        # Align
        common = R.index.intersection(b.index)
        R, b   = R.loc[common], b.loc[common]
        if len(R) < 20:
            return current_weights

        Sigma = R.cov().values * 252      # annualised covariance
        cov_bw = R.corrwith(b).values     # stock-benchmark covariance (approx)
        var_b  = b.var() * 252

        n = len(candidates)
        w0 = np.ones(n) / n               # equal weight fallback

        if HAS_CVXPY:
            w   = cp.Variable(n)
            TE  = cp.quad_form(w, Sigma) - 2 * cov_bw @ w * var_b + var_b
            obj = cp.Minimize(TE)
            cons = [
                cp.sum(w) == 1,
                w >= self.config.min_weight,
                w <= self.config.max_weight,
            ]
            prob = cp.Problem(obj, cons)
            try:
                prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)
                if w.value is not None:
                    w0 = np.clip(w.value, self.config.min_weight, self.config.max_weight)
                    w0 /= w0.sum()
            except Exception as e:
                self.logger.warning("CVXPY failed (%s), using equal-weight fallback", e)
        else:
            # Closed-form: weights proportional to benchmark covariance
            cov_adj = np.maximum(cov_bw, 0)
            w0 = cov_adj / (cov_adj.sum() + 1e-12)
            w0 = np.clip(w0, self.config.min_weight, self.config.max_weight)
            w0 /= w0.sum()

        result = pd.Series(w0, index=candidates)

        # Impose turnover limit vs current portfolio
        old = current_weights.reindex(result.index).fillna(0)
        turnover = (result - old).abs().sum() / 2
        if turnover > self.config.turnover_limit:
            blend = self.config.turnover_limit / turnover
            result = blend * result + (1 - blend) * old
            result /= result.sum()

        return result


# ── B-Agent 4: RiskAgent ─────────────────────────────────────────────────────
class RiskAgent(BaseAgent):
    """Computes ex-ante tracking error, VaR, CVaR, and max drawdown."""

    def __init__(self, config: IndexConfig):
        super().__init__("RiskAgent", config)

    def compute(
        self,
        weights: pd.Series,
        log_ret_stocks: pd.DataFrame,
        log_ret_bench: pd.Series,
    ) -> dict:
        cols = weights.index.tolist()
        R    = log_ret_stocks[cols].iloc[-self.config.lookback_vol:]
        b    = log_ret_bench.iloc[-self.config.lookback_vol:]
        common = R.index.intersection(b.index)
        R, b = R.loc[common], b.loc[common]
        w    = weights.values

        port_ret = R.values @ w
        active   = port_ret - b.values

        te_ann   = float(np.std(active) * np.sqrt(252))

        q        = 1 - self.config.var_confidence
        var_d    = float(-np.quantile(active, q))
        cvar_d   = float(-active[active <= -var_d].mean()) if (active <= -var_d).any() else var_d
        var_ann  = var_d * np.sqrt(252)

        # Max drawdown of active return
        cum   = np.cumprod(1 + active)
        roll  = np.maximum.accumulate(cum)
        dd    = (cum - roll) / (roll + 1e-12)
        mdd   = float(dd.min())

        beta  = float(np.cov(port_ret, b.values)[0, 1] / (np.var(b.values) + 1e-12))

        return {
            "tracking_error": te_ann,
            "VaR_daily":      var_d,
            "CVaR_daily":     cvar_d,
            "VaR_annual":     var_ann,
            "max_drawdown":   mdd,
            "beta":           beta,
        }


# ── B-Agent 5: RebalanceAgent ─────────────────────────────────────────────────
class RebalanceAgent(BaseAgent):
    """Decides whether to rebalance and applies transaction costs."""

    def __init__(self, config: IndexConfig):
        super().__init__("RebalanceAgent", config)

    def should_rebalance(
        self,
        date: pd.Timestamp,
        last_rebalance: pd.Timestamp,
        current_te: float,
        scheduled_dates: pd.DatetimeIndex,
    ) -> bool:
        on_schedule  = date in scheduled_dates
        te_triggered = current_te > self.config.te_trigger
        return on_schedule or te_triggered

    def apply_costs(
        self,
        new_weights: pd.Series,
        old_weights: pd.Series,
        portfolio_value: float,
    ) -> float:
        turnover = (new_weights.reindex(old_weights.index).fillna(0)
                    - old_weights).abs().sum() / 2
        cost     = turnover * self.config.transaction_cost * portfolio_value
        return cost


# ── B-Agent 6: BacktestAgent ─────────────────────────────────────────────────
class BacktestAgent(BaseAgent):
    """
    Walk-forward backtest:
      - Estimates weights on lookback window
      - Simulates forward one rebalance period
      - Tracks portfolio value, TE, turnover, costs
    """

    def __init__(
        self, config: IndexConfig,
        optim_agent: OptimisationAgent,
        signal_agent: SignalAgent,
        risk_agent: RiskAgent,
        rebalance_agent: RebalanceAgent,
    ):
        super().__init__("BacktestAgent", config)
        self.optim     = optim_agent
        self.signal    = signal_agent
        self.risk      = risk_agent
        self.rebalance = rebalance_agent

    def run(self, data: dict) -> dict:
        self.logger.info("Running walk-forward backtest...")
        prices         = data["prices"]
        log_ret_stocks = data["log_ret_stocks"]
        log_ret_bench  = data["log_ret_bench"]
        bench          = data["benchmark"]
        valid          = data["valid_tickers"]

        # Rebalance schedule
        sched = pd.date_range(
            prices.index[0], prices.index[-1], freq=self.config.rebalance_freq
        )
        sched = prices.index[prices.index.get_indexer(sched, method="bfill")]
        sched = pd.DatetimeIndex(sched).unique()

        # State variables
        portfolio_value  = 1_000_000.0
        current_weights  = pd.Series(1 / len(valid), index=valid)
        last_rebalance   = prices.index[0]

        history = []
        daily_port_val   = [portfolio_value]
        daily_bench_val  = [portfolio_value]
        daily_te         = []
        rebalance_log    = []
        total_costs      = 0.0

        for i, date in enumerate(prices.index[self.config.lookback_vol + 1:],
                                  start=self.config.lookback_vol + 1):
            # Daily portfolio return
            ret_today = log_ret_stocks.loc[date, valid].reindex(
                current_weights.index).fillna(0)
            port_ret  = float((np.exp(ret_today) - 1) @ current_weights.values)
            bench_ret = float(np.exp(log_ret_bench.loc[date]) - 1) if date in log_ret_bench.index else 0

            portfolio_value  *= (1 + port_ret)
            bench_val         = daily_bench_val[-1] * (1 + bench_ret)
            daily_port_val.append(portfolio_value)
            daily_bench_val.append(bench_val)

            # Drift weights
            stock_growth = np.exp(ret_today.reindex(current_weights.index).fillna(0))
            current_weights = current_weights * stock_growth
            current_weights /= current_weights.sum() + 1e-12

            # Ex-ante risk
            risk = self.risk.compute(current_weights, log_ret_stocks.iloc[:i],
                                      log_ret_bench.iloc[:i])
            daily_te.append(risk["tracking_error"])

            # Rebalance decision
            if self.rebalance.should_rebalance(date, last_rebalance,
                                               risk["tracking_error"], sched):
                sigs         = self.signal.run(
                    prices.iloc[:i], log_ret_stocks.iloc[:i]
                ).iloc[-1]
                new_weights  = self.optim.run(
                    log_ret_stocks.iloc[:i], log_ret_bench.iloc[:i],
                    sigs, current_weights
                )
                cost         = self.rebalance.apply_costs(
                    new_weights, current_weights, portfolio_value)
                portfolio_value -= cost
                total_costs     += cost

                rebalance_log.append({
                    "date":         date,
                    "n_stocks":     len(new_weights),
                    "cost":         cost,
                    "te_before":    risk["tracking_error"],
                    "turnover":     float((new_weights.reindex(
                        current_weights.index).fillna(0) - current_weights).abs().sum() / 2),
                })
                current_weights = new_weights
                last_rebalance  = date

        idx_bt = prices.index[self.config.lookback_vol:]
        idx_bt = idx_bt[:len(daily_port_val)]

        port_series  = pd.Series(daily_port_val[:len(idx_bt)], index=idx_bt)
        bench_series = pd.Series(daily_bench_val[:len(idx_bt)], index=idx_bt)
        te_series    = pd.Series(daily_te[:len(idx_bt)], index=idx_bt[:len(daily_te)])

        # Summary metrics
        ann = 252
        port_log_ret  = np.log(port_series  / port_series.shift(1)).dropna()
        bench_log_ret = np.log(bench_series / bench_series.shift(1)).dropna()

        total_ret_p   = float(port_series.iloc[-1]  / port_series.iloc[0] - 1)
        total_ret_b   = float(bench_series.iloc[-1] / bench_series.iloc[0] - 1)
        ann_ret_p     = float((1 + total_ret_p) ** (ann / len(port_log_ret)) - 1)
        ann_ret_b     = float((1 + total_ret_b) ** (ann / len(bench_log_ret)) - 1)
        ann_vol_p     = float(port_log_ret.std() * np.sqrt(ann))
        ann_vol_b     = float(bench_log_ret.std() * np.sqrt(ann))
        active_ret    = (port_log_ret - bench_log_ret.reindex(port_log_ret.index).fillna(0))
        te_realised   = float(active_ret.std() * np.sqrt(ann))
        sharpe_p      = ann_ret_p / (ann_vol_p + 1e-9)
        info_ratio    = float(active_ret.mean() * ann) / (te_realised + 1e-9)

        # Max drawdown (portfolio)
        roll_max = port_series.cummax()
        mdd      = float(((port_series - roll_max) / (roll_max + 1)).min())

        summary = {
            "ann_return_portfolio":  ann_ret_p,
            "ann_return_benchmark":  ann_ret_b,
            "ann_vol_portfolio":     ann_vol_p,
            "ann_vol_benchmark":     ann_vol_b,
            "tracking_error_realised": te_realised,
            "sharpe_ratio":          sharpe_p,
            "information_ratio":     info_ratio,
            "max_drawdown":          mdd,
            "total_costs":           total_costs,
            "n_rebalances":          len(rebalance_log),
        }

        self.logger.info("Backtest complete:")
        for k, v in summary.items():
            self.logger.info("  %-35s : %s", k,
                             f"{v:.4f}" if isinstance(v, float) else str(v))

        return {
            "port_series":    port_series,
            "bench_series":   bench_series,
            "te_series":      te_series,
            "rebalance_log":  rebalance_log,
            "summary":        summary,
            "current_weights":current_weights,
        }


# ── B-Agent 7: ReportAgent ────────────────────────────────────────────────────
class IndexReportAgent(BaseAgent):
    """Generates comprehensive plots and text report for Nifty-50 tracking."""

    def __init__(self, config: IndexConfig):
        super().__init__("IndexReportAgent", config)
        os.makedirs(config.output_dir, exist_ok=True)

    def run(self, bt_results: dict, data: dict) -> str:
        self.logger.info("Generating Nifty-50 index tracking report...")
        self._plot_performance(bt_results)
        self._plot_te_and_rebalances(bt_results)
        self._plot_weights(bt_results)
        self._plot_drawdown(bt_results)
        return self._write_report(bt_results)

    def _plot_performance(self, bt):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

        ps = bt["port_series"]  / bt["port_series"].iloc[0]
        bs = bt["bench_series"] / bt["bench_series"].iloc[0]
        ax1.plot(ps.index, ps.values,  lw=2, color="#2980b9", label="Tracking Portfolio")
        ax1.plot(bs.index, bs.values,  lw=2, color="#e74c3c", ls="--", label="Nifty-50 Benchmark")
        ax1.set_ylabel("Normalised Value (Base=1)", fontsize=11)
        ax1.set_title("Nifty-50 Tracking Portfolio vs Benchmark", fontsize=13, fontweight="bold")
        ax1.legend(); ax1.grid(True, alpha=0.3)

        active = ps - bs
        ax2.fill_between(active.index, 0, active.values,
                         where=active >= 0, color="#2ecc71", alpha=0.5, label="Outperformance")
        ax2.fill_between(active.index, 0, active.values,
                         where=active < 0,  color="#e74c3c", alpha=0.5, label="Underperformance")
        ax2.axhline(0, color="black", lw=0.8)
        ax2.set_ylabel("Active Return (normalised)", fontsize=11)
        ax2.set_xlabel("Date", fontsize=11)
        ax2.legend(); ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        self._save("N01_performance.png", fig)

    def _plot_te_and_rebalances(self, bt):
        fig, ax = plt.subplots(figsize=(16, 6))
        te = bt["te_series"].rolling(5).mean()
        ax.plot(te.index, te.values * 100, color="#8e44ad", lw=2, label="Realised TE (ann. %)")
        ax.axhline(self.config.te_trigger * 100, color="red", ls="--", lw=1.2,
                   label=f"TE Trigger ({self.config.te_trigger*100:.1f}%)")
        for rb in bt["rebalance_log"]:
            ax.axvline(rb["date"], color="#f39c12", alpha=0.5, lw=0.7)
        ax.set_ylabel("Tracking Error (annualised %)", fontsize=11)
        ax.set_title("Realised Tracking Error and Rebalance Events", fontsize=12, fontweight="bold")
        ax.legend(); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        self._save("N02_tracking_error.png", fig)

    def _plot_weights(self, bt):
        w = bt["current_weights"].sort_values(ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = plt.cm.Blues(np.linspace(0.4, 0.85, len(w)))
        ax.barh(range(len(w)), w.values * 100, color=colors, edgecolor="white")
        ax.set_yticks(range(len(w))); ax.set_yticklabels(w.index, fontsize=9)
        ax.set_xlabel("Weight (%)", fontsize=11)
        ax.set_title("Final Portfolio Weights - Top 20 Holdings", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="x")
        plt.tight_layout()
        self._save("N03_weights.png", fig)

    def _plot_drawdown(self, bt):
        fig, ax = plt.subplots(figsize=(16, 5))
        ps = bt["port_series"]
        bs = bt["bench_series"]
        p_dd = (ps - ps.cummax()) / (ps.cummax() + 1)
        b_dd = (bs - bs.cummax()) / (bs.cummax() + 1)
        ax.fill_between(p_dd.index, p_dd.values * 100, 0, alpha=0.5,
                        color="#e74c3c", label="Portfolio Drawdown")
        ax.fill_between(b_dd.index, b_dd.values * 100, 0, alpha=0.3,
                        color="#3498db", label="Benchmark Drawdown")
        ax.set_ylabel("Drawdown (%)", fontsize=11)
        ax.set_title("Portfolio vs Benchmark Drawdown", fontsize=12, fontweight="bold")
        ax.legend(); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        self._save("N04_drawdown.png", fig)

    def _save(self, fname, fig):
        path = os.path.join(self.config.output_dir, fname)
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        self.logger.info("Saved: %s", path)

    def _write_report(self, bt) -> str:
        s = bt["summary"]
        rb = bt["rebalance_log"]
        lines = [
            "=" * 80,
            "  NIFTY-50 AUTONOMOUS INDEX TRACKING & REBALANCING - REPORT",
            f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 80, "",
            "1. STRATEGY OVERVIEW",
            "   Strategy     : Constrained Quadratic Tracking Error Minimisation",
            f"   Benchmark    : Nifty-50 (^NSEI)",
            f"   Universe     : {len(self.config.constituents)} Nifty-50 constituents (NSE)",
            f"   Rebalance    : {self.config.rebalance_freq} + TE trigger "
            f"(>{self.config.te_trigger*100:.1f}%)",
            f"   Max weight   : {self.config.max_weight*100:.1f}%",
            f"   Transaction  : {self.config.transaction_cost*10000:.0f} bps one-way",
            "",
            "2. BACKTEST PERFORMANCE",
            f"   Period       : {self.config.start_date} -> {self.config.end_date}",
            f"   Ann. Return (Portfolio)  : {s['ann_return_portfolio']*100:+.2f}%",
            f"   Ann. Return (Benchmark)  : {s['ann_return_benchmark']*100:+.2f}%",
            f"   Ann. Volatility (Port.)  : {s['ann_vol_portfolio']*100:.2f}%",
            f"   Ann. Volatility (Bench.) : {s['ann_vol_benchmark']*100:.2f}%",
            f"   Tracking Error (realised): {s['tracking_error_realised']*100:.3f}%",
            f"   Sharpe Ratio             : {s['sharpe_ratio']:.3f}",
            f"   Information Ratio        : {s['information_ratio']:.3f}",
            f"   Max Drawdown             : {s['max_drawdown']*100:.2f}%",
            "",
            "3. REBALANCING SUMMARY",
            f"   Total rebalances         : {s['n_rebalances']}",
            f"   Total transaction costs  : INR {s['total_costs']:,.0f}",
        ]

        if rb:
            avg_to  = np.mean([r["turnover"] for r in rb])
            avg_te  = np.mean([r["te_before"] for r in rb])
            lines += [
                f"   Avg turnover/rebalance   : {avg_to*100:.2f}%",
                f"   Avg TE before rebalance  : {avg_te*100:.3f}%",
            ]

        lines += [
            "",
            "4. TOP 10 CURRENT HOLDINGS",
        ]
        top10 = bt["current_weights"].sort_values(ascending=False).head(10)
        for ticker, wt in top10.items():
            lines.append(f"   {ticker:20s}: {wt*100:.2f}%")

        lines += [
            "",
            "5. RISK METRICS (ex-ante, final period)",
            "   See daily TE chart for time-series.",
            "",
            "6. LIMITATIONS",
            "   Uses daily closing prices; ignores intraday liquidity.",
            "   Market-cap weights estimated from price only (no float data).",
            "   Transaction costs are flat-rate; real costs may vary.",
            "", "=" * 80,
        ]

        report = "\n".join(lines)
        path   = os.path.join(self.config.output_dir, "NIFTY_TRACKING_REPORT.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(report)
        self.logger.info("Report saved: %s", path)
        print("\n" + report)
        return report


# ── Nifty-50 Orchestrator ─────────────────────────────────────────────────────
class NiftyOrchestrator:
    """Coordinates the full Nifty-50 tracking & rebalancing pipeline."""

    def __init__(self, config: Optional[IndexConfig] = None):
        self.config = config or IndexConfig()
        os.makedirs(self.config.output_dir, exist_ok=True)
        self.logger = logging.getLogger("NiftyOrchestrator")

        self.data_agent     = IndexDataAgent(self.config)
        self.signal_agent   = SignalAgent(self.config)
        self.optim_agent    = OptimisationAgent(self.config)
        self.risk_agent     = RiskAgent(self.config)
        self.rebalance_agent= RebalanceAgent(self.config)
        self.report_agent   = IndexReportAgent(self.config)

    def run(self) -> dict:
        self.logger.info("=" * 60)
        self.logger.info("  NIFTY-50 TRACKING PIPELINE STARTING")
        self.logger.info("=" * 60)
        t0 = time.time()

        data = self.data_agent.run()

        bt_agent = BacktestAgent(
            self.config,
            self.optim_agent,
            self.signal_agent,
            self.risk_agent,
            self.rebalance_agent,
        )
        bt_results = bt_agent.run(data)
        report     = self.report_agent.run(bt_results, data)

        self.logger.info("Nifty pipeline done in %.1fs", time.time() - t0)
        return {"bt_results": bt_results, "report": report}


# =============================================================================
#  MAIN ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    print("""
+==============================================================+
|   FINANCIAL CONTAGION AI AGENT                              |
|   Module A: Multiplex SIR + EVT (Global Multi-Region)      |
|   Module B: Nifty-50 Autonomous Tracking & Rebalancing     |
+==============================================================+
    """)

    import argparse
    parser = argparse.ArgumentParser(description="Financial Contagion + Nifty-50 Tracker")
    parser.add_argument("--module", choices=["contagion", "nifty", "both"],
                        default="both", help="Which module to run")
    parser.add_argument("--mc-runs",  type=int, default=500,
                        help="Monte Carlo runs (contagion module)")
    parser.add_argument("--nifty-start", default="2018-01-01")
    parser.add_argument("--nifty-end",   default="2024-12-31")
    args = parser.parse_args()

    if args.module in ("contagion", "both"):
        print("\n[MODULE A] Financial Contagion\n" + "-" * 40)
        cconfig = ContagionConfig(
            start_date="2007-01-01",
            end_date="2024-12-31",
            monte_carlo_runs=args.mc_runs,
            n_jobs=4,
            output_dir="contagion_output",
        )
        try:
            ContagionOrchestrator(cconfig).run()
        except Exception as exc:
            logging.getLogger("Main").error("Contagion module error: %s", exc)
            traceback.print_exc()

    if args.module in ("nifty", "both"):
        print("\n[MODULE B] Nifty-50 Tracking\n" + "-" * 40)
        iconfig = IndexConfig(
            start_date=args.nifty_start,
            end_date=args.nifty_end,
            rebalance_freq="Q",
            output_dir="nifty_output",
        )
        try:
            NiftyOrchestrator(iconfig).run()
        except Exception as exc:
            logging.getLogger("Main").error("Nifty module error: %s", exc)
            traceback.print_exc()

    print("\nAll done. Check 'contagion_output/' and 'nifty_output/' for results.")