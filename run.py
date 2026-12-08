"""Run the experiments: python run.py [--n 1000] [--orderings 20] [--seed 0] [--skip-llm]

Writes CSVs to results/ and figures to figures/, and prints a summary table.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from agents import Agent, HistoryAwareAgent, MemorylessMinimalAgent, OversharingAgent, handle_request  # noqa: E402
from disclosure import postcode_constraint  # noqa: E402
from metrics import aggregate_sizes, constraint_mask, knowledge_mask  # noqa: E402
from population import make_population, summarize  # noqa: E402
from requests_def import REQUESTS  # noqa: E402

ROOT = Path(__file__).resolve().parent


@dataclass
class AgentRun:
    """Raw results of one agent: sizes[person, ordering, step], plus per-person utility counts."""

    agent: Agent
    sizes: np.ndarray    # (n_people, n_orderings, n_requests + 1); step 0 = postcode only
    served: np.ndarray   # (n_people, n_orderings): number of requests served
    prompts: np.ndarray  # (n_people, n_orderings): number of user prompts


def make_orderings(n_orderings: int, seed: int) -> list[np.ndarray]:
    """The same R request orderings are used for every person and every agent."""
    rng = np.random.default_rng(seed)
    return [rng.permutation(len(REQUESTS)) for _ in range(n_orderings)]


def run_agent(agent: Agent, pop: pd.DataFrame, orderings: list[np.ndarray], seed: int) -> AgentRun:
    """Send all requests, in each ordering, about each person to one recipient."""
    people = pop.to_dict("records")
    shape = (len(people), len(orderings))
    sizes = np.zeros((*shape, len(REQUESTS) + 1), dtype=int)
    served = np.zeros(shape, dtype=int)
    prompts = np.zeros(shape, dtype=int)
    for i, person in enumerate(people):
        for o, order in enumerate(orderings):
            rng = np.random.default_rng([seed, i, o])  # simulated user, independent of loop order
            history = [postcode_constraint(person)]
            known = knowledge_mask(pop, history)  # updated incrementally below
            sizes[i, o, 0] = np.count_nonzero(known)
            for t, r in enumerate(order, start=1):
                out = handle_request(agent, person, REQUESTS[r], history, pop, rng)
                history += out.revealed
                for c in out.revealed:
                    known &= constraint_mask(pop, c)
                sizes[i, o, t] = np.count_nonzero(known)
                served[i, o] += out.served
                prompts[i, o] += out.prompted
    return AgentRun(agent, sizes, served, prompts)


def per_step_table(runs: list[AgentRun], k: int, people: np.ndarray | None = None) -> pd.DataFrame:
    """Aggregate anonymity metrics per agent and step (over people and orderings)."""
    rows = []
    for run in runs:
        sizes = run.sizes if people is None else run.sizes[people]
        for step in range(sizes.shape[2]):
            rows.append({"agent": run.agent.name, "step": step, **aggregate_sizes(sizes[:, :, step], k)})
    return pd.DataFrame(rows)


def summary_row(run: AgentRun, k_eval: int) -> dict:
    """Final-step privacy and overall utility of one agent, evaluated at a fixed k_eval.

    baseline_pct_below_k: below k_eval from the postcode alone (step 0), before any disclosure.
    pct_pushed_below_k: among people starting at or above k_eval, the share that ends below it.
    """
    start, end = run.sizes[:, :, 0], run.sizes[:, :, -1]
    final = aggregate_sizes(end, k_eval)
    at_or_above = start >= k_eval
    return {
        "agent": run.agent.name,
        "final_median_size": final["median_size"],
        "final_pct_unique": final["pct_unique"],
        "baseline_pct_below_k": float(100 * (start < k_eval).mean()),
        "final_pct_below_k": final["pct_below_k"],
        "pct_pushed_below_k": float(100 * (end[at_or_above] < k_eval).mean()),
        "pct_served": 100 * run.served.mean() / len(REQUESTS),
        "avg_user_prompts": run.prompts.mean(),
    }


def postcode_groups(pop: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean person masks for small and large postcodes."""
    sizes = pop["postcode"].map(pop["postcode"].value_counts()).to_numpy()
    small = sizes <= config.SMALL_POSTCODE_SHARE * len(pop)
    share = f"{config.SMALL_POSTCODE_SHARE:.0%}"
    return {f"small (<={share})": small, f"large (>{share})": ~small}


def robustness_rows(runs: list[AgentRun], pop: pd.DataFrame, k_eval: int) -> list[dict]:
    """Final privacy and utility per agent, for everyone and for people in small postcodes."""
    groups = {"all": np.ones(len(pop), dtype=bool), "small postcodes": next(iter(postcode_groups(pop).values()))}
    rows = []
    for run in runs:
        for group, mask in groups.items():
            final = aggregate_sizes(run.sizes[mask][:, :, -1], k_eval)
            rows.append({
                "n": len(pop), "agent": run.agent.name, "group": group, "n_people": int(mask.sum()),
                "pct_unique": final["pct_unique"], "pct_below_k": final["pct_below_k"],
                "pct_served": 100 * run.served[mask].mean() / len(REQUESTS),
            })
    return rows


def plot_lines(per_step: pd.DataFrame, column: str, ylabel: str, path: Path, log: bool = False) -> None:
    """One line per agent of `column` against the number of requests."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for agent, df in per_step.groupby("agent", sort=False):
        ax.plot(df["step"], df[column], marker="o", markersize=4, label=agent)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("number of requests answered (0 = postcode only)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(REQUESTS) + 1))
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tradeoff(tradeoff: pd.DataFrame, k_eval: int, path: Path) -> None:
    """History-aware agent across k: privacy (fixed metrics) against % of requests served."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    panels = [("final_pct_unique", "% uniquely identified"),
              ("final_pct_below_k", f"% with final anonymity set < {k_eval}")]
    styles = {
        False: dict(color="tab:blue", marker="o", linestyle="-", label="asks user (approval {:.0%})"),
        True: dict(color="tab:red", marker="s", linestyle="--", label="strict (never asks, withholds)"),
    }
    for ax, (column, ylabel) in zip(axes, panels):
        for rate, df in tradeoff.groupby("user_approval_rate", sort=False):
            style = dict(styles[rate == 0])
            style["label"] = style["label"].format(rate)
            ax.plot(df["pct_served"], df[column], markersize=6, **style)
            for _, row in df.iterrows():
                ax.annotate(f"k={row.agent_k}", (row.pct_served, row[column]), textcoords="offset points",
                            xytext=(5, 5), fontsize=8, color=style["color"])
        ax.set_xlim(right=103)  # room for the k labels next to 100%
        ax.set_xlabel("% of requests served")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    fig.suptitle(f"History-aware agent across k, after {len(REQUESTS)} requests (evaluated at k = {k_eval})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=config.N_PEOPLE, help="population size")
    parser.add_argument("--orderings", type=int, default=config.N_ORDERINGS, help="request orderings per person")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--skip-llm", action="store_true", help="skip the LLM agent experiment")
    parser.add_argument("--skip-robustness", action="store_true",
                        help=f"skip the reruns at n = {', '.join(map(str, config.ROBUSTNESS_N))} (a few minutes)")
    args = parser.parse_args()

    results, figures = ROOT / config.RESULTS_DIR, ROOT / config.FIGURES_DIR
    results.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)

    pop = make_population(args.n, args.seed)
    print(summarize(pop), "\n")
    orderings = make_orderings(args.orderings, args.seed)

    k, k_eval, rate = config.K, config.K_EVAL, config.USER_APPROVAL_RATE
    main_agents: list[Agent] = [OversharingAgent(), MemorylessMinimalAgent(),
                                HistoryAwareAgent(k, rate), HistoryAwareAgent(k, 0)]
    sweep_agents = [HistoryAwareAgent(kk, r) for r in (rate, 0) for kk in config.K_VALUES]
    agents = {a.name: a for a in main_agents + sweep_agents}  # k=5 agents appear in both lists

    runs: dict[str, AgentRun] = {}
    for name, agent in agents.items():
        start = time.perf_counter()
        runs[name] = run_agent(agent, pop, orderings, args.seed)
        print(f"ran {name:<28} {time.perf_counter() - start:5.1f}s")
    main_runs = [runs[a.name] for a in main_agents]

    per_step = per_step_table(main_runs, k_eval)
    per_step.to_csv(results / "per_step.csv", index=False, float_format="%.3f")

    summary = pd.DataFrame([{"k_eval": ke, **summary_row(r, ke)}
                            for ke in (k_eval, config.K_EVAL_EXTRA) for r in main_runs])
    summary.to_csv(results / "summary.csv", index=False, float_format="%.3f")

    tradeoff = pd.DataFrame([
        {"agent_k": a.k, "user_approval_rate": a.user_approval_rate, **summary_row(runs[a.name], k_eval)}
        for a in sweep_agents
    ])
    tradeoff.to_csv(results / "tradeoff.csv", index=False, float_format="%.3f")

    by_postcode = pd.concat([
        per_step_table(main_runs, k_eval, mask).assign(postcode_group=group)
        for group, mask in postcode_groups(pop).items()
    ])
    by_postcode.to_csv(results / "by_postcode_size.csv", index=False, float_format="%.3f")

    robust_agents: list[Agent] = [MemorylessMinimalAgent(), HistoryAwareAgent(k, 0)]
    robustness = robustness_rows([runs[a.name] for a in robust_agents], pop, k_eval)
    if not args.skip_robustness:
        for n in config.ROBUSTNESS_N:  # same 20 postcodes and Zipf exponent, larger population
            big = make_population(n, args.seed)
            for agent in robust_agents:
                start = time.perf_counter()
                big_run = run_agent(agent, big, orderings, args.seed)
                robustness += robustness_rows([big_run], big, k_eval)
                print(f"ran {agent.name:<28} n={n:<6} {time.perf_counter() - start:5.1f}s")
        pd.DataFrame(robustness).to_csv(results / "robustness_n.csv", index=False, float_format="%.3f")

    plot_lines(per_step, "median_size", "median anonymity set size (log)",
               figures / "anonymity_over_steps.png", log=True)
    plot_lines(per_step, "pct_unique", "% uniquely identified", figures / "reidentified_over_steps.png")
    plot_tradeoff(tradeoff, k_eval, figures / "privacy_utility_tradeoff.png")

    pd.set_option("display.width", 140)
    print(f"\nSummary (n={args.n}, {args.orderings} orderings, agent k={k}, k_eval={k_eval}, approval rate={rate})")
    print(summary.round(2).to_string(index=False))
    if not args.skip_robustness:
        print(f"\nRobustness to population size (k_eval={k_eval})")
        print(pd.DataFrame(robustness).round(2).to_string(index=False))
    print(f"\nTrade-off for the history-aware agent (all evaluated at k_eval={k_eval})")
    print(tradeoff.drop(columns="agent").round(2).to_string(index=False))
    print(f"\nAfter all {len(REQUESTS)} requests, by postcode size (k_eval={k_eval})")
    final = by_postcode[by_postcode.step == len(REQUESTS)]
    print(final[["postcode_group", "agent", "median_size", "pct_unique", "pct_below_k"]]
          .round(2).to_string(index=False))

    if args.skip_llm:
        return
    try:
        import llm_agent  # noqa: F401  
    except ImportError:
        print("\nLLM agent not implemented yet; skipping (use --skip-llm to silence this).")
        return
    llm_agent.main(pop, results)


if __name__ == "__main__":
    main()
