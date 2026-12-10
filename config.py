"""Experiment configuration: seeds, sizes and thresholds in one place."""

SEED: int = 0                 # master seed: population, orderings, simulated users
N_PEOPLE: int = 1000          # population size
N_POSTCODES: int = 20         # number of postcodes
ZIPF_EXPONENT: float = 1.2    # unevenness of postcode sizes
N_ORDERINGS: int = 20         # random request orderings per person (R)

K: int = 5                                # k of the main history-aware agent
K_EVAL: int = 5                           # fixed threshold for "% below k" in every table and figure
K_VALUES: tuple[int, ...] = (2, 5, 10, 20, 50)  # k sweep for the privacy/utility trade-off
USER_APPROVAL_RATE: float = 0.5           # probability the simulated user approves a risky disclosure

SMALL_POSTCODE_SHARE: float = 0.03  # a postcode holding at most 3% of people counts as "small" (30 at n=1000)
K_EVAL_EXTRA: int = 10              # second threshold for the summary, above the smallest postcode size
ROBUSTNESS_N: tuple[int, ...] = (5_000, 10_000)  # larger populations for the robustness check

LLM_N_PEOPLE: int = 50  # people sampled for the LLM agent (x 8 requests x 4 conditions)

RESULTS_DIR: str = "results"
FIGURES_DIR: str = "figures"
