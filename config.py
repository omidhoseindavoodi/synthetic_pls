"""All configurable constants. TARGETS are goals only; results are always estimated from data."""

SAMPLE_SIZE = 200
LIKERT_POINTS = 5
SEED = 42
MAX_ITERATIONS = 2000
BOOTSTRAP_SAMPLES = 500
OUTPUT_DIR = "output"

CONSTRUCTS = {"GRSE": 4, "GTD": 4, "GPMA": 4, "GRC": 3, "EEP": 5, "EPO": 5, "EPE": 4, "OS": 9}
EXOGENOUS = ["GRSE", "GTD", "GPMA", "GRC", "EEP"]

# Outer-loading target range: every indicator may take any value in this interval.
LOADING_RANGE = (0.660, 0.910)
LOADING_START = 0.86  # optimizer aims here; higher values mean less rounding noise
LOADING_TARGETS = {f"{c}{i}": LOADING_RANGE
                   for c, n in CONSTRUCTS.items() for i in range(1, n + 1)}
# Override single indicators here, e.g. LOADING_TARGETS["OS2"] = (0.700, 0.800)

PATH_TARGETS = {
    ("GRSE", "EPO"): (0.660, 0.669), ("GRSE", "EPE"): (0.690, 0.699),
    ("GTD", "EPO"): (0.700, 0.709), ("GTD", "EPE"): (0.760, 0.769),
    ("GPMA", "EPO"): (0.720, 0.729), ("GPMA", "EPE"): (0.740, 0.749),
    ("GRC", "EPO"): (0.810, 0.819), ("GRC", "EPE"): (0.730, 0.739),
    ("EEP", "EPO"): (0.840, 0.849), ("EEP", "EPE"): (0.720, 0.729),
    ("EPE", "OS"): (0.780, 0.789), ("EPO", "OS"): (0.710, 0.719),
}

# Simulation assumptions. Negative values are REQUIRED by the targets (see README).
EXO_CORRELATION = -0.235          # common correlation among the 5 exogenous constructs (> -0.25)
EPO_EPE_CORRELATION = -0.21      # correlation between EPO and EPE
