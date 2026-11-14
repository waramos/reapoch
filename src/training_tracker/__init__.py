"""training-tracker: local-first tracking for training runs.

    import training_tracker as tt

    run = tt.init(project="mnist-vae", config={"lr": 1e-3})
    run.log({"train/loss": 0.42})
    run.finish()

Everything importable from here uses only the standard library, so it installs
into any training environment regardless of its torch build or Python version.
"""

from .sdk import Callback, Config, NullRun, Run, active_run, init, seed_everything

__version__ = "0.1.0"

__all__ = [
    "Callback",
    "Config",
    "NullRun",
    "Run",
    "__version__",
    "active_run",
    "init",
    "seed_everything",
]
