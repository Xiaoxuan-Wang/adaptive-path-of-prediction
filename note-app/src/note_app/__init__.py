"""Run Adaptive Path of Prediction on symbolic scores."""

__version__ = "0.1.0.dev0"


def analyze(*args, **kwargs):
    """Analyze a score, directory, or manifest. See note_app.analysis.analyze."""
    from .analysis import analyze as run

    return run(*args, **kwargs)
