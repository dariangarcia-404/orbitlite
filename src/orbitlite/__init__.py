"""orbitlite: synthetic data -> train -> export -> quantize -> benchmark, for small
on-orbit object detectors."""

__version__ = "0.1.0"

CLASSES: tuple[str, ...] = ("satellite", "debris", "rocket_body")
NUM_CLASSES = len(CLASSES)
