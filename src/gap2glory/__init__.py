"""the-gap-to-glory: a probabilistic forecast of Manchester United's return
to Premier League title contention.

The pipeline is split into five stages, each runnable on its own:

    ingest -> elo -> fit -> backtest / simulate

Every stage writes an immutable artefact under ``data/`` so that later stages
never re-download or re-derive earlier work.
"""

__version__ = "0.1.0"
