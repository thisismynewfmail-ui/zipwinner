"""ZipWinner: a simple loader and endpoint for local GGUF models, built on the Strata engine.

One command (`zipwinner`) opens an in-terminal UI that finds the models in the `models/` folder, detects the
graphics cards, prepares the model for the engine, and serves it as an OpenAI- and LM Studio-compatible API
(text and pictures) at http://<this machine>:8080/v1.

The engine, the API server and the model preparation tools are Strata's (engine/, terminal/serve/, terminal/tools/).
This package only finds, plans, prepares, starts and shows.
"""
from __future__ import annotations

__version__ = "1.0.0"
NAME = "ZipWinner"
