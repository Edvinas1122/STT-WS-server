#!/usr/bin/env python3
"""WebSocket STT streaming server."""

import asyncio
import os
import sys

import websockets

from src.handler import handle_client
from src.model import load_engine


import config


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, base)

    engine = load_engine(
        model_size=config.get("model_size"),
        device=config.get("device"),
        compute_type=config.get("compute_type"),
        beam_size=config.get("beam_size"),
    )

    port = config.get("ws_port")

    async def serve():
        async with websockets.serve(
            lambda ws: handle_client(ws, engine, verbose=config.get("verbose")),
            "0.0.0.0", port,
        ):
            print(f"STT server on ws://0.0.0.0:{port}", flush=True)
            await asyncio.Future()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
