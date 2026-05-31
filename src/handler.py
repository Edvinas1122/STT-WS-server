import asyncio
import base64
import io
import json
import sys
import time

import numpy as np
import scipy.io.wavfile as wav

_BUFFERS: dict[int, list[np.ndarray]] = {}


async def handle_client(websocket, engine, verbose=False):
    peer = websocket.remote_address
    conn_id = id(websocket)
    _BUFFERS[conn_id] = []
    t = time.time()
    print(f"[{t:.1f}] CONNECT {peer}", file=sys.stderr, flush=True)
    lang = None

    try:
        async for raw in websocket:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as e:
                await websocket.send(json.dumps({"type": "error", "message": f"invalid JSON: {e}"}))
                continue

            cmd = msg.get("type")

            if cmd == "configure":
                lang = msg.get("lang", lang)
                await websocket.send(json.dumps({"type": "configured", "lang": lang}))
            elif cmd == "audio":
                await _handle_audio(websocket, engine, msg, lang, conn_id, verbose)
            elif cmd == "flush":
                await _handle_flush(websocket, engine, lang, conn_id, verbose)
            else:
                await websocket.send(json.dumps({"type": "error", "message": f"unknown command: {cmd}"}))
    except Exception as e:
        t = time.time()
        print(f"[{t:.1f}] ERROR {peer}: {e}", file=sys.stderr, flush=True)
    finally:
        _BUFFERS.pop(conn_id, None)
        t = time.time()
        print(f"[{t:.1f}] DISCONNECT {peer}", file=sys.stderr, flush=True)


async def _handle_audio(websocket, engine, msg, lang, conn_id, verbose):
    data = base64.b64decode(msg["audio"])
    rate, arr = wav.read(io.BytesIO(data))
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    _BUFFERS[conn_id].append(arr)

    if msg.get("transcribe", False):
        await _transcribe_buffer(websocket, engine, lang, conn_id, verbose, final=False)


async def _handle_flush(websocket, engine, lang, conn_id, verbose):
    await _transcribe_buffer(websocket, engine, lang, conn_id, verbose, final=True)


async def _transcribe_buffer(websocket, engine, lang, conn_id, verbose, final):
    chunks = _BUFFERS.pop(conn_id, [])
    _BUFFERS[conn_id] = []
    if not chunks:
        await websocket.send(json.dumps({"type": "done" if final else "partial", "segments": 0}))
        return

    audio = np.concatenate(chunks)
    loop = asyncio.get_event_loop()

    def run():
        segments, _ = engine.model.transcribe(audio, language=lang, beam_size=engine.beam_size, vad_filter=True)
        return list(segments)

    segments = await loop.run_in_executor(None, run)

    for seg in segments:
        await websocket.send(json.dumps({
            "type": "text", "text": seg.text.strip(),
            "start": seg.start, "end": seg.end,
        }))
        if verbose:
            t = time.time()
            print(f"[{t:.1f}] TEXT: {seg.text.strip()}", file=sys.stderr, flush=True)

    await websocket.send(json.dumps({"type": "done" if final else "partial", "segments": len(segments)}))
