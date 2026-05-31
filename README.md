# STT

WebSocket speech-to-text server using `faster-whisper`.

**Model**: [openai/whisper-base](https://github.com/openai/whisper) via `faster-whisper`

## Start

```bash
cd ~/Documents/code/STT && ~/torch-env/bin/python server.py
```

Listens on `ws://0.0.0.0:8766`.

## WebSocket API

### Client → Server

| Type | Fields | Description |
|---|---|---|
| `configure` | `lang?` | Set language |
| `audio` | `audio: base64_wav`, `transcribe?` | Send audio chunk. If `transcribe=true`, transcribe buffer now |
| `flush` | — | Transcribe remaining buffered audio, mark done |

### Server → Client

| Type | Fields | Description |
|---|---|---|
| `configured` | `lang` | Confirms session change |
| `text` | `text, start, end` | One transcribed segment |
| `partial` | `segments` | Interim result (flush buffer but more audio may come) |
| `done` | `segments` | Final result (after `flush`) |
| `error` | `message` | Error |

## Flow

```
→ {"type":"audio", "audio":"<base64>"}
→ {"type":"audio", "audio":"<base64>", "transcribe":true}
← {"type":"text", "text":"hello world", "start":0.0, "end":1.5}
← {"type":"partial", "segments":1}
→ {"type":"audio", "audio":"<base64>"}
→ {"type":"flush"}
← {"type":"text", "text":"how are you", "start":0.0, "end":1.2}
← {"type":"done", "segments":1}
```

## Config

| Key | Default | Description |
|---|---|---|
| `ws_port` | 8766 | Listen port |
| `model_size` | base | Whisper model size (tiny/base/small/medium/large-v3) |
| `device` | cuda | CUDA or cpu |
| `compute_type` | float16 | float16/float32/int8 |
| `beam_size` | 5 | Beam search width |
| `vad_threshold` | 0.5 | Voice activity detection threshold |
