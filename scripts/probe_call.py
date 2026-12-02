"""Simulate a VoiceLink inbound call with no phone.

Synthesizes speech with ElevenLabs as 8kHz A-law, plays it into /ws/phone the
way VoiceLink would, and reports what the agent did and how fast.

    python3 scripts/probe_call.py                    # local server on :8000
    python3 scripts/probe_call.py wss://<host>       # a deployed server
    python3 scripts/probe_call.py wss://<host> "Mera internet nahi chal raha"
"""
import asyncio
import base64
import json
import os
import ssl
import sys
import time

import certifi

import httpx
from dotenv import load_dotenv
from websockets.asyncio.client import connect

load_dotenv()
BASE = sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:8000"
SAY = sys.argv[2] if len(sys.argv) > 2 else "Mera balance kitna hai?"
ALAW_SILENCE = b"\xd5"
FRAME = 800                      # 100ms of 8kHz A-law


async def synthesize(text: str) -> bytes:
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{os.getenv('ELEVENLABS_VOICE_ID', 'bajNon13EdhNMndG3z05')}",
            params={"output_format": "alaw_8000"},
            headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]},
            json={"text": text, "model_id": os.getenv("ELEVENLABS_MODEL", "eleven_turbo_v2_5")})
        r.raise_for_status()
        return r.content


async def main() -> int:
    speech = await synthesize(SAY)
    print(f"caller says: {SAY!r} ({len(speech) / 8000:.1f}s)")
    got = {"frames": 0, "bytes": 0, "clear": 0, "first": None}

    # macOS python.org builds ship without CA certs — same fix main.py uses for Sarvam
    tls = ssl.create_default_context(cafile=certifi.where()) if BASE.startswith("wss") else None
    async with connect(f"{BASE}/ws/phone?call_id=probe", open_timeout=20, ssl=tls) as ws:
        async def reader():
            async for m in ws:
                d = json.loads(m)
                if d.get("event") == "media":
                    got["first"] = got["first"] or time.monotonic()
                    got["frames"] += 1
                    got["bytes"] += len(base64.b64decode(d["media"]["payload"]))
                elif d.get("event") == "clear":
                    got["clear"] += 1
        task = asyncio.create_task(reader())

        async def send(audio: bytes):
            await ws.send(json.dumps({"event": "media",
                                      "media": {"track": "inbound", "payload": base64.b64encode(audio).decode()}}))

        await ws.send(json.dumps({"event": "connected"}))
        t0 = time.monotonic()
        await ws.send(json.dumps({"event": "start", "sequence_number": 0, "stream_sid": "stream_probe",
                                  "start": {"stream_sid": "stream_probe", "call_sid": "call_probe",
                                            "from": "+919812304567", "to": "+919429399594",
                                            "media_format": {"encoding": "audio/alaw", "sample_rate": "8000"}}}))
        # keep feeding line silence while the greeting plays, like a real carrier
        for _ in range(80):
            await send(ALAW_SILENCE * FRAME)
            await asyncio.sleep(0.1)
        greet_ttfa = (got["first"] - t0) if got["first"] else float("nan")
        greet_s = got["bytes"] / 8000
        print(f"greeting : first audio {greet_ttfa:.2f}s, {greet_s:.1f}s long")

        base = dict(got)
        got["first"] = None
        for i in range(0, len(speech), FRAME):
            await send(speech[i:i + FRAME])
            await asyncio.sleep(0.1)
        spoke_until = time.monotonic()
        for _ in range(120):     # 12s of silence: VAD ends the turn, reply plays
            await send(ALAW_SILENCE * FRAME)
            await asyncio.sleep(0.1)
        reply_ttfa = (got["first"] - spoke_until) if got["first"] else float("nan")
        reply_s = (got["bytes"] - base["bytes"]) / 8000
        print(f"reply    : first audio {reply_ttfa:.2f}s after caller stopped, {reply_s:.1f}s long")

        await ws.send(json.dumps({"event": "stop", "stop": {"callSid": "call_probe"}}))
        await asyncio.sleep(0.5)
        task.cancel()

    ok = greet_s > 0 and reply_s > 0
    print("PASS" if ok else "FAIL — check the server log for where it stopped")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
