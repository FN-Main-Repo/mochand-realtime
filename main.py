"""
Meeting Bot with Web Search + RAG + Leave Meeting + INTERRUPTION HANDLING

Features:
- OpenAI Realtime API (gpt-4o-realtime)
- Web Search via Perplexity/OpenRouter
- RAG Knowledge Base query
- Leave Meeting command
- Auto-reconnect
- Audio throttling
- BARGE-IN / INTERRUPTION support
"""

import asyncio
import json
import time
import base64
import os
import sys
from typing import Optional, Dict, Any
import numpy as np
import noisereduce as nr
from dotenv import load_dotenv
import websockets
import httpx

load_dotenv()
load_dotenv(".env.local")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
RECALL_API_KEY = os.getenv("RECALL_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
PUBLIC_URL = os.getenv("PUBLIC_URL")
RAG_URL = os.getenv("RAG_URL")
ENABLE_NOISE_REDUCTION = False

ENERGY_THRESHOLD = 200

import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("meeting-bot")

# Samplerate for fast resampling
try:
    import samplerate
    HAVE_SAMPLERATE = True
    logger.info("✅ Using libsamplerate")
except ImportError:
    HAVE_SAMPLERATE = False
    logger.warning("⚠️ samplerate not installed - using numpy")


# =============================================================================
# AUDIO RESAMPLER
# =============================================================================

class AudioResampler:
    """Resample between Recall (16kHz) and OpenAI (24kHz)."""
    
    def __init__(self):
        self.ratio_up = 24000 / 16000
        self.ratio_down = 16000 / 24000
        
        if HAVE_SAMPLERATE:
            self._up = samplerate.Resampler(samplerate.converters.ConverterType.sinc_fastest, 1)
            self._down = samplerate.Resampler(samplerate.converters.ConverterType.sinc_fastest, 1)
    
    def to_24k(self, audio_16k: bytes) -> bytes:
        samples = np.frombuffer(audio_16k, dtype=np.int16).astype(np.float32) / 32768.0
        if HAVE_SAMPLERATE:
            resampled = self._up.process(samples, self.ratio_up, end_of_input=False)
        else:
            new_len = int(len(samples) * self.ratio_up)
            resampled = np.interp(np.linspace(0, 1, new_len), np.linspace(0, 1, len(samples)), samples)
        return (resampled * 32768.0).astype(np.int16).tobytes()
    
    def to_16k(self, audio_24k: bytes) -> bytes:
        samples = np.frombuffer(audio_24k, dtype=np.int16).astype(np.float32) / 32768.0
        if HAVE_SAMPLERATE:
            resampled = self._down.process(samples, self.ratio_down, end_of_input=False)
        else:
            new_len = int(len(samples) * self.ratio_down)
            resampled = np.interp(np.linspace(0, 1, new_len), np.linspace(0, 1, len(samples)), samples)
        return (resampled * 32768.0).astype(np.int16).tobytes()


# =============================================================================
# PERPLEXITY WEB SEARCH
# =============================================================================

class PerplexitySearch:
    """Web search via Perplexity Sonar through OpenRouter."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self.model = "perplexity/sonar"
    
    async def search(self, query: str) -> str:
        logger.info(f"🔍 Web search: {query}")
        
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    self.base_url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                        "HTTP-Referer": "https://meeting-bot.local",
                        "X-Title": "Meeting Bot"
                    },
                    json={
                        "model": self.model,
                        "messages": [
                            {
                                "role": "system",
                                "content": "You are a helpful search assistant. Provide concise, factual answers. Keep responses under 100 words for voice readability."
                            },
                            {"role": "user", "content": query}
                        ],
                        "max_tokens": 300
                    },
                    timeout=15.0
                )
                
                if resp.status_code != 200:
                    logger.error(f"Search API error: {resp.status_code}")
                    return "Sorry, I couldn't search for that right now."
                
                data = resp.json()
                answer = data["choices"][0]["message"]["content"]
                logger.info(f"📝 Search result: {answer[:100]}...")
                return answer
                
        except Exception as e:
            logger.error(f"Search error: {e}")
            return f"Sorry, search failed."


# =============================================================================
# RAG SYSTEM
# =============================================================================

class RAGSystem:
    """RAG knowledge base query system."""
    
    def __init__(self):
        self.rag_url = RAG_URL
        if self.rag_url:
            logger.info(f"📚 RAG System initialized: {self.rag_url}")
        else:
            logger.warning("⚠️ RAG_URL not set - knowledge base disabled")
    
    async def query(self, question: str, top_k: int = 3) -> str:
        logger.info(f"📖 RAG query: {question}")

        if not self.rag_url:
            return "Knowledge base not configured. Set RAG_URL in .env"

        payload = {
            "user_id": "system",
            "query_text": question,
            "n_results": top_k
        }

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    self.rag_url,
                    json=payload,
                    headers={
                        "accept": "application/json",
                        "Content-Type": "application/json"
                    },
                    timeout=15.0
                )

            if resp.status_code != 200:
                logger.error(f"❌ RAG API error {resp.status_code}: {resp.text}")
                return "Sorry, I couldn't retrieve that information."

            data = resp.json()
            results = data.get("results", [])

            if not results:
                logger.info("⚠️ No RAG results found")
                return "No relevant information found in knowledge base."

            results.sort(key=lambda r: r.get("distance", 1.0))

            formatted_chunks = []
            for idx, r in enumerate(results, start=1):
                source = r.get("metadata", {}).get("source", "Unknown")
                page = r.get("metadata", {}).get("page_label", "N/A")
                text = r.get("document", "").strip()
                formatted_chunks.append(f"[{idx}] Source: {source}, Page: {page}\n{text}")

            context = "\n\n".join(formatted_chunks)
            logger.info(f"📝 RAG context: {len(results)} chunks")
            return context

        except Exception as e:
            logger.exception("🔥 RAG query error")
            return "An error occurred while searching knowledge base."


# =============================================================================
# TOOL DEFINITIONS
# =============================================================================

TOOLS = [
    {
        "type": "function",
        "name": "web_search",
        "description": "Search the web for current information, news, weather, stocks, sports, or real-time data.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                }
            },
            "required": ["query"]
        }
    },
    {
        "type": "function",
        "name": "query_knowledge_base",
        "description": "Search internal knowledge base for company info, policies, documentation.",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The question to search"
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results (default: 3)",
                    "default": 3
                }
            },
            "required": ["question"]
        }
    },
    {
        "type": "function",
        "name": "leave_meeting",
        "description": "Leave the meeting. Use when user says: leave, exit, stop, go away, end meeting.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
]


# =============================================================================
# OPENAI REALTIME CLIENT
# =============================================================================

class OpenAIRealtime:
    """OpenAI Realtime API with tool calling and INTERRUPTION HANDLING."""
    
    URL = "wss://api.openai.com/v1/realtime?model=gpt-4o-mini-realtime-preview"
    
    def __init__(
        self, 
        api_key: str, 
        search_client: Optional[PerplexitySearch],
        rag_system: RAGSystem,
        voice: str = "alloy", 
        silence_ms: int = 400
    ):
        self.api_key = api_key
        self.voice = voice
        self.silence_ms = silence_ms
        self.search_client = search_client
        self.rag_system = rag_system
        
        self._ws = None
        self._connected = False
        self._task = None
        
        # Callbacks
        self.on_audio = None
        self.on_transcript = None
        self.on_leave_meeting = None
        self.on_interrupt = None  # NEW: Callback to clear audio queue
        
        # Latency tracking
        self._speech_end_time = None
        self._first_audio_time = None
        
        # Interruption state
        self._is_responding = False
        self._current_response_id = None
    
    async def connect(self):
        logger.info("🔌 Connecting to OpenAI Realtime...")
        
        self._ws = await websockets.connect(
            self.URL,
            additional_headers={
                "Authorization": f"Bearer {self.api_key}",
                "OpenAI-Beta": "realtime=v1",
            },
            max_size=None,
            ping_interval=20,
            ping_timeout=60,
        )
        self._connected = True
        
        # Configure session
        await self._send({
            "type": "session.update",
            "session": {
                "modalities": ["text", "audio"],
                "instructions": """You are a helpful AI assistant in a video meeting.

RULES:
1. Be VERY concise - max 2-3 sentences
2. Sound natural and conversational
3. Use tools when needed:
   - web_search: current events, news, weather, stocks, real-time info
   - query_knowledge_base: consumer rights information.
   - leave_meeting: when user asks you to leave/exit/stop
4. Don't say "I'm an AI" unless asked
5. Summarize tool results briefly for voice
6. If interrupted, immediately focus on the new input

EXAMPLES:
- "What's the weather?" → web_search
- "Consumer related things policy?" → query_knowledge_base
- "Please leave the meeting" → leave_meeting
""",
                "voice": self.voice,
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "input_audio_transcription": {"model": "gpt-4o-mini-transcribe"},
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.5,
                    "prefix_padding_ms": 300,
                    "silence_duration_ms": self.silence_ms,
                },
                "tools": TOOLS,
                "tool_choice": "auto"
            }
        })
        
        self._task = asyncio.create_task(self._receive_loop())
        logger.info("✅ OpenAI Realtime connected!")
    
    async def disconnect(self):
        self._connected = False
        if self._task:
            self._task.cancel()
        if self._ws:
            await self._ws.close()
    
    async def _send(self, msg: dict):
        if self._ws and self._connected:
            await self._ws.send(json.dumps(msg))
    
    async def send_audio(self, audio_24k: bytes):
        if self._connected:
            await self._send({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(audio_24k).decode(),
            })
    
    async def cancel_response(self):
        """Cancel the current response - used for interruption."""
        if self._is_responding:
            logger.info("🛑 Cancelling current response (interruption)")
            await self._send({"type": "response.cancel"})
            self._is_responding = False
            
            # Clear the audio queue
            if self.on_interrupt:
                await self.on_interrupt()
    
    async def _receive_loop(self):
        """Receive loop with auto-reconnect."""
        reconnect_attempts = 0
        max_reconnects = 5
        
        while self._connected and reconnect_attempts < max_reconnects:
            try:
                async for msg in self._ws:
                    event = json.loads(msg)
                    await self._handle_event(event)
                    reconnect_attempts = 0
                    
            except websockets.ConnectionClosed as e:
                logger.warning(f"OpenAI connection closed: {e}")
                if not self._connected:
                    break
                    
                reconnect_attempts += 1
                if reconnect_attempts < max_reconnects:
                    logger.info(f"🔄 Reconnecting... ({reconnect_attempts}/{max_reconnects})")
                    await asyncio.sleep(2)
                    try:
                        await self.connect()
                    except Exception as re:
                        logger.error(f"Reconnect failed: {re}")
                        
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"OpenAI error: {e}")
                await asyncio.sleep(1)
    
    async def _handle_event(self, event: dict):
        t = event.get("type", "")
        
        # =====================================================================
        # INTERRUPTION HANDLING - Key events
        # =====================================================================
        
        if t == "input_audio_buffer.speech_started":
            logger.info("🎤 Speech detected - checking for interruption")
            # User started speaking - cancel current response if any
            if self._is_responding:
                await self.cancel_response()
        
        elif t == "input_audio_buffer.speech_stopped":
            logger.info("🔇 Speech ended")
            self._speech_end_time = time.time()
            self._first_audio_time = None
        
        elif t == "response.created":
            # New response starting
            self._current_response_id = event.get("response", {}).get("id")
            self._is_responding = True
            logger.debug(f"📤 Response started: {self._current_response_id}")
        
        elif t == "response.done":
            # Response finished
            self._is_responding = False
            status = event.get("response", {}).get("status")
            if status == "cancelled":
                logger.info("✂️ Response was cancelled (interrupted)")
            else:
                logger.debug("📥 Response completed")
        
        # =====================================================================
        # Other events
        # =====================================================================
        
        elif t == "conversation.item.input_audio_transcription.completed":
            text = event.get("transcript", "")
            if text:
                logger.info(f"👤 User: {text}")
        
        elif t == "response.output_item.done":
            item = event.get("item", {})
            if item.get("type") == "function_call":
                call_id = item.get("call_id", "")
                func_name = item.get("name", "")
                args_str = item.get("arguments", "{}")
                
                logger.info(f"🔧 Tool call: {func_name}")
                asyncio.create_task(self._execute_tool(call_id, func_name, args_str))
        
        elif t == "response.audio.delta":
            # Only process audio if we're still responding (not interrupted)
            if not self._is_responding:
                return
                
            if self._speech_end_time and not self._first_audio_time:
                self._first_audio_time = time.time()
                latency = (self._first_audio_time - self._speech_end_time) * 1000
                logger.info(f"⚡ Latency: {latency:.0f}ms")
            
            audio_b64 = event.get("delta", "")
            if audio_b64 and self.on_audio:
                await self.on_audio(base64.b64decode(audio_b64))
        
        elif t == "response.audio_transcript.done":
            text = event.get("transcript", "")
            if text:
                logger.info(f"🤖 Bot: {text}")
        
        elif t == "error":
            err = event.get("error", {})
            logger.error(f"❌ OpenAI Error: {err.get('message')}")
    
    async def _execute_tool(self, call_id: str, func_name: str, args_str: str):
        """Execute a tool and send result back."""
        try:
            args = json.loads(args_str) if args_str else {}
            
            if func_name == "web_search":
                if self.search_client:
                    result = await self.search_client.search(args.get("query", ""))
                else:
                    result = "Web search not configured. Set OPENROUTER_API_KEY."
                
            elif func_name == "query_knowledge_base":
                result = await self.rag_system.query(
                    args.get("question", ""),
                    args.get("top_k", 3)
                )
                
            elif func_name == "leave_meeting":
                result = "Leaving the meeting now. Goodbye!"
                await self._send_tool_result(call_id, result)
                await asyncio.sleep(1.5)  # Let TTS finish
                if self.on_leave_meeting:
                    await self.on_leave_meeting()
                return
            else:
                result = f"Unknown tool: {func_name}"
            
            await self._send_tool_result(call_id, result)
            
        except Exception as e:
            logger.error(f"Tool error: {e}")
            await self._send_tool_result(call_id, f"Error: {str(e)}")
    
    async def _send_tool_result(self, call_id: str, result: str):
        await self._send({
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": json.dumps({
                    "result": result
                })
            }
        })
        await self._send({"type": "response.create"})
        logger.info("✅ Tool result sent")


# =============================================================================
# RECALL.AI CLIENT
# =============================================================================

class RecallClient:
    """Recall.ai API client."""
    
    API = "https://us-west-2.recall.ai/api/v1"
    
    def __init__(self, api_key: str):
        self.api_key = api_key
    
    async def create_bot(self, meeting_url: str, bot_name: str, ws_url: str, page_url: str) -> dict:
        payload = {
            "meeting_url": meeting_url,
            "bot_name": bot_name,
            "output_media": {
                "camera": {
                    "kind": "webpage",
                    "config": {"url": page_url}
                }
            },
            "recording_config": {
                "audio_mixed_raw": {},
                "realtime_endpoints": [{
                    "type": "websocket",
                    "url": ws_url,
                    "events": ["audio_mixed_raw.data"]
                }]
            }
        }
        
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{self.API}/bot",
                headers={
                    "Authorization": f"Token {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=30.0,
            )
            
            if resp.status_code not in (200, 201):
                raise Exception(f"Recall error: {resp.status_code} - {resp.text}")
            
            return resp.json()
    
    async def delete_bot(self, bot_id: str):
        async with httpx.AsyncClient() as client:
            await client.post(
                f"{self.API}/bot/{bot_id}/leave_call",
                headers={"Authorization": f"Token {self.api_key}"},
            )


# =============================================================================
# MEETING BOT
# =============================================================================

class MeetingBot:
    """Main meeting bot orchestrator with interruption support."""
    
    def __init__(self):
        self.recall = RecallClient(RECALL_API_KEY)
        self.search = PerplexitySearch(OPENROUTER_API_KEY) if OPENROUTER_API_KEY else None
        self.rag = RAGSystem()
        self.openai = OpenAIRealtime(
            OPENAI_API_KEY,
            self.search,
            self.rag
        )
        self.resampler = AudioResampler()
        
        self.bot_id = None
        self.audio_queue = asyncio.Queue()
        self._last_audio_time = 0
        self._running = True
    
    async def start(self):
        self.openai.on_audio = self._on_audio
        self.openai.on_leave_meeting = self._leave
        self.openai.on_interrupt = self._on_interrupt  # NEW: Handle interruption
        await self.openai.connect()
    
    async def _on_interrupt(self):
        """Clear audio queue when interrupted."""
        cleared = 0
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
                cleared += 1
            except asyncio.QueueEmpty:
                break
        if cleared > 0:
            logger.info(f"🗑️ Cleared {cleared} audio chunks from queue")
    
    async def stop(self):
        self._running = False
        await self.openai.disconnect()
        if self.bot_id:
            try:
                await self.recall.delete_bot(self.bot_id)
                logger.info("Bot left meeting")
            except:
                pass
    
    async def _leave(self):
        """Leave meeting gracefully."""
        logger.info("🚪 Leaving meeting...")
        await self.stop()
    
    async def join(self, meeting_url: str, ws_url: str, page_url: str):
        logger.info(f"📞 Joining: {meeting_url}")
        result = await self.recall.create_bot(meeting_url, "AI Assistant", ws_url, page_url)
        self.bot_id = result.get("id")
        logger.info(f"✅ Bot created: {self.bot_id}")
        return self.bot_id
    
    def rms_energy(self, audio_pcm16: bytes) -> float:
        samples = np.frombuffer(audio_pcm16, dtype=np.int16).astype(np.float32)
        return np.sqrt(np.mean(samples ** 2)), samples
    
    async def handle_audio(self, audio_data: bytes):
        """Process audio from Recall.ai."""
        if not audio_data or len(audio_data) < 100:
            return
        
        energy, samples = self.rms_energy(audio_data)
        # if energy < ENERGY_THRESHOLD:
        #     return
        
        if ENABLE_NOISE_REDUCTION:
            try:
                reduced = nr.reduce_noise(
                    y=samples,
                    sr=16000,
                    stationary=False,
                    prop_decrease=0.8
                )
                samples = reduced
            except Exception as e:
                logger.warning(f"Noise reduction failed: {e}")

        
        audio_clean = np.clip(samples, -32768, 32767).astype(np.int16).tobytes()
        
        
        now = time.time()
        if now - self._last_audio_time < 0.02:
            return
        self._last_audio_time = now
        
        try:
            audio_24k = self.resampler.to_24k(audio_clean)
            await self.openai.send_audio(audio_24k)
        except Exception as e:
            logger.error(f"Audio error: {e}")
    
    async def _on_audio(self, audio_24k: bytes):
        """Handle audio from OpenAI."""
        audio_16k = self.resampler.to_16k(audio_24k)
        await self.audio_queue.put(audio_16k)


# =============================================================================
# FASTAPI SERVER
# =============================================================================

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import uvicorn

app = FastAPI()
bot: MeetingBot = None

CONTROLLER_HTML = """
<!DOCTYPE html>
<html>
<head><title>AI Assistant</title></head>
<body style="background:#1a1a2e;color:white;display:flex;justify-content:center;align-items:center;height:100vh;font-family:Arial;">
<div style="text-align:center">
    <div style="font-size:48px;margin-bottom:20px">🤖</div>
    <div style="font-size:24px">AI Assistant</div>
    <div style="font-size:12px;margin-top:10px;color:#666">Web Search + Knowledge Base</div>
    <div id="status" style="margin-top:15px;color:#4ecca3">Connecting...</div>
</div>
<script>
const WS = "ws://" + location.host + "/ws/output";
let ctx, playing = false, queue = [];

async function init() {
    ctx = new AudioContext({sampleRate: 16000});
    const ws = new WebSocket(WS);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => document.getElementById('status').textContent = '🟢 Active';
    ws.onmessage = e => { queue.push(e.data); if (!playing) play(); };
    ws.onclose = () => document.getElementById('status').textContent = '🔴 Disconnected';
}

async function play() {
    if (!queue.length) { playing = false; return; }
    playing = true;
    const data = queue.shift();
    const int16 = new Int16Array(data);
    const float32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) float32[i] = int16[i] / 32768;
    const buf = ctx.createBuffer(1, float32.length, 16000);
    buf.getChannelData(0).set(float32);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    src.onended = play;
    src.start();
}

init();
</script>
</body>
</html>
"""

@app.get("/")
async def root():
    return {"status": "running", "bot_id": bot.bot_id if bot else None}

@app.get("/controller", response_class=HTMLResponse)
async def controller():
    return CONTROLLER_HTML

@app.websocket("/ws/recall")
async def recall_ws(websocket: WebSocket):
    await websocket.accept()
    logger.info("🔗 Recall.ai connected")
    
    try:
        while bot and bot._running:
            msg = await websocket.receive_text()
            try:
                event = json.loads(msg)
                if event.get("event") == "audio_mixed_raw.data":
                    audio_b64 = event.get("data", {}).get("data", {}).get("buffer", "")
                    if audio_b64:
                        await bot.handle_audio(base64.b64decode(audio_b64))
            except:
                pass
    except WebSocketDisconnect:
        logger.info("Recall.ai disconnected")
    except Exception as e:
        logger.error(f"WS error: {e}")

@app.websocket("/ws/output")
async def output_ws(websocket: WebSocket):
    await websocket.accept()
    logger.info("🔊 Output connected")
    
    try:
        while bot and bot._running:
            audio = await bot.audio_queue.get()
            await websocket.send_bytes(audio)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"Output error: {e}")


# =============================================================================
# MAIN
# =============================================================================

async def run(meeting_url: str):
    global bot
    
    # Check env
    missing = []
    if not OPENAI_API_KEY: missing.append("OPENAI_API_KEY")
    if not RECALL_API_KEY: missing.append("RECALL_API_KEY")
    if not PUBLIC_URL: missing.append("PUBLIC_URL")
    
    if missing:
        print(f"❌ Missing: {', '.join(missing)}")
        return
    
    print("\n" + "=" * 60)
    print("🎤 MEETING BOT (with Interruption Handling)")
    print("=" * 60)
    print(f"Meeting: {meeting_url}")
    print(f"Public URL: {PUBLIC_URL}")
    print(f"Web Search: {'✅' if OPENROUTER_API_KEY else '❌'}")
    print(f"RAG: {'✅' if RAG_URL else '❌'}")
    print("=" * 60 + "\n")
    
    bot = MeetingBot()
    await bot.start()
    
    ws_url = PUBLIC_URL.replace("https://", "wss://").replace("http://", "ws://") + "/ws/recall"
    page_url = PUBLIC_URL + "/controller"
    
    try:
        await bot.join(meeting_url, ws_url, page_url)
        
        print("\n✅ Bot joining meeting!")
        print("🔍 Commands: 'search for X', 'what's our policy on X', 'leave meeting'")
        print("🎯 Interruption: Start speaking to interrupt the bot!")
        print("🛑 Ctrl+C to stop\n")
        
        while bot._running:
            await asyncio.sleep(1)
    
    except KeyboardInterrupt:
        print("\n🛑 Stopping...")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        await bot.stop()
        print("✅ Done")


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_meeting_fixed.py <meeting_url>")
        print("\nExample:")
        print('  python test_meeting_fixed.py "https://meet.google.com/xxx-xxxx-xxx"')
        sys.exit(1)
    
    meeting_url = sys.argv[1]
    
    # Start server
    import threading
    def run_server():
        uvicorn.run(app, host="0.0.0.0", port=8765, log_level="warning")
    
    threading.Thread(target=run_server, daemon=True).start()
    time.sleep(1)
    print(f"🌐 Server: http://localhost:8765")
    
    asyncio.run(run(meeting_url))


if __name__ == "__main__":
    main()