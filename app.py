"""FastAPI server: /chat, /logs, /health and a lightweight web UI."""
from __future__ import annotations

import logging
import re
import sqlite3
import threading
import uuid
import webbrowser
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

import config
import database
import seed_faqs
from nlp_engine import ChatEngine, ContextStore

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("support_bot")

_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class _State:
    """Holds objects created at startup."""

    engine: Optional[ChatEngine] = None
    contexts: ContextStore = ContextStore()


state = _State()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialise the database, seed FAQs and build the NLP engine."""
    seed_faqs.ensure_seeded()
    state.engine = ChatEngine(database.load_faqs())
    logger.info("Chatbot ready with %d intents.", len(state.engine.faqs))
    yield


app = FastAPI(title="Offline Support Chatbot", version="1.0.0", lifespan=lifespan)


class ChatRequest(BaseModel):
    """Incoming chat message."""

    message: str = Field(..., min_length=1, max_length=config.MAX_MESSAGE_LENGTH)
    session_id: Optional[str] = None

    @field_validator("message")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("message must not be blank")
        return v

    @field_validator("session_id")
    @classmethod
    def _valid_session(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not _SESSION_RE.match(v):
            raise ValueError("session_id must be 1-64 chars of letters, digits, _ or -")
        return v


class ChatResponse(BaseModel):
    """Chatbot reply."""

    session_id: str
    response: str
    matched_intent: str
    confidence: float
    topic: Optional[str] = None
    is_followup: bool
    suggestions: List[str]
    log_id: Optional[int] = None


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """Answer a message, keeping per-session context and logging the turn."""
    engine = state.engine
    if engine is None:
        raise HTTPException(status_code=503, detail="Chat engine is not ready.")

    session_id = req.session_id or uuid.uuid4().hex
    ctx, created = state.contexts.get(session_id)
    if created and req.session_id:  # restore context after a restart
        try:
            engine.hydrate(ctx, database.get_recent_turns(session_id, config.CONTEXT_TURNS))
        except sqlite3.Error:
            logger.exception("Could not restore session context.")

    try:
        reply = engine.respond(req.message, ctx)
    except Exception:
        logger.exception("Engine failure.")
        raise HTTPException(status_code=500, detail="Failed to process your message.")

    log_id: Optional[int] = None
    try:
        log_id = database.log_interaction(session_id, req.message, reply.response,
                                          reply.intent, reply.confidence)
    except sqlite3.Error:
        logger.exception("Failed to log interaction.")  # chat still works

    return ChatResponse(session_id=session_id, response=reply.response,
                        matched_intent=reply.intent, confidence=reply.confidence,
                        topic=reply.topic, is_followup=reply.is_followup,
                        suggestions=reply.suggestions, log_id=log_id)


@app.get("/logs")
def logs(
    session_id: Optional[str] = Query(None, max_length=64),
    limit: int = Query(50, ge=1, le=config.MAX_LOG_PAGE_SIZE),
    offset: int = Query(0, ge=0),
) -> Dict[str, Any]:
    """Return logged interactions (newest first), optionally for one session."""
    try:
        total, items = database.get_logs(session_id, limit, offset)
    except sqlite3.Error:
        logger.exception("Failed to read logs.")
        raise HTTPException(status_code=500, detail="Could not read logs.")
    return {"total": total, "limit": limit, "offset": offset, "items": items}


@app.get("/health")
def health() -> Dict[str, Any]:
    """Liveness check."""
    return {"status": "ok", "engine_ready": state.engine is not None}


INDEX_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Support Chatbot</title>
<style>
 :root{
  --bg:#070b1a; --bg2:#0b1226; --surface:#111a33; --surface2:#16213f;
  --border:rgba(130,150,255,.16); --text:#e8ecff; --muted:#8e9ac4;
  --blue:#3b82f6; --violet:#8b5cf6; --grad:linear-gradient(135deg,#3b82f6 0%,#7c5cf6 55%,#a855f7 100%);
  --glow:0 0 0 1px rgba(124,92,246,.35),0 8px 30px rgba(59,130,246,.18);
 }
 *{box-sizing:border-box}
 html,body{height:100%}
 body{margin:0;display:flex;justify-content:center;align-items:center;overflow-x:hidden;
  font-family:"Inter","Segoe UI",system-ui,-apple-system,Roboto,sans-serif;color:var(--text);
  background:
   radial-gradient(900px 500px at 12% -10%,rgba(59,130,246,.22),transparent 60%),
   radial-gradient(800px 500px at 100% 110%,rgba(139,92,246,.22),transparent 60%),
   linear-gradient(160deg,var(--bg) 0%,var(--bg2) 100%);}
 .wrap{width:100%;max-width:760px;height:100vh;height:100dvh;max-height:900px;display:flex;flex-direction:column;
  background:linear-gradient(180deg,rgba(20,30,62,.72),rgba(10,16,36,.78));
  backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);
  border:1px solid var(--border);border-radius:22px;overflow:hidden;
  box-shadow:0 30px 80px rgba(0,0,0,.55),0 0 60px rgba(99,102,241,.12);}
 @media (max-width:800px){.wrap{max-height:none;border-radius:0;border-left:0;border-right:0}}
 header{padding:16px 20px;display:flex;justify-content:space-between;align-items:center;gap:12px;
  background:rgba(255,255,255,.03);border-bottom:1px solid var(--border);position:relative}
 header::after{content:"";position:absolute;left:0;right:0;bottom:-1px;height:1px;
  background:linear-gradient(90deg,transparent,rgba(124,92,246,.7),rgba(59,130,246,.7),transparent)}
 header strong{font-size:18px;font-weight:650;letter-spacing:.2px;
  background:var(--grad);-webkit-background-clip:text;background-clip:text;color:transparent;
  -webkit-text-fill-color:transparent;white-space:nowrap}
 header span{display:flex;align-items:center;gap:8px;flex-wrap:wrap;justify-content:flex-end}
 header a,header button{color:var(--text);font:inherit;font-size:13px;margin:0;background:rgba(255,255,255,.05);
  border:1px solid var(--border);border-radius:999px;padding:6px 14px;cursor:pointer;text-decoration:none;
  transition:background .2s,border-color .2s,box-shadow .2s,transform .2s}
 header a:hover,header button:hover{background:rgba(124,92,246,.18);border-color:rgba(139,92,246,.6);
  box-shadow:0 0 18px rgba(124,92,246,.35);transform:translateY(-1px)}
 header a:focus-visible,header button:focus-visible{outline:2px solid var(--violet);outline-offset:2px}
 #box{flex:1;min-height:0;overflow-y:auto;overflow-x:hidden;padding:24px 22px;display:flex;flex-direction:column;gap:14px;
  scrollbar-width:thin;scrollbar-color:rgba(139,92,246,.45) transparent}
 #box::-webkit-scrollbar{width:8px}
 #box::-webkit-scrollbar-thumb{background:rgba(139,92,246,.4);border-radius:8px}
 .msg{max-width:80%;padding:12px 16px;border-radius:18px;white-space:pre-wrap;line-height:1.55;font-size:15px;
  overflow-wrap:anywhere;animation:rise .25s ease-out both}
 .user{align-self:flex-end;background:var(--grad);color:#fff;border-bottom-right-radius:6px;
  box-shadow:0 8px 24px rgba(99,102,241,.35)}
 .bot{align-self:flex-start;background:linear-gradient(180deg,var(--surface2),var(--surface));color:var(--text);
  border:1px solid var(--border);border-bottom-left-radius:6px;box-shadow:0 6px 20px rgba(0,0,0,.35)}
 .msg small{display:block;margin-top:6px;opacity:.65;font-size:11px;color:var(--muted);letter-spacing:.2px}
 .user small{color:rgba(255,255,255,.8)}
 #chips{padding:0 22px 10px;display:flex;flex-wrap:wrap;gap:8px}
 #chips:empty{padding:0}
 .chip{border:1px solid rgba(139,92,246,.5);color:#cdd6ff;background:rgba(99,102,241,.08);border-radius:999px;
  padding:7px 14px;font:inherit;font-size:12.5px;cursor:pointer;max-width:100%;
  transition:background .2s,box-shadow .2s,transform .2s,color .2s}
 .chip:hover{background:rgba(124,92,246,.25);color:#fff;box-shadow:0 0 16px rgba(124,92,246,.45);transform:translateY(-1px)}
 .chip:focus-visible{outline:2px solid var(--violet);outline-offset:2px}
 form{display:flex;gap:10px;padding:14px 16px 18px;border-top:1px solid var(--border);background:rgba(255,255,255,.025)}
 input{flex:1;min-width:0;padding:13px 18px;border:1px solid var(--border);border-radius:999px;font:inherit;font-size:15px;
  color:var(--text);background:rgba(8,13,30,.75);outline:none;transition:border-color .2s,box-shadow .2s}
 input::placeholder{color:var(--muted)}
 input:focus{border-color:rgba(139,92,246,.8);box-shadow:0 0 0 3px rgba(124,92,246,.22),0 0 24px rgba(59,130,246,.2)}
 form button{padding:0 26px;border:0;border-radius:999px;background:var(--grad);color:#fff;font:inherit;font-size:15px;
  font-weight:600;cursor:pointer;box-shadow:0 8px 22px rgba(99,102,241,.4);transition:transform .2s,box-shadow .2s,filter .2s}
 form button:hover{transform:translateY(-1px);filter:brightness(1.1);box-shadow:0 10px 28px rgba(124,92,246,.55)}
 form button:active{transform:translateY(0)}
 form button:focus-visible{outline:2px solid #fff;outline-offset:2px}
 @keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
 @media (max-width:480px){
  header{padding:12px 14px}header strong{font-size:16px}
  #box{padding:16px 12px}#chips{padding:0 12px 8px}.msg{max-width:90%}form{padding:10px 10px 14px}
 }
 @media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body><div class="wrap">
<header><strong>Support Chatbot</strong>
 <span><a href="/logs" target="_blank">Logs</a><a href="/docs" target="_blank">API</a>
 <button id="reset" type="button">New chat</button></span></header>
<div id="box"></div><div id="chips"></div>
<form id="form"><input id="input" maxlength="500" autocomplete="off"
 placeholder="Ask about orders, shipping, refunds..." autofocus>
 <button type="submit">Send</button></form></div>
<script>
const box=document.getElementById('box'),chips=document.getElementById('chips'),
      input=document.getElementById('input');
let sid=null; try{sid=localStorage.getItem('sid')}catch(e){}
function add(text,cls,meta){
  const d=document.createElement('div'); d.className='msg '+cls; d.textContent=text;
  if(meta){const m=document.createElement('small'); m.textContent=meta; d.appendChild(m);}
  box.appendChild(d); box.scrollTop=box.scrollHeight;
}
function showChips(list){
  chips.textContent='';
  (list||[]).forEach(s=>{const b=document.createElement('button'); b.type='button';
    b.className='chip'; b.textContent=s; b.onclick=()=>send(s); chips.appendChild(b);});
}
async function send(text){
  text=text.trim(); if(!text) return;
  add(text,'user'); input.value=''; showChips([]);
  try{
    const res=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({message:text,session_id:sid})});
    const data=await res.json();
    if(!res.ok){add('Error: '+(typeof data.detail==='string'?data.detail:'invalid request'),'bot');return;}
    sid=data.session_id; try{localStorage.setItem('sid',sid)}catch(e){}
    add(data.response,'bot',data.matched_intent+' \\u00b7 '+Math.round(data.confidence*100)+'%'
        +(data.is_followup?' \\u00b7 follow-up':''));
    showChips(data.suggestions);
  }catch(e){add('Network error. Is the server running?','bot');}
}
document.getElementById('form').onsubmit=e=>{e.preventDefault();send(input.value);};
document.getElementById('reset').onclick=()=>{sid=null;try{localStorage.removeItem('sid')}catch(e){}
  box.textContent='';showChips([]);add('New conversation started. How can I help?','bot');};
add('Hi! Ask me about orders, shipping, refunds, payments or your account.','bot');
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Serve the chat web UI."""
    return INDEX_HTML


if __name__ == "__main__":
    url = f"http://{config.HOST}:{config.PORT}"
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()  # open browser automatically
    uvicorn.run("app:app", host=config.HOST, port=config.PORT, reload=False)
