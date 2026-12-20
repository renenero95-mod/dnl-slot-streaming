#!/usr/bin/env python3
"""DNL Studio v6.2 - Mini workspace stile AI Studio su Termux con Qwen4 KV Cache, Compattazione, Video (Wan 2.2) e Studio Codice.

Novità principali v6.2:
- Supporto Qwen4-35B-A3B INT4 (~/dnl/Qwen4-35B-A3B-int4) con selezione automatica priorità INT4 -> INT8 -> BF16.
- Intestazione e composer compatti su mobile (niente righe spezzate o barra ridotta) + lettura chiara RAM app (VmRSS) e RAM libera (MemAvailable).
- Cache KV/stato del prompt di sistema abilitata anche su Qwen4 (scatta_foto/ripristina_foto ~65 MB) + compattazione automatica.
- Modalità "Video (Wan 2.2)" pronta nell'interfaccia e bottoni separati "Elimina file" / "Elimina cartella".

Uso:
  cd ~/storage/downloads && python dnl_studio.py
  python dnl_studio.py --modello qwen4_int4
  python dnl_studio.py --porta 8080 --lan
"""
import ast
import base64
import gc
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in reversed((os.path.expanduser("~/dnl"), _SCRIPT_DIR, os.path.expanduser("~/storage/downloads"))):
    if _p and os.path.isdir(_p):
        if _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)

try:
    import diffusione as df
except ImportError:
    df = None

try:
    import motore_int8 as m8
except ImportError:
    m8 = None

try:
    import motore_parole as mp
except ImportError:
    mp = None

try:
    from tokenizzatore import Tokenizer
except ImportError:
    Tokenizer = None

RADICE_PROGETTI = os.path.expanduser("~/dnl/progetti")
CARTELLA_QWEN = os.path.expanduser("~/dnl/Qwen4-35B-A3B")
CARTELLA_QWEN_INT8 = os.path.expanduser("~/dnl/Qwen4-35B-A3B-int8")
CARTELLA_QWEN_INT4 = os.path.expanduser("~/dnl/Qwen4-35B-A3B-int4")
CARTELLA_WAN = os.path.expanduser("~/dnl/Wan2.2-TI2V-5B")
CARTELLA_INT8_DEF = os.path.expanduser("~/dnl/HybridDiffusion-4B-int8")
CARTELLA_INT4_DEF = os.path.expanduser("~/dnl/HybridDiffusion-4B-int4")
CARTELLA_BF16_DEF = os.path.expanduser("~/dnl/HybridDiffusion-4B/modello")
NOME_PROGETTO_RE = re.compile(r"^[a-zA-Z0-9_-]{1,40}$")
MAX_FILE_PER_PROGETTO = 64
MAX_BYTE_FILE = 512 * 1024
TIMEOUT_ESECUZIONE_S = 5.0
MAX_TURNI_CRONOLOGIA = 6
MAX_COMPACT_CHARS = 700

SYSTEM_PROMPT = (
    "Sei DNL Studio, assistente programmatore locale dentro una cartella progetto.\n"
    "Regole:\n"
    "1) Domande o spiegazioni: rispondi in italiano chiaro SENZA modificare file.\n"
    "2) Se ti serve un file o una funzione non mostrati sotto, usa i numeri [inizio-fine] nella mappa e scrivi SOLO <leggi path=\"nome_file.est\" simbolo=\"nome\" /> oppure <leggi path=\"nome_file.est\" da=\"inizio\" a=\"fine\" /> o <cerca testo=\"parola\" /> e FERMATI subito per riceverli.\n"
    "3) Creare o riscrivere file in QUALSIASI linguaggio (HTML, CSS, JS, TS, Python, C, C++, Rust, Go, ecc.):\n"
    "<file path=\"nome_file.est\">\ncontenuto completo\n</file>\n"
    "4) Cambiare poche righe di un file già mostrato (max 3 blocchi):\n"
    "<sostituisci path=\"nome_file.est\">\n<cerca>righe esatte copiate dal file mostrato</cerca>\n<con>righe nuove</con>\n</sostituisci>\n"
    "5) NON inventare righe in <cerca>: se devi cambiare molte parti usa <file path=\"...\">completo</file>.\n"
    "6) Eliminare un file: <elimina path=\"nome_file.est\" />. Breve nota fuori dai tag."
)

ESTENSIONI_FALLBACK = {
    "html": "index.html",
    "htm": "index.html",
    "python": "app.py",
    "py": "app.py",
    "css": "style.css",
    "javascript": "app.js",
    "js": "app.js",
    "typescript": "app.ts",
    "ts": "app.ts",
    "tsx": "App.tsx",
    "jsx": "App.jsx",
    "json": "dati.json",
    "c": "main.c",
    "cpp": "main.cpp",
    "c++": "main.cpp",
    "rust": "main.rs",
    "rs": "main.rs",
    "go": "main.go",
    "java": "Main.java",
    "kotlin": "Main.kt",
    "kt": "Main.kt",
    "sql": "query.sql",
    "bash": "script.sh",
    "sh": "script.sh",
    "markdown": "README.md",
    "md": "README.md",
}

PAGINA_HTML = r"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DNL Studio Locale</title>
<style>
  :root {
    --bg: #f8fafc;
    --card: #ffffff;
    --line: #e2e8f0;
    --ink: #0f172a;
    --muted: #64748b;
    --accent: #1d4ed8;
    --accent-soft: #eff6ff;
    --warn: #b45309;
    --warn-soft: #fffbeb;
    --danger: #b91c1c;
    --danger-soft: #fef2f2;
    --ok: #047857;
    --ok-soft: #ecfdf5;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    height: 100dvh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    background: var(--card);
    border-bottom: 1px solid var(--line);
    padding: 8px 12px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-shrink: 0;
  }
  .brand { display: flex; align-items: center; gap: 8px; min-width: 0; flex-wrap: nowrap; }
  .brand strong { font-size: 16px; letter-spacing: -0.01em; white-space: nowrap; flex-shrink: 0; }
  .tag {
    font-size: 11px;
    font-family: var(--mono);
    background: var(--accent-soft);
    color: var(--accent);
    padding: 3px 7px;
    border-radius: 6px;
    font-weight: 600;
    white-space: nowrap;
    flex-shrink: 0;
  }
  .status-pill {
    font-size: 12px;
    padding: 3px 9px;
    border-radius: 999px;
    background: #f1f5f9;
    color: var(--muted);
    font-weight: 500;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .status-pill.busy { background: #fef3c7; color: #92400e; }
  .status-pill.ok { background: var(--ok-soft); color: var(--ok); }
  .status-pill.warn { background: var(--warn-soft); color: var(--warn); }
  .proj-bar { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; min-width: 0; }
  .proj-actions { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; min-width: 0; }
  select, input[type="text"], textarea {
    font: inherit;
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 6px 9px;
    background: #fff;
    color: var(--ink);
    font-size: 13px;
  }
  button {
    font: inherit;
    border: 1px solid var(--line);
    background: #fff;
    color: var(--ink);
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
  }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.primary:disabled { opacity: 0.5; cursor: not-allowed; }
  button.warn { background: var(--warn-soft); border-color: #fde68a; color: var(--warn); }
  button.danger { background: var(--danger-soft); border-color: #fecaca; color: var(--danger); }
  button.small { padding: 5px 9px; font-size: 12px; }

  .mobile-tabs {
    display: flex;
    gap: 6px;
    padding: 6px 10px;
    background: var(--card);
    border-bottom: 1px solid var(--line);
    flex-shrink: 0;
  }
  .mobile-tabs button { flex: 1; padding: 6px 8px; font-size: 12px; }
  .mobile-tabs button.active { background: var(--accent-soft); border-color: #bfdbfe; color: var(--accent); }

  main {
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    padding: 12px;
  }
  .pane {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 12px;
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }
  .pane-head {
    padding: 8px 12px;
    border-bottom: 1px solid var(--line);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
    flex-shrink: 0;
  }
  .pane-head h2 { margin: 0; font-size: 13px; }
  .starters {
    padding: 6px 10px;
    border-bottom: 1px solid var(--line);
    display: flex;
    gap: 6px;
    overflow-x: auto;
    background: #fcfdff;
    flex-shrink: 0;
    scrollbar-width: none;
  }
  .starters button { white-space: nowrap; font-size: 12px; padding: 4px 9px; flex-shrink: 0; }

  .chat-feed {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .msg {
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 13px;
    line-height: 1.5;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .msg.user { background: var(--accent-soft); border-color: #bfdbfe; }
  .msg.ai { background: #fff; font-size: 13px; }
  .msg.ai.streaming { font-family: var(--mono); font-size: 12px; }
  .msg.sys { background: var(--ok-soft); border-color: #a7f3d0; color: #065f46; font-size: 12px; }
  .msg.warn { background: var(--warn-soft); border-color: #fde68a; color: #92400e; font-size: 12px; }
  .msg.err { background: var(--danger-soft); border-color: #fecaca; color: var(--danger); font-size: 12px; }

  details.think-box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 6px 10px;
    margin-bottom: 8px;
    font-size: 12px;
    color: #334155;
  }
  details.think-box summary {
    cursor: pointer;
    font-weight: 600;
    color: #475569;
  }
  .think-body {
    margin-top: 6px;
    white-space: pre-wrap;
    font-family: var(--mono);
    font-size: 11px;
    line-height: 1.45;
  }

  .media-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 6px 8px;
    border: 1px dashed #93c5fd;
    background: #f8fbff;
    border-radius: 8px;
    flex-wrap: wrap;
  }
  .media-thumbs { display: flex; gap: 4px; align-items: center; flex-wrap: wrap; }
  .media-thumbs img {
    height: 44px;
    width: auto;
    border-radius: 4px;
    border: 1px solid var(--line);
    object-fit: cover;
  }

  .composer {
    border-top: 1px solid var(--line);
    padding: 8px 10px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    background: #fcfdff;
    flex-shrink: 0;
  }
  .composer textarea { width: 100%; min-height: 52px; max-height: 150px; resize: vertical; font-size: 13px; padding: 6px 8px; }
  .composer-row { display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap; }
  .composer-opts { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .composer-opts label { font-size: 11px; color: var(--muted); display: inline-flex; align-items: center; gap: 3px; }
  .composer-opts select { padding: 3px 6px; font-size: 12px; }
  .composer-actions { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }

  .right-body { flex: 1; min-height: 0; display: flex; flex-direction: column; }
  .preview-wrap { flex: 1; min-height: 0; display: flex; flex-direction: column; }
  .preview-wrap iframe {
    flex: 1;
    width: 100%;
    border: 0;
    background: #fff;
  }
  .files-wrap { flex: 1; min-height: 0; display: flex; flex-direction: column; padding: 10px; gap: 8px; overflow: hidden; }
  .file-list { display: flex; gap: 6px; flex-wrap: wrap; }
  .file-chip.active { background: var(--accent-soft); border-color: #93c5fd; color: var(--accent); }
  .code-editor {
    flex: 1;
    min-height: 180px;
    width: 100%;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.45;
    resize: none;
  }
  .console-out {
    max-height: 150px;
    overflow-y: auto;
    background: #0f172a;
    color: #e2e8f0;
    border-radius: 8px;
    padding: 8px 10px;
    font-family: var(--mono);
    font-size: 12px;
    white-space: pre-wrap;
  }
  .hidden { display: none !important; }
  .confirm-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(15, 23, 42, 0.45);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 16px;
    z-index: 999;
  }
  .confirm-card {
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 12px;
    max-width: 420px;
    width: 100%;
    padding: 14px 16px;
    box-shadow: 0 12px 32px rgba(15, 23, 42, 0.2);
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .confirm-card h3 { margin: 0; font-size: 15px; }
  .confirm-card p { margin: 0; font-size: 13px; color: var(--muted); line-height: 1.4; }
  .confirm-card input[type="text"] {
    width: 100%;
    font-family: var(--mono);
    font-size: 12px;
    padding: 7px 9px;
    border: 1px solid var(--line);
    border-radius: 8px;
  }
  .video-bar {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    align-items: center;
    padding: 8px 10px;
    border: 1px solid #bfdbfe;
    background: #eff6ff;
    border-radius: 8px;
    font-size: 12px;
  }

  @media (max-width: 900px) {
    header { padding: 6px 10px; gap: 5px; }
    .brand { width: 100%; gap: 6px; }
    .brand strong { font-size: 14px; }
    .tag { font-size: 10px; padding: 2px 6px; }
    .status-pill { flex: 1; font-size: 11px; padding: 2px 8px; }
    .proj-bar { width: 100%; flex-direction: column; align-items: stretch; gap: 5px; }
    #modelSelect { width: 100%; padding: 5px 8px; font-size: 12px; text-overflow: ellipsis; }
    .proj-actions { flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; gap: 5px; }
    .proj-actions > * { flex-shrink: 0; white-space: nowrap; }
    .proj-actions select, .proj-actions button { padding: 4px 8px; font-size: 11px; }
    main { grid-template-columns: 1fr; padding: 6px; gap: 6px; }
    .pane.mobile-hide { display: none; }
    .pane-head { padding: 6px 10px; }
    .pane-head h2 { font-size: 12px; }
    .composer { padding: 6px 8px; gap: 5px; }
    .composer textarea { min-height: 44px; font-size: 12px; padding: 5px 8px; }
    .composer-row { gap: 4px; }
    .composer-opts { width: 100%; gap: 4px; }
    .composer-opts select { padding: 3px 5px; font-size: 11px; }
    .composer-actions { width: 100%; justify-content: flex-end; gap: 4px; }
    .composer-actions select, .composer-actions button { padding: 4px 8px; font-size: 11px; }
    #mediaQualitySelect { margin-right: auto; max-width: 140px; }
  }
  @media (min-width: 901px) {
    .mobile-tabs { display: none; }
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <strong>DNL Studio</strong>
    <span id="modelTag" class="tag">QWEN4</span>
    <span id="statusPill" class="status-pill">Pronto</span>
  </div>
  <div class="proj-bar">
    <select id="modelSelect" title="Modello IA locale"></select>
    <div class="proj-actions">
      <select id="projSelect" title="Cartella progetto attiva"></select>
      <button id="btnNewProj" class="small">+ Progetto</button>
      <button id="btnDelFolder" class="small danger" title="Elimina la cartella progetto attiva o una sottocartella">Elimina cartella</button>
      <button id="btnDiag" class="small" title="Verifica Vision Encoder, MTP, RAM e Spazio Disco">Diagnostica</button>
      <button id="btnDiskInfo" class="small" title="Vedi spazio disco e modelli su ~/dnl">Spazio</button>
    </div>
  </div>
</header>

<div class="mobile-tabs">
  <button id="tabChat" class="active">Chat IA</button>
  <button id="tabPreview">Anteprima</button>
  <button id="tabFiles">File (<span id="fileCountMob">0</span>)</button>
</div>

<main>
  <section id="leftPane" class="pane">
    <div class="pane-head">
      <h2>Cartella: <span id="projPathLabel" style="font-family:var(--mono);font-weight:500;">-</span></h2>
      <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
        <span id="ramTokenInfo" style="font-size:11px;color:var(--muted);font-family:var(--mono);">KV: 0 tok</span>
        <button id="btnClear" class="small" title="Azzera la cronologia e libera i token dalla RAM tenendo i file su disco">Azzera RAM</button>
      </div>
    </div>
    <div class="starters">
      <button data-mode="chat" data-prompt="Qual è la capitale d'Italia?">Chat veloce</button>
      <button data-mode="chat" data-think="on" data-prompt="Risolvi passo dopo passo: se ho 3 mele, ne compro altre 4 e ne regalo 2, quante me ne restano?">Test Pensiero ON</button>
      <button data-mode="chat" data-prompt="Descrivi in dettaglio ciò che vedi in questa immagine.">Analizza Foto/Video</button>
      <button data-mode="studio" data-prompt="Crea index.html con il gioco Tris (X contro O), controllo vittoria e Nuova partita.">Crea Gioco Tris</button>
      <button data-mode="studio" data-prompt="Spiegami in parole semplici cosa fa il progetto attuale senza modificare file.">Solo spiega codice</button>
    </div>
    <div id="chatFeed" class="chat-feed"></div>
    <div class="composer">
      <div id="mediaPreviewBar" class="media-bar hidden">
        <div id="mediaThumbs" class="media-thumbs"></div>
        <span id="mediaMeta" style="font-size:12px;color:var(--ink);font-family:var(--mono);flex:1;"></span>
        <button id="btnClearMedia" class="small danger">Rimuovi media</button>
      </div>

      <div id="videoOptsWrap" class="video-bar hidden">
        <strong style="color:#1e40af;">Video (Wan 2.2 TI2V-5B)</strong>
        <label>Ris:
          <select id="vidResSelect" style="padding:3px 6px;font-size:12px;">
            <option value="320x192" selected>320×192 (test veloce)</option>
            <option value="480x288">480×288</option>
            <option value="1280x720">720p (1280×720)</option>
          </select>
        </label>
        <label>Frame:
          <select id="vidFramesSelect" style="padding:3px 6px;font-size:12px;">
            <option value="9" selected>9</option>
            <option value="17">17</option>
            <option value="25">25</option>
          </select>
        </label>
        <label>Step:
          <select id="vidStepsSelect" style="padding:3px 6px;font-size:12px;">
            <option value="10" selected>10</option>
            <option value="20">20</option>
            <option value="30">30</option>
          </select>
        </label>
        <span id="vidStatusBadge" style="font-family:var(--mono);font-size:11px;color:#334155;">Controllo...</span>
        <button id="btnCheckWan" class="small">Verifica Wan 2.2</button>
      </div>

      <textarea id="promptInput" placeholder="Scrivi una domanda, attiva Pensiero ON/OFF, scegli Video (Wan 2.2) o allega una Foto/Video..."></textarea>

      <div class="composer-row">
        <div class="composer-opts">
          <label>
            Modo:
            <select id="chatModeSelect" title="Chat/Vision usa un prompt snello; Studio codice usa file + cache KV + <leggi>; Video prepara la generazione con Wan2.2-TI2V-5B">
              <option value="chat" selected>Chat / Vision</option>
              <option value="studio">Studio codice</option>
              <option value="video">Video (Wan 2.2)</option>
            </select>
          </label>
          <label>
            Pensiero:
            <select id="thinkSelect" title="Attiva o disattiva il ragionamento esplicito <think>">
              <option value="off" selected>OFF</option>
              <option value="on">ON</option>
            </select>
          </label>
          <label>
            PLE:
            <select id="pleSelect" title="Memoria N-gram da 41 GB di Qwen4">
              <option value="on" selected>ON</option>
              <option value="off">OFF</option>
            </select>
          </label>
          <label>
            Max:
            <select id="maxTokensSelect">
              <option value="64">64</option>
              <option value="256" selected>256</option>
              <option value="600">600</option>
              <option value="1200">1200</option>
              <option value="2400">2400</option>
            </select>
          </label>
          <label id="taskModeWrap" class="hidden">
            Task:
            <select id="taskModeSelect">
              <option value="auto" selected>Auto</option>
              <option value="singolo">Singolo</option>
              <option value="multi">Multi</option>
            </select>
          </label>
        </div>
        <div class="composer-actions">
          <input id="mediaInput" type="file" accept="image/*,video/*" class="hidden">
          <select id="mediaQualitySelect" style="padding:4px 7px;font-size:12px;" title="Risoluzione di analisi per Foto/Video">
            <option value="320" selected>Media 320px</option>
            <option value="384">Media 384px</option>
            <option value="448">Media 448px</option>
          </select>
          <button id="btnPickMedia" class="small" title="Allega Foto o Video reale dal telefono">Foto/Video</button>
          <button id="btnContinue" class="warn small hidden">Continua</button>
          <button id="btnFixErr" class="small hidden">Correggi</button>
          <button id="btnStop" class="danger small" disabled>Ferma</button>
          <button id="btnSend" class="primary">Invia</button>
        </div>
      </div>
      <div id="speedInfo" style="font-size:11px;color:var(--muted);font-family:var(--mono);"></div>
    </div>
  </section>

  <section id="rightPane" class="pane mobile-hide">
    <div class="pane-head">
      <div style="display:flex;gap:6px;">
        <button id="modePreview" class="small primary">Anteprima live</button>
        <button id="modeFiles" class="small">File e Codice (<span id="fileCountDesk">0</span>)</button>
      </div>
      <div style="display:flex;gap:6px;">
        <button id="btnReloadPrev" class="small">Ricarica</button>
        <button id="btnVerifyFile" class="small hidden">Verifica</button>
        <button id="btnRunFile" class="small hidden">Esegui (max 5s)</button>
      </div>
    </div>
    <div class="right-body">
      <div id="previewWrap" class="preview-wrap">
        <div id="noHtmlMsg" style="padding:20px;font-size:13px;color:var(--muted);">
          Nessun file <code>index.html</code> in questo progetto. Usa <strong>Chat / Vision</strong> per testare Qwen4 (chat, Pensiero ON/OFF, Foto, Video) oppure scegli <strong>Studio codice</strong> per creare pagine HTML o programmi Python/C++.
        </div>
        <iframe id="previewFrame" class="hidden" sandbox="allow-scripts allow-forms allow-modals"></iframe>
      </div>
      <div id="filesWrap" class="files-wrap hidden">
        <div id="fileList" class="file-list"></div>
        <textarea id="codeEditor" class="code-editor" placeholder="Seleziona o crea un file..."></textarea>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span id="activeFileMeta" style="font-size:12px;color:var(--muted);font-family:var(--mono);">Nessun file selezionato</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button id="btnNewFile" class="small">+ File</button>
            <button id="btnDelFile" class="small danger" disabled title="Elimina solo il file selezionato">Elimina file</button>
            <button id="btnSaveFile" class="small primary">Salva file</button>
          </div>
        </div>
        <div id="consoleOut" class="console-out hidden"></div>
      </div>
    </div>
  </section>
</main>

<div id="confirmModal" class="confirm-backdrop hidden">
  <div class="confirm-card">
    <h3 id="confirmTitle">Conferma eliminazione</h3>
    <p id="confirmText"></p>
    <div id="confirmSubWrap" class="hidden">
      <label style="font-size:12px;color:var(--muted);display:block;margin-bottom:4px;">Sottocartella (lascia vuoto per eliminare l'intero progetto):</label>
      <input id="confirmSubInput" type="text" placeholder="es. assets oppure vuoto = intero progetto">
    </div>
    <div style="display:flex;gap:8px;justify-content:flex-end;">
      <button id="btnConfirmCancel" class="small">Annulla</button>
      <button id="btnConfirmOk" class="small danger">Elimina</button>
    </div>
  </div>
</div>

<script>
let state = {
  model: "qwen4",
  project: "primo_progetto",
  projects: [],
  files: [],
  activeFile: "",
  lastError: "",
  rightMode: "preview",
  mobileTab: "chat",
  busy: false,
  pollTimer: null,
  mediaPayload: null,
  diskInfo: null
};

const el = (id) => document.getElementById(id);

async function api(path, opts) {
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.errore || ("HTTP " + res.status));
  return data;
}

function renderAiContent(box, text, isStreaming) {
  box.className = "msg ai" + (isStreaming ? " streaming" : "");
  box.innerHTML = "";
  const idxOpen = text.indexOf("<think>");
  const idxClose = text.indexOf("</think>");
  if (idxOpen !== -1 || idxClose !== -1) {
    let thinkTxt = "";
    let restTxt = "";
    if (idxClose !== -1) {
      const startT = idxOpen !== -1 ? idxOpen + 7 : 0;
      thinkTxt = text.slice(startT, idxClose).trim();
      restTxt = text.slice(idxClose + 8).trim();
    } else {
      thinkTxt = text.slice(idxOpen + 7).trim();
    }
    if (thinkTxt || idxClose === -1) {
      const det = document.createElement("details");
      det.className = "think-box";
      det.open = true;
      const sum = document.createElement("summary");
      sum.textContent = idxClose === -1 ? "Ragionamento (<think> in corso...)" : "Ragionamento (<think>)";
      const body = document.createElement("div");
      body.className = "think-body";
      body.textContent = thinkTxt || "...";
      det.appendChild(sum);
      det.appendChild(body);
      box.appendChild(det);
    }
    if (restTxt) {
      const ans = document.createElement("div");
      ans.textContent = restTxt;
      box.appendChild(ans);
    }
  } else {
    box.textContent = text;
  }
}

function addMsg(kind, text) {
  const box = document.createElement("div");
  box.className = "msg " + kind;
  if (kind === "ai") {
    renderAiContent(box, text, false);
  } else {
    box.textContent = text;
  }
  el("chatFeed").appendChild(box);
  el("chatFeed").scrollTop = el("chatFeed").scrollHeight;
  return box;
}

function setMobileTab(tab) {
  state.mobileTab = tab;
  el("tabChat").classList.toggle("active", tab === "chat");
  el("tabPreview").classList.toggle("active", tab === "preview");
  el("tabFiles").classList.toggle("active", tab === "files");
  el("leftPane").classList.toggle("mobile-hide", tab !== "chat");
  el("rightPane").classList.toggle("mobile-hide", tab === "chat");
  if (tab === "preview") setRightMode("preview");
  if (tab === "files") setRightMode("files");
}

function setRightMode(mode) {
  state.rightMode = mode;
  el("modePreview").classList.toggle("primary", mode === "preview");
  el("modeFiles").classList.toggle("primary", mode === "files");
  el("previewWrap").classList.toggle("hidden", mode !== "preview");
  el("filesWrap").classList.toggle("hidden", mode !== "files");
}

function refreshPreview() {
  const hasIndex = state.files.some((f) => f.name === "index.html");
  el("noHtmlMsg").classList.toggle("hidden", hasIndex);
  el("previewFrame").classList.toggle("hidden", !hasIndex);
  if (hasIndex) {
    el("previewFrame").src = "/preview/" + encodeURIComponent(state.project) + "/index.html?t=" + Date.now();
  }
}

function updateActionButtons(name) {
  const ext = (name.split(".").pop() || "").toLowerCase();
  const canVerify = ["py", "js", "mjs", "c", "cpp", "cc", "json", "html", "htm", "sh"].includes(ext);
  const canRun = ["py", "js", "mjs", "c", "cpp", "cc"].includes(ext);
  el("btnVerifyFile").classList.toggle("hidden", !name || !canVerify);
  el("btnRunFile").classList.toggle("hidden", !name || !canRun);
}

async function loadModels() {
  const data = await api("/api/modelli");
  state.model = data.attivo || "qwen4";
  state.diskInfo = data.spazio || null;
  el("modelTag").textContent = state.model.toUpperCase();
  const sel = el("modelSelect");
  sel.innerHTML = "";
  (data.modelli || []).forEach((m) => {
    const o = document.createElement("option");
    o.value = m.id;
    o.textContent = m.etichetta;
    if (m.disabilitato) o.disabled = true;
    if (m.id === state.model) o.selected = true;
    sel.appendChild(o);
  });
}

async function loadProjects(keepSelected = true) {
  const data = await api("/api/progetti");
  state.projects = data.progetti || [];
  if (!keepSelected || !state.projects.includes(state.project)) {
    state.project = data.attivo || state.projects[0] || "primo_progetto";
  }
  const sel = el("projSelect");
  sel.innerHTML = "";
  state.projects.forEach((p) => {
    const o = document.createElement("option");
    o.value = p;
    o.textContent = p;
    if (p === state.project) o.selected = true;
    sel.appendChild(o);
  });
  el("projPathLabel").textContent = "~/dnl/progetti/" + state.project;
  await loadFiles();
}

async function loadFiles() {
  const data = await api("/api/file?progetto=" + encodeURIComponent(state.project));
  state.files = data.file || [];
  el("fileCountMob").textContent = state.files.length;
  el("fileCountDesk").textContent = state.files.length;
  const list = el("fileList");
  list.innerHTML = "";
  if (!state.files.some((f) => f.name === state.activeFile)) {
    state.activeFile = state.files.length ? state.files[0].name : "";
  }
  state.files.forEach((f) => {
    const b = document.createElement("button");
    b.className = "small file-chip" + (f.name === state.activeFile ? " active" : "");
    b.textContent = f.name + " (" + f.bytes + " B)";
    b.onclick = () => selectFile(f.name);
    list.appendChild(b);
  });
  if (state.activeFile) {
    await selectFile(state.activeFile);
  } else {
    el("codeEditor").value = "";
    el("activeFileMeta").textContent = "Cartella vuota";
    el("btnDelFile").disabled = true;
    updateActionButtons("");
  }
  refreshPreview();
}

async function selectFile(name) {
  state.activeFile = name;
  Array.from(el("fileList").children).forEach((btn) => {
    btn.classList.toggle("active", btn.textContent.startsWith(name + " ("));
  });
  const data = await api(
    "/api/file_leggi?progetto=" + encodeURIComponent(state.project) + "&nome=" + encodeURIComponent(name)
  );
  el("codeEditor").value = data.contenuto || "";
  el("activeFileMeta").textContent = name + " · " + data.contenuto.length + " caratteri";
  el("btnDelFile").disabled = !name;
  updateActionButtons(name);
}

async function saveActiveFile() {
  if (!state.activeFile) return;
  await api("/api/file_salva", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      progetto: state.project,
      nome: state.activeFile,
      contenuto: el("codeEditor").value
    })
  });
  addMsg("sys", "File salvato manualmente: " + state.activeFile);
  await loadFiles();
}

async function runOrVerifyFile(modo) {
  if (!state.activeFile) return;
  await saveActiveFile();
  el("consoleOut").classList.remove("hidden");
  el("consoleOut").textContent = (modo === "verifica" ? "Controllo " : "Eseguo ") + state.activeFile + "...";
  const res = await api("/api/esegui", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ progetto: state.project, nome: state.activeFile, modo })
  });
  el("consoleOut").textContent =
    "[exit=" + res.codice + " · " + res.secondi.toFixed(2) + " s]\n" +
    (res.output || "(nessun output)");
  if (res.codice !== 0) {
    state.lastError = res.output;
    el("btnFixErr").classList.remove("hidden");
  } else {
    state.lastError = "";
    el("btnFixErr").classList.add("hidden");
  }
}

function uint8ToBase64(bytes) {
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function alignDim(val, maxEdge, mult = 32) {
  const s = Math.min(1, maxEdge / Math.max(1, val));
  return Math.max(64, Math.round((val * s) / mult) * mult);
}

function canvasExtractRgbBase64(src, targetW, targetH) {
  const cv = document.createElement("canvas");
  cv.width = targetW;
  cv.height = targetH;
  const ctx = cv.getContext("2d");
  ctx.drawImage(src, 0, 0, targetW, targetH);
  const rgba = ctx.getImageData(0, 0, targetW, targetH).data;
  const rgb = new Uint8Array(targetW * targetH * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }
  return { b64: uint8ToBase64(rgb), dataUrl: cv.toDataURL("image/jpeg", 0.75) };
}

async function handleMediaPicked(file) {
  if (!file) return;
  const isVid = file.type.startsWith("video/");
  const maxEdge = isVid ? Math.min(320, Number(el("mediaQualitySelect").value || 320)) : Number(el("mediaQualitySelect").value || 320);

  if (!isVid) {
    const url = URL.createObjectURL(file);
    try {
      const img = new Image();
      await new Promise((res, rej) => {
        img.onload = res;
        img.onerror = () => rej(new Error("Immagine non leggibile dal browser."));
        img.src = url;
      });
      const scale = Math.min(1, maxEdge / Math.max(img.naturalWidth, img.naturalHeight, 1));
      const w = Math.max(64, Math.round((img.naturalWidth * scale) / 32) * 32);
      const h = Math.max(64, Math.round((img.naturalHeight * scale) / 32) * 32);
      const { b64, dataUrl } = canvasExtractRgbBase64(img, w, h);
      const nVisTok = (h / 32) * (w / 32);
      state.mediaPayload = { kind: "image", name: file.name, w, h, frames_b64: [b64] };
      el("mediaThumbs").innerHTML = `<img src="${dataUrl}" alt="Foto">`;
      el("mediaMeta").textContent = `Foto ${w}×${h} · ${nVisTok} token visivi`;
      el("mediaPreviewBar").classList.remove("hidden");
    } finally {
      URL.revokeObjectURL(url);
    }
    return;
  }

  // Video frame extraction (4 evenly spaced frames -> temporal_patch_size=2 -> grid_t=2)
  const url = URL.createObjectURL(file);
  const vid = document.createElement("video");
  vid.muted = true;
  vid.playsInline = true;
  vid.preload = "auto";
  try {
    vid.src = url;
    await new Promise((res, rej) => {
      vid.onloadeddata = res;
      vid.onerror = () => rej(new Error("Video non leggibile dal browser."));
    });
    const dur = Math.max(0.2, isFinite(vid.duration) ? vid.duration : 2.0);
    const scale = Math.min(1, maxEdge / Math.max(vid.videoWidth, vid.videoHeight, 1));
    const w = Math.max(64, Math.round((vid.videoWidth * scale) / 32) * 32);
    const h = Math.max(64, Math.round((vid.videoHeight * scale) / 32) * 32);
    const nFrames = 4;
    const framesB64 = [];
    const thumbsHtml = [];
    for (let f = 0; f < nFrames; f++) {
      const ts = Math.min(dur - 0.05, Math.max(0.02, ((f + 0.5) / nFrames) * dur));
      vid.currentTime = ts;
      await new Promise((res) => { vid.onseeked = res; });
      const { b64, dataUrl } = canvasExtractRgbBase64(vid, w, h);
      framesB64.push(b64);
      thumbsHtml.push(`<img src="${dataUrl}" alt="F${f+1}">`);
    }
    const nVisTok = (nFrames / 2) * (h / 32) * (w / 32);
    state.mediaPayload = { kind: "video", name: file.name, w, h, frames_b64: framesB64 };
    el("mediaThumbs").innerHTML = thumbsHtml.join("");
    el("mediaMeta").textContent = `Video ${nFrames} frame (${w}×${h}) · ${nVisTok} token visivi`;
    el("mediaPreviewBar").classList.remove("hidden");
  } finally {
    URL.revokeObjectURL(url);
  }
}

function clearMedia() {
  state.mediaPayload = null;
  el("mediaInput").value = "";
  el("mediaThumbs").innerHTML = "";
  el("mediaMeta").textContent = "";
  el("mediaPreviewBar").classList.add("hidden");
}

let liveAiBox = null;
async function pollStatus() {
  try {
    const s = await api("/api/stato");
    el("statusPill").textContent = s.stato_testo || "Pronto";
    el("statusPill").className = "status-pill " + (s.occupato ? "busy" : (s.incompleto ? "warn" : "ok"));
    let ramParts = ["KV: " + (s.kv_token || 0)];
    if (s.rss_mb > 0) ramParts.push("App: " + Math.round(s.rss_mb) + "MB");
    if (s.mem_avail_mb > 0) ramParts.push("Libera: " + Math.round(s.mem_avail_mb) + "MB");
    el("ramTokenInfo").textContent = ramParts.join(" · ");
    if (s.modello_attivo && s.modello_attivo !== state.model) {
      state.model = s.modello_attivo;
      el("modelTag").textContent = state.model.toUpperCase();
      await loadModels();
    }
    state.busy = !!s.occupato;
    el("btnSend").disabled = state.busy;
    el("modelSelect").disabled = state.busy;
    el("btnDiag").disabled = state.busy;
    el("btnStop").disabled = !state.busy;
    el("btnContinue").classList.toggle("hidden", state.busy || !s.incompleto);

    let sp = "";
    if (s.prefill_sec > 0) sp += "Prefill: " + s.prefill_sec.toFixed(2) + "s";
    if (s.token_scritti > 0) {
      const tps = s.sec_per_tok > 0 ? (1 / s.sec_per_tok) : 0;
      const tpsStr = tps.toFixed(2).replace(".", ",");
      sp += (sp ? " · " : "") + "Decode: " + s.token_scritti + " tok (~" + tpsStr + " tok/s · " + s.sec_per_tok.toFixed(2) + " s/tok)";
    }
    if (sp) el("speedInfo").textContent = sp;

    if (liveAiBox) {
      const shown = s.occupato ? s.testo_live : (s.testo_chat || s.testo_live);
      if (shown) {
        renderAiContent(liveAiBox, shown, !!s.occupato);
        el("chatFeed").scrollTop = el("chatFeed").scrollHeight;
      }
    }

    if (!s.occupato && state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      if (s.errore) {
        addMsg("err", "Errore: " + s.errore);
      }
      if (s.file_scritti && s.file_scritti.length) {
        addMsg("sys", "File aggiornati su disco: " + s.file_scritti.join(", "));
        if (s.esito_verifica) {
          addMsg(s.verifica_ok ? "sys" : "err", s.esito_verifica);
          if (!s.verifica_ok) {
            state.lastError = s.esito_verifica;
            el("btnFixErr").classList.remove("hidden");
          }
        }
        await loadFiles();
        if (s.file_scritti.includes("index.html")) {
          setRightMode("preview");
        } else {
          state.activeFile = s.file_scritti[0];
          await loadFiles();
          setRightMode("files");
        }
      }
      if (s.file_eliminati && s.file_eliminati.length) {
        addMsg("sys", "File eliminati: " + s.file_eliminati.join(", "));
        await loadFiles();
      }
      if (s.incompleto) {
        addMsg(
          "warn",
          s.avviso_incompleto ||
            "Risposta interrotta prima della fine: premi \"Continua\" oppure scrivi \"continua\"."
        );
      }
      liveAiBox = null;
    }
  } catch (e) {
    // Ritenta al giro successivo
  }
}

async function sendPrompt(customText) {
  if (state.busy) return;
  const media = state.mediaPayload;
  let text = (customText ?? el("promptInput").value).trim();
  if (!text && media) {
    text = media.kind === "video"
      ? "Descrivi cosa succede in questo video in italiano."
      : "Descrivi dettagliatamente ciò che vedi in questa foto in italiano.";
  }
  if (!text) return;
  if (!customText) el("promptInput").value = "";
  el("btnFixErr").classList.add("hidden");
  const modoChat = el("chatModeSelect").value || "chat";
  if (modoChat === "video") {
    addMsg("user", "[Video Wan 2.2 · " + el("vidResSelect").value + " · " + el("vidFramesSelect").value + "f] " + text);
    try {
      const vr = await api("/api/video_genera", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: text,
          risoluzione: el("vidResSelect").value,
          frame: Number(el("vidFramesSelect").value || 9),
          step: Number(el("vidStepsSelect").value || 10)
        })
      });
      addMsg("sys", vr.messaggio || "Richiesta video ricevuta.");
    } catch (e) {
      addMsg("warn", e.message);
    }
    return;
  }
  const mediaBadge = media ? (" [" + (media.kind === "video" ? "Video " + media.frames_b64.length + "f" : "Foto") + " " + media.w + "×" + media.h + "] ") : "";
  addMsg("user", mediaBadge + text);
  if (!liveAiBox) {
    liveAiBox = addMsg("ai", "Elaborazione locale (" + state.model.toUpperCase() + ")...");
    liveAiBox.classList.add("streaming");
  }
  el("btnSend").disabled = true;
  el("modelSelect").disabled = true;
  el("btnDiag").disabled = true;
  el("btnStop").disabled = false;
  el("btnContinue").classList.add("hidden");
  try {
    const thinkOn = el("thinkSelect").value === "on";
    const pleOn = el("pleSelect").value !== "off";
    await api("/api/genera", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        progetto: state.project,
        richiesta: text,
        file_attivo: state.activeFile || "",
        max_token: Number(el("maxTokensSelect").value || 256),
        modo_task: modoChat === "studio" ? (el("taskModeSelect").value || "auto") : "singolo",
        modo_chat: modoChat,
        pensiero: thinkOn,
        usa_ple: pleOn,
        media: media ? [media] : []
      })
    });
    if (media) clearMedia();
    if (!state.pollTimer) {
      state.pollTimer = setInterval(pollStatus, 300);
    }
  } catch (e) {
    addMsg("err", e.message);
    el("btnSend").disabled = false;
    el("modelSelect").disabled = false;
    el("btnDiag").disabled = false;
    el("btnStop").disabled = true;
    liveAiBox = null;
  }
}

async function continueGeneration() {
  if (state.busy) return;
  el("btnFixErr").classList.add("hidden");
  el("btnContinue").classList.add("hidden");
  addMsg("sys", "Riprendo dalla memoria esatta del modello...");
  liveAiBox = addMsg("ai", "Riprendo...");
  liveAiBox.classList.add("streaming");
  el("btnSend").disabled = true;
  el("modelSelect").disabled = true;
  el("btnStop").disabled = false;
  try {
    await api("/api/continua", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        progetto: state.project,
        max_token: Number(el("maxTokensSelect").value || 256)
      })
    });
    if (!state.pollTimer) {
      state.pollTimer = setInterval(pollStatus, 300);
    }
  } catch (e) {
    addMsg("err", e.message);
    el("btnSend").disabled = false;
    el("modelSelect").disabled = false;
    el("btnStop").disabled = true;
    liveAiBox = null;
  }
}

async function refreshVideoStatus() {
  try {
    const st = await api("/api/video_stato");
    el("vidStatusBadge").textContent = st.pronto
      ? ("Pronto (" + st.gb + " GB)")
      : ("Non scaricato (" + st.gb + " GB)");
    return st;
  } catch (e) {
    el("vidStatusBadge").textContent = "Stato non disponibile";
    return null;
  }
}

el("chatModeSelect").onchange = () => {
  const mode = el("chatModeSelect").value;
  const isStudio = mode === "studio";
  el("taskModeWrap").classList.toggle("hidden", !isStudio);
  el("videoOptsWrap").classList.toggle("hidden", mode !== "video");
  if (isStudio && Number(el("maxTokensSelect").value) < 600) {
    el("maxTokensSelect").value = "1200";
  }
  if (mode === "video") refreshVideoStatus();
};
el("btnCheckWan").onclick = async () => {
  const st = await refreshVideoStatus();
  if (st) {
    addMsg(st.pronto ? "sys" : "warn", st.messaggio || (st.pronto ? "Wan2.2-TI2V-5B pronto." : "Wan2.2-TI2V-5B non trovato."));
  }
};

el("btnPickMedia").onclick = () => el("mediaInput").click();
el("mediaInput").onchange = (e) => {
  const f = e.target.files && e.target.files[0];
  if (f) handleMediaPicked(f).catch((err) => addMsg("err", err.message));
};
el("btnClearMedia").onclick = clearMedia;

el("btnDiag").onclick = async () => {
  if (state.busy) return;
  addMsg("sys", "Avvio test diagnostico Vision + MTP + RAM in corso...");
  try {
    const r = await api("/api/diagnostica", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    addMsg("sys", r.report || "Diagnostica completata.");
  } catch (e) {
    addMsg("err", e.message);
  }
};

el("btnDiskInfo").onclick = async () => {
  try {
    const data = await api("/api/modelli");
    const sp = data.spazio || {};
    let msg = `Spazio su ~/dnl: ${sp.liberi_gb ?? "?"} GB liberi su ${sp.totali_gb ?? "?"} GB totali.\n`;
    if (sp.cartelle && sp.cartelle.length) {
      msg += "\nModelli rilevati su disco:\n" + sp.cartelle.map((c) => `• ${c.nome}: ${c.gb} GB (${c.percorso})`).join("\n");
    }
    msg += "\n\nPer recuperare spazio dopo aver verificato Qwen4 INT4/INT8:\n• Elimina vecchi 4B: rm -rf ~/dnl/HybridDiffusion-4B*\n• Oppure BF16 puro (~114 GB): rm -rf ~/dnl/Qwen4-35B-A3B";
    addMsg("sys", msg);
  } catch (e) {
    addMsg("err", e.message);
  }
};

el("modelSelect").onchange = async (e) => {
  const nuovo = e.target.value;
  if (nuovo === state.model || state.busy) return;
  addMsg("sys", "Cambio modello verso " + nuovo.toUpperCase() + " (libero la RAM precedente)...");
  try {
    await api("/api/modello_cambia", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ modello: nuovo })
    });
    if (!state.pollTimer) {
      state.pollTimer = setInterval(pollStatus, 400);
    }
  } catch (err) {
    addMsg("err", err.message);
    await loadModels();
  }
};

el("btnSend").onclick = () => sendPrompt();
el("btnContinue").onclick = () => continueGeneration();
el("btnStop").onclick = async () => {
  await api("/api/ferma", { method: "POST" });
  addMsg("sys", "Richiesto arresto sicuro del modello...");
};
el("btnClear").onclick = async () => {
  await api("/api/chat_azzera", { method: "POST" });
  el("chatFeed").innerHTML = "";
  el("btnContinue").classList.add("hidden");
  el("ramTokenInfo").textContent = "KV: 0";
  addMsg("sys", "RAM dei token azzerata. I file su disco restano salvati.");
};
el("btnFixErr").onclick = () => {
  if (!state.lastError) return;
  el("chatModeSelect").value = "studio";
  sendPrompt("Correggi questo errore in " + (state.activeFile || "progetto") + " usando <sostituisci> o <file>:\n" + state.lastError);
};

el("projSelect").onchange = async (e) => {
  state.project = e.target.value;
  await api("/api/chat_azzera", { method: "POST" });
  el("projPathLabel").textContent = "~/dnl/progetti/" + state.project;
  el("consoleOut").classList.add("hidden");
  el("btnContinue").classList.add("hidden");
  await loadFiles();
};

el("btnNewProj").onclick = async () => {
  const nome = window.prompt("Nome nuovo progetto (solo lettere, numeri, _ o -):", "nuovo_progetto");
  if (!nome) return;
  try {
    await api("/api/progetto_nuovo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ nome: nome.trim() })
    });
    state.project = nome.trim();
    await api("/api/chat_azzera", { method: "POST" });
    await loadProjects(true);
    addMsg("sys", "Creata cartella sicura ~/dnl/progetti/" + state.project);
  } catch (e) {
    addMsg("err", e.message);
  }
};

el("btnNewFile").onclick = async () => {
  const nome = window.prompt("Nome file in qualsiasi linguaggio (es. index.html, main.c, app.py, style.css):", "app.py");
  if (!nome) return;
  try {
    await api("/api/file_salva", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ progetto: state.project, nome: nome.trim(), contenuto: "" })
    });
    state.activeFile = nome.trim();
    await loadFiles();
  } catch (e) {
    addMsg("err", e.message);
  }
};

let confirmAction = null;
function openConfirmModal(opts) {
  el("confirmTitle").textContent = opts.title || "Conferma eliminazione";
  el("confirmText").textContent = opts.text || "";
  el("confirmSubWrap").classList.toggle("hidden", !opts.askSub);
  el("confirmSubInput").value = "";
  el("btnConfirmOk").textContent = opts.okLabel || "Elimina";
  confirmAction = opts.onConfirm || null;
  el("confirmModal").classList.remove("hidden");
}
function closeConfirmModal() {
  el("confirmModal").classList.add("hidden");
  confirmAction = null;
}
el("btnConfirmCancel").onclick = closeConfirmModal;
el("btnConfirmOk").onclick = async () => {
  const fn = confirmAction;
  const sub = el("confirmSubInput").value.trim();
  closeConfirmModal();
  if (fn) await fn(sub);
};

el("btnDelFolder").onclick = () => {
  openConfirmModal({
    title: "Elimina cartella",
    text: "Progetto attivo: ~/dnl/progetti/" + state.project + ". Scrivi il nome di una sottocartella per eliminare solo quella, oppure lascia vuoto per eliminare l'intera cartella progetto.",
    askSub: true,
    okLabel: "Elimina cartella",
    onConfirm: async (sub) => {
      try {
        const res = await api("/api/cartella_elimina", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ progetto: state.project, sottocartella: sub })
        });
        await api("/api/chat_azzera", { method: "POST" });
        if (sub) {
          addMsg("sys", "Sottocartella eliminata: " + res.eliminata);
          await loadFiles();
        } else {
          state.activeFile = "";
          addMsg("sys", "Cartella progetto eliminata: " + res.eliminata);
          await loadProjects(false);
        }
      } catch (e) {
        addMsg("err", e.message);
      }
    }
  });
};

el("btnDelFile").onclick = () => {
  if (!state.activeFile) return;
  const target = state.activeFile;
  openConfirmModal({
    title: "Elimina file",
    text: "Vuoi eliminare definitivamente il file '" + target + "' da ~/dnl/progetti/" + state.project + "?",
    askSub: false,
    okLabel: "Elimina file",
    onConfirm: async () => {
      try {
        const res = await api("/api/file_elimina", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ progetto: state.project, nome: target })
        });
        state.activeFile = "";
        addMsg("sys", "File eliminato: " + (res.eliminato || target));
        await loadFiles();
      } catch (e) {
        addMsg("err", e.message);
      }
    }
  });
};

el("btnSaveFile").onclick = () => saveActiveFile().catch((e) => addMsg("err", e.message));
el("btnVerifyFile").onclick = () => runOrVerifyFile("verifica").catch((e) => addMsg("err", e.message));
el("btnRunFile").onclick = () => runOrVerifyFile("esegui").catch((e) => addMsg("err", e.message));
el("btnReloadPrev").onclick = refreshPreview;
el("modePreview").onclick = () => setRightMode("preview");
el("modeFiles").onclick = () => setRightMode("files");
el("tabChat").onclick = () => setMobileTab("chat");
el("tabPreview").onclick = () => setMobileTab("preview");
el("tabFiles").onclick = () => setMobileTab("files");

document.querySelectorAll(".starters button").forEach((btn) => {
  btn.onclick = () => {
    const md = btn.getAttribute("data-mode");
    const th = btn.getAttribute("data-think");
    if (md) {
      el("chatModeSelect").value = md;
      el("chatModeSelect").onchange();
    }
    if (th) el("thinkSelect").value = th;
    el("promptInput").value = btn.getAttribute("data-prompt") || "";
  };
});

addMsg("sys", "Pronto! Scegli Pensiero ON/OFF, attiva PLE ON/OFF oppure allega una Foto o un Video reale con 'Foto / Video'.");
Promise.all([loadModels(), loadProjects()]).catch((e) => addMsg("err", "Avvio fallito: " + e.message));
</script>
</body>
</html>
"""


class Qwen4TokWrap:
    def __init__(self, tok):
        self.tok = tok

    def codifica(self, testo):
        return list(self.tok.encode(testo))

    def decodifica(self, ids):
        return self.tok.decode(list(ids))


class Qwen4StudioAdapter:
    def __init__(self, engine, tok):
        self.engine = engine
        self.tok_raw = tok
        self.letti = 0
        self.disabilita_cache_sys = not hasattr(engine, "scatta_foto")
        self.preferisce_batch_unico = True
        self.usa_ple = True
        self.c = {
            "eos_token_id": getattr(tok, "eos_token_id", 248044),
        }

    def azzera(self):
        self.engine.reset_state()
        self.letti = 0

    def scatta_foto(self, includi_kv=True):
        return self.engine.scatta_foto(includi_kv=includi_kv)

    def ripristina_foto(self, foto):
        self.engine.ripristina_foto(foto)
        self.letti = len(self.engine.tok_hist)

    def prepara_media(self, media_list, progress_cb=None):
        import motore_qwen4 as mq
        vision_items = []
        vision_specs = []
        for item in media_list:
            kind = str(item.get("kind", "image"))
            w = int(item["w"])
            h = int(item["h"])
            frames_b64 = item.get("frames_b64") or []
            frames = []
            for fb in frames_b64:
                raw = base64.b64decode(fb)
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy()
                frames.append(arr)
            if not frames:
                continue
            arr_u8 = np.stack(frames, axis=0)
            vemb, thw = self.engine.encode_vision(arr_u8, progress_cb=progress_cb)
            vision_items.append((vemb, thw))
            vision_specs.append((kind, int(vemb.shape[0]), thw))
        return vision_items, vision_specs

    def passo_multimodale(self, ids, vision_items=None, progress_cb=None, stop_cb=None):
        logits, _ = self.engine.prefill_tokens(
            list(ids),
            use_ple=self.usa_ple,
            vision_items=vision_items,
            progress_cb=progress_cb,
            stop_cb=stop_cb,
        )
        if logits is None:
            return None
        self.letti += len(ids)
        return [logits]

    def passo_tutti(self, ids):
        if len(ids) == 1:
            logits, _ = self.engine.forward_token(int(ids[0]), want_logits=True, use_ple=self.usa_ple)
            self.letti += 1
            return [logits]
        logits, _ = self.engine.prefill_tokens(list(ids), use_ple=self.usa_ple)
        self.letti += len(ids)
        return [logits]

    def esegui_diagnostica(self):
        buf = io.StringIO()
        orig_stdout = sys.stdout
        try:
            sys.stdout = buf
            self.engine.run_vision_test()
            t0 = time.time()
            self.engine.reset_state()
            logits, h_last = self.engine.forward_token(248045, want_logits=True, use_ple=True)
            top1 = int(np.argmax(logits))
            self.engine.run_mtp_test(top1, h_last)
            self.engine.reset_state()
            print(f"[ENGINE OK] Pin={self.engine.n_pinned}/{self.engine.nlayers} | 1tok_smoke={time.time()-t0:.2f}s")
        finally:
            sys.stdout = orig_stdout
        return buf.getvalue().strip()


def _trova_file_dnl(nome):
    cands = [
        os.path.expanduser(os.path.join("~/dnl", nome)),
        os.path.join(_SCRIPT_DIR, nome),
        os.path.expanduser(os.path.join("~/storage/downloads", nome)),
    ]
    for p in cands:
        if os.path.isfile(p):
            return p
    return None


def _qwen4_disponibile():
    return (
        os.path.isfile(os.path.join(CARTELLA_QWEN, "config.json"))
        and _trova_file_dnl("motore_qwen4.py") is not None
        and _trova_file_dnl("tokenizzatore_qwen4.py") is not None
    )


def _qwen4_int8_disponibile():
    return (
        os.path.isfile(os.path.join(CARTELLA_QWEN_INT8, "config.json"))
        and os.path.isfile(os.path.join(CARTELLA_QWEN_INT8, "model.safetensors.index.json"))
        and _trova_file_dnl("motore_qwen4.py") is not None
        and _trova_file_dnl("tokenizzatore_qwen4.py") is not None
    )


def _qwen4_int4_disponibile():
    return (
        os.path.isfile(os.path.join(CARTELLA_QWEN_INT4, "config.json"))
        and os.path.isfile(os.path.join(CARTELLA_QWEN_INT4, "model.safetensors.index.json"))
        and _trova_file_dnl("motore_qwen4.py") is not None
        and _trova_file_dnl("tokenizzatore_qwen4.py") is not None
    )


def _dimensione_cartella_gb(path):
    if not os.path.isdir(path):
        return 0.0
    tot = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            if not os.path.islink(fp):
                try:
                    tot += os.path.getsize(fp)
                except OSError:
                    pass
    return round(tot / 1e9, 2)


def _spazio_disco_info():
    base = os.path.expanduser("~/dnl")
    os.makedirs(base, exist_ok=True)
    du = shutil.disk_usage(base)
    cands = [
        ("Qwen4-35B-A3B (INT4 separato)", CARTELLA_QWEN_INT4),
        ("Qwen4-35B-A3B (INT8 separato)", CARTELLA_QWEN_INT8),
        ("Qwen4-35B-A3B (BF16 puro)", CARTELLA_QWEN),
        ("Wan2.2-TI2V-5B (Video, Apache 2.0)", CARTELLA_WAN),
        ("HybridDiffusion-4B (BF16)", os.path.expanduser("~/dnl/HybridDiffusion-4B")),
        ("HybridDiffusion-4B-int8", CARTELLA_INT8_DEF),
        ("HybridDiffusion-4B-int4", CARTELLA_INT4_DEF),
    ]
    cartelle = []
    for nome, p in cands:
        if os.path.isdir(p):
            cartelle.append({"nome": nome, "percorso": p, "gb": _dimensione_cartella_gb(p)})
    return {
        "liberi_gb": round(du.free / 1e9, 1),
        "totali_gb": round(du.total / 1e9, 1),
        "cartelle": cartelle,
    }


def _stato_video_modello():
    esiste = os.path.isdir(CARTELLA_WAN)
    if not esiste:
        return {
            "pronto": False,
            "percorso": CARTELLA_WAN,
            "gb": 0.0,
            "mancanti": ["Wan2.2-TI2V-5B (~34 GB: DiT + T5 + VAE)"],
            "messaggio": (
                "Wan2.2-TI2V-5B (Apache 2.0) non ancora scaricato in ~/dnl/Wan2.2-TI2V-5B. "
                "Quando vorrai provarlo: hf download Wan-AI/Wan2.2-TI2V-5B --local-dir ~/dnl/Wan2.2-TI2V-5B"
            ),
        }
    gb = _dimensione_cartella_gb(CARTELLA_WAN)
    voci = set(os.listdir(CARTELLA_WAN))
    has_dit = any(n.endswith(".safetensors") and "diffusion_pytorch_model" in n for n in voci)
    has_t5 = any("umt5" in n.lower() for n in voci)
    has_vae = any("vae" in n.lower() for n in voci)
    mancanti = []
    if not has_dit:
        mancanti.append("DiT safetensors (~20 GB)")
    if not has_t5:
        mancanti.append("Text encoder T5 (~11,4 GB)")
    if not has_vae:
        mancanti.append("VAE (~2,8 GB)")
    pronto = not mancanti
    return {
        "pronto": pronto,
        "percorso": CARTELLA_WAN,
        "gb": gb,
        "mancanti": mancanti,
        "messaggio": (
            f"Wan2.2-TI2V-5B rilevato ({gb} GB). Modello pronto su disco per l'integrazione del motore video a slot."
            if pronto else
            f"Wan2.2-TI2V-5B incompleto ({gb} GB). Mancano: {', '.join(mancanti)}."
        ),
    }


def _stato_ram_modello(studio, modello_id, base_non_attivo):
    if studio is None or studio.modello_attivo != modello_id or studio.motore is None:
        return base_non_attivo
    if hasattr(studio.motore, "engine"):
        eng = studio.motore.engine
        extra = []
        if getattr(eng, "lm_head_pinned", None) is not None:
            extra.append("lm_pin")
        if getattr(eng, "io_threads", 0) > 4:
            extra.append("io=%d" % eng.io_threads)
        suf = (" · " + ",".join(extra)) if extra else ""
        return "%d/%d RAM + slot%s" % (eng.n_pinned, eng.nlayers, suf)
    fissi = getattr(studio.motore, "fissi", None)
    lavori = getattr(studio.motore, "lavori", None)
    if isinstance(fissi, dict) and isinstance(lavori, list) and len(lavori) > 0:
        n_f, n_t = len(fissi), len(lavori)
        if n_f >= n_t:
            return "%d/%d in RAM" % (n_f, n_t)
        if n_f > 0:
            return "%d/%d RAM + slot" % (n_f, n_t)
        return "0/%d solo slot" % n_t
    return base_non_attivo


def elenca_modelli_disponibili(studio=None):
    """Elenca i modelli rilevati nelle cartelle separate sotto ~/dnl/."""
    has_qwen4 = _qwen4_disponibile()
    has_qwen4_i8 = _qwen4_int8_disponibile()
    has_qwen4_i4 = _qwen4_int4_disponibile()
    c_int8 = m8.CARTELLA_INT8 if m8 is not None else CARTELLA_INT8_DEF
    n_int8 = m8.FILE_INT8 if m8 is not None else "modello_int8.safetensors"
    f_int8 = os.path.join(c_int8, n_int8)
    f_int4 = os.path.join(CARTELLA_INT4_DEF, "modello_int4.safetensors")
    p_bf16 = mp.MODELLO if mp is not None else CARTELLA_BF16_DEF
    has_bf16 = os.path.isdir(p_bf16)

    info_q4_i4 = _stato_ram_modello(studio, "qwen4_int4", "INT4 · Foto/Video/Think")
    info_q4_i8 = _stato_ram_modello(studio, "qwen4_int8", "INT8 · Foto/Video/Think")
    info_q4 = _stato_ram_modello(studio, "qwen4", "BF16 puro · Foto/Video/Think")
    info_int8 = _stato_ram_modello(studio, "int8", "RAM + slot")
    info_int4 = _stato_ram_modello(studio, "int4", "RAM + slot")
    info_bf16 = _stato_ram_modello(studio, "bf16", "RAM + slot · lento")

    gb_q4_i4 = _dimensione_cartella_gb(CARTELLA_QWEN_INT4) if has_qwen4_i4 else 0.0
    gb_q4_i8 = _dimensione_cartella_gb(CARTELLA_QWEN_INT8) if has_qwen4_i8 else 0.0

    modelli = [
        {
            "id": "qwen4_int4",
            "etichetta": ("Qwen4-35B-A3B INT4 (%.1f GB · %s)" % (gb_q4_i4, info_q4_i4)) if has_qwen4_i4 else "Qwen4-35B-A3B INT4 (non trovato)",
            "pronto": has_qwen4_i4,
            "disabilitato": not has_qwen4_i4,
        },
        {
            "id": "qwen4_int8",
            "etichetta": ("Qwen4-35B-A3B INT8 (%.1f GB · %s)" % (gb_q4_i8, info_q4_i8)) if has_qwen4_i8 else "Qwen4-35B-A3B INT8 (non trovato)",
            "pronto": has_qwen4_i8,
            "disabilitato": not has_qwen4_i8,
        },
        {
            "id": "qwen4",
            "etichetta": ("Qwen4-35B-A3B BF16 (113,6 GB · %s)" % info_q4) if has_qwen4 else "Qwen4-35B-A3B (non trovato)",
            "pronto": has_qwen4,
            "disabilitato": not has_qwen4,
        },
        {
            "id": "int4",
            "etichetta": ("4B INT4 (2,7 GB · %s)" % info_int4) if os.path.isfile(f_int4) else ("4B INT4 (crea al clic)" if has_bf16 else "4B INT4 (assente)"),
            "pronto": os.path.isfile(f_int4),
            "disabilitato": not ((os.path.isfile(f_int4) or has_bf16) and Tokenizer is not None),
        },
        {
            "id": "int8",
            "etichetta": ("4B INT8 (4,85 GB · %s)" % info_int8) if os.path.isfile(f_int8) else ("4B INT8 (crea al clic)" if has_bf16 else "4B INT8 (assente)"),
            "pronto": os.path.isfile(f_int8),
            "disabilitato": not ((os.path.isfile(f_int8) or has_bf16) and m8 is not None and Tokenizer is not None),
        },
        {
            "id": "bf16",
            "etichetta": ("4B BF16 originale (9,68 GB · %s)" % info_bf16) if has_bf16 else "4B BF16 (assente)",
            "pronto": has_bf16,
            "disabilitato": not (has_bf16 and mp is not None and Tokenizer is not None),
        },
    ]
    return modelli


def carica_motore_per_id(modello_id, fissi_gb=5.0):
    if modello_id in ("qwen4", "qwen4_int8", "qwen4_int4"):
        if modello_id == "qwen4_int4":
            c_dir = CARTELLA_QWEN_INT4
            ok = _qwen4_int4_disponibile()
        elif modello_id == "qwen4_int8":
            c_dir = CARTELLA_QWEN_INT8
            ok = _qwen4_int8_disponibile()
        else:
            c_dir = CARTELLA_QWEN
            ok = _qwen4_disponibile()
        if not ok:
            raise FileNotFoundError(f"Manca {c_dir} oppure motore_qwen4.py / tokenizzatore_qwen4.py.")
        import motore_qwen4 as mq
        tok_raw = mq.load_tok(c_dir)
        eng = mq.Qwen4Engine(c_dir, cpu_threads=5, io_threads=None, pin_layers="auto", min_liberi_mb=1800)
        adapter = Qwen4StudioAdapter(eng, tok_raw)
        tok = Qwen4TokWrap(tok_raw)
        im_end = mq.find_special_id(tok_raw, "<|im_end|>", 248046)
        eos = getattr(tok_raw, "eos_token_id", 248044)
        return adapter, tok, {eos, im_end, 248044, 248046}

    if modello_id == "int8":
        if m8 is None or Tokenizer is None:
            raise FileNotFoundError("Manca motore_int8.py o tokenizzatore.py.")
        m8.MotoreInt8.fissi_gb = fissi_gb
        m8.prepara_int8()
        tok = Tokenizer(os.path.join(m8.CARTELLA_INT8, "tokenizer.json"))
        mot = m8.MotoreInt8(m8.CARTELLA_INT8)
        chiusura_id = tok.speciali.get("<|im_end|>", mot.c["eos_token_id"])
        return mot, tok, {mot.c["eos_token_id"], chiusura_id}

    if modello_id == "int4":
        if Tokenizer is None:
            raise FileNotFoundError("Manca tokenizzatore.py.")
        try:
            import motore_int4 as m4
        except ImportError:
            raise FileNotFoundError("Manca motore_int4.py nella cartella ~/storage/downloads.")
        m4.MotoreInt4.fissi_gb = fissi_gb
        m4.prepara_int4()
        tok = Tokenizer(os.path.join(m4.CARTELLA_INT4, "tokenizer.json"))
        mot = m4.MotoreInt4(m4.CARTELLA_INT4)
        chiusura_id = tok.speciali.get("<|im_end|>", mot.c["eos_token_id"])
        return mot, tok, {mot.c["eos_token_id"], chiusura_id}

    if modello_id == "bf16":
        if mp is None or Tokenizer is None:
            raise FileNotFoundError("Manca motore_parole.py o tokenizzatore.py.")
        try:
            import motore_v2 as mv2
        except ImportError:
            raise FileNotFoundError("Manca motore_v2.py nella cartella ~/storage/downloads.")
        mv2.MotoreV2.fissi_gb = min(3.0, fissi_gb)
        tok = Tokenizer(os.path.join(mp.MODELLO, "tokenizer.json"))
        mot = mv2.MotoreV2(mp.MODELLO)
        chiusura_id = tok.speciali.get("<|im_end|>", mot.c["eos_token_id"])
        return mot, tok, {mot.c["eos_token_id"], chiusura_id}

    raise ValueError("Modello non supportato o non presente: " + str(modello_id))


def valida_nome_progetto(nome):
    if not isinstance(nome, str) or not NOME_PROGETTO_RE.fullmatch(nome):
        raise ValueError("Nome progetto non valido: usa solo lettere, numeri, _ e - (max 40).")
    return nome


def dir_progetto(nome, crea=False):
    valida_nome_progetto(nome)
    os.makedirs(RADICE_PROGETTI, exist_ok=True)
    radice_reale = os.path.realpath(RADICE_PROGETTI)
    cartella = os.path.realpath(os.path.join(radice_reale, nome))
    if os.path.dirname(cartella) != radice_reale:
        raise ValueError("Percorso progetto fuori dalla cartella consentita.")
    if crea:
        os.makedirs(cartella, exist_ok=True)
    elif not os.path.isdir(cartella):
        raise FileNotFoundError("Progetto inesistente: " + nome)
    return cartella


def percorso_sicuro(cartella_progetto, nome_relativo):
    if not isinstance(nome_relativo, str):
        raise ValueError("Percorso file non valido.")
    pulito = nome_relativo.strip().replace("\\", "/")
    if not pulito or pulito.startswith("/") or pulito.startswith("~") or pulito.startswith(".") or "/." in pulito or ".." in pulito.split("/"):
        raise ValueError("Percorso file non consentito: " + str(nome_relativo))
    if any(ch in pulito for ch in ("\x00", ":", "*", "?", "<", ">", "|")):
        raise ValueError("Caratteri non ammessi nel nome file.")
    radice = os.path.realpath(cartella_progetto)
    dest = os.path.realpath(os.path.join(radice, pulito))
    if dest == radice or not dest.startswith(radice + os.sep):
        raise ValueError("Tentativo di uscire dalla cartella del progetto bloccato.")
    return pulito, dest


def lista_file_progetto(cartella):
    radice = os.path.realpath(cartella)
    risultati = []
    for root, dirs, files in os.walk(radice):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
        for fn in sorted(files):
            if fn.startswith(".") or fn.endswith(".tmp"):
                continue
            p = os.path.join(root, fn)
            if os.path.islink(p):
                continue
            rel = os.path.relpath(p, radice).replace(os.sep, "/")
            risultati.append({"name": rel, "bytes": os.path.getsize(p)})
    return risultati


def salva_file_sicuro(cartella, nome_relativo, contenuto):
    pulito, dest = percorso_sicuro(cartella, nome_relativo)
    dati = contenuto.encode("utf-8")
    if len(dati) > MAX_BYTE_FILE:
        raise ValueError("File troppo grande (max 512 KB).")
    esistenti = lista_file_progetto(cartella)
    if not os.path.exists(dest) and len(esistenti) >= MAX_FILE_PER_PROGETTO:
        raise ValueError("Limite raggiunto: massimo %d file per progetto." % MAX_FILE_PER_PROGETTO)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".tmp"
    with open(tmp, "wb") as f:
        f.write(dati)
    os.replace(tmp, dest)
    return pulito


def _pulisci_prefissi_riga(blocco):
    righe = blocco.replace("\r\n", "\n").split("\n")
    if righe and all((not r.strip()) or re.match(r"^\s*\d{1,5}\s*\|\s?", r) for r in righe):
        righe = [re.sub(r"^\s*\d{1,5}\s*\|\s?", "", r) if r.strip() else "" for r in righe]
    return "\n".join(righe)


def _trova_sostituzione(testo, cerca):
    norm_testo = testo.replace("\r\n", "\n")
    c_pulito = _pulisci_prefissi_riga(cerca)
    if not c_pulito.strip():
        return None
    if c_pulito in norm_testo:
        idx = norm_testo.index(c_pulito)
        return idx, idx + len(c_pulito)

    c_norm = c_pulito.strip()
    if c_norm in norm_testo:
        idx = norm_testo.index(c_norm)
        return idx, idx + len(c_norm)

    t_righe = norm_testo.splitlines(keepends=True)
    c_righe = [re.sub(r"\s+", " ", r.strip()) for r in c_pulito.splitlines() if r.strip()]
    if not c_righe:
        return None
    t_nonvuote = [(i, re.sub(r"\s+", " ", r.strip())) for i, r in enumerate(t_righe) if r.strip()]
    k = len(c_righe)
    for j in range(len(t_nonvuote) - k + 1):
        if all(t_nonvuote[j + p][1] == c_righe[p] for p in range(k)):
            i0 = t_nonvuote[j][0]
            i1 = t_nonvuote[j + k - 1][0]
            start_off = sum(len(t_righe[u]) for u in range(i0))
            end_off = sum(len(t_righe[u]) for u in range(i1 + 1))
            if norm_testo[end_off - 1:end_off] == "\n":
                end_off -= 1
            return start_off, end_off
    return None


def applica_sostituisci_sicuro(cartella, nome_relativo, cerca, con):
    pulito, dest = percorso_sicuro(cartella, nome_relativo)
    if not os.path.isfile(dest):
        raise FileNotFoundError("File da modificare non trovato: " + pulito)
    with open(dest, "r", encoding="utf-8", errors="replace") as f:
        testo = f.read().replace("\r\n", "\n")
    pos = _trova_sostituzione(testo, cerca)
    if pos is None:
        raise ValueError("Testo da sostituire non trovato in " + pulito)
    con_pulito = _pulisci_prefissi_riga(con)
    a, b = pos
    nuovo = testo[:a] + con_pulito + testo[b:]
    return salva_file_sicuro(cartella, pulito, nuovo)


def applica_modifica_righe_sicura(cartella, nome_relativo, da, a, nuovo_blocco):
    pulito, dest = percorso_sicuro(cartella, nome_relativo)
    if not os.path.isfile(dest):
        raise FileNotFoundError("File da modificare non trovato: " + pulito)
    with open(dest, "r", encoding="utf-8", errors="replace") as f:
        righe = f.read().splitlines()
    da_i = max(1, int(da))
    a_i = min(len(righe), int(a))
    if da_i > a_i or da_i > len(righe):
        raise ValueError("Intervallo righe non valido (%d..%d) su %s" % (da_i, a_i, pulito))
    nuove = nuovo_blocco.splitlines() if nuovo_blocco else []
    risultato = "\n".join(righe[:da_i - 1] + nuove + righe[a_i:]) + "\n"
    return salva_file_sicuro(cartella, pulito, risultato)


def elimina_file_sicuro(cartella, nome_relativo):
    pulito, dest = percorso_sicuro(cartella, nome_relativo)
    if os.path.isfile(dest):
        os.remove(dest)
        return pulito
    return None


def elimina_cartella_sicura(nome_progetto, sottocartella=""):
    nome = valida_nome_progetto(nome_progetto)
    radice_reale = os.path.realpath(RADICE_PROGETTI)
    cart_proj = dir_progetto(nome, crea=False)
    sub = (sottocartella or "").replace("\\", "/").strip().strip("/")
    if sub:
        pulito, dest = percorso_sicuro(cart_proj, sub)
        if os.path.realpath(dest) == os.path.realpath(cart_proj):
            raise ValueError("Usa il campo vuoto per eliminare l'intero progetto.")
        if not os.path.isdir(dest):
            raise FileNotFoundError("Sottocartella non trovata: " + pulito)
        shutil.rmtree(dest)
        return nome + "/" + pulito
    if os.path.dirname(os.path.realpath(cart_proj)) != radice_reale:
        raise ValueError("Percorso fuori da ~/dnl/progetti bloccato.")
    shutil.rmtree(cart_proj)
    rimasti = [
        d for d in os.listdir(radice_reale)
        if NOME_PROGETTO_RE.fullmatch(d) and os.path.isdir(os.path.join(radice_reale, d))
    ]
    if not rimasti:
        dir_progetto("primo_progetto", crea=True)
    return nome


def _parte_fuori_think(testo):
    if "</think>" in testo:
        return testo.split("</think>", 1)[1]
    if "<think>" in testo:
        return ""
    return testo


def estrai_azioni(testo):
    """Estrae file completi, patch <sostituisci>/<modifica> e <elimina> (ignorando bozze dentro <think>)."""
    testo_op = _parte_fuori_think(testo)
    scrivi = []
    sostituzioni = []
    modifiche_righe = []
    elimina = []

    for m in re.finditer(r'<elimina\s+path=["\']([^"\']+)["\']\s*/?>', testo_op, re.IGNORECASE):
        elimina.append(m.group(1).strip())

    for m in re.finditer(
        r'<sostituisci\s+path=["\']([^"\']+)["\']\s*>\s*<cerca>([\s\S]*?)</cerca>\s*<con>([\s\S]*?)</con>\s*</sostituisci>',
        testo_op,
        re.IGNORECASE,
    ):
        sostituzioni.append((m.group(1).strip(), m.group(2).strip("\r\n"), m.group(3).strip("\r\n")))

    for m in re.finditer(
        r'<modifica\s+path=["\']([^"\']+)["\']\s+da=["\']?(\d+)["\']?\s+a=["\']?(\d+)["\']?\s*>\n?([\s\S]*?)</modifica>',
        testo_op,
        re.IGNORECASE,
    ):
        modifiche_righe.append((m.group(1).strip(), int(m.group(2)), int(m.group(3)), m.group(4).strip("\r\n")))

    for m in re.finditer(r'<file\s+path=["\']([^"\']+)["\']\s*>\n?([\s\S]*?)</file>', testo_op, re.IGNORECASE):
        scrivi.append((m.group(1).strip(), m.group(2).strip("\r\n") + "\n"))
    if scrivi or sostituzioni or modifiche_righe or elimina:
        return scrivi, sostituzioni, modifiche_righe, elimina

    for m in re.finditer(
        r"(?:^|\n)(?:#+\s*)?(?:FILE|File)\s*:\s*([^\n`]+)\n+```[^\n]*\n([\s\S]*?)```",
        testo_op,
    ):
        scrivi.append((m.group(1).strip(), m.group(2).rstrip() + "\n"))
    if scrivi:
        return scrivi, sostituzioni, modifiche_righe, elimina

    usati = set()
    for m in re.finditer(r"```([a-zA-Z0-9_+#-]+)\s*\n([\s\S]*?)```", testo_op):
        ling = m.group(1).lower()
        default_nome = ESTENSIONI_FALLBACK.get(ling)
        if default_nome and default_nome not in usati:
            usati.add(default_nome)
            scrivi.append((default_nome, m.group(2).rstrip() + "\n"))
    return scrivi, sostituzioni, modifiche_righe, elimina


def estrai_letture(testo):
    testo_op = _parte_fuori_think(testo)
    letture = []
    ricerche = []
    for m in re.finditer(r'<leggi\s+([^/>]+)/?>', testo_op, re.IGNORECASE):
        attrs = m.group(1)
        pm = re.search(r'path=["\']([^"\']+)["\']', attrs, re.IGNORECASE)
        if not pm:
            continue
        path = pm.group(1).strip()
        sm = re.search(r'(?:simbolo|blocco)=["\']([^"\']+)["\']', attrs, re.IGNORECASE)
        dm = re.search(r'da=["\']?(\d+)["\']?', attrs, re.IGNORECASE)
        am = re.search(r'a=["\']?(\d+)["\']?', attrs, re.IGNORECASE)
        if sm and not (dm or am):
            letture.append((path, sm.group(1).strip(), None))
        else:
            da = int(dm.group(1)) if dm else 1
            a = int(am.group(1)) if am else 0
            letture.append((path, max(1, da), max(0, a)))
    for m in re.finditer(r'<cerca\s+testo=["\']([^"\']+)["\']\s*/?>', testo_op, re.IGNORECASE):
        t = m.group(1).strip()
        if t:
            ricerche.append(t)
    return letture[:3], ricerche[:2]


def _taglia_righe_per_budget(righe, da, a, max_chars=3800):
    inizio = max(1, da)
    fine_req = min(len(righe), a) if a and a >= inizio else len(righe)
    scelte = []
    tot = 0
    fine_eff = inizio - 1
    for idx in range(inizio, fine_req + 1):
        r = righe[idx - 1]
        costo = len(r) + (1 if scelte else 0)
        if scelte and tot + costo > max_chars:
            break
        scelte.append(r if len(r) <= max_chars else r[:max_chars])
        tot += costo
        fine_eff = idx
    return "\n".join(scelte), inizio, max(inizio, fine_eff)


def esegui_letture_mirate(cartella, letture, ricerche):
    blocchi = []
    note = []
    for nome_rel, arg1, arg2 in letture:
        try:
            pulito, dest = percorso_sicuro(cartella, nome_rel)
            if not os.path.isfile(dest):
                blocchi.append("File non trovato: " + nome_rel)
                continue
            with open(dest, "r", encoding="utf-8", errors="replace") as f:
                righe = f.read().splitlines()
            if isinstance(arg1, str):
                ext = os.path.splitext(pulito)[1].lower()
                blocchi_idx = _indicizza_blocchi_file(righe, ext)
                target_low = arg1.lower()
                trov = [b for b in blocchi_idx if b[0].lower() == target_low or b[0].lower().endswith("." + target_low)]
                if not trov:
                    trov = [b for b in blocchi_idx if target_low in b[0].lower()]
                if trov:
                    _, da, a = trov[0]
                else:
                    da, a = 1, len(righe)
            else:
                da, a = arg1, (arg2 if arg2 else len(righe))

            estratto, inizio, fine_r = _taglia_righe_per_budget(righe, da, a, max_chars=3800)
            blocchi.append('<lettura path="%s" righe="%d..%d" totale="%d">\n%s\n</lettura>' % (
                pulito, inizio, fine_r, len(righe), estratto
            ))
            note.append("%s:%d-%d" % (pulito, inizio, fine_r))
        except Exception as e:
            blocchi.append("Errore lettura %s: %s" % (nome_rel, e))

    for termine in ricerche:
        trovati = []
        ago = termine.lower()
        for item in lista_file_progetto(cartella):
            _, dest = percorso_sicuro(cartella, item["name"])
            try:
                with open(dest, "r", encoding="utf-8", errors="replace") as f:
                    for idx, r in enumerate(f, 1):
                        if ago in r.lower():
                            trovati.append("%s:%d | %s" % (item["name"], idx, r.strip()[:110]))
                            if len(trovati) >= 14:
                                break
            except OSError:
                continue
            if len(trovati) >= 14:
                break
        if trovati:
            blocchi.append('<ricerca testo="%s">\n%s\n</ricerca>' % (termine, "\n".join(trovati)))
        else:
            blocchi.append('<ricerca testo="%s">Nessuna corrispondenza.</ricerca>' % termine)
        note.append("cerca:%s" % termine)
    return "\n\n".join(blocchi), note


def rileva_file_incompleto(testo):
    aperto = list(re.finditer(r'<file\s+path=["\']([^"\']+)["\']\s*>', testo, re.IGNORECASE))
    if aperto:
        ultimo = aperto[-1]
        if "</file>" not in testo[ultimo.end():].lower():
            return ultimo.group(1).strip()
    if testo.count("```") % 2 == 1:
        return "blocco di codice aperto"
    return None


def formatta_chat_pulita(testo, salvati, eliminati):
    pulito = re.sub(
        r'<file\s+path=["\']([^"\']+)["\']\s*>([\s\S]*?)</file>',
        lambda m: "\n[File scritto: %s (%d righe)]\n" % (
            m.group(1).strip(),
            max(1, len(m.group(2).strip().splitlines())),
        ),
        testo,
        flags=re.IGNORECASE,
    )
    pulito = re.sub(
        r'<sostituisci\s+path=["\']([^"\']+)["\']\s*>[\s\S]*?</sostituisci>',
        lambda m: "\n[Modifica mirata applicata: %s]\n" % m.group(1).strip(),
        pulito,
        flags=re.IGNORECASE,
    )
    pulito = re.sub(
        r'<modifica\s+path=["\']([^"\']+)["\'][^>]*>[\s\S]*?</modifica>',
        lambda m: "\n[Righe aggiornate: %s]\n" % m.group(1).strip(),
        pulito,
        flags=re.IGNORECASE,
    )
    pulito = re.sub(
        r'<elimina\s+path=["\']([^"\']+)["\']\s*/?>',
        lambda m: "\n[File eliminato: %s]\n" % m.group(1).strip(),
        pulito,
        flags=re.IGNORECASE,
    )
    pulito = re.sub(r"\n{3,}", "\n\n", pulito).strip()
    if not pulito and (salvati or eliminati):
        parti = []
        if salvati:
            parti.append("Aggiornato su disco: " + ", ".join(salvati) + ".")
        if eliminati:
            parti.append("Eliminato: " + ", ".join(eliminati) + ".")
        return " ".join(parti)
    return pulito


def verifica_file_progetto(cartella, nomi_scritti):
    errori = []
    verificati = []
    for fn in nomi_scritti:
        _, dest = percorso_sicuro(cartella, fn)
        ext = os.path.splitext(fn)[1].lower()
        if ext == ".py":
            p = subprocess.run([sys.executable, "-m", "py_compile", dest], capture_output=True, text=True, timeout=5)
            verificati.append(fn)
            if p.returncode != 0:
                errori.append((p.stderr or p.stdout or "Errore sintassi in " + fn).strip())
        elif ext == ".json":
            verificati.append(fn)
            try:
                with open(dest, "r", encoding="utf-8") as f:
                    json.load(f)
            except Exception as e:
                errori.append("JSON non valido in %s: %s" % (fn, e))
        elif ext in (".js", ".mjs") and shutil.which("node"):
            verificati.append(fn)
            p = subprocess.run(["node", "--check", dest], capture_output=True, text=True, timeout=5)
            if p.returncode != 0:
                errori.append((p.stderr or p.stdout or "Errore JS in " + fn).strip())
        elif ext in (".c", ".cpp", ".cc"):
            comp = shutil.which("clang++" if ext != ".c" else "clang") or shutil.which("g++" if ext != ".c" else "gcc")
            if comp:
                verificati.append(fn)
                p = subprocess.run([comp, "-fsyntax-only", dest], capture_output=True, text=True, timeout=5)
                if p.returncode != 0:
                    errori.append((p.stderr or p.stdout or "Errore C/C++ in " + fn).strip())
        elif ext == ".sh" and shutil.which("sh"):
            verificati.append(fn)
            p = subprocess.run(["sh", "-n", dest], capture_output=True, text=True, timeout=5)
            if p.returncode != 0:
                errori.append((p.stderr or p.stdout or "Errore shell in " + fn).strip())

    if errori:
        return False, "Errori rilevati:\n" + "\n".join(errori)
    if verificati:
        return True, "Controllo sintassi superato (" + ", ".join(verificati) + ")."
    return True, ""


def esegui_file_sicuro(cartella, nome_relativo, modo="esegui"):
    _, dest = percorso_sicuro(cartella, nome_relativo)
    if not os.path.isfile(dest):
        raise FileNotFoundError("File non trovato: " + nome_relativo)
    ext = os.path.splitext(nome_relativo)[1].lower()
    t0 = time.perf_counter()

    if modo == "verifica":
        if ext in (".html", ".htm"):
            with open(dest, "r", encoding="utf-8", errors="replace") as f:
                txt = f.read()
            if not txt.strip():
                return 1, time.perf_counter() - t0, "File HTML vuoto."
            return 0, time.perf_counter() - t0, "HTML presente (%d caratteri). Apri Anteprima live per testarlo." % len(txt)
        ok, msg = verifica_file_progetto(cartella, [nome_relativo])
        return (0 if ok else 1), time.perf_counter() - t0, (msg or "Nessun controllore locale per " + ext)

    try:
        if ext == ".py":
            cmd = [sys.executable, dest]
        elif ext in (".js", ".mjs"):
            node = shutil.which("node")
            if not node:
                return 1, 0.0, "Node.js non installato in Termux (scrivi: pkg install nodejs)."
            cmd = [node, dest]
        elif ext in (".c", ".cpp", ".cc"):
            comp = shutil.which("clang++" if ext != ".c" else "clang") or shutil.which("g++" if ext != ".c" else "gcc")
            if not comp:
                return 1, 0.0, "Compilatore C/C++ non trovato (scrivi: pkg install clang)."
            with tempfile.TemporaryDirectory() as tmpd:
                exe = os.path.join(tmpd, "prog_test")
                c_res = subprocess.run([comp, "-O2", dest, "-o", exe], cwd=cartella, capture_output=True, text=True, timeout=10)
                if c_res.returncode != 0:
                    return c_res.returncode, time.perf_counter() - t0, (c_res.stderr or c_res.stdout).strip()
                r_res = subprocess.run([exe], cwd=cartella, capture_output=True, text=True, timeout=TIMEOUT_ESECUZIONE_S)
                out = (r_res.stdout or "") + (("\n[stderr]\n" + r_res.stderr) if r_res.stderr else "")
                return r_res.returncode, time.perf_counter() - t0, out.strip()
        else:
            raise ValueError("Esecuzione diretta non supportata per %s (usa Verifica o Anteprima HTML)." % ext)

        p = subprocess.run(cmd, cwd=cartella, capture_output=True, text=True, timeout=TIMEOUT_ESECUZIONE_S)
        out = (p.stdout or "") + (("\n[stderr]\n" + p.stderr) if p.stderr else "")
        return p.returncode, time.perf_counter() - t0, out.strip()
    except subprocess.TimeoutExpired:
        return -1, time.perf_counter() - t0, "Fermato automaticamente: superato il limite di %.0f secondi." % TIMEOUT_ESECUZIONE_S


def decodifica_sicura(tok, ids):
    try:
        return tok.decodifica(ids)
    except Exception:
        if df is not None:
            return df.testo_sicuro(tok, ids)
        return "".join(str(x) for x in ids)


def e_comando_continua(testo):
    t = re.sub(r"[.!\s]+$", "", testo.strip().lower())
    return t in ("continua", "prosegui", "vai avanti", "continua pure", "finisci")


def _conta_parentesi_linea(riga, in_blocco_commento):
    delta = 0
    aperta = False
    n = len(riga)
    i = 0
    quote = ""
    while i < n:
        ch = riga[i]
        nxt = riga[i + 1] if i + 1 < n else ""
        if in_blocco_commento:
            if ch == "*" and nxt == "/":
                in_blocco_commento = False
                i += 2
                continue
            i += 1
            continue
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = ""
            i += 1
            continue
        if ch == "/" and nxt == "/":
            break
        if ch == "/" and nxt == "*":
            in_blocco_commento = True
            i += 2
            continue
        if ch in ('"', "'", chr(96)):
            quote = ch
            i += 1
            continue
        if ch == "{":
            delta += 1
            aperta = True
        elif ch == "}":
            delta -= 1
        i += 1
    return delta, aperta, in_blocco_commento


def _nome_blocco_graffe(riga, ext):
    s = riga.strip()
    if not s or s.startswith(("//", "/*", "*", "}")):
        return None
    if ext == ".css":
        m = re.match(r"^([.#@]?[a-zA-Z0-9_.*,: >+~\[\]()=-]+?)\s*\{", s)
        return m.group(1).strip() if m else None
    if ext in (".js", ".mjs", ".ts", ".tsx", ".jsx"):
        for pat in (
            r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([a-zA-Z_$][a-zA-Z0-9_$]*)",
            r"^(?:export\s+)?(?:abstract\s+)?class\s+([a-zA-Z_$][a-zA-Z0-9_$]*)",
            r"^(?:export\s+)?(?:const|let|var)\s+([a-zA-Z_$][a-zA-Z0-9_$]*)\s*=\s*(?:async\s*)?(?:\(|[a-zA-Z_$][a-zA-Z0-9_$]*\s*=>|function\b|\{)",
            r"^(?:async\s+)?([a-zA-Z_$][a-zA-Z0-9_$]*)\s*\([^)]*\)\s*\{",
        ):
            m = re.match(pat, s)
            if m and m.group(1) not in ("if", "for", "while", "switch", "catch"):
                return m.group(1)
        return None
    if ext in (".c", ".cpp", ".cc", ".go", ".rs", ".java", ".kt"):
        for pat in (
            r"^(?:pub\s+)?(?:async\s+)?fn\s+([a-zA-Z_][a-zA-Z0-9_]*)",
            r"^func\s+(?:\([^)]*\)\s*)?([a-zA-Z_][a-zA-Z0-9_]*)",
            r"^(?:struct|class|enum|interface)\s+([a-zA-Z_][a-zA-Z0-9_]*)",
            r"^(?:public|private|protected|static|inline|virtual|const|\s)*[a-zA-Z_][a-zA-Z0-9_:*<>\[\]]*\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(",
        ):
            m = re.match(pat, s)
            if m and m.group(1) not in ("if", "for", "while", "switch", "return"):
                return m.group(1)
    return None


def _indicizza_blocchi_file(righe, ext):
    if not righe:
        return []
    blocchi = []
    if ext == ".py":
        try:
            albero = ast.parse("\n".join(righe))
            for nodo in albero.body:
                if isinstance(nodo, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    da = nodo.lineno
                    decs = getattr(nodo, "decorator_list", None) or []
                    if decs:
                        da = min([da] + [d.lineno for d in decs])
                    a = getattr(nodo, "end_lineno", da) or da
                    nome = ("class " + nodo.name) if isinstance(nodo, ast.ClassDef) else nodo.name
                    blocchi.append((nome, da, a))
            if blocchi:
                return blocchi
        except SyntaxError:
            pass
        corrente = None
        for idx, r in enumerate(righe, 1):
            m = re.match(r"^(?:async\s+)?(?:def|class)\s+([a-zA-Z_][a-zA-Z0-9_]*)", r)
            if m:
                if corrente is not None:
                    blocchi.append((corrente[0], corrente[1], idx - 1))
                corrente = (m.group(1), idx)
        if corrente is not None:
            blocchi.append((corrente[0], corrente[1], len(righe)))
        return blocchi

    if ext in (".html", ".htm"):
        for tag in ("head", "style", "body", "script"):
            apri = None
            for idx, r in enumerate(righe, 1):
                rl = r.lower()
                if apri is None and re.search(r"<" + tag + r"\b", rl):
                    apri = idx
                if apri is not None and ("</" + tag + ">") in rl:
                    blocchi.append(("<" + tag + ">", apri, idx))
                    apri = None
        blocchi.sort(key=lambda b: (b[1], b[2]))
        return blocchi

    depth = 0
    in_blk = False
    pila = []
    candidato = None
    for idx, r in enumerate(righe, 1):
        delta, aperta, in_blk = _conta_parentesi_linea(r, in_blk)
        in_contenitore = (depth == 0) or (depth == 1 and pila and pila[-1][3])
        if in_contenitore:
            nome = _nome_blocco_graffe(r, ext)
            if nome:
                e_classe = bool(re.search(r"\b(class|struct|interface|enum)\b", r))
                if aperta:
                    pref = (pila[-1][0] + ".") if pila else ""
                    pila.append((pref + nome, idx, depth, e_classe))
                    candidato = None
                else:
                    candidato = (nome, idx, e_classe)
            elif aperta and candidato is not None:
                pref = (pila[-1][0] + ".") if pila else ""
                pila.append((pref + candidato[0], candidato[1], depth, candidato[2]))
                candidato = None
            elif r.strip() and not r.strip().startswith(("//", "/*")):
                if candidato is not None and idx > candidato[1] + 1:
                    candidato = None
        depth = max(0, depth + delta)
        while pila and depth <= pila[-1][2]:
            nm, da, _, _ = pila.pop()
            blocchi.append((nm, da, idx))
    while pila:
        nm, da, _, _ = pila.pop()
        blocchi.append((nm, da, len(righe)))
    blocchi.sort(key=lambda b: (b[1], b[2]))
    return blocchi


def _scegli_intervallo_intelligente(righe, blocchi, parole_chiave, max_chars=3400):
    testo_intero = "\n".join(righe)
    if len(testo_intero) <= max_chars:
        return 1, len(righe)
    top_blocchi = [b for b in blocchi if "." not in b[0]] or blocchi
    if top_blocchi:
        miglior_pos = 0
        miglior_p = -1
        for pos_b, (nome, da, a) in enumerate(top_blocchi):
            nome_low = nome.lower()
            corpo_low = "\n".join(righe[da - 1:a]).lower()
            punti = 0
            for w in parole_chiave:
                if w in nome_low:
                    punti += 20
                elif w in corpo_low:
                    punti += 4
            if punti > miglior_p:
                miglior_p = punti
                miglior_pos = pos_b

        lo = miglior_pos if miglior_p > 0 else 0
        hi = lo
        da, a = top_blocchi[lo][1], top_blocchi[lo][2]
        while True:
            esteso = False
            if hi + 1 < len(top_blocchi):
                cand_a = top_blocchi[hi + 1][2]
                if len("\n".join(righe[da - 1:cand_a])) <= max_chars:
                    hi += 1
                    a = cand_a
                    esteso = True
            if lo - 1 >= 0:
                cand_da = top_blocchi[lo - 1][1]
                if len("\n".join(righe[cand_da - 1:a])) <= max_chars:
                    lo -= 1
                    da = cand_da
                    esteso = True
            if not esteso:
                break
        return da, a
    _, inizio, fine = _taglia_righe_per_budget(righe, 1, len(righe), max_chars=max_chars)
    return inizio, fine


def _assistant_prefix(pensiero=False):
    if pensiero:
        return "<|im_start|>assistant\n<think>\n"
    return "<|im_start|>assistant\n<think>\n</think>\n\n"


def costruisci_contesto_selettivo(cartella, cronologia, richiesta, file_attivo="", usa_cache_sys=False, pensiero=False, modo_chat="studio", memoria_compatta=""):
    if modo_chat == "chat":
        blocchi = []
        if memoria_compatta:
            blocchi.append("<|im_start|>system\nContesto compattato:\n" + memoria_compatta + "<|im_end|>")
        for ruolo, msg in cronologia[-MAX_TURNI_CRONOLOGIA:]:
            blocchi.append("<|im_start|>%s\n%s<|im_end|>" % (ruolo, msg))
        blocchi.append("<|im_start|>user\n" + richiesta + "<|im_end|>")
        blocchi.append(_assistant_prefix(pensiero=pensiero))
        return "\n".join(blocchi), set()

    files = lista_file_progetto(cartella)
    req_low = richiesta.lower()
    parole = [w for w in re.findall(r"[a-zA-Z0-9_]{3,}", req_low) if w not in ("che", "con", "per", "una", "del", "nel", "file", "fare", "crea")]
    solo_spiegazione = any(k in req_low for k in ("solo chat", "spiegami", "cosa fa", "che cos")) and not any(
        k in req_low for k in ("modifica", "cambia", "aggiungi", "correggi", "crea", "migliora", "colore")
    )

    mappa = []
    candidati = []
    for item in files:
        nome = item["name"]
        _, dest = percorso_sicuro(cartella, nome)
        try:
            with open(dest, "r", encoding="utf-8", errors="replace") as f:
                righe = f.read().splitlines()
        except OSError:
            continue
        ext = os.path.splitext(nome)[1].lower()
        blocchi_idx = _indicizza_blocchi_file(righe, ext)
        sim_lista = ["%s [%d-%d]" % (b[0], b[1], b[2]) for b in blocchi_idx[:18]]
        sim_txt = (" · blocchi: " + ", ".join(sim_lista) + ("..." if len(blocchi_idx) > 18 else "")) if sim_lista else ""
        mappa.append("- %s (%d righe, %d B)%s" % (nome, len(righe), item["bytes"], sim_txt))

        punteggio = 0
        nome_low = nome.lower()
        if nome_low in req_low or os.path.basename(nome_low) in req_low:
            punteggio += 100
        if file_attivo and nome == file_attivo:
            punteggio += 30
        testo_low = "\n".join(righe).lower()
        for w in parole:
            if w in nome_low:
                punti = 15
                punteggio += punti
            elif w in testo_low:
                punteggio += 4
        if ext in (".js", ".py", ".ts", ".c", ".cpp") and punteggio == 0:
            punteggio += 2
        candidati.append((punteggio, len(righe), nome, righe, blocchi_idx))

    candidati.sort(key=lambda x: (-x[0], x[1], x[2]))
    scelti = []
    gia_mostrati = set()
    budget = 1400 if solo_spiegazione else 3600
    max_file_pieni = 1 if len(files) >= 3 or solo_spiegazione else 2
    for punteggio, _, nome, righe, blocchi_idx in candidati[:max_file_pieni]:
        if solo_spiegazione and punteggio < 20 and len(files) > 1:
            continue
        da, a = _scegli_intervallo_intelligente(righe, blocchi_idx, parole, max_chars=3400)
        contenuto_pulito, da_eff, a_eff = _taglia_righe_per_budget(righe, da, a, max_chars=3400)
        blocco = '<file_rilevante path="%s" righe="%d..%d" totale="%d">\n%s\n</file_rilevante>' % (
            nome, da_eff, a_eff, len(righe), contenuto_pulito
        )
        if len(blocco) <= budget or not scelti:
            scelti.append(blocco)
            gia_mostrati.add((nome, da_eff, a_eff))
            budget -= len(blocco)

    if mappa:
        contesto = "Mappa progetto su disco (ogni blocco ha [riga_inizio-riga_fine]):\n" + "\n".join(mappa)
        if scelti:
            contesto += "\n\nDettaglio file/blocchi rilevanti (usa <leggi path=\"...\" simbolo=\"...\" /> o da/a solo per altri blocchi):\n" + "\n".join(scelti)
        contesto += "\n\n"
    else:
        contesto = "Cartella vuota.\n\n"

    blocchi = []
    if not usa_cache_sys:
        blocchi.append("<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>")
    if memoria_compatta:
        blocchi.append("<|im_start|>user\n[Riassunto turni precedenti]\n" + memoria_compatta + "<|im_end|>\n<|im_start|>assistant\nRicevuto, tengo conto del contesto precedente.<|im_end|>")
    for ruolo, msg in cronologia[-MAX_TURNI_CRONOLOGIA:]:
        blocchi.append("<|im_start|>%s\n%s<|im_end|>" % (ruolo, msg))
    blocchi.append("<|im_start|>user\n" + contesto + "Richiesta: " + richiesta + "<|im_end|>")
    blocchi.append(_assistant_prefix(pensiero=pensiero))
    return "\n".join(blocchi), gia_mostrati


def campiona_token(logits_row, generati, temperature=0.0, top_k=20, top_p=0.80, presence_penalty=0.0, repetition_penalty=1.0):
    if temperature <= 0.0:
        return int(np.argmax(logits_row))
    lg = np.asarray(logits_row, dtype=np.float32).copy()
    if generati and (presence_penalty > 0.0 or repetition_penalty > 1.0):
        visti = set(int(t) for t in generati[-128:])
        for tid in visti:
            if 0 <= tid < lg.shape[0]:
                if repetition_penalty > 1.0:
                    if lg[tid] > 0.0:
                        lg[tid] /= repetition_penalty
                    else:
                        lg[tid] *= repetition_penalty
                if presence_penalty > 0.0:
                    lg[tid] -= presence_penalty
    k = min(max(1, int(top_k)), lg.shape[0])
    idx = np.argpartition(lg, -k)[-k:]
    vals = lg[idx] / float(temperature)
    vals -= np.max(vals)
    probs = np.exp(vals)
    s = float(np.sum(probs))
    if not (s > 0.0) or not np.isfinite(s):
        return int(idx[int(np.argmax(vals))])
    probs /= s
    order = np.argsort(-probs)
    idx = idx[order]
    probs = probs[order]
    if 0.0 < top_p < 1.0:
        csum = np.cumsum(probs)
        keep = int(np.searchsorted(csum, top_p)) + 1
        keep = max(1, min(keep, len(probs)))
        idx = idx[:keep]
        probs = probs[:keep]
        probs /= float(np.sum(probs))
    return int(np.random.choice(idx, p=probs))


def _passo_motore(motore, ids):
    if hasattr(motore, "passo_tutti"):
        return motore.passo_tutti(ids)
    return [motore.passo(ids)]


def _richiede_scomposizione(richiesta, modo_task="auto"):
    if modo_task == "singolo":
        return False
    if modo_task == "multi":
        return True
    r = richiesta.strip().lower()
    if len(r) < 42 or e_comando_continua(r):
        return False
    if any(k in r for k in ("solo chat", "spiegami", "cosa fa", "che cos", "come ti chiami")):
        return False
    indizi = 0
    for kw in ("html", "css", "js", "javascript", "touch", "android", "pc", "tastiera", "grafica", "gameplay", "multi-file", "separat", "più file", "piu file", " e anche ", " con anche "):
        if kw in r:
            indizi += 1
    if r.count(",") >= 2 or " e poi " in r:
        indizi += 1
    return indizi >= 3


class StatoStudio:
    def __init__(self, modello_id, motore, tok, fine, fissi_gb=5.0):
        self.modello_attivo = modello_id
        self.fissi_gb = fissi_gb
        self.motore = motore
        self.tok = tok
        self.fine = fine
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.occupato = False
        self.stato_testo = "Pronto"
        self.testo_live = ""
        self.testo_chat = ""
        self.prefill_sec = 0.0
        self.token_scritti = 0
        self.sec_per_tok = 0.0
        self.file_scritti = []
        self.file_eliminati = []
        self.esito_verifica = ""
        self.verifica_ok = True
        self.errore = ""
        self.fermato = False
        self.incompleto = False
        self.avviso_incompleto = ""
        self.cronologia = []
        self._memoria_compatta = []
        self._cont_stato = None
        self._kv_sistema = None
        self._prepara_cache_sistema()

    def _compatta_cronologia(self):
        while len(self.cronologia) > MAX_TURNI_CRONOLOGIA:
            ruolo, msg = self.cronologia.pop(0)
            breve = re.sub(r"\s+", " ", (msg or "")).strip()[:110]
            if breve:
                self._memoria_compatta.append(("%s: %s" % ("U" if ruolo == "user" else "A", breve)))
        while self._memoria_compatta and sum(len(x) + 1 for x in self._memoria_compatta) > MAX_COMPACT_CHARS:
            self._memoria_compatta.pop(0)

    def _testo_memoria_compatta(self):
        return "\n".join(self._memoria_compatta)

    def _prepara_cache_sistema(self):
        self._kv_sistema = None
        if self.motore is None or getattr(self.motore, "disabilita_cache_sys", False) or not hasattr(self.motore, "scatta_foto"):
            return
        try:
            pref = "<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n"
            ids = self.tok.codifica(pref)
            self.motore.azzera()
            if getattr(self.motore, "preferisce_batch_unico", False):
                _passo_motore(self.motore, ids)
            else:
                for k in range(0, len(ids), 48):
                    _passo_motore(self.motore, ids[k:k + 48])
            self._kv_sistema = self.motore.scatta_foto(includi_kv=True)
            self.motore.azzera()
        except Exception:
            self._kv_sistema = None
            self.motore.azzera()

    def azzera_chat(self):
        with self.lock:
            self.cronologia = []
            self._memoria_compatta = []
            self._cont_stato = None
            self.incompleto = False
            self.avviso_incompleto = ""
            if self.motore is not None:
                self.motore.azzera()

    def istantanea(self):
        avail_mb = 0.0
        rss_mb = 0.0
        try:
            with open("/proc/meminfo") as mf:
                for line in mf:
                    if line.startswith("MemAvailable:"):
                        avail_mb = int(line.split()[1]) / 1024.0
                        break
        except Exception:
            pass
        try:
            with open("/proc/self/status") as sf:
                for line in sf:
                    if line.startswith("VmRSS:"):
                        rss_mb = int(line.split()[1]) / 1024.0
                        break
        except Exception:
            pass
        with self.lock:
            kv = getattr(self.motore, "letti", 0) if self.motore is not None else 0
            return {
                "modello_attivo": self.modello_attivo,
                "kv_token": kv,
                "rss_mb": rss_mb,
                "mem_avail_mb": avail_mb,
                "occupato": self.occupato,
                "stato_testo": self.stato_testo,
                "testo_live": self.testo_live,
                "testo_chat": self.testo_chat,
                "prefill_sec": self.prefill_sec,
                "token_scritti": self.token_scritti,
                "sec_per_tok": self.sec_per_tok,
                "file_scritti": list(self.file_scritti),
                "file_eliminati": list(self.file_eliminati),
                "esito_verifica": self.esito_verifica,
                "verifica_ok": self.verifica_ok,
                "errore": self.errore,
                "fermato": self.fermato,
                "incompleto": self.incompleto,
                "avviso_incompleto": self.avviso_incompleto,
            }

    def avvia_cambio_modello(self, modello_id):
        with self.lock:
            if self.occupato:
                raise RuntimeError("Attendi la fine o premi Ferma prima di cambiare modello.")
            self.occupato = True
            self.errore = ""
            self.incompleto = False
            self._cont_stato = None
            self._kv_sistema = None
            self.file_scritti = []
            self.file_eliminati = []
            self.testo_live = ""
            self.testo_chat = ""
            self.prefill_sec = 0.0
            self.stato_testo = "Carico " + modello_id.upper() + "..."

        th = threading.Thread(target=self._worker_modello, args=(modello_id,), daemon=True)
        th.start()

    def _worker_modello(self, modello_id):
        try:
            with self.lock:
                self.motore = None
            gc.collect()
            mot, tok, fine = carica_motore_per_id(modello_id, self.fissi_gb)
            with self.lock:
                self.motore = mot
                self.tok = tok
                self.fine = fine
                self.modello_attivo = modello_id
                self._prepara_cache_sistema()
                self.stato_testo = "Pronto"
                self.occupato = False
        except Exception as e:
            with self.lock:
                self.errore = str(e)
                self.stato_testo = "Errore"
                self.occupato = False

    def esegui_diagnostica(self):
        with self.lock:
            if self.occupato:
                raise RuntimeError("Attendi la fine del lavoro corrente.")
            if self.motore is None:
                raise RuntimeError("Nessun modello caricato.")
            self.occupato = True
            self.stato_testo = "Diagnostica Vision + MTP..."
        try:
            sp = _spazio_disco_info()
            if hasattr(self.motore, "esegui_diagnostica"):
                rep = self.motore.esegui_diagnostica()
            else:
                rep = "Modello attivo: %s (solo testo, kv_token=%s)." % (self.modello_attivo.upper(), getattr(self.motore, "letti", 0))
            rep += "\n[DISCO] %.1f GB liberi su %.1f GB" % (sp["liberi_gb"], sp["totali_gb"])
            return rep
        finally:
            with self.lock:
                self.occupato = False
                self.stato_testo = "Pronto"

    def avvia_generazione(self, progetto, richiesta, max_token, file_attivo="", modo_task="auto", modo_chat="studio", pensiero=False, usa_ple=True, media=None):
        cartella = dir_progetto(progetto, crea=False)
        if not media and e_comando_continua(richiesta) and self._cont_stato is not None and self._cont_stato["cartella"] == cartella:
            return self.avvia_continuazione(progetto, max_token)

        with self.lock:
            if self.occupato:
                raise RuntimeError("Il modello sta già lavorando: premi Ferma o attendi.")
            if self.motore is None:
                raise RuntimeError("Nessun modello caricato al momento.")
            if media and not hasattr(self.motore, "prepara_media"):
                raise RuntimeError("Foto e Video sono supportati solo con Qwen4-35B-A3B selezionato.")
            self.occupato = True
            self.stop_event.clear()
            self._cont_stato = None
            self.stato_testo = "Preparo contesto..."
            self.testo_live = ""
            self.testo_chat = ""
            self.prefill_sec = 0.0
            self.token_scritti = 0
            self.sec_per_tok = 0.0
            self.file_scritti = []
            self.file_eliminati = []
            self.esito_verifica = ""
            self.verifica_ok = True
            self.errore = ""
            self.fermato = False
            self.incompleto = False
            self.avviso_incompleto = ""
            if hasattr(self.motore, "usa_ple"):
                self.motore.usa_ple = bool(usa_ple)

        th = threading.Thread(
            target=self._worker,
            args=(cartella, richiesta, max(16, min(4096, int(max_token))), False, file_attivo, modo_task, modo_chat, bool(pensiero), media or []),
            daemon=True,
        )
        th.start()

    def avvia_continuazione(self, progetto, max_token):
        cartella = dir_progetto(progetto, crea=False)
        with self.lock:
            if self.occupato:
                raise RuntimeError("Il modello sta già lavorando.")
            if self._cont_stato is None or self._cont_stato["cartella"] != cartella:
                raise RuntimeError("Nessuna risposta precedente da continuare per questo progetto.")
            self.occupato = True
            self.stop_event.clear()
            self.stato_testo = "Riprendo dalla memoria..."
            self.errore = ""
            self.fermato = False
            self.incompleto = False
            self.avviso_incompleto = ""
            self.file_scritti = []
            self.file_eliminati = []
            self.esito_verifica = ""
            self.verifica_ok = True

        cs = self._cont_stato
        th = threading.Thread(
            target=self._worker,
            args=(cartella, cs["richiesta"], max(16, min(4096, int(max_token))), True, "", "singolo", cs.get("modo_chat", "chat"), cs.get("pensiero", False), []),
            daemon=True,
        )
        th.start()

    def _prefill_chunk(self, ids, prefisso_stato="", vision_items=None):
        t0 = time.perf_counter()
        if getattr(self.motore, "preferisce_batch_unico", False) and hasattr(self.motore, "passo_multimodale"):
            def _pcb(cur_l, tot_l):
                self.stato_testo = "%sLeggo %d tok (strato %d/%d)..." % (prefisso_stato, len(ids), cur_l, tot_l)
            logits = self.motore.passo_multimodale(
                ids,
                vision_items=vision_items,
                progress_cb=_pcb,
                stop_cb=self.stop_event.is_set,
            )
            if logits is None or self.stop_event.is_set():
                self.fermato = True
                return None
            self.prefill_sec = time.perf_counter() - t0
            return logits

        tot_pre = len(ids)
        last_logits = None
        for k in range(0, tot_pre, 48):
            if self.stop_event.is_set():
                self.fermato = True
                return None
            chunk = ids[k:k + 48]
            self.stato_testo = "%sLeggo (%d/%d token)..." % (prefisso_stato, min(k + 48, tot_pre), tot_pre)
            last_logits = _passo_motore(self.motore, chunk)
        self.prefill_sec = time.perf_counter() - t0
        return last_logits

    def _pianifica_task(self, cartella, richiesta):
        files = lista_file_progetto(cartella)
        nomi = ", ".join(f["name"] for f in files[:12]) if files else "cartella vuota"
        prompt_piano = (
            "<|im_start|>system\n"
            "Sei un pianificatore compatto. Dividi richieste complesse in massimo 4 sotto-task sequenziali brevi e indipendenti su file (es. 1: HTML+CSS, 2: JS logica, 3: controlli touch/PC). "
            "Se basta 1 solo passo rispondi SOLO <singolo />. Altrimenti rispondi SOLO con:\n"
            "<piano><task>...</task><task>...</task></piano><|im_end|>\n"
            "<|im_start|>user\nFile attuali: " + nomi + "\nRichiesta: " + richiesta + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n\n"
        )
        ids = self.tok.codifica(prompt_piano)
        self.motore.azzera()
        pre_lg = self._prefill_chunk(ids[:-1], prefisso_stato="Piano: ")
        if pre_lg is None:
            self.motore.azzera()
            return []
        corrente = ids[-1]
        scritti = []
        t0 = time.perf_counter()
        for _ in range(160):
            if self.stop_event.is_set():
                self.fermato = True
                break
            logits = _passo_motore(self.motore, [corrente])
            scelto = int(np.argmax(logits[0]))
            if scelto in self.fine:
                break
            scritti.append(scelto)
            corrente = scelto
            self.token_scritti = len(scritti)
            self.sec_per_tok = (time.perf_counter() - t0) / max(1, len(scritti))
            self.stato_testo = "Pianifico task (%d tok)..." % len(scritti)
            txt = decodifica_sicura(self.tok, scritti)
            if not txt.endswith("\ufffd"):
                self.testo_live = txt
                low = txt.lower()
                if "</piano>" in low or "<singolo" in low:
                    break
        txt = decodifica_sicura(self.tok, scritti)
        self.motore.azzera()
        if "<singolo" in txt.lower():
            return []
        tasks = [re.sub(r"\s+", " ", m.group(1)).strip() for m in re.finditer(r"<task>([\s\S]*?)</task>", txt, re.IGNORECASE)]
        tasks = [t for t in dict.fromkeys(tasks) if t][:4]
        return tasks if len(tasks) >= 2 else []

    def _esegui_turno_singolo(self, cartella, richiesta, max_token, riprendi, file_attivo="", prefisso_stato="", modo_chat="chat", pensiero=False, media=None):
        gia_letti = set()
        gia_cercati = set()
        first_logits = None

        if riprendi and self._cont_stato is not None:
            scritti = list(self._cont_stato["scritti"])
            corrente = self._cont_stato["corrente"]
            live_prefix = "<think>\n" if pensiero else ""
        else:
            vision_items = None
            if media and hasattr(self.motore, "prepara_media"):
                import motore_qwen4 as mq
                self.stato_testo = "Codifico Foto/Video (Vision Encoder)..."
                vision_items, vision_specs = self.motore.prepara_media(
                    media,
                    progress_cb=lambda m: setattr(self, "stato_testo", m),
                )
                eng = self.motore.engine
                self.motore.azzera()
                numeri = mq.build_multimodal_user_tokens(
                    self.motore.tok_raw,
                    richiesta,
                    vision_specs,
                    think=pensiero,
                    vis_start=eng.vis_start_id,
                    vis_end=eng.vis_end_id,
                    img_pad=eng.image_pad_id,
                    vid_pad=eng.video_pad_id,
                )
            else:
                usa_cache = (modo_chat == "studio") and (self._kv_sistema is not None)
                prompt, gia_mostrati = costruisci_contesto_selettivo(
                    cartella, self.cronologia, richiesta,
                    file_attivo=file_attivo,
                    usa_cache_sys=usa_cache,
                    pensiero=pensiero,
                    modo_chat=modo_chat,
                    memoria_compatta=self._testo_memoria_compatta(),
                )
                gia_letti.update(gia_mostrati)
                numeri = self.tok.codifica(prompt)
                if usa_cache:
                    self.motore.ripristina_foto(self._kv_sistema)
                    prefisso_stato = (prefisso_stato + "Cache KV sys OK · ") if prefisso_stato else "Cache KV sys OK · "
                else:
                    self.motore.azzera()

            live_prefix = "<think>\n" if pensiero else ""
            if getattr(self.motore, "preferisce_batch_unico", False):
                first_logits = self._prefill_chunk(numeri, prefisso_stato=prefisso_stato, vision_items=vision_items)
                if first_logits is None:
                    return None
                scritti = []
                corrente = None
            else:
                if self._prefill_chunk(numeri[:-1], prefisso_stato=prefisso_stato) is None:
                    return None
                scritti = []
                corrente = numeri[-1]

        t_gen = time.perf_counter()
        nuovi_n = 0
        finito_naturale = False
        ripetuto = False
        giri_lettura = 0
        testo_finale = ""
        n_sost_visti = decodifica_sicura(self.tok, scritti).lower().count("</sostituisci>") if riprendi and scritti else 0

        while True:
            pausa_tool = False
            for idx in range(max_token):
                if self.stop_event.is_set():
                    self.fermato = True
                    break
                if first_logits is not None:
                    logits = first_logits
                    first_logits = None
                else:
                    logits = _passo_motore(self.motore, [corrente])
                if modo_chat == "chat":
                    if pensiero:
                        scelto = campiona_token(
                            logits[0], scritti,
                            temperature=0.8, top_k=20, top_p=0.95,
                            presence_penalty=0.0, repetition_penalty=1.02,
                        )
                    else:
                        scelto = campiona_token(
                            logits[0], scritti,
                            temperature=0.6, top_k=20, top_p=0.80,
                            presence_penalty=1.0, repetition_penalty=1.05,
                        )
                else:
                    scelto = int(np.argmax(logits[0]))
                if scelto in self.fine:
                    finito_naturale = True
                    break
                scritti.append(scelto)
                corrente = scelto
                nuovi_n += 1
                dt = time.perf_counter() - t_gen
                self.token_scritti = len(scritti)
                self.sec_per_tok = dt / max(1, nuovi_n - 1 if getattr(self.motore, "preferisce_batch_unico", False) and nuovi_n > 1 else nuovi_n)
                self.stato_testo = (
                    "%sScrivo (%d tok · +%d)" % (prefisso_stato, len(scritti), idx + 1)
                    if riprendi else
                    "%sScrivo (%d tok · %.0f%%)" % (prefisso_stato, len(scritti), ((idx + 1) * 100.0) / max_token)
                )
                testo_raw = live_prefix + decodifica_sicura(self.tok, scritti)
                if not testo_raw.endswith("\ufffd"):
                    self.testo_live = testo_raw

                    if modo_chat == "studio" and giri_lettura < 3 and ">" in testo_raw[-4:]:
                        a_scr, a_sos, a_rig, a_el = estrai_azioni(testo_raw)
                        if not (a_scr or a_sos or a_rig or a_el):
                            let_t, ric_t = estrai_letture(testo_raw)
                            nuove_l = [x for x in let_t if x not in gia_letti]
                            nuove_r = [x for x in ric_t if x not in gia_cercati]
                            if nuove_l or nuove_r:
                                pausa_tool = True
                                break

                    if modo_chat == "studio" and "</sostituisci>" in testo_raw[-32:].lower():
                        n_chiusi = testo_raw.lower().count("</sostituisci>")
                        if n_chiusi > n_sost_visti:
                            n_sost_visti = n_chiusi
                            _, s_chk, _, _ = estrai_azioni(testo_raw)
                            if len(s_chk) >= 4:
                                ripetuto = True
                                break
                            mancati = 0
                            for fn_chk, cerca_chk, _ in s_chk:
                                try:
                                    _, p_chk = percorso_sicuro(cartella, fn_chk)
                                    if not os.path.isfile(p_chk):
                                        mancati += 1
                                    else:
                                        with open(p_chk, "r", encoding="utf-8", errors="replace") as fchk:
                                            if _trova_sostituzione(fchk.read(), cerca_chk) is None:
                                                mancati += 1
                                except Exception:
                                    mancati += 1
                            if mancati >= 2:
                                ripetuto = True
                                break

                n_sc = len(scritti)
                if n_sc >= 48:
                    coda = scritti[-16:]
                    if scritti[-32:-16] == coda and scritti[-48:-32] == coda:
                        ripetuto = True
                        break
                if n_sc >= 96 and scritti[-48:] == scritti[-96:-48]:
                    ripetuto = True
                    break
                if n_sc >= 128 and scritti[-64:] == scritti[-128:-64]:
                    ripetuto = True
                    break

            testo_finale = live_prefix + decodifica_sicura(self.tok, scritti)
            self.testo_live = testo_finale
            if modo_chat == "studio":
                azioni_scrivi, azioni_sost, azioni_righe, azioni_elimina = estrai_azioni(testo_finale)
                ha_modifiche = bool(azioni_scrivi or azioni_sost or azioni_righe or azioni_elimina)
                letture, ricerche = estrai_letture(testo_finale)
                nuove_l = [x for x in letture if x not in gia_letti]
                nuove_r = [x for x in ricerche if x not in gia_cercati]
            else:
                azioni_scrivi, azioni_sost, azioni_righe, azioni_elimina = [], [], [], []
                ha_modifiche = False
                nuove_l, nuove_r = [], []

            if modo_chat == "studio" and (pausa_tool or finito_naturale) and not ha_modifiche and (nuove_l or nuove_r) and giri_lettura < 3 and not self.stop_event.is_set():
                giri_lettura += 1
                gia_letti.update(nuove_l)
                gia_cercati.update(nuove_r)
                osservazione, note_let = esegui_letture_mirate(cartella, nuove_l, nuove_r)
                self.stato_testo = "%sLettura mirata (%s)..." % (prefisso_stato, ", ".join(note_let))
                seguito = (
                    "<|im_end|>\n<|im_start|>user\nContenuto richiesto:\n"
                    + osservazione
                    + "\nOra hai il codice: NON ripetere <leggi>, applica subito <sostituisci> o <file> oppure rispondi.<|im_end|>\n"
                    + _assistant_prefix(pensiero=pensiero)
                )
                seg_ids = ([corrente] if (pausa_tool and corrente is not None) else []) + self.tok.codifica(seguito)
                if getattr(self.motore, "preferisce_batch_unico", False):
                    first_logits = self._prefill_chunk(seg_ids, prefisso_stato=prefisso_stato)
                    if first_logits is None:
                        break
                    corrente = None
                else:
                    if self._prefill_chunk(seg_ids[:-1], prefisso_stato=prefisso_stato) is None:
                        break
                    corrente = seg_ids[-1]
                scritti = []
                n_sost_visti = 0
                finito_naturale = False
                continue
            break

        salvati = []
        avvisi_patch = []
        for nome_file, contenuto in azioni_scrivi:
            salvati.append(salva_file_sicuro(cartella, nome_file, contenuto))
        for nome_file, cerca, con in azioni_sost:
            try:
                salvati.append(applica_sostituisci_sicuro(cartella, nome_file, cerca, con))
            except Exception as pe:
                avvisi_patch.append(str(pe))
        for nome_file, da, a, blocco in azioni_righe:
            try:
                salvati.append(applica_modifica_righe_sicura(cartella, nome_file, da, a, blocco))
            except Exception as pe:
                avvisi_patch.append(str(pe))

        salvati = list(dict.fromkeys(salvati))
        eliminati = []
        for nome_del in azioni_elimina:
            res = elimina_file_sicuro(cartella, nome_del)
            if res:
                eliminati.append(res)

        return {
            "testo_finale": testo_finale,
            "salvati": salvati,
            "eliminati": eliminati,
            "avvisi_patch": avvisi_patch,
            "finito_naturale": finito_naturale,
            "ripetuto": ripetuto,
            "scritti": scritti,
            "corrente": corrente,
        }

    def _worker(self, cartella, richiesta, max_token, riprendi, file_attivo="", modo_task="auto", modo_chat="studio", pensiero=False, media=None):
        try:
            tasks = []
            if not riprendi and modo_chat == "studio" and not media and _richiede_scomposizione(richiesta, modo_task):
                tasks = self._pianifica_task(cartella, richiesta)

            if len(tasks) >= 2:
                salvati_tot = []
                eliminati_tot = []
                avvisi_tot = []
                resoconti = ["Piano eseguito (%d task, RAM azzerata tra un passo e il successivo):" % len(tasks)]
                ripetuto_tot = False
                for idx_t, sub in enumerate(tasks, 1):
                    if self.stop_event.is_set():
                        self.fermato = True
                        break
                    pref = "Task %d/%d · " % (idx_t, len(tasks))
                    prompt_sub = (
                        "Obiettivo generale: %s\nEsegui SOLO il passo %d di %d: %s\n"
                        "Crea o aggiorna solo ciò che serve a questo passo tenendo i collegamenti coerenti con i file già su disco."
                        % (richiesta, idx_t, len(tasks), sub)
                    )
                    esito = self._esegui_turno_singolo(cartella, prompt_sub, max_token, False, file_attivo=file_attivo, prefisso_stato=pref, modo_chat="studio", pensiero=pensiero)
                    if esito is None:
                        break
                    salvati_tot.extend(esito["salvati"])
                    eliminati_tot.extend(esito["eliminati"])
                    avvisi_tot.extend(esito["avvisi_patch"])
                    if esito["ripetuto"]:
                        ripetuto_tot = True
                    nota_step = formatta_chat_pulita(esito["testo_finale"], esito["salvati"], esito["eliminati"])
                    resoconti.append("%d) %s -> %s" % (idx_t, sub, (nota_step.splitlines()[0][:180] if nota_step else "Completato.")))
                    self.cronologia.append(("user", sub[:180]))
                    self.cronologia.append(("assistant", ("Aggiornati: " + ", ".join(esito["salvati"])) if esito["salvati"] else "Passo completato."))
                    self.cronologia = self.cronologia[-MAX_TURNI_CRONOLOGIA:]
                    self.motore.azzera()

                salvati_tot = list(dict.fromkeys(salvati_tot))
                eliminati_tot = list(dict.fromkeys(eliminati_tot))
                ok, msg = verifica_file_progetto(cartella, salvati_tot) if salvati_tot else (True, "")
                if avvisi_tot:
                    ok = False
                    msg = ("\n".join(list(dict.fromkeys(avvisi_tot))) + ("\n" + msg if msg else "")).strip()
                with self.lock:
                    self.file_scritti = salvati_tot
                    self.file_eliminati = eliminati_tot
                    self.verifica_ok = ok
                    self.esito_verifica = msg
                    self.testo_chat = "\n".join(resoconti)
                    self._cont_stato = None
                    self.incompleto = False
                    self.avviso_incompleto = ""
                    self.stato_testo = "Fermato" if self.fermato else ("Fermato (ripetizione)" if ripetuto_tot else "Pronto (RAM libera)")
                    self.occupato = False
                return

            esito = self._esegui_turno_singolo(
                cartella, richiesta, max_token, riprendi,
                file_attivo=file_attivo, modo_chat=modo_chat, pensiero=pensiero, media=media
            )
            if esito is None:
                with self.lock:
                    self.stato_testo = "Fermato"
                    self.occupato = False
                return

            salvati = esito["salvati"]
            eliminati = esito["eliminati"]
            avvisi_patch = esito["avvisi_patch"]
            finito_naturale = esito["finito_naturale"]
            ripetuto = esito["ripetuto"]
            testo_finale = esito["testo_finale"]

            ok, msg = verifica_file_progetto(cartella, salvati) if salvati else (True, "")
            if avvisi_patch:
                ok = False
                avvisi_unici = list(dict.fromkeys(avvisi_patch))
                msg = (
                    "\n".join(avvisi_unici)
                    + "\nSuggerimento: se il modello inventa righe non esatte, chiedi 'Riscrivi app.js completo aggiungendo ...'."
                    + ("\n" + msg if msg else "")
                ).strip()

            chat_pulita = formatta_chat_pulita(testo_finale, salvati, eliminati) if modo_chat == "studio" else testo_finale
            aperto = rileva_file_incompleto(testo_finale) if (modo_chat == "studio" and not (finito_naturale or ripetuto)) else None

            with self.lock:
                self.file_scritti = salvati
                self.file_eliminati = eliminati
                self.verifica_ok = ok
                self.esito_verifica = msg
                self.testo_chat = chat_pulita

                if finito_naturale or ripetuto:
                    self._cont_stato = None
                    self.incompleto = False
                    self.avviso_incompleto = ""
                    if salvati or eliminati:
                        parti_s = []
                        if salvati:
                            parti_s.append("Aggiornati su disco: " + ", ".join(salvati) + ".")
                        if eliminati:
                            parti_s.append("Eliminati: " + ", ".join(eliminati) + ".")
                        nota_sintesi = " ".join(parti_s)
                    else:
                        fuori = _parte_fuori_think(chat_pulita).strip() or chat_pulita
                        nota_sintesi = (fuori.splitlines()[0][:220] if fuori else "Operazione completata.")
                    self.cronologia.append(("user", richiesta[:240]))
                    self.cronologia.append(("assistant", nota_sintesi))
                    self._compatta_cronologia()
                    self.motore.azzera()
                    self.stato_testo = "Fermato (ripetizione)" if ripetuto else "Pronto (RAM libera)"
                else:
                    self._cont_stato = {
                        "cartella": cartella,
                        "richiesta": richiesta,
                        "scritti": esito["scritti"],
                        "corrente": esito["corrente"],
                        "modo_chat": modo_chat,
                        "pensiero": pensiero,
                    }
                    self.incompleto = True
                    if aperto:
                        self.avviso_incompleto = (
                            "Pausa mentre stava scrivendo '%s': premi \"Continua\" "
                            "o scrivi \"continua\" per completare da questo punto." % aperto
                        )
                    else:
                        self.avviso_incompleto = (
                            "Risposta interrotta prima della fine: premi \"Continua\" "
                            "o scrivi \"continua\" per proseguire."
                        )
                    self.stato_testo = "Pausa (puoi continuare)"
                self.occupato = False
        except Exception as e:
            with self.lock:
                self.errore = str(e)
                self.stato_testo = "Errore"
                self.occupato = False
        finally:
            with self.lock:
                self.occupato = False


def crea_handler(studio):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body_json(self):
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n > 12 * 1024 * 1024:
                raise ValueError("Richiesta troppo grande (max 12 MB).")
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                if parsed.path == "/":
                    raw = PAGINA_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if parsed.path == "/api/stato":
                    self._json(HTTPStatus.OK, studio.istantanea())
                    return

                if parsed.path == "/api/modelli":
                    self._json(HTTPStatus.OK, {
                        "attivo": studio.modello_attivo,
                        "modelli": elenca_modelli_disponibili(studio),
                        "spazio": _spazio_disco_info(),
                        "video": _stato_video_modello(),
                    })
                    return

                if parsed.path == "/api/video_stato":
                    self._json(HTTPStatus.OK, _stato_video_modello())
                    return

                if parsed.path == "/api/progetti":
                    os.makedirs(RADICE_PROGETTI, exist_ok=True)
                    radice_reale = os.path.realpath(RADICE_PROGETTI)
                    progetti = sorted(
                        d for d in os.listdir(radice_reale)
                        if NOME_PROGETTO_RE.fullmatch(d) and os.path.isdir(os.path.join(radice_reale, d))
                    )
                    if not progetti:
                        dir_progetto("primo_progetto", crea=True)
                        progetti = ["primo_progetto"]
                    self._json(HTTPStatus.OK, {"progetti": progetti, "attivo": progetti[0]})
                    return

                if parsed.path == "/api/file":
                    prog = qs.get("progetto", [""])[0]
                    cart = dir_progetto(prog, crea=False)
                    self._json(HTTPStatus.OK, {"file": lista_file_progetto(cart)})
                    return

                if parsed.path == "/api/file_leggi":
                    prog = qs.get("progetto", [""])[0]
                    nome = qs.get("nome", [""])[0]
                    cart = dir_progetto(prog, crea=False)
                    _, dest = percorso_sicuro(cart, nome)
                    if not os.path.isfile(dest):
                        raise FileNotFoundError("File non trovato: " + nome)
                    with open(dest, "r", encoding="utf-8", errors="replace") as f:
                        contenuto = f.read()
                    self._json(HTTPStatus.OK, {"nome": nome, "contenuto": contenuto})
                    return

                if parsed.path.startswith("/preview/"):
                    parti = parsed.path[len("/preview/"):].split("/", 1)
                    if len(parti) != 2 or not parti[1]:
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    prog = urllib.parse.unquote(parti[0])
                    rel = urllib.parse.unquote(parti[1])
                    cart = dir_progetto(prog, crea=False)
                    _, dest = percorso_sicuro(cart, rel)
                    if not os.path.isfile(dest):
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    mime, _ = mimetypes.guess_type(dest)
                    with open(dest, "rb") as f:
                        dati = f.read()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", (mime or "application/octet-stream") + ("; charset=utf-8" if (mime or "").startswith("text/") else ""))
                    self.send_header("Content-Length", str(len(dati)))
                    self.end_headers()
                    self.wfile.write(dati)
                    return

                self.send_error(HTTPStatus.NOT_FOUND)
            except (ValueError, FileNotFoundError) as e:
                self._json(HTTPStatus.BAD_REQUEST, {"errore": str(e)})
            except Exception as e:
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"errore": str(e)})

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            try:
                dati = self._body_json()
                if parsed.path == "/api/genera":
                    studio.avvia_generazione(
                        dati.get("progetto", "primo_progetto"),
                        dati.get("richiesta", ""),
                        dati.get("max_token", 256),
                        dati.get("file_attivo", ""),
                        dati.get("modo_task", "auto"),
                        dati.get("modo_chat", "chat"),
                        bool(dati.get("pensiero", False)),
                        bool(dati.get("usa_ple", True)),
                        dati.get("media") or [],
                    )
                    self._json(HTTPStatus.OK, {"avviato": True})
                    return

                if parsed.path == "/api/continua":
                    studio.avvia_continuazione(
                        dati.get("progetto", "primo_progetto"),
                        dati.get("max_token", 256),
                    )
                    self._json(HTTPStatus.OK, {"continuato": True})
                    return

                if parsed.path == "/api/diagnostica":
                    rep = studio.esegui_diagnostica()
                    self._json(HTTPStatus.OK, {"report": rep})
                    return

                if parsed.path == "/api/modello_cambia":
                    studio.avvia_cambio_modello(dati.get("modello", "qwen4"))
                    self._json(HTTPStatus.OK, {"avviato": True})
                    return

                if parsed.path == "/api/chat_azzera":
                    studio.azzera_chat()
                    self._json(HTTPStatus.OK, {"azzerato": True})
                    return

                if parsed.path == "/api/ferma":
                    studio.stop_event.set()
                    self._json(HTTPStatus.OK, {"fermato": True})
                    return

                if parsed.path == "/api/progetto_nuovo":
                    nome = valida_nome_progetto(dati.get("nome", ""))
                    dir_progetto(nome, crea=True)
                    self._json(HTTPStatus.OK, {"progetto": nome})
                    return

                if parsed.path == "/api/file_salva":
                    cart = dir_progetto(dati.get("progetto", ""), crea=False)
                    pulito = salva_file_sicuro(cart, dati.get("nome", ""), dati.get("contenuto", ""))
                    self._json(HTTPStatus.OK, {"salvato": pulito})
                    return

                if parsed.path == "/api/file_elimina":
                    cart = dir_progetto(dati.get("progetto", ""), crea=False)
                    eliminato = elimina_file_sicuro(cart, dati.get("nome", ""))
                    if not eliminato:
                        raise FileNotFoundError("File non trovato.")
                    self._json(HTTPStatus.OK, {"eliminato": eliminato})
                    return

                if parsed.path == "/api/cartella_elimina":
                    eliminata = elimina_cartella_sicura(
                        dati.get("progetto", ""),
                        dati.get("sottocartella", ""),
                    )
                    self._json(HTTPStatus.OK, {"eliminata": eliminata})
                    return

                if parsed.path == "/api/video_genera":
                    st = _stato_video_modello()
                    if not st["pronto"]:
                        self._json(HTTPStatus.BAD_REQUEST, {"errore": st["messaggio"], "stato": st})
                        return
                    self._json(HTTPStatus.OK, {
                        "avviato": False,
                        "stato": st,
                        "messaggio": (
                            "Wan2.2-TI2V-5B è presente su disco (%s GB), ma il runner di diffusione video a slot "
                            "non è ancora stato collegato: verrà aggiunto dopo la verifica del checkpoint." % st["gb"]
                        ),
                    })
                    return

                if parsed.path == "/api/esegui":
                    cart = dir_progetto(dati.get("progetto", ""), crea=False)
                    code, dt, out = esegui_file_sicuro(
                        cart,
                        dati.get("nome", ""),
                        dati.get("modo", "esegui"),
                    )
                    self._json(HTTPStatus.OK, {"codice": code, "secondi": dt, "output": out})
                    return

                self._json(HTTPStatus.NOT_FOUND, {"errore": "Endpoint sconosciuto"})
            except (ValueError, FileNotFoundError, RuntimeError) as e:
                self._json(HTTPStatus.BAD_REQUEST, {"errore": str(e)})
            except Exception as e:
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"errore": str(e)})

    return Handler


def ip_locale():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def main():
    args = sys.argv[1:]
    porta = 8080
    modello_id = None
    fissi_gb = 5.0
    usa_lan = "--lan" in args
    if usa_lan:
        args.remove("--lan")
    if "--porta" in args:
        i = args.index("--porta")
        porta = int(args[i + 1])
        del args[i:i + 2]
    if "--fissi" in args:
        i = args.index("--fissi")
        fissi_gb = float(args[i + 1])
        del args[i:i + 2]
    if "--modello" in args:
        i = args.index("--modello")
        modello_id = args[i + 1].lower()
        del args[i:i + 2]

    if modello_id is None:
        if _qwen4_int4_disponibile():
            modello_id = "qwen4_int4"
        elif _qwen4_int8_disponibile():
            modello_id = "qwen4_int8"
        elif _qwen4_disponibile():
            modello_id = "qwen4"
        else:
            disp = [m["id"] for m in elenca_modelli_disponibili() if not m["disabilitato"]]
            modello_id = disp[0] if disp else "int8"

    os.makedirs(RADICE_PROGETTI, exist_ok=True)
    dir_progetto("primo_progetto", crea=True)

    print("Preparo DNL Studio v6.2 (modello: %s, cartella sicura ~/dnl/progetti)..." % modello_id.upper())
    motore, tok, fine = carica_motore_per_id(modello_id, fissi_gb)

    studio = StatoStudio(modello_id, motore, tok, fine, fissi_gb)
    host = "0.0.0.0" if usa_lan else "127.0.0.1"
    server = ThreadingHTTPServer((host, porta), crea_handler(studio))

    print("\n=== DNL Studio Locale v6.2 pronto ===")
    print("Modello attivo    : %s" % modello_id.upper())
    if hasattr(motore, "engine"):
        eg = motore.engine
        print("Motore Qwen4      : Pin=%d/%d | io=%d | lm_pin=%s | ovl=%s | nofadv=%s" % (
            eg.n_pinned, eg.nlayers, eg.io_threads,
            "SI" if eg.lm_head_pinned is not None else "NO",
            "SI" if eg.exp_overlap else "NO",
            "SI" if eg.exp_no_fadvise else "NO",
        ))
    print("Cache KV sistema  : %s" % ("ATTIVA" if studio._kv_sistema is not None else "OFF"))
    print("Cartella progetti : %s" % RADICE_PROGETTI)
    print("Apri Chrome qui   : http://127.0.0.1:%d" % porta)
    if usa_lan:
        print("Da PC stesso Wi-Fi: http://%s:%d" % (ip_locale(), porta))
    print("Premi CTRL+C qui in Termux per chiudere.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nChiusura DNL Studio...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
