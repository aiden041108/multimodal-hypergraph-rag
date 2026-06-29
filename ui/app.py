"""Local web UI for HyperGraph-Evidence RAG generation."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tools.config import generation_llm_model  # noqa: E402


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>HyperGraph Evidence RAG</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --line: #d9dde5;
      --text: #151922;
      --muted: #5c6575;
      --accent: #2764d8;
      --accent-weak: #e9f0ff;
      --danger: #a4362a;
      --radius: 8px;
    }
    * { box-sizing: border-box; }
    html { height: 100%; }
    body {
      margin: 0;
      height: 100%;
      background: var(--bg);
      color: var(--text);
      font: 14px/1.45 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      height: 56px;
      padding: 0 20px;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
    }
    h1 {
      margin: 0;
      font-size: 16px;
      font-weight: 650;
      letter-spacing: 0;
    }
    main {
      display: grid;
      grid-template-columns: minmax(320px, 420px) minmax(0, 1fr);
      gap: 14px;
      padding: 14px;
      height: calc(100vh - 56px);
    }
    section, aside {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      min-width: 0;
    }
    aside {
      padding: 14px;
      overflow: auto;
    }
    .workspace {
      display: grid;
      grid-template-rows: auto minmax(0, 1fr) auto;
      overflow: hidden;
    }
    .toolbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 10px 12px;
      border-bottom: 1px solid var(--line);
    }
    .tabs {
      display: inline-flex;
      border: 1px solid var(--line);
      border-radius: 7px;
      overflow: hidden;
      background: #f9fafc;
    }
    .tab {
      border: 0;
      border-right: 1px solid var(--line);
      background: transparent;
      padding: 7px 10px;
      cursor: pointer;
      color: var(--muted);
      min-width: 92px;
    }
    .tab:last-child { border-right: 0; }
    .tab.active {
      background: var(--accent-weak);
      color: var(--accent);
      font-weight: 650;
    }
    .content {
      padding: 14px;
      overflow: auto;
      min-height: 0;
    }
    label {
      display: block;
      font-weight: 620;
      margin: 12px 0 6px;
    }
    input, textarea, select {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 7px;
      padding: 8px 9px;
      font: inherit;
      background: #fff;
      color: var(--text);
    }
    textarea { resize: vertical; min-height: 86px; }
    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    .policy {
      margin-top: 6px;
      border: 1px solid var(--line);
      border-radius: var(--radius);
      background: #f9fafc;
      overflow: hidden;
    }
    .policy-row {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 10px;
      padding: 7px 9px;
      border-bottom: 1px solid var(--line);
      color: var(--muted);
      font-size: 12px;
    }
    .policy-row:last-child { border-bottom: 0; }
    .policy-row strong {
      color: var(--text);
      font-weight: 650;
    }
    .actions {
      display: flex;
      gap: 8px;
      margin-top: 14px;
    }
    button.secondary {
      border: 1px solid var(--line);
      border-radius: 7px;
      background: #fff;
      color: var(--text);
      padding: 9px 12px;
      cursor: pointer;
    }
    button:disabled { opacity: 0.55; cursor: wait; }
    .status { color: var(--muted); white-space: nowrap; }
    .progress-panel {
      margin-top: 12px;
      border: 1px solid var(--line);
      border-radius: var(--radius);
      background: #f9fafc;
      overflow: hidden;
    }
    .progress-current {
      display: flex;
      align-items: center;
      gap: 8px;
      min-height: 40px;
      padding: 9px 10px;
      color: var(--text);
      font-weight: 650;
      border-bottom: 1px solid var(--line);
      white-space: normal;
      word-break: break-word;
    }
    .progress-current::before {
      content: "";
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: var(--muted);
      flex: 0 0 auto;
    }
    .progress-current.active::before {
      background: var(--accent);
      box-shadow: 0 0 0 4px var(--accent-weak);
    }
    .progress-current.error::before { background: var(--danger); box-shadow: none; }
    .progress-steps {
      display: grid;
      gap: 0;
      min-height: 78px;
      max-height: 150px;
      overflow: auto;
    }
    .progress-step {
      display: grid;
      grid-template-columns: 88px minmax(0, 1fr);
      gap: 8px;
      padding: 7px 10px;
      border-bottom: 1px solid var(--line);
      color: var(--muted);
      font-size: 12px;
    }
    .progress-step:last-child { border-bottom: 0; }
    .progress-step strong {
      color: var(--text);
      font-weight: 650;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .progress-step span {
      min-width: 0;
    }
    .progress-detail {
      display: block;
      margin-top: 3px;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.35;
      white-space: normal;
      word-break: break-word;
    }
    pre {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .answer {
      font-size: 15px;
      line-height: 1.55;
    }
    .chat-thread {
      display: grid;
      gap: 14px;
      max-width: 980px;
      margin: 0 auto;
    }
    .chat-message {
      display: grid;
      gap: 7px;
      align-items: start;
    }
    .chat-message.user { justify-items: end; }
    .chat-message.assistant { justify-items: start; }
    .chat-label {
      color: var(--muted);
      font-size: 12px;
      font-weight: 680;
    }
    .chat-message.user .chat-label { text-align: right; }
    .chat-bubble {
      width: fit-content;
      max-width: min(780px, 100%);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      background: #fff;
      padding: 10px 12px;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .chat-message.user .chat-bubble {
      background: var(--accent-weak);
      border-color: #cbd8f4;
    }
    .chat-message.assistant .chat-bubble {
      width: min(780px, 100%);
    }
    .activity-line {
      position: relative;
    }
    .activity-bubble {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: 13px;
      min-height: 24px;
      max-width: min(760px, 100%);
      outline: none;
    }
    .activity-bubble::before {
      content: "";
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--muted);
      opacity: 0.72;
      flex: 0 0 auto;
      animation: pulse 1.4s ease-in-out infinite;
    }
    .activity-text {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .activity-popover {
      position: absolute;
      left: 0;
      bottom: calc(100% + 8px);
      width: min(560px, calc(100vw - 52px));
      max-height: 280px;
      overflow: auto;
      border: 1px solid var(--line);
      border-radius: var(--radius);
      background: #fff;
      box-shadow: 0 12px 30px rgba(21, 25, 34, 0.14);
      color: var(--text);
      font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      padding: 10px 11px;
      white-space: pre-wrap;
      word-break: break-word;
      opacity: 0;
      visibility: hidden;
      pointer-events: none;
      z-index: 10;
      transition:
        opacity 120ms ease 700ms,
        visibility 0s linear 820ms;
    }
    .activity-line:hover .activity-popover,
    .activity-line:focus-within .activity-popover {
      opacity: 1;
      visibility: visible;
      transition:
        opacity 120ms ease 700ms,
        visibility 0s linear 700ms;
    }
    @keyframes pulse {
      0%, 100% { transform: scale(0.82); opacity: 0.45; }
      50% { transform: scale(1); opacity: 0.9; }
    }
    .composer {
      border-top: 1px solid var(--line);
      background: var(--panel);
      padding: 12px 14px 14px;
    }
    .composer-shell {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 40px;
      gap: 8px;
      align-items: end;
      max-width: 980px;
      margin: 0 auto;
      border: 1px solid var(--line);
      border-radius: var(--radius);
      background: #fff;
      padding: 8px;
    }
    .composer textarea {
      min-height: 24px;
      max-height: 160px;
      resize: none;
      border: 0;
      border-radius: 0;
      padding: 6px 7px;
      overflow-y: auto;
    }
    .composer textarea:focus {
      outline: none;
    }
    .send-button {
      display: inline-grid;
      place-items: center;
      width: 36px;
      height: 36px;
      border: 0;
      border-radius: 7px;
      background: var(--accent);
      color: #fff;
      cursor: pointer;
      font-size: 19px;
      line-height: 1;
      font-weight: 700;
    }
    .send-button:disabled {
      opacity: 0.55;
      cursor: wait;
    }
    .answer strong {
      font-weight: 760;
      background: #fff4b8;
      padding: 0 2px;
      border-radius: 3px;
    }
    .answer code {
      border: 1px solid var(--line);
      border-radius: 4px;
      background: #f6f7f9;
      padding: 1px 4px;
      font: 0.92em/1.35 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .math-inline,
    .math-block {
      font-family: ui-serif, Georgia, "Times New Roman", serif;
      font-style: italic;
    }
    .math-inline {
      white-space: nowrap;
    }
    .math-block {
      display: block;
      margin: 12px 0;
      padding: 10px 12px;
      border-left: 3px solid var(--accent);
      background: #f9fafc;
      overflow-x: auto;
      font-size: 17px;
      line-height: 1.5;
      white-space: nowrap;
    }
    .math-frac {
      display: inline-grid;
      grid-template-rows: auto auto;
      align-items: center;
      text-align: center;
      vertical-align: middle;
      margin: 0 2px;
      line-height: 1.05;
    }
    .math-frac > span:first-child {
      border-bottom: 1px solid currentColor;
      padding: 0 4px 1px;
    }
    .math-frac > span:last-child {
      padding: 1px 4px 0;
    }
    .answer figure.inline-crop {
      margin: 12px 0;
      max-width: 720px;
    }
    .answer figure.inline-crop img {
      max-height: 420px;
    }
    .answer-crops {
      display: grid;
      gap: 12px;
      margin-top: 16px;
      padding-top: 14px;
      border-top: 1px solid var(--line);
    }
    .answer-crops-title {
      color: var(--muted);
      font-size: 12px;
      font-weight: 680;
    }
    .answer figure.answer-crop img {
      max-height: 560px;
    }
    .inline-missing {
      display: block;
      margin: 8px 0;
      color: var(--danger);
      font-size: 12px;
      font-weight: 620;
    }
    .hidden { display: none; }
    .crop-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
      gap: 12px;
    }
    figure {
      margin: 0;
      border: 1px solid var(--line);
      border-radius: var(--radius);
      overflow: hidden;
      background: #fff;
    }
    figure img {
      display: block;
      width: 100%;
      max-height: 320px;
      object-fit: contain;
      background: #f0f2f6;
    }
    figcaption {
      border-top: 1px solid var(--line);
      padding: 8px;
      color: var(--muted);
      font-size: 12px;
      word-break: break-word;
    }
    .source-kind {
      display: inline-block;
      margin-right: 6px;
      color: var(--accent);
      font-weight: 700;
    }
    .error {
      color: var(--danger);
      font-weight: 620;
      white-space: pre-wrap;
    }
    @media (max-width: 900px) {
      main {
        grid-template-columns: 1fr;
        height: auto;
        min-height: calc(100vh - 56px);
      }
      header { align-items: flex-start; height: auto; padding: 12px 14px; }
      .toolbar { align-items: flex-start; flex-direction: column; }
      .tabs { width: 100%; display: grid; grid-template-columns: repeat(4, 1fr); }
      .tab { min-width: 0; border-bottom: 1px solid var(--line); }
      .workspace { min-height: 70vh; }
    }
  </style>
</head>
<body>
  <header>
    <h1>HyperGraph Evidence RAG</h1>
    <div class="status" id="status">Idle</div>
  </header>
  <main>
    <aside>
      <label for="corpus">Corpus</label>
      <select id="corpus"></select>
      <div class="row">
        <div>
          <label for="model">Model</label>
          <input id="model" placeholder="GENERATION_LLM_MODEL">
        </div>
        <div>
          <label for="embedding">Embedding (fixed)</label>
          <input id="embedding" value="text-embedding-3-small" disabled>
        </div>
      </div>
      <label>Generate Loop</label>
      <div class="policy" aria-label="retrieval policy">
        <div class="policy-row"><span>engine</span><strong>fixed_hypergraphrag_generate</strong></div>
        <div class="policy-row"><span>available tools</span><strong>retrieve_hyperedge / invest_evidence_block</strong></div>
        <div class="policy-row"><span>evidence selector</span><strong>inspect request list</strong></div>
        <div class="policy-row"><span>native crops</span><strong>query-conditioned</strong></div>
      </div>
      <div class="actions">
        <button class="secondary" id="reload">Reload</button>
      </div>
      <div class="progress-panel" aria-live="polite">
        <div class="progress-current" id="progressCurrent">Idle</div>
        <div class="progress-steps" id="progressSteps"></div>
      </div>
    </aside>
    <section class="workspace">
      <div class="toolbar">
        <div class="tabs">
          <button class="tab active" data-tab="answer">Answer</button>
          <button class="tab" data-tab="crops">Sources</button>
          <button class="tab" data-tab="prompt">Prompt</button>
          <button class="tab" data-tab="retrieval">Retrieval</button>
        </div>
        <div class="status" id="summary"></div>
      </div>
      <div class="content">
        <div id="answer" class="pane answer"></div>
        <div id="crops" class="pane hidden"><div class="crop-grid" id="cropGrid"></div></div>
        <div id="prompt" class="pane hidden"><pre id="promptText"></pre></div>
        <div id="retrieval" class="pane hidden"><pre id="retrievalText"></pre></div>
      </div>
      <form class="composer" id="composer">
        <div class="composer-shell">
          <textarea id="question" rows="1">What does the retrieved evidence show?</textarea>
          <button class="send-button" id="run" type="submit" aria-label="Send" title="Send">↑</button>
        </div>
      </form>
    </section>
  </main>
  <script>
    const $ = (id) => document.getElementById(id);
    let lastResult = null;
    let activityLog = [];
    let activityLine = null;
    let activityText = null;
    let activityPopover = null;
    let activeQuestionText = "";

    function setStatus(text) {
      $("status").textContent = text;
    }

    function setProgress(text, state = "active") {
      const current = $("progressCurrent");
      current.textContent = text;
      current.classList.remove("active", "error");
      if (state) current.classList.add(state);
    }

    function resetProgress() {
      $("progressSteps").innerHTML = "";
      setProgress("대기중", "");
    }

    function recordProgress(event) {
      const message = event.message || event.stage || event.node || "작업 중";
      const details = normalizeDetails(event.details);
      const currentMessage = details.length ? `${message} - ${details[0]}` : message;
      setProgress(currentMessage, event.stage === "complete" ? "" : "active");
      const row = document.createElement("div");
      row.className = "progress-step";
      const node = document.createElement("strong");
      node.textContent = event.node || "-";
      const label = document.createElement("span");
      label.textContent = message;
      details.forEach((detail) => {
        const detailNode = document.createElement("span");
        detailNode.className = "progress-detail";
        detailNode.textContent = detail;
        label.appendChild(detailNode);
      });
      row.appendChild(node);
      row.appendChild(label);
      $("progressSteps").appendChild(row);
      $("progressSteps").scrollTop = $("progressSteps").scrollHeight;
      updateActivityIndicator(event);
    }

    function normalizeDetails(raw) {
      if (!raw) return [];
      if (Array.isArray(raw)) return raw.map(String).filter(Boolean);
      return [String(raw)].filter(Boolean);
    }

    function buildPayload() {
      return {
        corpus_id: $("corpus").value,
        question: $("question").value,
        model: $("model").value
      };
    }

    function beginChat(question) {
      const container = $("answer");
      container.innerHTML = "";
      resetActivityIndicator();
      activeQuestionText = question || "";
      const thread = document.createElement("div");
      thread.className = "chat-thread";
      thread.dataset.live = "1";
      thread.dataset.question = activeQuestionText;
      container.appendChild(thread);
      ensureQuestionMessage(thread);
      ensureActivityIndicator(thread);
    }

    function activeThread() {
      let thread = $("answer").querySelector(".chat-thread");
      if (!thread) {
        beginChat(activeQuestionText || $("question").value);
        thread = $("answer").querySelector(".chat-thread");
      }
      ensureQuestionMessage(thread);
      return thread;
    }

    function resetActivityIndicator() {
      activityLog = [];
      activityLine = null;
      activityText = null;
      activityPopover = null;
    }

    function ensureQuestionMessage(thread) {
      if (!thread) return null;
      const existing = thread.querySelector('[data-message-role="user"]');
      if (existing) return existing;
      const question = thread.dataset.question || activeQuestionText || $("question").value || "";
      const message = appendChatMessage(thread, "user", "You", question);
      if (activityLine && thread.contains(activityLine)) {
        thread.insertBefore(message, activityLine);
      }
      return message;
    }

    function ensureActivityIndicator(thread) {
      if (activityLine && thread.contains(activityLine)) return activityLine;
      activityLine = document.createElement("div");
      activityLine.className = "chat-message assistant activity-line";
      activityLine.tabIndex = 0;
      const labelNode = document.createElement("div");
      labelNode.className = "chat-label";
      labelNode.textContent = "chatbot";
      const bubble = document.createElement("div");
      bubble.className = "chat-bubble activity-bubble";
      activityText = document.createElement("span");
      activityText.className = "activity-text";
      activityText.textContent = "대기 중";
      activityPopover = document.createElement("div");
      activityPopover.className = "activity-popover";
      activityPopover.textContent = "";
      bubble.appendChild(activityText);
      bubble.appendChild(activityPopover);
      activityLine.appendChild(labelNode);
      activityLine.appendChild(bubble);
      thread.appendChild(activityLine);
      return activityLine;
    }

    function updateActivityIndicator(event) {
      const thread = activeThread();
      if (!thread || thread.dataset.live !== "1") return;
      ensureActivityIndicator(thread);
      const line = formatProgressLine(event);
      activityLog.push(line);
      if (activityText) activityText.textContent = activityLabel(event);
      if (activityPopover) activityPopover.textContent = activityLog.join("\\n");
    }

    function activityLabel(event) {
      const node = String(event.node || "");
      const stage = String(event.stage || "");
      const details = normalizeDetails(event.details);
      let base = event.message || "작업 중";
      if (node === "start") base = "준비 중";
      if (node === "orchestrator" || node === "controller") base = "근거 판단 중";
      if (node === "tool:retrieve") base = stage === "tool_result" ? "문서 검색 완료" : "문서 찾는 중";
      if (node === "tool:retrieve_hyperedge") base = stage === "tool_result" ? "hyperedge 검색 완료" : "hyperedge 찾는 중";
      if (node === "tool:expand") base = stage === "tool_result" ? "관련 근거 확장 완료" : "관련 근거 확장 중";
      if (node === "tool:crops") base = stage === "tool_result" ? "원본 crop 확인 완료" : "원본 crop 확인 중";
      if (node === "tool:invest_evidence_block") base = stage === "tool_result" ? "evidence block 확인 완료" : "evidence block 확인 중";
      if (node === "tool:answer") base = "답변 정리 중";
      if (node === "end" || stage === "complete") base = "답변 정리 중";
      return details.length ? `${base}: ${details.join(" · ")}` : base;
    }

    function formatProgressLine(event) {
      const node = event.node || "-";
      const stage = event.stage || "-";
      const message = event.message || "작업 중";
      const details = normalizeDetails(event.details);
      const detailText = details.length ? ` - ${details.join(" | ")}` : "";
      const index = String(activityLog.length + 1).padStart(2, "0");
      return `${index}. [${node}/${stage}] ${message}${detailText}`;
    }

    async function loadCorpora() {
      const response = await fetch("/api/corpora");
      const data = await response.json();
      const select = $("corpus");
      select.innerHTML = "";
      data.corpora.forEach((item) => {
        const option = document.createElement("option");
        option.value = item.id;
        option.textContent = `${item.id}${item.ready ? "" : " (not ready)"}`;
        option.disabled = !item.ready;
        select.appendChild(option);
      });
      setStatus(data.corpora.length ? "Ready" : "No corpora");
    }

    async function run() {
      const question = $("question").value;
      if (!question.trim() || $("run").disabled) return;
      $("run").disabled = true;
      $("question").disabled = true;
      setStatus("Running");
      resetProgress();
      beginChat(question);
      $("promptText").textContent = "";
      $("retrievalText").textContent = "";
      $("cropGrid").innerHTML = "";
      try {
        const result = await runStreamingAnswer(buildPayload());
        lastResult = result;
        render(result);
        setStatus("Done");
        setProgress("완료", "");
      } catch (error) {
        $("answer").innerHTML = `<div class="error">${escapeHtml(error.stack || error.message)}</div>`;
        setStatus("Error");
        setProgress("오류", "error");
      } finally {
        $("run").disabled = false;
        $("question").disabled = false;
        $("question").focus();
      }
    }

    async function runStreamingAnswer(payload) {
      if (!window.ReadableStream) {
        return runPlainAnswer(payload);
      }
      const response = await fetch("/api/answer/stream", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload)
      });
      if (!response.ok || !response.body) {
        const errorPayload = await response.json().catch(() => ({}));
        throw new Error(errorPayload.error || "Request failed");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finalResult = null;
      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, {stream: true});
        const lines = buffer.split("\\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          if (!line.trim()) continue;
          const event = JSON.parse(line);
          if (event.type === "progress") {
            recordProgress(event.event || {});
          } else if (event.type === "result") {
            finalResult = event.result;
          } else if (event.type === "error") {
            throw new Error(event.error || "Request failed");
          }
        }
      }
      if (buffer.trim()) {
        const event = JSON.parse(buffer);
        if (event.type === "progress") recordProgress(event.event || {});
        if (event.type === "result") finalResult = event.result;
        if (event.type === "error") throw new Error(event.error || "Request failed");
      }
      if (!finalResult) throw new Error("No result returned");
      return finalResult;
    }

    async function runPlainAnswer(payload) {
      const response = await fetch("/api/answer", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload)
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Request failed");
      (result.generation_steps || []).forEach(recordProgress);
      return result;
    }

    function render(result) {
      renderConversation(result);
      const hyperedges = result.retrieval?.hyperedges || [];
      const nodeCount = uniqueNodeCount(hyperedges);
      const toolTrace = result.tool_trace || [];
      $("summary").textContent = `HE=${hyperedges.length} nodes=${nodeCount} crops=${(result.shown_crops || []).length} tools=${toolTrace.length}`;
      $("promptText").textContent = JSON.stringify(result.run_summary || {}, null, 2);
      $("retrievalText").textContent = JSON.stringify({
        route: result.route,
        flow: result.flow,
        used_multimodal: result.used_multimodal,
        answer_source_selection: result.answer_source_selection,
        retrieval: result.retrieval,
        tool_trace: toolTrace,
        shown_crops: result.shown_crops,
        generation_steps: result.generation_steps
      }, null, 2);
      const grid = $("cropGrid");
      grid.innerHTML = "";
      (result.shown_crops || []).forEach((crop) => {
        grid.appendChild(sourceFigure("Crop", crop.crop_path, `${crop.marker} ${crop.type} p.${crop.page}`));
        if (crop.source_page_path) {
          grid.appendChild(sourceFigure("Page", crop.source_page_path, `Original page for ${crop.marker} p.${crop.page}`));
        }
      });
    }

    function renderConversation(result) {
      const container = $("answer");
      container.innerHTML = "";
      resetActivityIndicator();
      activeQuestionText = result.question || activeQuestionText || $("question").value || "";
      const thread = document.createElement("div");
      thread.className = "chat-thread";
      thread.dataset.question = activeQuestionText;
      container.appendChild(thread);

      ensureQuestionMessage(thread);
      appendAssistantAnswer(thread, result);
    }

    function appendChatMessage(thread, role, label, text) {
      const message = document.createElement("div");
      message.className = `chat-message ${role}`;
      message.dataset.messageRole = role;
      const labelNode = document.createElement("div");
      labelNode.className = "chat-label";
      labelNode.textContent = label;
      const bubble = document.createElement("div");
      bubble.className = "chat-bubble";
      appendMarkdown(bubble, text || "");
      message.appendChild(labelNode);
      message.appendChild(bubble);
      thread.appendChild(message);
      return message;
    }

    function appendAssistantAnswer(thread, result) {
      const message = document.createElement("div");
      message.className = "chat-message assistant";
      const labelNode = document.createElement("div");
      labelNode.className = "chat-label";
      labelNode.textContent = "chatbot";
      const bubble = document.createElement("div");
      bubble.className = "chat-bubble";
      renderAnswerContent(bubble, result);
      message.appendChild(labelNode);
      message.appendChild(bubble);
      thread.appendChild(message);
    }

    function renderAnswerContent(container, result) {
      const text = normalizeCropMarkers(result.answer || "");
      const cropMap = buildCropMap(result);
      const tokenPattern = /!\\[([^\\]]*)\\]\\(attachment:\\/\\/([^)]+)\\)|\\[SHOW_CROP:([A-Za-z0-9_-]+)\\]/g;
      let cursor = 0;
      let match;

      while ((match = tokenPattern.exec(text)) !== null) {
        appendMarkdown(container, text.slice(cursor, match.index));
        const isAttachment = Boolean(match[2]);
        const cropId = normalizeCropId(match[2] || match[3]);
        const label = isAttachment && match[1] ? match[1] : `[SHOW_CROP:${cropId}]`;
        appendInlineCrop(container, cropMap, cropId, label);
        cursor = tokenPattern.lastIndex;
      }
      appendMarkdown(container, text.slice(cursor));
    }

    function normalizeCropMarkers(rawText) {
      return String(rawText || "").replace(
        /\\[([^\\]]*?)\\s*,?\\s*SHOW_CROP:([A-Za-z0-9_-]+)\\s*,?\\s*([^\\]]*?)\\]/g,
        (_match, before, cropId, after) => {
          const citation = [before, after]
            .map((part) => String(part || "").trim().replace(/^,\\s*|\\s*,$/g, ""))
            .filter(Boolean)
            .join(", ")
            .replace(/\\s+,/g, ",")
            .replace(/,\\s*,/g, ",")
            .trim();
          return citation ? `[${citation}]\\n[SHOW_CROP:${cropId}]` : `[SHOW_CROP:${cropId}]`;
        }
      );
    }

    function appendInlineCrop(container, cropMap, cropId, labelText) {
      const crop = cropMap.get(cropId);
      if (crop && crop.crop_path) {
        const label = `${labelText} ${crop.type || "evidence"} p.${crop.page || "?"}`;
        const figure = sourceFigure("Crop", crop.crop_path, label);
        figure.classList.add("inline-crop");
        container.appendChild(figure);
      } else {
        const missing = document.createElement("span");
        missing.className = "inline-missing";
        missing.textContent = `Missing crop ${labelText || cropId}`;
        container.appendChild(missing);
      }
    }

    function normalizeCropId(value) {
      return String(value || "")
        .trim()
        .replace(/^attachment:\\/\\//, "")
        .replace(/\\.[A-Za-z0-9]+$/, "");
    }

    function buildCropMap(result) {
      const crops = new Map();
      (result.shown_crops || []).forEach((crop) => {
        const id = crop.id || cropIdFromMarker(crop.marker);
        if (id) crops.set(id, crop);
      });
      return crops;
    }

    function uniqueNodeCount(hyperedges) {
      const ids = new Set();
      (hyperedges || []).forEach((edge) => {
        (edge.nodes || []).forEach((node) => {
          const id = typeof node === "string" ? node : (node.node_id || node.id);
          if (id) ids.add(id);
        });
      });
      return ids.size;
    }

    function cropIdFromMarker(marker) {
      const match = String(marker || "").match(/\\[SHOW_CROP:([A-Za-z0-9_-]+)\\]/);
      return match ? match[1] : "";
    }

    function appendMarkdown(container, text) {
      if (!text) return;
      const span = document.createElement("span");
      span.innerHTML = renderMarkdown(text);
      container.appendChild(span);
    }

    function sourceFigure(kind, path, label) {
      const figure = document.createElement("figure");
      const caption = document.createElement("figcaption");
      const img = document.createElement("img");
      img.alt = label;
      img.onerror = () => {
        img.remove();
        caption.innerHTML = `<span class="source-kind">${escapeHtml(kind)}</span> missing: ${escapeHtml(path)}`;
      };
      img.src = `/api/crop?path=${encodeURIComponent(path)}`;
      caption.innerHTML = `<span class="source-kind">${escapeHtml(kind)}</span>${escapeHtml(label)}<br>${escapeHtml(path)}`;
      figure.appendChild(img);
      figure.appendChild(caption);
      return figure;
    }

    function renderMarkdown(text) {
      const tokens = [];
      const stash = (html) => {
        const token = `@@HTML_TOKEN_${tokens.length}@@`;
        tokens.push({token, html});
        return token;
      };
      let source = String(text || "");
      source = source.replace(/\$\$([\s\S]+?)\$\$/g, (_match, expr) => stash(renderMathBlock(expr)));
      source = source.replace(/\\\\\\[([\\s\\S]+?)\\\\\\]/g, (_match, expr) => stash(renderMathBlock(expr)));
      source = source.replace(/\\\\\\(([\\s\\S]+?)\\\\\\)/g, (_match, expr) => stash(renderMathInline(expr)));

      let html = escapeHtml(source);
      html = html.replace(/\\*\\*([^*]+)\\*\\*/g, "<strong>$1</strong>");
      html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
      tokens.forEach((item) => {
        html = html.replaceAll(escapeHtml(item.token), item.html);
      });
      return html;
    }

    function renderMathInline(expr) {
      return `<span class="math-inline" role="math">${renderMath(expr)}</span>`;
    }

    function renderMathBlock(expr) {
      return `<span class="math-block" role="math">${renderMath(expr)}</span>`;
    }

    function renderMath(expr) {
      const tokens = [];
      const stash = (html) => {
        const token = `@@MATHTOKEN${tokens.length}@@`;
        tokens.push({token, html});
        return token;
      };
      let math = String(expr || "")
        .trim()
        .replace(/\s+/g, " ")
        .replace(/\\\\left|\\\\right/g, "")
        .replace(/\\\\[,;!]/g, "");

      math = math.replace(/\\\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}/g, (_match, top, bottom) => {
        return stash(`<span class="math-frac"><span>${renderMath(top)}</span><span>${renderMath(bottom)}</span></span>`);
      });
      math = math.replace(/\^\{([^{}]+)\}/g, (_match, value) => stash(`<sup>${renderMath(value)}</sup>`));
      math = math.replace(/_\{([^{}]+)\}/g, (_match, value) => stash(`<sub>${renderMath(value)}</sub>`));
      math = math.replace(/\^([A-Za-z0-9+\-=]+)/g, (_match, value) => stash(`<sup>${escapeHtml(value)}</sup>`));
      math = math.replace(/_([A-Za-z0-9+\-=]+)/g, (_match, value) => stash(`<sub>${escapeHtml(value)}</sub>`));

      math = math
        .replace(/\\\\cdot\\b/g, " · ")
        .replace(/\\\\times\\b/g, " × ")
        .replace(/\\\\div\\b/g, " ÷ ")
        .replace(/\\\\leq\\b/g, " ≤ ")
        .replace(/\\\\geq\\b/g, " ≥ ")
        .replace(/\\\\neq\\b/g, " ≠ ")
        .replace(/\\\\approx\\b/g, " ≈ ")
        .replace(/\\\\pm\\b/g, " ± ")
        .replace(/\\\\rightarrow\\b/g, " → ")
        .replace(/\\\\leftarrow\\b/g, " ← ")
        .replace(/\\\\alpha\\b/g, "α")
        .replace(/\\\\beta\\b/g, "β")
        .replace(/\\\\gamma\\b/g, "γ")
        .replace(/\\\\delta\\b/g, "δ")
        .replace(/\\\\Delta\\b/g, "Δ")
        .replace(/\\\\theta\\b/g, "θ")
        .replace(/\\\\lambda\\b/g, "λ")
        .replace(/\\\\mu\\b/g, "μ")
        .replace(/\\\\pi\\b/g, "π")
        .replace(/\\\\omega\\b/g, "ω")
        .replace(/\\\\Omega\\b/g, "Ω")
        .replace(/\\\\text\s*\{([^{}]*)\}/g, "$1")
        .replace(/\\\\mathrm\s*\{([^{}]*)\}/g, "$1")
        .replace(/\\\\([A-Za-z]+)/g, "$1");

      let html = escapeHtml(math).replace(/\s+/g, " ").trim();
      tokens.forEach((item) => {
        html = html.replaceAll(escapeHtml(item.token), item.html);
      });
      return html;
    }

    function escapeHtml(text) {
      return String(text).replace(/[&<>"']/g, (ch) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;"
      }[ch]));
    }

    function resizeQuestionInput() {
      const input = $("question");
      input.style.height = "auto";
      input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
    }

    document.querySelectorAll(".tab").forEach((button) => {
      button.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((item) => item.classList.remove("active"));
        document.querySelectorAll(".pane").forEach((item) => item.classList.add("hidden"));
        button.classList.add("active");
        $(button.dataset.tab).classList.remove("hidden");
      });
    });
    $("composer").addEventListener("submit", (event) => {
      event.preventDefault();
      run();
    });
    $("question").addEventListener("input", resizeQuestionInput);
    $("question").addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        $("composer").requestSubmit();
      }
    });
    $("reload").addEventListener("click", loadCorpora);
    resizeQuestionInput();
    loadCorpora();
  </script>
</body>
</html>
"""


class AppHandler(BaseHTTPRequestHandler):
    server_version = "HyperGraphEvidenceUI/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_text(INDEX_HTML, "text/html; charset=utf-8")
            return
        if parsed.path == "/api/corpora":
            self._send_json({"corpora": _list_corpora()})
            return
        if parsed.path == "/api/crop":
            query = parse_qs(parsed.query)
            raw_path = query.get("path", [""])[0]
            try:
                self._send_file(_safe_crop_path(raw_path))
            except Exception as error:
                self._send_json({"error": str(error)}, status=HTTPStatus.NOT_FOUND)
            return
        self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in {"/api/answer", "/api/answer/stream"}:
            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
            return
        try:
            payload = self._read_json()
            if parsed.path == "/api/answer/stream":
                self._send_answer_stream(payload)
            else:
                result = _answer(payload)
                self._send_json(result)
        except Exception as error:
            self._send_json(
                {
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                },
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(
        self,
        text: str,
        content_type: str,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        body = path.read_bytes()
        content_type = _content_type(path)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_answer_stream(self, payload: dict[str, Any]) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def send_event(event: Mapping[str, Any]) -> None:
            body = json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n"
            self.wfile.write(body)
            self.wfile.flush()

        try:
            result = _answer(
                payload,
                progress_callback=lambda event: send_event(
                    {"type": "progress", "event": dict(event)}
                ),
            )
            send_event({"type": "result", "result": result})
        except BrokenPipeError:
            return
        except Exception as error:
            send_event(
                {
                    "type": "error",
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }
            )


def _answer(
    payload: dict[str, Any],
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    from src.generation.answer import answer_question

    corpus_id = str(payload.get("corpus_id") or "").strip()
    if not corpus_id:
        raise ValueError("corpus_id is required")
    evidence_root = PROJECT_ROOT / "data" / "evidence_blocks" / corpus_id
    graph_path = evidence_root / "linked_relational_hypergraph.json"
    evidence_path = evidence_root / "evidence_blocks.json"
    if not graph_path.exists():
        raise FileNotFoundError(f"Missing linked graph: {graph_path}")
    if not evidence_path.exists():
        raise FileNotFoundError(f"Missing evidence blocks: {evidence_path}")

    return answer_question(
        question=str(payload.get("question") or ""),
        graph_path=graph_path,
        evidence_blocks_path=evidence_path,
        model=str(payload.get("model") or "").strip() or generation_llm_model(),
        progress_callback=progress_callback,
    )


def _list_corpora() -> list[dict[str, Any]]:
    root = PROJECT_ROOT / "data" / "evidence_blocks"
    if not root.exists():
        return []
    output = []
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        evidence_path = path / "evidence_blocks.json"
        linked_path = path / "linked_relational_hypergraph.json"
        if evidence_path.exists() or linked_path.exists():
            output.append(
                {
                    "id": path.name,
                    "evidence_blocks": str(evidence_path),
                    "linked_graph": str(linked_path),
                    "ready": evidence_path.exists() and linked_path.exists(),
                }
            )
    return output


def _safe_crop_path(raw_path: str) -> Path:
    if not raw_path:
        raise ValueError("path is required")
    path = Path(raw_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    allowed_roots = [
        (PROJECT_ROOT / "data" / "parsed_pages").resolve(),
        (PROJECT_ROOT / "data" / "evidence_blocks").resolve(),
    ]
    if not any(path == root or root in path.parents for root in allowed_roots):
        raise ValueError(f"Refusing to serve path outside evidence data: {path}")
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError(f"Refusing to serve non-image file: {path}")
    return path


def _content_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    return "image/png"


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    with env_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if key not in os.environ:
                os.environ[key] = value


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local HyperGraph Evidence RAG UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    server = ThreadingHTTPServer((args.host, args.port), AppHandler)
    print(f"UI running at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
