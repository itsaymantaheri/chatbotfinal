"""
Assistant Tourisme Maroc Flask Web Server
========================
REST API + Static Frontend for the Assistant Tourisme Maroc chatbot.

Install:
    pip install flask

Run:
    python server.py

Open: http://localhost:5000
"""

import os
import re
import sys
import threading
import traceback
from datetime import datetime
from typing import Optional

# ── Path setup ──
# server.py lives one level above chatbotfinal/ — resolve the actual code root
_SERVER_DIR  = os.path.dirname(os.path.abspath(__file__))
_CODE_ROOT   = os.path.join(_SERVER_DIR, "chatbotfinal")
PROJECT_ROOT = _CODE_ROOT if os.path.isdir(_CODE_ROOT) else _SERVER_DIR
sys.path.insert(0, PROJECT_ROOT)

from flask import Flask, request, jsonify, send_file, send_from_directory, abort, Response, stream_with_context

app = Flask(__name__)


# ── Inline chart-path extractor (avoids importing Streamlit components) ──
_CHARTS_DIR = os.path.join(PROJECT_ROOT, "charts")

def extract_chart_path(text: str) -> Optional[str]:
    """Extract chart path from LLM response, restricted to the charts/ directory."""
    if not text:
        return None
    patterns = [
        r"📊\s*Chart:\s*(.+\.html)",
        r"Chart:\s*(.+\.html)",
        r"((?:[^\s]*/charts/|charts/)[^\s]+\.html)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            path = match.group(1).strip()
            # Resolve to absolute path
            if not os.path.isabs(path):
                path = os.path.join(PROJECT_ROOT, path)
            # Security: must be inside the charts/ directory
            real_path = os.path.realpath(path)
            real_charts = os.path.realpath(_CHARTS_DIR)
            if real_path.startswith(real_charts) and os.path.exists(real_path):
                return real_path
    return None

# ── CORS ──
@app.after_request
def _cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,DELETE,OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response

@app.route("/api/<path:path>", methods=["OPTIONS"])
def _options(path):
    return "", 204


# ══════════════════════════════════════════════════════════════════════════════
# Lazy singletons
# ══════════════════════════════════════════════════════════════════════════════

_orchestrator = None
_session_manager = None
_init_lock = threading.Lock()


def _get_orch():
    global _orchestrator
    if _orchestrator is None:
        with _init_lock:
            if _orchestrator is None:
                from agents.orchestrator import Orchestrator
                _orchestrator = Orchestrator()
    return _orchestrator


def _get_mgr():
    global _session_manager
    if _session_manager is None:
        with _init_lock:
            if _session_manager is None:
                from ui.state.session import SessionManager
                _session_manager = SessionManager()
    return _session_manager


# ══════════════════════════════════════════════════════════════════════════════
# Static files
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    path = os.path.join(PROJECT_ROOT, "frontend", "index.html")
    if os.path.exists(path):
        return send_file(path)
    return "<h2>Assistant Tourisme Maroc</h2><p>Place <code>frontend/index.html</code> in the project root.</p>", 200


@app.route("/charts/<path:filename>")
def serve_chart(filename):
    charts_dir = os.path.join(PROJECT_ROOT, "charts")
    try:
        return send_from_directory(charts_dir, filename)
    except Exception:
        abort(404)


@app.route("/assets/<path:filename>")
def serve_assets(filename):
    return send_from_directory(os.path.join(PROJECT_ROOT, "ui", "assets"), filename)


# ══════════════════════════════════════════════════════════════════════════════
# API: Health & status
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "platform": "Assistant Tourisme Maroc", "ts": datetime.now().isoformat()})


@app.route("/api/status")
def status():
    try:
        orch = _get_orch()
        return jsonify({
            "status": "ready",
            "datasets": len(orch.analytics_agent.datasets),
            "year_range": {"min": orch.min_year, "max": orch.max_year},
            "last_agent": orch.last_agent,
            "message_count": orch.message_count,
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


# ══════════════════════════════════════════════════════════════════════════════
# API: Conversations
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/conversations", methods=["GET"])
def list_conversations():
    return jsonify(_get_mgr().get_conversation_list())


@app.route("/api/conversations", methods=["POST"])
def new_conversation():
    mgr = _get_mgr()
    # Reset orchestrator context for a clean slate
    try:
        orch = _get_orch()
        orch.last_agent = None
        orch.conversation_log.clear()
    except Exception:
        pass
    conv = mgr.new_conversation()
    return jsonify({"id": conv.id, "title": conv.title, "created_at": conv.created_at})


@app.route("/api/conversations/<cid>", methods=["GET"])
def get_conversation(cid):
    conv = _get_mgr().conversations.get(cid)
    if not conv:
        return jsonify({"error": "Not found"}), 404
    return jsonify(conv.to_dict())


@app.route("/api/conversations/<cid>/activate", methods=["POST"])
def activate_conversation(cid):
    conv = _get_mgr().switch_conversation(cid)
    if not conv:
        return jsonify({"error": "Not found"}), 404
    return jsonify({"success": True})


@app.route("/api/conversations/<cid>", methods=["DELETE"])
def delete_conversation(cid):
    if _get_mgr().delete_conversation(cid):
        return jsonify({"success": True})
    return jsonify({"error": "Not found"}), 404


@app.route("/api/conversations/clear", methods=["POST"])
def clear_all():
    mgr = _get_mgr()
    count = mgr.clear_all_history()
    try:
        orch = _get_orch()
        orch.last_agent = None
        orch.conversation_log.clear()
        orch.routing_history.clear()
        orch.message_count = 0
    except Exception:
        pass
    return jsonify({"cleared": count})


# ══════════════════════════════════════════════════════════════════════════════
# API: Chat
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    message = (data.get("message") or "").strip()
    cid = data.get("conversation_id")

    if not message:
        return jsonify({"error": "Message required"}), 400

    try:
        from ui.state.session import Message

        mgr = _get_mgr()
        orch = _get_orch()

        # Activate conversation
        if cid:
            mgr.switch_conversation(cid)
        if mgr.get_active_conversation() is None:
            conv = mgr.new_conversation()
            cid = conv.id
        else:
            cid = mgr.active_conversation_id

        # Save user message
        mgr.add_message_to_active(Message(role="user", content=message))

        # ── Orchestrator commands: /help, /agents, /history, /cache, /resetall ──
        cmd_result = orch.handle_orchestrator_commands(message)
        if cmd_result:
            am = Message(role="assistant", content=cmd_result,
                         agent="normal", agent_name="Orchestrateur", agent_icon="🎯")
            mgr.add_message_to_active(am)
            return jsonify(_resp("normal", "🎯", "Orchestrateur",
                                 cmd_result, False, 0.0, 0.0, None, cid))

        # ── Analytics quick commands ──
        lower = message.lower().strip()
        analytics_cmds = {
            "/datasets": lambda: orch.analytics_agent.list_datasets(),
            "/stats":    lambda: orch.analytics_agent.quick_stats(),
            "/schema":   lambda: orch.analytics_agent.get_schema(),
            "/columns":  lambda: orch.analytics_agent.get_columns(),
            "/sample":   lambda: orch.analytics_agent.get_sample(),
        }
        if lower in analytics_cmds:
            text = analytics_cmds[lower]()
            am = Message(role="assistant", content=text, agent="analytics",
                         agent_name="Analyste de Données", agent_icon="📊")
            mgr.add_message_to_active(am)
            return jsonify(_resp("analytics", "📊", "Analyste de Données",
                                 text, False, 0.0, 0.0, None, cid))

        if lower.startswith("/switch "):
            ds_name = message.split(None, 1)[1]
            text = orch.analytics_agent.switch_dataset(ds_name)
            am = Message(role="assistant", content=text, agent="analytics",
                         agent_name="Analyste de Données", agent_icon="📊")
            mgr.add_message_to_active(am)
            return jsonify(_resp("analytics", "📊", "Analyste de Données",
                                 text, False, 0.0, 0.0, None, cid))

        # ── Normal routing ──
        result = orch.route(message)

        chart_path = extract_chart_path(result["response"])
        chart_url = None
        if chart_path and os.path.exists(chart_path):
            chart_url = "/charts/" + os.path.basename(chart_path)

        am = Message(
            role="assistant",
            content=result["response"],
            agent=result["agent"],
            agent_icon=result["agent_icon"],
            agent_name=result["agent_name"],
            chart_path=chart_path,
            rerouted=result["rerouted"],
            classification_time_ms=result["classification_time_ms"],
            total_time_ms=result["total_time_ms"],
        )
        mgr.add_message_to_active(am)

        return jsonify(_resp(
            result["agent"], result["agent_icon"], result["agent_name"],
            result["response"], result["rerouted"],
            result["classification_time_ms"], result["total_time_ms"],
            chart_url, cid,
        ))

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


def _resp(agent, icon, name, response, rerouted, cls_ms, tot_ms, chart_url, cid):
    return {
        "agent": agent,
        "agent_icon": icon,
        "agent_name": name,
        "response": response,
        "rerouted": rerouted,
        "classification_time_ms": cls_ms,
        "total_time_ms": tot_ms,
        "chart_url": chart_url,
        "conversation_id": cid,
    }


# ══════════════════════════════════════════════════════════════════════════════
# API: Streaming Chat (SSE)
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/chat/stream", methods=["POST"])
def chat_stream():
    """
    Server-Sent Events endpoint for streaming analytics responses.
    Falls back gracefully for non-analytics queries.
    """
    import json as _json
    import time as _time

    data = request.get_json() or {}
    message = (data.get("message") or "").strip()
    cid = data.get("conversation_id")

    if not message:
        return jsonify({"error": "Message required"}), 400

    def generate():
        try:
            from ui.state.session import Message

            mgr  = _get_mgr()
            orch = _get_orch()

            # Activate / create conversation
            if cid:
                mgr.switch_conversation(cid)
            if mgr.get_active_conversation() is None:
                mgr.new_conversation()
            active_cid = mgr.active_conversation_id

            # Save user message
            mgr.add_message_to_active(Message(role="user", content=message))

            # ── Orchestrator commands ──
            cmd_result = orch.handle_orchestrator_commands(message)
            if cmd_result:
                yield f"data: {_json.dumps({'type':'token','text':cmd_result})}\n\n"
                yield f"data: {_json.dumps({'type':'done','meta':{'agent':'normal','agent_name':'Orchestrateur','agent_icon':'🎯','chart_url':None,'conversation_id':active_cid}})}\n\n"
                mgr.add_message_to_active(Message(role="assistant", content=cmd_result, agent="normal", agent_name="Orchestrateur", agent_icon="🎯"))
                return

            # ── Classify ──
            t0 = _time.time()
            yield f"data: {_json.dumps({'type':'status','text':'Classification…'})}\n\n"
            agent_key = orch.classify(message)
            cls_ms = (_time.time() - t0) * 1000

            # ── Route to correct handler ──
            if agent_key == "analytics":
                # Stream analytics
                full_text = ""
                chart_url = None
                for event in orch.analytics_agent.stream_chat(message):
                    yield f"data: {_json.dumps(event)}\n\n"
                    if event["type"] == "token":
                        full_text += event["text"]
                    elif event["type"] == "output":
                        full_text += "\n" + event["text"]
                    elif event["type"] == "chart":
                        chart_url = event["url"]
                    elif event["type"] == "done":
                        tot_ms = (_time.time() - t0) * 1000
                        meta = {
                            "agent": "analytics", "agent_name": "Analyste de Données",
                            "agent_icon": "📊", "chart_url": chart_url,
                            "conversation_id": active_cid,
                            "classification_time_ms": cls_ms,
                            "total_time_ms": tot_ms,
                        }
                        yield f"data: {_json.dumps({'type':'done','meta':meta})}\n\n"
                        mgr.add_message_to_active(Message(
                            role="assistant", content=full_text.strip() or "✅ Analyse terminée.",
                            agent="analytics", agent_name="Analyste de Données", agent_icon="📊",
                            chart_path=None,
                        ))
                        return
            else:
                # Non-analytics: fall back to regular routing, stream as single token
                yield f"data: {_json.dumps({'type':'status','text':'Recherche…'})}\n\n"
                result = orch.route(message)
                response_text = result["response"]
                chart_url = None
                chart_path = extract_chart_path(response_text)
                if chart_path and os.path.exists(chart_path):
                    chart_url = "/charts/" + os.path.basename(chart_path)
                yield f"data: {_json.dumps({'type':'token','text':response_text})}\n\n"
                tot_ms = (_time.time() - t0) * 1000
                meta = {
                    "agent": result["agent"], "agent_name": result["agent_name"],
                    "agent_icon": result["agent_icon"], "chart_url": chart_url,
                    "conversation_id": active_cid,
                    "classification_time_ms": cls_ms, "total_time_ms": tot_ms,
                }
                yield f"data: {_json.dumps({'type':'done','meta':meta})}\n\n"
                mgr.add_message_to_active(Message(
                    role="assistant", content=response_text,
                    agent=result["agent"], agent_name=result["agent_name"],
                    agent_icon=result["agent_icon"], chart_path=chart_path,
                ))
        except Exception as e:
            traceback.print_exc()
            yield f"data: {_json.dumps({'type':'error','text':str(e)})}\n\n"

    return Response(
        stream_with_context(generate()),
        content_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
            "Connection": "keep-alive",
        },
    )


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import io, sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    print("\n" + "=" * 58)
    print("  Assistant Tourisme Maroc -- Ministère du Tourisme")
    print("  Ministere du Tourisme, Artisanat & Economie Sociale")
    print("=" * 58 + "\n")

    print("Initialisation du système...")
    try:
        _get_orch()
        _get_mgr()
        print("✅ Système prêt!\n")
    except Exception as exc:
        print(f"⚠️  Avertissement lors de l'init: {exc}")
        print("   Le système réessaiera à la première requête.\n")

    print("🌐 Serveur disponible sur: http://localhost:5000")
    print("   Appuyez sur Ctrl+C pour arrêter.\n")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False, threaded=True)
