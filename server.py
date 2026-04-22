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
import uuid
from datetime import datetime
from typing import Optional

# ── Path setup ──
# server.py lives one level above chatbotfinal/ — resolve the actual code root
_SERVER_DIR  = os.path.dirname(os.path.abspath(__file__))
_CODE_ROOT   = os.path.join(_SERVER_DIR, "chatbotfinal")
PROJECT_ROOT = _CODE_ROOT if os.path.isdir(_CODE_ROOT) else _SERVER_DIR
sys.path.insert(0, PROJECT_ROOT)

from flask import Flask, request, jsonify, send_file, send_from_directory, abort, Response, g, stream_with_context

from config.settings import (
    APF_DATA_PATH,
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_WEBSEARCH_DEPLOYMENT,
    CORS_ALLOWED_ORIGINS,
    SESSION_COOKIE_NAME,
    SESSION_COOKIE_SECURE,
    ensure_runtime_directories,
    validate_config,
)

app = Flask(__name__)
ensure_runtime_directories()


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

def _is_origin_allowed(origin: Optional[str]) -> bool:
    """Check whether a cross-origin request origin is allowed."""
    if not origin:
        return False
    return origin in CORS_ALLOWED_ORIGINS


def _get_history_dir(session_id: str) -> str:
    """Return the session-scoped history directory."""
    return os.path.join(PROJECT_ROOT, "chat_history", session_id)


def _current_session_id() -> str:
    """Return the current request-scoped session id."""
    return g.session_id


def _runtime_status() -> dict:
    """Build a lightweight readiness snapshot without forcing agent startup."""
    try:
        validate_config(require_tavily=False)
        llm_ready = True
        config_error = None
    except Exception as exc:
        llm_ready = False
        config_error = str(exc)

    return {
        "status": "ready" if llm_ready else "degraded",
        "platform": "Assistant Tourisme Maroc",
        "llm_ready": llm_ready,
        "web_search_ready": bool(
            AZURE_OPENAI_API_KEY and AZURE_OPENAI_API_KEY.strip()
            and AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_ENDPOINT.strip()
            and AZURE_OPENAI_WEBSEARCH_DEPLOYMENT and AZURE_OPENAI_WEBSEARCH_DEPLOYMENT.strip()
        ),
        "dataset_ready": os.path.exists(APF_DATA_PATH),
        "azure": {
            "endpoint_configured": bool(AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_ENDPOINT.strip()),
            "deployment_configured": bool(AZURE_OPENAI_DEPLOYMENT and AZURE_OPENAI_DEPLOYMENT.strip()),
            "api_key_configured": bool(AZURE_OPENAI_API_KEY and AZURE_OPENAI_API_KEY.strip()),
        },
        "config_error": config_error,
        "ts": datetime.now().isoformat(),
    }


@app.before_request
def _bind_session():
    """Bind or create a stable browser session id for per-user isolation."""
    session_id = request.cookies.get(SESSION_COOKIE_NAME)
    if not session_id:
        session_id = uuid.uuid4().hex
        g._new_session_cookie = session_id
    g.session_id = session_id


@app.after_request
def _apply_response_headers(response):
    """Apply security headers, optional CORS, and the session cookie."""
    origin = request.headers.get("Origin")
    if _is_origin_allowed(origin):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = "GET,POST,PATCH,DELETE,OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Credentials"] = "true"
        response.headers["Vary"] = "Origin"

    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "same-origin")

    if hasattr(g, "_new_session_cookie"):
        response.set_cookie(
            SESSION_COOKIE_NAME,
            g._new_session_cookie,
            httponly=True,
            samesite="Lax",
            secure=SESSION_COOKIE_SECURE,
            max_age=60 * 60 * 24 * 30,
        )

    return response

@app.route("/api/<path:path>", methods=["OPTIONS"])
def _options(path):
    return "", 204


# ══════════════════════════════════════════════════════════════════════════════
# Session-scoped registries
# ══════════════════════════════════════════════════════════════════════════════

_session_managers = {}
_orchestrators = {}
_registry_lock = threading.Lock()


def _get_orch(conversation_id: str):
    """Get or create the orchestrator for one session+conversation pair."""
    session_id = _current_session_id()
    key = (session_id, conversation_id)
    if key in _orchestrators:
        return _orchestrators[key]

    with _registry_lock:
        if key not in _orchestrators:
            from agents.orchestrator import Orchestrator
            _orchestrators[key] = Orchestrator()
        return _orchestrators[key]


def _get_mgr():
    """Get or create the session manager for the current browser session."""
    session_id = _current_session_id()
    if session_id in _session_managers:
        return _session_managers[session_id]

    with _registry_lock:
        if session_id not in _session_managers:
            from ui.state.session import SessionManager
            _session_managers[session_id] = SessionManager(
                history_dir=_get_history_dir(session_id)
            )
        return _session_managers[session_id]


def _clear_orchestrators(conversation_id: Optional[str] = None) -> None:
    """Drop cached orchestrators for the current session."""
    session_id = _current_session_id()
    with _registry_lock:
        if conversation_id is None:
            keys = [key for key in _orchestrators if key[0] == session_id]
        else:
            keys = [(session_id, conversation_id)]
        for key in keys:
            _orchestrators.pop(key, None)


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
    snapshot = _runtime_status()
    status_code = 200 if snapshot["status"] == "ready" else 503
    return jsonify(snapshot), status_code


@app.route("/api/status")
def status():
    snapshot = _runtime_status()
    mgr = _get_mgr()
    payload = {
        **snapshot,
        "conversation_count": len(mgr.get_conversation_list()),
    }
    if snapshot["status"] != "ready":
        return jsonify(payload), 503

    conversations = mgr.get_conversation_list()
    active = mgr.get_active_conversation()
    try:
        orch = _get_orch(active.id) if active else None
    except Exception as exc:
        payload["status"] = "degraded"
        payload["config_error"] = str(exc)
        return jsonify(payload), 503
    payload.update({
        "datasets": len(orch.analytics_agent.datasets) if orch else 0,
        "year_range": {"min": orch.min_year if orch else None, "max": orch.max_year if orch else None},
        "last_agent": orch.last_agent if orch else None,
        "message_count": orch.message_count if orch else 0,
        "conversation_count": len(conversations),
    })
    return jsonify(payload)


# ══════════════════════════════════════════════════════════════════════════════
# API: Conversations
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/conversations", methods=["GET"])
def list_conversations():
    return jsonify(_get_mgr().get_conversation_list())


@app.route("/api/conversations", methods=["POST"])
def new_conversation():
    mgr = _get_mgr()
    conv = mgr.new_conversation()
    return jsonify({"id": conv.id, "title": conv.title, "created_at": conv.created_at})


@app.route("/api/conversations/<cid>", methods=["GET"])
def get_conversation(cid):
    conv = _get_mgr().get_conversation(cid)
    if not conv:
        return jsonify({"error": "Not found"}), 404
    return jsonify(conv.to_dict())


@app.route("/api/conversations/<cid>/title", methods=["PATCH"])
def update_conversation_title(cid):
    data = request.get_json() or {}
    title = (data.get("title") or "").strip()
    if not title:
        return jsonify({"error": "Title required"}), 400

    conv = _get_mgr().rename_conversation(cid, title)
    if not conv:
        return jsonify({"error": "Not found"}), 404
    return jsonify({
        "id": conv.id,
        "title": conv.title,
        "updated_at": conv.updated_at,
    })


@app.route("/api/conversations/<cid>/activate", methods=["POST"])
def activate_conversation(cid):
    conv = _get_mgr().switch_conversation(cid)
    if not conv:
        return jsonify({"error": "Not found"}), 404
    return jsonify({"success": True})


@app.route("/api/conversations/<cid>", methods=["DELETE"])
def delete_conversation(cid):
    if _get_mgr().delete_conversation(cid):
        _clear_orchestrators(cid)
        return jsonify({"success": True})
    return jsonify({"error": "Not found"}), 404


@app.route("/api/conversations/clear", methods=["POST"])
def clear_all():
    mgr = _get_mgr()
    count = mgr.clear_all_history()
    _clear_orchestrators()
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
        conv = mgr.ensure_conversation(cid)
        cid = conv.id
        orch = _get_orch(cid)

        # Save user message
        mgr.add_message(cid, Message(role="user", content=message))

        # ── Orchestrator commands: /help, /agents, /history, /cache, /resetall ──
        cmd_result = orch.handle_orchestrator_commands(message)
        if cmd_result:
            am = Message(role="assistant", content=cmd_result,
                         agent="normal", agent_name="Orchestrateur", agent_icon="🎯")
            mgr.add_message(cid, am)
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
            mgr.add_message(cid, am)
            return jsonify(_resp("analytics", "📊", "Analyste de Données",
                                 text, False, 0.0, 0.0, None, cid))

        if lower.startswith("/switch "):
            ds_name = message.split(None, 1)[1]
            text = orch.analytics_agent.switch_dataset(ds_name)
            am = Message(role="assistant", content=text, agent="analytics",
                         agent_name="Analyste de Données", agent_icon="📊")
            mgr.add_message(cid, am)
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
        mgr.add_message(cid, am)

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
            conv = mgr.ensure_conversation(cid)
            active_cid = conv.id
            orch = _get_orch(active_cid)

            # Save user message
            mgr.add_message(active_cid, Message(role="user", content=message))

            # ── Orchestrator commands ──
            cmd_result = orch.handle_orchestrator_commands(message)
            if cmd_result:
                yield f"data: {_json.dumps({'type':'token','text':cmd_result})}\n\n"
                yield f"data: {_json.dumps({'type':'done','meta':{'agent':'normal','agent_name':'Orchestrateur','agent_icon':'🎯','chart_url':None,'conversation_id':active_cid}})}\n\n"
                mgr.add_message(active_cid, Message(role="assistant", content=cmd_result, agent="normal", agent_name="Orchestrateur", agent_icon="🎯"))
                return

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
                yield f"data: {_json.dumps({'type':'token','text':text})}\n\n"
                yield f"data: {_json.dumps({'type':'done','meta':{'agent':'analytics','agent_name':'Analyste de Données','agent_icon':'📊','chart_url':None,'conversation_id':active_cid}})}\n\n"
                mgr.add_message(active_cid, Message(role="assistant", content=text, agent="analytics", agent_name="Analyste de Données", agent_icon="📊"))
                orch.record_streamed_response(message, "analytics", text, False)
                return

            if lower.startswith("/switch "):
                ds_name = message.split(None, 1)[1]
                text = orch.analytics_agent.switch_dataset(ds_name)
                yield f"data: {_json.dumps({'type':'token','text':text})}\n\n"
                yield f"data: {_json.dumps({'type':'done','meta':{'agent':'analytics','agent_name':'Analyste de Données','agent_icon':'📊','chart_url':None,'conversation_id':active_cid}})}\n\n"
                mgr.add_message(active_cid, Message(role="assistant", content=text, agent="analytics", agent_name="Analyste de Données", agent_icon="📊"))
                orch.record_streamed_response(message, "analytics", text, False)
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
                yield f"data: {_json.dumps({'type':'meta','meta':{'agent':'analytics','agent_name':'Analyste de Données','agent_icon':'📊'}})}\n\n"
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
                        chart_path = (
                            os.path.join(PROJECT_ROOT, chart_url.lstrip("/"))
                            if chart_url else None
                        )
                        mgr.add_message(active_cid, Message(
                            role="assistant", content=full_text.strip() or "✅ Analyse terminée.",
                            agent="analytics", agent_name="Analyste de Données", agent_icon="📊",
                            chart_path=chart_path,
                        ))
                        orch.record_streamed_response(
                            message,
                            "analytics",
                            full_text.strip() or "✅ Analyse terminée.",
                            False,
                        )
                        return
            else:
                # Non-analytics: stream from the selected agent when possible
                icons = {"normal": "🏛️", "researcher": "🔍"}
                names = {"normal": "Assistant Général", "researcher": "Chercheur Tourisme"}
                status_text = "Recherche…" if agent_key == "researcher" else "Rédaction…"
                yield f"data: {_json.dumps({'type':'status','text':status_text})}\n\n"
                yield f"data: {_json.dumps({'type':'meta','meta':{'agent':agent_key,'agent_name':names.get(agent_key, 'Agent'),'agent_icon':icons.get(agent_key, '🤖')}})}\n\n"

                if agent_key == "researcher":
                    stream = orch.researcher_agent.stream_chat(message)
                else:
                    stream = orch.normal_agent.stream_chat(message)

                response_text = ""
                for event in stream:
                    yield f"data: {_json.dumps(event)}\n\n"
                    if event["type"] == "token":
                        response_text += event["text"]
                    elif event["type"] == "error":
                        response_text = event["text"]
                        tot_ms = (_time.time() - t0) * 1000
                        meta = {
                            "agent": agent_key,
                            "agent_name": names.get(agent_key, "Agent"),
                            "agent_icon": icons.get(agent_key, "🤖"),
                            "chart_url": None,
                            "conversation_id": active_cid,
                            "classification_time_ms": cls_ms,
                            "total_time_ms": tot_ms,
                        }
                        yield f"data: {_json.dumps({'type':'done','meta':meta})}\n\n"
                        mgr.add_message(active_cid, Message(
                            role="assistant", content=response_text,
                            agent=agent_key, agent_name=names.get(agent_key, "Agent"),
                            agent_icon=icons.get(agent_key, "🤖"), chart_path=None,
                        ))
                        orch.record_streamed_response(message, agent_key, response_text, False)
                        return

                tot_ms = (_time.time() - t0) * 1000
                meta = {
                    "agent": agent_key, "agent_name": names.get(agent_key, "Agent"),
                    "agent_icon": icons.get(agent_key, "🤖"), "chart_url": None,
                    "conversation_id": active_cid,
                    "classification_time_ms": cls_ms, "total_time_ms": tot_ms,
                }
                yield f"data: {_json.dumps({'type':'done','meta':meta})}\n\n"
                mgr.add_message(active_cid, Message(
                    role="assistant", content=response_text,
                    agent=agent_key, agent_name=names.get(agent_key, "Agent"),
                    agent_icon=icons.get(agent_key, "🤖"), chart_path=None,
                ))
                orch.record_streamed_response(message, agent_key, response_text, False)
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
    snapshot = _runtime_status()
    if snapshot["status"] == "ready":
        print("✅ Système prêt!\n")
    else:
        print("⚠️  Démarrage en mode dégradé.")
        if snapshot["config_error"]:
            print(snapshot["config_error"])
        print()

    print("🌐 Serveur disponible sur: http://localhost:5000")
    print("   Appuyez sur Ctrl+C pour arrêter.\n")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False, threaded=True)
