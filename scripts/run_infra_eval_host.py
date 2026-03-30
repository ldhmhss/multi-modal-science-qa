from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.infra_assessment import run_docker_assessment, run_e2e_assessment, run_k8s_assessment, summarize_infra_assessment
from src.eval.latest_eval_store import build_latest_eval_payload, save_latest_eval
from src.eval.web_eval_data import ROUTE_EVAL_DATASET


def _post_chat_turn(base_url: str, session_id: str, user_question: str, timeout_seconds: float) -> dict:
    body = json.dumps(
        {
            "session_id": session_id,
            "user_question": user_question,
        }
    ).encode("utf-8")
    req = Request(
        url=f"{base_url.rstrip('/')}/chat/turn",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=max(5.0, float(timeout_seconds))) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _find_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def _probe_k8s_service(namespace: str, chat_timeout_seconds: float) -> dict:
    port = _find_open_port()
    proc = subprocess.Popen(  # noqa: S603
        ["kubectl", "-n", namespace, "port-forward", "service/rag-api", f"{port}:80"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    result = {
        "port": port,
        "ready": False,
        "ready_elapsed_ms": 0.0,
        "chat_ok": False,
        "chat_latency_ms": 0.0,
        "error": "",
    }
    try:
        started = time.perf_counter()
        deadline = time.perf_counter() + 60.0
        while time.perf_counter() < deadline:
            try:
                with urlopen(f"http://127.0.0.1:{port}/ready", timeout=5.0) as resp:  # noqa: S310
                    if int(getattr(resp, "status", 0) or 0) == 200:
                        result["ready"] = True
                        break
            except Exception:
                time.sleep(1.0)
        result["ready_elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        if result["ready"]:
            chat_started = time.perf_counter()
            try:
                state = _post_chat_turn(
                    f"http://127.0.0.1:{port}",
                    session_id=f"k8s-verify-{uuid.uuid4().hex[:10]}",
                    user_question="上一题为什么选A？",
                    timeout_seconds=chat_timeout_seconds,
                )
                result["chat_ok"] = str(state.get("status", "") or "") == "completed"
            except Exception as exc:  # noqa: BLE001
                result["chat_ok"] = False
                result["error"] = str(exc)
            result["chat_latency_ms"] = round((time.perf_counter() - chat_started) * 1000.0, 3)
        else:
            result["error"] = "k8s service ready timeout"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except Exception:  # noqa: BLE001
            proc.kill()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run host-side infra assessment and persist the latest result for the web eval page.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running service base URL for end-to-end requests.")
    parser.add_argument(
        "--image-tag",
        default="science-qa-rag-platform:eval",
        help="Docker image tag used during assessment.",
    )
    parser.add_argument("--namespace", default="rag-qa", help="Kubernetes namespace used during assessment.")
    parser.add_argument("--e2e-requests", type=int, default=12, help="Total end-to-end requests.")
    parser.add_argument("--e2e-concurrency", type=int, default=3, help="Concurrent end-to-end workers.")
    parser.add_argument("--chat-timeout-seconds", type=float, default=30.0, help="End-to-end single request timeout.")
    parser.add_argument("--skip-build", action="store_true", help="Skip Docker build and only assess runtime readiness.")
    parser.add_argument("--skip-runtime-probe", action="store_true", help="Skip Docker runtime readiness probe.")
    args = parser.parse_args()

    started = time.perf_counter()
    docker_result = run_docker_assessment(
        project_root=PROJECT_ROOT,
        image_tag=args.image_tag,
        skip_build=bool(args.skip_build),
        skip_runtime_probe=bool(args.skip_runtime_probe),
        build_timeout_seconds=1800.0,
        startup_timeout_seconds=120.0,
        chat_timeout_seconds=args.chat_timeout_seconds,
    )
    k8s_result = run_k8s_assessment(
        manifest_dir=PROJECT_ROOT / "k8s",
        namespace=args.namespace,
        timeout_seconds=20.0,
    )
    if bool(k8s_result.get("live", {}).get("available", False)):
        k8s_result["service_probe"] = _probe_k8s_service(args.namespace, args.chat_timeout_seconds)
    e2e_questions = [str(item.get("input", "")).strip() for item in ROUTE_EVAL_DATASET if isinstance(item, dict)]
    e2e_result = run_e2e_assessment(
        run_turn=lambda session_id, user_question: _post_chat_turn(
            args.base_url,
            session_id=session_id,
            user_question=user_question,
            timeout_seconds=args.chat_timeout_seconds,
        ),
        questions=e2e_questions,
        requests=max(1, int(args.e2e_requests)),
        concurrency=max(1, int(args.e2e_concurrency)),
        timeout_seconds=max(30.0, float(args.chat_timeout_seconds)),
    )

    e2e_summary = e2e_result.get("summary", {}) if isinstance(e2e_result.get("summary"), dict) else {}
    e2e_latency = e2e_summary.get("latency_ms", {}) if isinstance(e2e_summary.get("latency_ms"), dict) else {}
    docker_runtime = docker_result.get("runtime", {}) if isinstance(docker_result.get("runtime"), dict) else {}
    docker_resource_probe = docker_result.get("resource_probe", {}) if isinstance(docker_result.get("resource_probe"), dict) else {}
    docker_image = docker_result.get("image", {}) if isinstance(docker_result.get("image"), dict) else {}
    k8s_live = k8s_result.get("live", {}) if isinstance(k8s_result.get("live"), dict) else {}
    k8s_pods = k8s_live.get("pods", {}) if isinstance(k8s_live.get("pods"), dict) else {}
    k8s_top = k8s_live.get("top", {}) if isinstance(k8s_live.get("top"), dict) else {}
    k8s_service_probe = k8s_result.get("service_probe", {}) if isinstance(k8s_result.get("service_probe"), dict) else {}
    docker_image_size_mb = round(float(docker_image.get("size_bytes", 0) or 0) / (1024.0 * 1024.0), 3)
    result = {
        "total": 3,
        "dataset_count": 3,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
        "source": "host",
        "metrics": {
            "docker_ready": 1.0 if bool(docker_runtime.get("ready", False)) else 0.0,
            "docker_health_ok": 1.0 if bool(docker_runtime.get("health_reliable", False)) else 0.0,
            "docker_limited_ready": 1.0 if bool(docker_resource_probe.get("ready", False)) else 0.0,
            "docker_build_ms": float(docker_result.get("build", {}).get("elapsed_ms", 0.0) or 0.0),
            "docker_startup_ms": float(docker_runtime.get("ready_elapsed_ms", 0.0) or 0.0),
            "docker_image_size_mb": docker_image_size_mb,
            "docker_limited_chat_latency_ms": float(docker_resource_probe.get("smoke_chat_latency_ms", 0.0) or 0.0),
            "k8s_static_pass_rate": round(float(k8s_result.get("static", {}).get("pass_rate", 0.0) or 0.0), 4),
            "k8s_live_ready_rate": round(float(k8s_pods.get("ready_rate", 0.0) or 0.0), 4),
            "k8s_hpa_count": float(len(k8s_live.get("hpa", []) or [])) if isinstance(k8s_live.get("hpa"), list) else 0.0,
            "k8s_pod_restart_total": float(k8s_pods.get("restart_total", 0) or 0),
            "k8s_pod_count": float(k8s_pods.get("total", 0) or 0),
            "k8s_total_cpu_m": float(k8s_top.get("total_cpu_m", 0) or 0),
            "k8s_total_memory_mi": float(k8s_top.get("total_memory_mi", 0) or 0),
            "k8s_service_ready": 1.0 if bool(k8s_service_probe.get("ready", False)) else 0.0,
            "k8s_service_chat_ok": 1.0 if bool(k8s_service_probe.get("chat_ok", False)) else 0.0,
            "k8s_service_ready_ms": float(k8s_service_probe.get("ready_elapsed_ms", 0.0) or 0.0),
            "k8s_service_chat_latency_ms": float(k8s_service_probe.get("chat_latency_ms", 0.0) or 0.0),
            "e2e_success_rate": float(e2e_summary.get("success_rate", 0.0) or 0.0),
            "e2e_qps": float(e2e_summary.get("achieved_qps", 0.0) or 0.0),
            "e2e_p95_ms": float(e2e_latency.get("p95", 0.0) or 0.0),
            "e2e_error_requests": float(e2e_summary.get("error_requests", 0) or 0),
        },
        "docker": docker_result,
        "k8s": k8s_result,
        "e2e": e2e_result,
    }
    result["summary"] = summarize_infra_assessment(result)

    logs_dir = PROJECT_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    raw_path = logs_dir / "infra_eval_manual_latest.json"
    raw_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = build_latest_eval_payload(
        eval_type="infra",
        job_id=f"host-{uuid.uuid4().hex[:10]}",
        status="completed",
        result=result,
    )
    payload["source"] = "host"
    save_latest_eval(logs_dir / "latest_eval_result_infra_host.json", payload)

    print(json.dumps({"raw_path": str(raw_path), "payload_path": str(logs_dir / "latest_eval_result_infra_host.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
