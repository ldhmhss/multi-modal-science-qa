from __future__ import annotations

import json
import socket
import statistics
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable
from urllib.error import URLError
from urllib.request import Request, urlopen


STATUS_ORDER = {"pass": 3, "warn": 2, "fail": 1, "unknown": 0}


def _quantile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    idx = int(max(0.0, min(1.0, float(p))) * (len(sorted_values) - 1))
    return float(sorted_values[idx])


def summarize_records(records: list[dict[str, Any]], elapsed_seconds: float) -> dict[str, Any]:
    total = len(records)
    ok_count = sum(1 for row in records if bool(row.get("ok", False)))
    err_count = total - ok_count

    latencies = [float(row.get("latency_ms", 0.0) or 0.0) for row in records]
    latencies.sort()

    avg = statistics.mean(latencies) if latencies else 0.0
    p50 = _quantile(latencies, 0.50)
    p95 = _quantile(latencies, 0.95)
    p99 = _quantile(latencies, 0.99)
    max_v = max(latencies) if latencies else 0.0

    success_rate = (ok_count / total) if total else 0.0
    achieved_qps = (total / elapsed_seconds) if elapsed_seconds > 0 else 0.0

    return {
        "total_requests": total,
        "ok_requests": ok_count,
        "error_requests": err_count,
        "success_rate": round(success_rate, 6),
        "achieved_qps": round(achieved_qps, 3),
        "latency_ms": {
            "avg": round(avg, 3),
            "p50": round(p50, 3),
            "p95": round(p95, 3),
            "p99": round(p99, 3),
            "max": round(max_v, 3),
        },
    }


def parse_kubectl_top_pods(raw: str) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    total_cpu_m = 0
    total_mem_mi = 0

    for line in str(raw or "").splitlines():
        text = line.strip()
        if not text:
            continue
        parts = text.split()
        if len(parts) < 3:
            continue
        name, cpu_text, mem_text = parts[0], parts[1], parts[2]
        rows.append({"pod": name, "cpu": cpu_text, "memory": mem_text})

        if cpu_text.endswith("m"):
            try:
                total_cpu_m += int(cpu_text[:-1])
            except ValueError:
                pass
        elif cpu_text:
            try:
                total_cpu_m += int(float(cpu_text) * 1000)
            except ValueError:
                pass

        if mem_text.lower().endswith("mi"):
            try:
                total_mem_mi += int(mem_text[:-2])
            except ValueError:
                pass
        elif mem_text.lower().endswith("gi"):
            try:
                total_mem_mi += int(float(mem_text[:-2]) * 1024)
            except ValueError:
                pass

    return {
        "pods": rows,
        "pod_count": len(rows),
        "total_cpu_m": total_cpu_m,
        "total_memory_mi": total_mem_mi,
    }


def _read_text_if_exists(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")


def evaluate_k8s_static(manifest_dir: Path) -> dict[str, Any]:
    files = {
        "namespace": manifest_dir / "namespace.yaml",
        "configmap": manifest_dir / "configmap.yaml",
        "pvc": manifest_dir / "pvc.yaml",
        "vector_store": manifest_dir / "vector-store.yaml",
        "rag_api": manifest_dir / "rag-api.yaml",
        "ops": manifest_dir / "ops.yaml",
        "ingress": manifest_dir / "ingress.yaml",
        "indexer": manifest_dir / "indexer.yaml",
        "kustomization": manifest_dir / "kustomization.yaml",
    }

    exists = {name: path.exists() for name, path in files.items()}

    rag_api_text = _read_text_if_exists(files["rag_api"])
    vector_store_text = _read_text_if_exists(files["vector_store"])
    ops_text = _read_text_if_exists(files["ops"])
    indexer_text = _read_text_if_exists(files["indexer"])

    checks = {
        "required_files_present": all(exists.values()),
        "rag_api_has_liveness_probe": "livenessProbe" in rag_api_text,
        "rag_api_has_readiness_probe": "readinessProbe" in rag_api_text,
        "rag_api_has_startup_probe": "startupProbe" in rag_api_text,
        "vector_store_is_statefulset": "kind: StatefulSet" in vector_store_text,
        "ops_has_hpa": "kind: HorizontalPodAutoscaler" in ops_text,
        "ops_has_pdb": "kind: PodDisruptionBudget" in ops_text,
        "ops_has_service_monitor": "kind: ServiceMonitor" in ops_text,
        "indexer_has_job": "kind: Job" in indexer_text,
        "indexer_has_cronjob": "kind: CronJob" in indexer_text,
    }

    pass_count = sum(1 for value in checks.values() if value)
    total_checks = len(checks)

    return {
        "manifest_dir": str(manifest_dir),
        "files": {name: str(path) for name, path in files.items()},
        "file_exists": exists,
        "checks": checks,
        "pass_count": pass_count,
        "total_checks": total_checks,
        "pass_rate": round(pass_count / total_checks, 4) if total_checks else 0.0,
    }


def _run_command(
    command: list[str],
    *,
    cwd: Path | None = None,
    timeout_seconds: float = 30.0,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=max(1.0, float(timeout_seconds)),
            check=False,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return {
            "ok": completed.returncode == 0,
            "command": command,
            "exit_code": int(completed.returncode),
            "elapsed_ms": elapsed_ms,
            "stdout": str(completed.stdout or "").strip(),
            "stderr": str(completed.stderr or "").strip(),
        }
    except FileNotFoundError as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return {
            "ok": False,
            "command": command,
            "exit_code": -1,
            "elapsed_ms": elapsed_ms,
            "stdout": "",
            "stderr": str(exc),
        }
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return {
            "ok": False,
            "command": command,
            "exit_code": -2,
            "elapsed_ms": elapsed_ms,
            "stdout": str((exc.stdout or "")).strip(),
            "stderr": f"timeout after {timeout_seconds}s",
        }


def _find_open_port(start_port: int = 18080, end_port: int = 18180) -> int:
    for port in range(int(start_port), int(end_port) + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free tcp port found for docker runtime probe")


def _probe_http_json_ok(url: str, timeout_seconds: float = 3.0) -> tuple[bool, int]:
    try:
        with urlopen(url, timeout=max(1.0, float(timeout_seconds))) as resp:  # noqa: S310
            status = int(getattr(resp, "status", 0) or 0)
            return status == 200, status
    except Exception:
        return False, 0


def _run_docker_runtime_probe(
    *,
    image_tag: str,
    startup_timeout_seconds: float,
    chat_timeout_seconds: float,
    cpu_limit: str | None = None,
    memory_limit: str | None = None,
) -> dict[str, Any]:
    port = _find_open_port()
    container_name = f"agent-eval-{uuid.uuid4().hex[:8]}"
    command = [
        "docker",
        "run",
        "-d",
        "--rm",
        "--name",
        container_name,
        "-p",
        f"{port}:8000",
    ]
    if cpu_limit:
        command += ["--cpus", str(cpu_limit)]
    if memory_limit:
        command += ["--memory", str(memory_limit)]
    command += [
        "-e",
        "MODEL_INFERENCE_MODE=stub",
        "-e",
        "MODEL_API_KEY=dummy",
        "-e",
        "CHROMA_CLIENT_MODE=local",
        "-e",
        "CHROMA_PERSIST_DIR=/tmp/chroma-eval",
        "-e",
        "LOG_FILE_ENABLED=false",
        image_tag,
    ]
    run_cmd = _run_command(command, timeout_seconds=60.0)
    runtime: dict[str, Any] = {
        "port": port,
        "container_name": container_name,
        "run": run_cmd,
        "ready": False,
        "ready_elapsed_ms": 0.0,
        "health_ok": False,
        "health_reliable": False,
        "health_status_codes": [],
        "smoke_chat_ok": False,
        "smoke_chat_latency_ms": 0.0,
    }
    if not run_cmd.get("ok", False):
        return runtime

    readiness_started = time.perf_counter()
    ready_deadline = time.perf_counter() + max(5.0, float(startup_timeout_seconds))
    while time.perf_counter() < ready_deadline:
        ok, _ = _probe_http_json_ok(f"http://127.0.0.1:{port}/ready")
        if ok:
            runtime["ready"] = True
            break
        time.sleep(1.0)
    runtime["ready_elapsed_ms"] = round((time.perf_counter() - readiness_started) * 1000.0, 3)

    if runtime["ready"]:
        health_status_codes: list[int] = []
        health_ok_count = 0
        for _ in range(3):
            ok, status_code = _probe_http_json_ok(f"http://127.0.0.1:{port}/health")
            health_status_codes.append(status_code)
            health_ok_count += 1 if ok else 0
            time.sleep(0.2)
        runtime["health_status_codes"] = health_status_codes
        runtime["health_ok"] = health_ok_count > 0
        runtime["health_reliable"] = health_ok_count == 3

        request_started = time.perf_counter()
        body = json.dumps(
            {
                "session_id": f"docker-eval-{uuid.uuid4().hex[:8]}",
                "user_question": "上一题为什么选A？",
            }
        ).encode("utf-8")
        req = Request(
            url=f"http://127.0.0.1:{port}/chat/turn",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=max(5.0, float(chat_timeout_seconds))) as resp:  # noqa: S310
                runtime["smoke_chat_ok"] = int(getattr(resp, "status", 0) or 0) == 200
        except Exception:
            runtime["smoke_chat_ok"] = False
        runtime["smoke_chat_latency_ms"] = round((time.perf_counter() - request_started) * 1000.0, 3)

    _run_command(["docker", "stop", container_name], timeout_seconds=20.0)
    return runtime


def _format_bytes(raw_size: int | None) -> str:
    if raw_size is None or raw_size < 0:
        return "未知"
    size = float(raw_size)
    unit = "B"
    for candidate in ("KB", "MB", "GB", "TB"):
        if size < 1024.0:
            break
        size /= 1024.0
        unit = candidate
    return f"{size:.2f} {unit}"


def _pct_text(value: float) -> str:
    return f"{max(0.0, float(value or 0.0)) * 100.0:.1f}%"


def _status_text(status: str) -> str:
    mapping = {
        "pass": "通过",
        "warn": "告警",
        "fail": "失败",
        "unknown": "未知",
    }
    return mapping.get(str(status or "").strip().lower(), "未知")


def _combine_statuses(*statuses: str) -> str:
    best = "unknown"
    best_rank = -1
    for item in statuses:
        status = str(item or "unknown").strip().lower() or "unknown"
        rank = STATUS_ORDER.get(status, 0)
        if rank > best_rank:
            best = status
            best_rank = rank
    return best


def _bool_text(value: bool) -> str:
    return "是" if bool(value) else "否"


def _infra_reason_text(reason: str) -> str:
    mapping = {
        "docker_unavailable_or_daemon_unreachable": "当前运行环境无法直接访问宿主机 Docker 或 Docker 守护进程",
        "docker_build_failed": "容器镜像构建失败",
        "kubectl_not_checked": "尚未检查 Kubernetes 集群",
        "kubectl_unavailable": "当前运行环境未安装 kubectl，无法直连 Kubernetes 集群",
        "cluster_unreachable": "kubectl 已安装，但当前无法连接 Kubernetes 集群",
        "host_tools_unavailable_in_container": "服务运行在容器内，无法直接评估宿主机 Docker 或 Kubernetes",
    }
    key = str(reason or "").strip()
    return mapping.get(key, key or "未知原因")


def summarize_docker_assessment(result: dict[str, Any]) -> dict[str, Any]:
    build = result.get("build", {}) if isinstance(result.get("build"), dict) else {}
    runtime = result.get("runtime", {}) if isinstance(result.get("runtime"), dict) else {}
    resource_probe = result.get("resource_probe", {}) if isinstance(result.get("resource_probe"), dict) else {}
    available = bool(result.get("available", False))
    build_skipped = bool(build.get("skipped", False))
    runtime_skipped = bool(runtime.get("skipped", False))
    build_ok = build_skipped or bool(build.get("ok", False))
    runtime_ready = bool(runtime.get("ready", False))
    health_reliable = bool(runtime.get("health_reliable", False))
    smoke_chat_ok = bool(runtime.get("smoke_chat_ok", False))
    limited_ready = bool(resource_probe.get("ready", False))
    limited_health_reliable = bool(resource_probe.get("health_reliable", False))

    if not available:
        status = "fail"
    elif not build_ok:
        status = "fail"
    elif runtime_skipped:
        status = "warn"
    elif runtime_ready and smoke_chat_ok and health_reliable and limited_ready and limited_health_reliable:
        status = "pass"
    elif runtime_ready and smoke_chat_ok and health_reliable:
        status = "warn"
    else:
        status = "fail"

    highlights = [
        f"镜像标签 {result.get('image_tag', '-')}",
        f"镜像大小 {result.get('image', {}).get('size_human', '未知')}",
    ]
    if result.get("reason"):
        highlights.append(f"环境说明 {_infra_reason_text(str(result.get('reason')))}")
    if not build_skipped:
        highlights.append(f"构建耗时 {round(float(build.get('elapsed_ms', 0.0) or 0.0), 1)}ms")
    else:
        highlights.append("构建阶段已跳过")
    if runtime_skipped:
        highlights.append("运行态探测已跳过")
    else:
        highlights.append(f"容器就绪 {_bool_text(runtime_ready)}")
        highlights.append(f"就绪耗时 {round(float(runtime.get('ready_elapsed_ms', 0.0) or 0.0), 1)}ms")
        highlights.append(f"健康检查稳定 {_bool_text(health_reliable)}")
        highlights.append(f"冒烟对话 {_bool_text(smoke_chat_ok)}")
        highlights.append(f"对话延迟 {round(float(runtime.get('smoke_chat_latency_ms', 0.0) or 0.0), 1)}ms")
        if resource_probe:
            highlights.append(f"限额容器就绪 {_bool_text(limited_ready)}")
            highlights.append(f"限额健康检查稳定 {_bool_text(limited_health_reliable)}")
            highlights.append(f"限额容器启动 {round(float(resource_probe.get('ready_elapsed_ms', 0.0) or 0.0), 1)}ms")
            highlights.append(f"限额对话延迟 {round(float(resource_probe.get('smoke_chat_latency_ms', 0.0) or 0.0), 1)}ms")

    return {
        "status": status,
        "status_text": _status_text(status),
        "available": available,
        "build_ok": build_ok,
        "build_skipped": build_skipped,
        "runtime_skipped": runtime_skipped,
        "runtime_ready": runtime_ready,
        "health_reliable": health_reliable,
        "smoke_chat_ok": smoke_chat_ok,
        "limited_ready": limited_ready,
        "limited_health_reliable": limited_health_reliable,
        "image_size_human": result.get("image", {}).get("size_human", "未知"),
        "build_elapsed_ms": round(float(build.get("elapsed_ms", 0.0) or 0.0), 3),
        "ready_elapsed_ms": round(float(runtime.get("ready_elapsed_ms", 0.0) or 0.0), 3),
        "smoke_chat_latency_ms": round(float(runtime.get("smoke_chat_latency_ms", 0.0) or 0.0), 3),
        "limited_ready_elapsed_ms": round(float(resource_probe.get("ready_elapsed_ms", 0.0) or 0.0), 3),
        "limited_smoke_chat_latency_ms": round(float(resource_probe.get("smoke_chat_latency_ms", 0.0) or 0.0), 3),
        "highlights": highlights,
    }


def summarize_k8s_assessment(result: dict[str, Any]) -> dict[str, Any]:
    static = result.get("static", {}) if isinstance(result.get("static"), dict) else {}
    live = result.get("live", {}) if isinstance(result.get("live"), dict) else {}
    service_probe = result.get("service_probe", {}) if isinstance(result.get("service_probe"), dict) else {}
    pods = live.get("pods", {}) if isinstance(live.get("pods"), dict) else {}
    top = live.get("top", {}) if isinstance(live.get("top"), dict) else {}
    live_available = bool(live.get("available", False))
    static_pass_rate = float(static.get("pass_rate", 0.0) or 0.0)
    ready_rate = float(pods.get("ready_rate", 0.0) or 0.0)
    restart_total = int(pods.get("restart_total", 0) or 0)
    hpa_count = len(live.get("hpa", []) or []) if isinstance(live.get("hpa"), list) else 0
    pod_count = int(pods.get("total", 0) or 0)
    service_ready = bool(service_probe.get("ready", False))
    service_chat_ok = bool(service_probe.get("chat_ok", False))

    if static_pass_rate < 0.8:
        status = "fail"
    elif not live_available:
        status = "warn"
    elif ready_rate >= 0.95 and restart_total == 0:
        status = "pass"
    elif ready_rate >= 0.8:
        status = "warn"
    else:
        status = "fail"

    highlights = [
        f"静态清单通过率 {_pct_text(static_pass_rate)}",
        f"在线集群可达 {_bool_text(live_available)}",
        f"就绪 Pod 比例 {_pct_text(ready_rate)}",
        f"Pod 重启次数 {restart_total}",
        f"HPA 数量 {hpa_count}",
        f"Pod 数量 {pod_count}",
    ]
    if service_probe:
        highlights.append(f"K8s 服务就绪 {_bool_text(service_ready)}")
        highlights.append(f"K8s 服务就绪耗时 {round(float(service_probe.get('ready_elapsed_ms', 0.0) or 0.0), 1)}ms")
        highlights.append(f"K8s 对话冒烟 {_bool_text(service_chat_ok)}")
        highlights.append(f"K8s 对话延迟 {round(float(service_probe.get('chat_latency_ms', 0.0) or 0.0), 1)}ms")
    if top:
        highlights.append(f"CPU 总量 {int(top.get('total_cpu_m', 0) or 0)}m")
        highlights.append(f"内存总量 {int(top.get('total_memory_mi', 0) or 0)}Mi")
    if not live_available and live.get("reason"):
        highlights.append(f"不可达原因 {_infra_reason_text(str(live.get('reason')))}")

    return {
        "status": status,
        "status_text": _status_text(status),
        "static_pass_rate": round(static_pass_rate, 4),
        "live_available": live_available,
        "ready_rate": round(ready_rate, 4),
        "restart_total": restart_total,
        "hpa_count": hpa_count,
        "pod_count": pod_count,
        "total_cpu_m": int(top.get("total_cpu_m", 0) or 0),
        "total_memory_mi": int(top.get("total_memory_mi", 0) or 0),
        "service_ready": service_ready,
        "service_chat_ok": service_chat_ok,
        "highlights": highlights,
    }


def summarize_e2e_assessment(result: dict[str, Any]) -> dict[str, Any]:
    summary = result.get("summary", {}) if isinstance(result.get("summary"), dict) else {}
    latency = summary.get("latency_ms", {}) if isinstance(summary.get("latency_ms"), dict) else {}
    success_rate = float(summary.get("success_rate", 0.0) or 0.0)
    error_requests = int(summary.get("error_requests", 0) or 0)
    p95_ms = float(latency.get("p95", 0.0) or 0.0)
    p99_ms = float(latency.get("p99", 0.0) or 0.0)
    achieved_qps = float(summary.get("achieved_qps", 0.0) or 0.0)

    if success_rate >= 0.95 and p95_ms <= 5000.0 and error_requests == 0:
        status = "pass"
    elif success_rate >= 0.8 and p95_ms <= 10000.0:
        status = "warn"
    else:
        status = "fail"

    highlights = [
        f"请求数 {int(result.get('total', 0) or 0)}",
        f"并发度 {int(result.get('concurrency', 0) or 0)}",
        f"成功率 {_pct_text(success_rate)}",
        f"吞吐量 {achieved_qps:.3f} 次/秒",
        f"P95 延迟 {p95_ms:.1f}ms",
        f"P99 延迟 {p99_ms:.1f}ms",
        f"错误请求 {error_requests}",
    ]

    return {
        "status": status,
        "status_text": _status_text(status),
        "requests": int(result.get("total", 0) or 0),
        "concurrency": int(result.get("concurrency", 0) or 0),
        "success_rate": round(success_rate, 6),
        "achieved_qps": round(achieved_qps, 3),
        "p95_ms": round(p95_ms, 3),
        "p99_ms": round(p99_ms, 3),
        "error_requests": error_requests,
        "highlights": highlights,
    }


def summarize_infra_assessment(result: dict[str, Any]) -> dict[str, Any]:
    docker = summarize_docker_assessment(result.get("docker", {}) if isinstance(result.get("docker"), dict) else {})
    k8s = summarize_k8s_assessment(result.get("k8s", {}) if isinstance(result.get("k8s"), dict) else {})
    e2e = summarize_e2e_assessment(result.get("e2e", {}) if isinstance(result.get("e2e"), dict) else {})

    statuses = [docker["status"], k8s["status"], e2e["status"]]
    if "fail" in statuses:
        overall_status = "fail"
    elif "warn" in statuses:
        overall_status = "warn"
    elif all(item == "pass" for item in statuses):
        overall_status = "pass"
    else:
        overall_status = _combine_statuses(*statuses)

    overall_highlights = [
        f"容器层 {_status_text(docker['status'])}",
        f"编排层 {_status_text(k8s['status'])}",
        f"端到端 {_status_text(e2e['status'])}",
        f"端到端成功率 {_pct_text(e2e['success_rate'])}",
        f"端到端 P95 {e2e['p95_ms']:.1f}ms",
    ]

    return {
        "overall_status": overall_status,
        "overall_status_text": _status_text(overall_status),
        "overall_highlights": overall_highlights,
        "sections": [
            {
                "key": "docker",
                "label": "容器层",
                "status": docker["status"],
                "status_text": docker["status_text"],
                "highlights": list(docker["highlights"]),
            },
            {
                "key": "k8s",
                "label": "编排层",
                "status": k8s["status"],
                "status_text": k8s["status_text"],
                "highlights": list(k8s["highlights"]),
            },
            {
                "key": "e2e",
                "label": "端到端压测",
                "status": e2e["status"],
                "status_text": e2e["status_text"],
                "highlights": list(e2e["highlights"]),
            },
        ],
        "docker": docker,
        "k8s": k8s,
        "e2e": e2e,
    }


def run_docker_assessment(
    *,
    project_root: Path,
    image_tag: str = "science-qa-rag-platform:eval",
    skip_build: bool = False,
    skip_runtime_probe: bool = False,
    build_timeout_seconds: float = 1200.0,
    startup_timeout_seconds: float = 120.0,
    chat_timeout_seconds: float = 30.0,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "available": False,
        "image_tag": image_tag,
        "build": {"skipped": bool(skip_build)},
        "image": {},
        "runtime": {"skipped": bool(skip_runtime_probe)},
    }

    version_cmd = _run_command(["docker", "version", "--format", "{{.Server.Version}}"], timeout_seconds=20.0)
    result["version"] = version_cmd
    if not version_cmd.get("ok", False):
        result["reason"] = "docker_unavailable_or_daemon_unreachable"
        return result

    result["available"] = True

    if not skip_build:
        build_cmd = _run_command(
            ["docker", "build", "-t", image_tag, "-f", "Dockerfile", "."],
            cwd=project_root,
            timeout_seconds=build_timeout_seconds,
        )
        result["build"] = build_cmd
        if not build_cmd.get("ok", False):
            result["reason"] = "docker_build_failed"
            return result

    inspect_cmd = _run_command(
        ["docker", "image", "inspect", image_tag, "--format", "{{.Size}}"],
        timeout_seconds=20.0,
    )
    size_bytes: int | None = None
    if inspect_cmd.get("ok", False):
        try:
            size_bytes = int(str(inspect_cmd.get("stdout", "")).strip())
        except ValueError:
            size_bytes = None

    result["image"] = {
        "inspect": inspect_cmd,
        "size_bytes": size_bytes,
        "size_human": _format_bytes(size_bytes),
    }

    if skip_runtime_probe:
        return result

    runtime = _run_docker_runtime_probe(
        image_tag=image_tag,
        startup_timeout_seconds=startup_timeout_seconds,
        chat_timeout_seconds=chat_timeout_seconds,
    )
    result["runtime"] = runtime
    if not runtime.get("run", {}).get("ok", False):
        return result

    result["resource_probe"] = _run_docker_runtime_probe(
        image_tag=image_tag,
        startup_timeout_seconds=startup_timeout_seconds,
        chat_timeout_seconds=chat_timeout_seconds,
        cpu_limit="1.0",
        memory_limit="1g",
    )
    return result


def run_k8s_assessment(
    *,
    manifest_dir: Path,
    namespace: str = "rag-qa",
    timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    static_eval = evaluate_k8s_static(manifest_dir)
    out: dict[str, Any] = {
        "namespace": namespace,
        "static": static_eval,
        "live": {
            "available": False,
            "reason": "kubectl_not_checked",
        },
    }

    kubectl_client = _run_command(["kubectl", "version", "--client", "--output=json"], timeout_seconds=timeout_seconds)
    if not kubectl_client.get("ok", False):
        out["live"] = {
            "available": False,
            "reason": "kubectl_unavailable",
            "client_check": kubectl_client,
        }
        return out

    cluster_info = _run_command(["kubectl", "cluster-info"], timeout_seconds=timeout_seconds)
    if not cluster_info.get("ok", False):
        out["live"] = {
            "available": False,
            "reason": "cluster_unreachable",
            "client_check": kubectl_client,
            "cluster_info": cluster_info,
        }
        return out

    pods_cmd = _run_command(
        ["kubectl", "-n", namespace, "get", "pods", "-o", "json"],
        timeout_seconds=timeout_seconds,
    )
    deploy_cmd = _run_command(
        ["kubectl", "-n", namespace, "get", "deploy", "-o", "json"],
        timeout_seconds=timeout_seconds,
    )
    hpa_cmd = _run_command(
        ["kubectl", "-n", namespace, "get", "hpa", "-o", "json"],
        timeout_seconds=timeout_seconds,
    )
    top_cmd = _run_command(
        ["kubectl", "-n", namespace, "top", "pods", "--no-headers"],
        timeout_seconds=timeout_seconds,
    )

    pods_payload = {}
    deployments_payload = {}
    hpa_payload = {}
    try:
        pods_payload = json.loads(str(pods_cmd.get("stdout", "") or "{}")) if pods_cmd.get("ok") else {}
    except json.JSONDecodeError:
        pods_payload = {}

    try:
        deployments_payload = json.loads(str(deploy_cmd.get("stdout", "") or "{}")) if deploy_cmd.get("ok") else {}
    except json.JSONDecodeError:
        deployments_payload = {}

    try:
        hpa_payload = json.loads(str(hpa_cmd.get("stdout", "") or "{}")) if hpa_cmd.get("ok") else {}
    except json.JSONDecodeError:
        hpa_payload = {}

    pod_items = list(pods_payload.get("items", []) or [])
    pod_total = len(pod_items)
    pod_running = 0
    pod_ready = 0
    restart_total = 0
    non_ready_pods: list[str] = []

    for item in pod_items:
        metadata = item.get("metadata", {}) if isinstance(item, dict) else {}
        status = item.get("status", {}) if isinstance(item, dict) else {}
        pod_name = str(metadata.get("name", "") or "")
        phase = str(status.get("phase", "") or "")
        if phase.lower() == "running":
            pod_running += 1

        ready_flag = False
        for cond in list(status.get("conditions", []) or []):
            if str(cond.get("type", "")) == "Ready" and str(cond.get("status", "")) == "True":
                ready_flag = True
                break
        if ready_flag:
            pod_ready += 1
        elif pod_name:
            non_ready_pods.append(pod_name)

        for container_status in list(status.get("containerStatuses", []) or []):
            try:
                restart_total += int(container_status.get("restartCount", 0) or 0)
            except (TypeError, ValueError):
                pass

    deployment_items = list(deployments_payload.get("items", []) or [])
    deployment_summary: list[dict[str, Any]] = []
    for item in deployment_items:
        metadata = item.get("metadata", {}) if isinstance(item, dict) else {}
        status = item.get("status", {}) if isinstance(item, dict) else {}
        deployment_summary.append(
            {
                "name": metadata.get("name", ""),
                "replicas": int(status.get("replicas", 0) or 0),
                "available_replicas": int(status.get("availableReplicas", 0) or 0),
                "ready_replicas": int(status.get("readyReplicas", 0) or 0),
            }
        )

    hpa_items = list(hpa_payload.get("items", []) or [])
    hpa_summary: list[dict[str, Any]] = []
    for item in hpa_items:
        metadata = item.get("metadata", {}) if isinstance(item, dict) else {}
        status = item.get("status", {}) if isinstance(item, dict) else {}
        hpa_summary.append(
            {
                "name": metadata.get("name", ""),
                "current_replicas": int(status.get("currentReplicas", 0) or 0),
                "desired_replicas": int(status.get("desiredReplicas", 0) or 0),
                "cpu_current": status.get("currentCPUUtilizationPercentage"),
            }
        )

    live = {
        "available": True,
        "client_check": kubectl_client,
        "cluster_info": cluster_info,
        "pods": {
            "total": pod_total,
            "running": pod_running,
            "ready": pod_ready,
            "ready_rate": round((pod_ready / pod_total), 4) if pod_total else 0.0,
            "restart_total": restart_total,
            "non_ready_pods": non_ready_pods,
        },
        "deployments": deployment_summary,
        "hpa": hpa_summary,
        "top": parse_kubectl_top_pods(str(top_cmd.get("stdout", "") or "")) if top_cmd.get("ok") else {},
        "raw": {
            "pods_cmd": pods_cmd,
            "deploy_cmd": deploy_cmd,
            "hpa_cmd": hpa_cmd,
            "top_cmd": top_cmd,
        },
    }
    out["live"] = live
    return out


def run_e2e_assessment(
    *,
    run_turn: Callable[[str, str], dict[str, Any]],
    questions: list[str],
    requests: int = 30,
    concurrency: int = 4,
    timeout_seconds: float = 45.0,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    total = max(1, int(requests))
    max_workers = max(1, int(concurrency))
    prompts = [str(text or "").strip() for text in questions if str(text or "").strip()]
    if not prompts:
        prompts = ["上一题为什么选A？", "请出3道地理选择题"]

    records: list[dict[str, Any]] = []

    def _run_one(index: int) -> dict[str, Any]:
        session_id = f"e2e-{uuid.uuid4().hex[:10]}"
        question = prompts[index % len(prompts)]
        started = time.perf_counter()
        try:
            state = run_turn(session_id, question)
            status = str(state.get("status", "") or "")
            final_response = str(state.get("final_response", "") or "").strip()
            ok = status == "completed" and bool(final_response)
            error = "" if ok else str(state.get("error", "state_not_completed"))
            return {
                "index": index,
                "ok": ok,
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "status_code": 200 if ok else 500,
                "error": error,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "index": index,
                "ok": False,
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "status_code": 500,
                "error": str(exc),
            }

    started = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_index = {pool.submit(_run_one, idx): idx for idx in range(total)}
        for future in as_completed(future_to_index):
            records.append(future.result())
            done += 1
            if progress_cb is not None:
                progress_cb(done, total)

    elapsed = time.perf_counter() - started
    summary = summarize_records(records, elapsed_seconds=elapsed)
    errors = [row for row in records if not bool(row.get("ok", False))]

    return {
        "total": total,
        "concurrency": max_workers,
        "elapsed_ms": round(elapsed * 1000.0, 3),
        "summary": summary,
        "error_samples": errors[:20],
        "records_sample": records[:30],
    }
