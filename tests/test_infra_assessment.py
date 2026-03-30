from __future__ import annotations

from pathlib import Path

from src.eval.infra_assessment import (
    evaluate_k8s_static,
    parse_kubectl_top_pods,
    summarize_infra_assessment,
    summarize_records,
)


def test_summarize_records() -> None:
    records = [
        {"ok": True, "latency_ms": 10.0, "status_code": 200},
        {"ok": True, "latency_ms": 20.0, "status_code": 200},
        {"ok": False, "latency_ms": 30.0, "status_code": 500, "error": "x"},
    ]
    out = summarize_records(records, elapsed_seconds=1.0)
    assert out["total_requests"] == 3
    assert out["ok_requests"] == 2
    assert out["error_requests"] == 1
    assert out["latency_ms"]["p95"] >= out["latency_ms"]["p50"]


def test_parse_kubectl_top_pods() -> None:
    raw = """
rag-api-abc 120m 256Mi
vector-store-0 80m 1Gi
"""
    out = parse_kubectl_top_pods(raw)
    assert out["pod_count"] == 2
    assert out["total_cpu_m"] == 200
    assert out["total_memory_mi"] == 1280


def test_evaluate_k8s_static_all_checks_pass(tmp_path: Path) -> None:
    files = {
        "namespace.yaml": "kind: Namespace\n",
        "configmap.yaml": "kind: ConfigMap\n",
        "pvc.yaml": "kind: PersistentVolumeClaim\n",
        "vector-store.yaml": "kind: StatefulSet\n",
        "rag-api.yaml": "livenessProbe: {}\nreadinessProbe: {}\nstartupProbe: {}\n",
        "ops.yaml": "kind: HorizontalPodAutoscaler\n---\nkind: PodDisruptionBudget\n---\nkind: ServiceMonitor\n",
        "ingress.yaml": "kind: Ingress\n",
        "indexer.yaml": "kind: Job\n---\nkind: CronJob\n",
        "kustomization.yaml": "resources: []\n",
    }

    for name, content in files.items():
        (tmp_path / name).write_text(content, encoding="utf-8")

    out = evaluate_k8s_static(tmp_path)
    assert out["file_exists"]["rag_api"] is True
    assert out["checks"]["required_files_present"] is True
    assert out["checks"]["rag_api_has_liveness_probe"] is True
    assert out["checks"]["rag_api_has_readiness_probe"] is True
    assert out["checks"]["rag_api_has_startup_probe"] is True
    assert out["checks"]["vector_store_is_statefulset"] is True
    assert out["checks"]["ops_has_hpa"] is True
    assert out["checks"]["ops_has_pdb"] is True
    assert out["checks"]["ops_has_service_monitor"] is True
    assert out["checks"]["indexer_has_job"] is True
    assert out["checks"]["indexer_has_cronjob"] is True
    assert out["pass_rate"] == 1.0


def test_summarize_infra_assessment_builds_section_overview() -> None:
    result = {
        "docker": {
            "available": True,
            "image_tag": "science-qa-rag-platform:eval",
            "build": {"ok": True, "elapsed_ms": 1234.0},
            "image": {"size_human": "512.00 MB"},
            "runtime": {
                "ready": True,
                "health_reliable": True,
                "ready_elapsed_ms": 456.0,
                "smoke_chat_ok": True,
                "smoke_chat_latency_ms": 78.0,
            },
            "resource_probe": {
                "ready": True,
                "health_reliable": True,
                "ready_elapsed_ms": 789.0,
                "smoke_chat_ok": True,
                "smoke_chat_latency_ms": 95.0,
            },
        },
        "k8s": {
            "static": {"pass_rate": 1.0},
            "live": {
                "available": True,
                "pods": {"total": 2, "ready_rate": 1.0, "restart_total": 0},
                "hpa": [{"name": "rag-api"}],
                "top": {"total_cpu_m": 200, "total_memory_mi": 512},
            },
        },
        "e2e": {
            "total": 30,
            "concurrency": 4,
            "summary": {
                "success_rate": 1.0,
                "achieved_qps": 8.5,
                "error_requests": 0,
                "latency_ms": {"p95": 240.0, "p99": 320.0},
            },
        },
    }

    out = summarize_infra_assessment(result)
    assert out["overall_status"] == "pass"
    assert out["docker"]["status"] == "pass"
    assert out["k8s"]["status"] == "pass"
    assert out["e2e"]["status"] == "pass"
    assert any("端到端成功率" in item for item in out["overall_highlights"])


def test_summarize_infra_assessment_marks_missing_live_cluster_as_warn() -> None:
    result = {
        "docker": {
            "available": True,
            "image_tag": "science-qa-rag-platform:eval",
            "build": {"ok": True, "elapsed_ms": 100.0},
            "image": {"size_human": "256.00 MB"},
            "runtime": {"skipped": True},
        },
        "k8s": {
            "static": {"pass_rate": 0.9},
            "live": {"available": False, "reason": "cluster_unreachable"},
        },
        "e2e": {
            "total": 10,
            "concurrency": 2,
            "summary": {
                "success_rate": 0.9,
                "achieved_qps": 3.2,
                "error_requests": 1,
                "latency_ms": {"p95": 1200.0, "p99": 1500.0},
            },
        },
    }

    out = summarize_infra_assessment(result)
    assert out["overall_status"] == "warn"
    assert out["k8s"]["status"] == "warn"
    assert any("无法连接 Kubernetes 集群" in item for item in out["k8s"]["highlights"])
