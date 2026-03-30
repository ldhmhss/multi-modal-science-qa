# Kubernetes Deployment Guide

## 1. What is included

- `namespace.yaml`: dedicated namespace (`rag-qa`).
- `configmap.yaml`: non-sensitive runtime configs.
- `secret.example.yaml`: secret template (`MODEL_API_KEY`, optional Chroma headers).
- `pvc.yaml`: persistent volumes for vector data, datasets, and logs.
- `vector-store.yaml`: stateful Chroma service (StatefulSet + Service).
- `rag-api.yaml`: stateless API service (Deployment + Service).
- `ingress.yaml`: external HTTP entry.
- `ops.yaml`: HPA + PDB + ServiceMonitor.
- `indexer.yaml`: index build Job + nightly consistency CronJob.
- `kustomization.yaml`: one-command apply entry.

## 2. Deploy

1. Create a real secret file based on `secret.example.yaml`.
2. Apply all resources:

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/pvc.yaml
kubectl apply -f k8s/vector-store.yaml
kubectl apply -f k8s/rag-api.yaml
kubectl apply -f k8s/ops.yaml
kubectl apply -f k8s/ingress.yaml
kubectl apply -f k8s/indexer.yaml
```

Or use kustomize:

```bash
kubectl apply -k k8s/
```

Note: `kustomization.yaml` intentionally does not include `secret.example.yaml`. Apply your real secret separately.

## 3. Verify

```bash
kubectl -n rag-qa get pods
kubectl -n rag-qa get svc
kubectl -n rag-qa get ingress
kubectl -n rag-qa get hpa
```

Health endpoints:

- liveness: `/live`
- readiness: `/ready`
- startup: `/health`
- metrics: `/metrics`

