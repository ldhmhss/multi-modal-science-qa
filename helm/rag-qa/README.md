# Helm Chart: rag-qa

## Install

```bash
helm upgrade --install rag-qa ./helm/rag-qa \
  --namespace rag-qa \
  --create-namespace \
  -f helm/rag-qa/values.yaml \
  -f helm/rag-qa/values-staging.yaml \
  --set secret.MODEL_API_KEY=YOUR_KEY
```

## Environment values

- `values-dev.yaml`
- `values-staging.yaml`
- `values-prod.yaml`

## What this chart deploys

- Stateless `rag-api` Deployment + Service.
- Stateful `vector-store` StatefulSet + Service.
- Optional PVCs (`vector`, `rag-data`, `logs`).
- Optional Ingress.
- Optional HPA + PDB.
- Optional ServiceMonitor for Prometheus.
- Optional index build Job and index consistency CronJob.

