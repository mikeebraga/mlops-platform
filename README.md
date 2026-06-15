# mlops-platform

Production-grade MLOps platform built on a Kubernetes-native stack.  
Demonstrates end-to-end ML lifecycle management: data ingestion → training → model registry → serving → GitOps-driven deployment.

## Stack

| Layer | Technology |
|---|---|
| Orchestration | Kubernetes (Kind / Minikube) |
| GitOps | ArgoCD |
| Experiment Tracking | MLflow |
| Model Serving | FastAPI |
| CI/CD | GitHub Actions |
| Security | Non-root containers, distroless images, NetworkPolicies |

## Repository Layout

```
mlops-platform/
├── apps/
│   ├── model-training/     # Training scripts, MLflow integration
│   └── model-serving/      # FastAPI inference server
├── gitops/
│   ├── argo-apps/          # ArgoCD Application manifests
│   └── k8s-manifests/      # Deployments, Services, NetworkPolicies
└── .github/workflows/      # CI/CD pipeline definitions
```

## Security Posture

- All containers run as non-root (UID 1000)
- Minimal base images (distroless / alpine)
- Zero hardcoded secrets — all credentials via Kubernetes Secrets or external secret managers
- NetworkPolicies enforce least-privilege pod communication
- CKS-aligned hardening throughout

## Domain

Environmental / climate ML — predicting meteorological indicators using NOAA public datasets.
