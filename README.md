# Security Rhythm

**Lyapunov-Based Temporal Orchestration and Budget-Aware Control for Agentic SOCs**

## Overview

Integrating Large Language Model (LLM) agents into Security Operations Centers (SOCs) introduces a fundamental operational mismatch: unlike deterministic detection rules (millisecond latency, near-zero marginal cost), AI agents are slow, stochastic, and bound by strict compute and token budgets.

Naive event-driven SOAR pipelines fail under heavy-tailed alert bursts, asynchronous telemetry delays, and adversarial resource exhaustion (**Sponge Attacks**), leading to feedback storms and budget depletion on non-critical assets.

**Security Rhythm** is a two-timescale temporal control framework that formally coordinates:
1. **Continuous Rhythm (Fast Loop):** Deterministic ingestion, lightweight ML scoring (LightGBM), and automated reflex containment for critical threats.
2. **Scheduled Rhythm (Periodic Floor):** Fixed-interval proactive threat hunting to catch *low-and-slow* intrusions.
3. **Adaptive Rhythm (Slow Loop):** Real-time AI agent allocation governed by a **Lyapunov Drift-plus-Penalty** controller.

## Architecture

```mermaid
flowchart LR
    A[SOC Telemetry Stream] --> B[Continuous Rhythm<br/>LightGBM Fast Scorer]
    B -->|Critical Score| C[Deterministic Containment<br/>ms Latency]
    B -->|Alert Queues Q_z,t| D[Lyapunov Controller<br/>Drift-plus-Penalty]
    E[Scheduled Floor<br/>Threat Hunting] --> D
    F[Virtual Budget Queues<br/>Global Y_t & Per-Zone H_z,t] --> D
    G[Hysteresis & Dwell Time<br/>Regime r_t] --> D
    D -->|Budget-Bounded Allocation| H[AI Agents<br/>Triage / Investigation / Hunt]