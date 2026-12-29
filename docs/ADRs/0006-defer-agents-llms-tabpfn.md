# ADR 0006: Deferring Agents, Local LLMs, EHR World Models, and Non-Commercial TabPFN

- **Status:** Accepted (2026-12-28)
- **Context:** Several 2025–2026 AI components (MCP agents, EHR world models, time-series foundation models, TabPFN `>= 2.5`) add complexity or licensing restrictions without improving causal identification.
- **Decision:** Defer LLM memos (use 100% deterministic template memos traced to `InteractionResult`), skip MCP agents for v0.1, skip EHR world models and TS foundation models, exclude TabPFN `>= 2.5` (non-commercial weights/outputs), and keep `TabICL v2` (BSD-3) strictly optional behind a `[tabular-fm]` extra pending RMSE ablation (`≥ 10%` improvement required).
- **Consequences:** Focused, fast, commercially clean, scientifically defensible core software.
