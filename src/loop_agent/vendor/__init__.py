"""Vendored, self-contained copies of deltaflow's reusable harness layers.

`deltaflow_ai` (provider streaming layer) and `deltaflow_agent` (portable agent
loop, harness, tools, and events) are copied verbatim from the deltaflow project
with their imports rewritten to the ``loop_agent.vendor`` namespace. They are
kept dependency-free from the rest of loop_agent so the harness can be swapped or
upgraded independently.
"""
from __future__ import annotations

