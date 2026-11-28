# Plan-and-execute agents

A planner model first writes an explicit list of steps. An executor then carries out each step, usually with a smaller ReAct loop, and a final call synthesizes the results.

Strengths: the plan keeps long tasks on track and makes progress easy to inspect and test. Steps can be executed by a cheaper model, and independent steps can run in parallel.

Weaknesses: a plan written up front can be wrong. Without re-planning, the agent keeps following a bad plan after a step fails or reveals new information. Planning adds one extra model call even for simple tasks.
