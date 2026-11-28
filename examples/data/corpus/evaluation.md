# Evaluating agents

Agents are hard to evaluate because the same task can be solved along many paths. Useful measurements include task success rate on a fixed set of tasks, number of steps and tool calls, token cost, latency, and how often the agent hits its step budget.

Deterministic replays help: record the model's responses once, then replay them with a scripted provider to test the orchestration code without network calls or API costs. Traces of every step make failures debuggable.
