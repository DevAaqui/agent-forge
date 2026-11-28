# ReAct agents

ReAct interleaves reasoning and acting. At each step the model looks at the conversation so far, decides whether it needs a tool, calls it, and reads the observation before deciding again.

Strengths: ReAct adapts on every step, so it copes well with surprises such as a failed search or an unexpected tool result. It needs no up-front plan and is simple to implement: one loop, one prompt.

Weaknesses: on long tasks ReAct can lose track of the overall goal, repeat work, or wander. Every step is a full model call over a growing context, so cost and latency grow with the number of steps. A step budget is essential to stop runaway loops.
