# Native tool calling

Modern model APIs accept a list of tools, each with a name, a description and a JSON schema for its arguments. The model replies with structured tool calls instead of free text, which removes the fragile regex parsing that early agents relied on.

Good tool descriptions matter as much as good prompts: say what the tool does, when to use it, and what each argument means. Validate arguments before running a tool, and return validation errors to the model as tool results so it can correct the call instead of crashing the run.

When a model requests several independent tool calls in one turn, they can be executed concurrently and their results returned together.
