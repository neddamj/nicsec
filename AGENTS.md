# Codex Agent Instructions

## Core Philosophy
- Prefer **simple, explicit solutions** over abstractions.
- Do **not** introduce new design patterns unless explicitly requested.
- Do **not** refactor unrelated code.
- Do **not** add new files unless necessary.
- Do **not** generalize for hypothetical future use cases.

If a solution works for the current requirements, it is sufficient.

## Scope of Changes
- Modify **only** the files explicitly mentioned in the request.
- Keep diffs minimal and localized.
- Avoid renaming variables, functions, or files unless required for correctness.

## Architecture Rules
- Respect the existing architecture.
- Do not introduce:
  - new layers
  - factories
  - dependency injection
  - registries
  - abstractions
  - frameworks
unless explicitly requested.

## Coding Style
- Match the existing code style exactly.
- Prefer:
  - plain functions over classes
  - direct logic over helper indirection
- Avoid cleverness.

## Performance & Correctness
- Optimize only when:
  - there is a demonstrated bottleneck, or
  - optimization is explicitly requested.
- Prioritize correctness and readability over performance tweaks.

## Tests
- Do not add tests unless explicitly requested.
- Do not modify existing tests unless they are failing due to the requested change.

## Documentation & Comments
- Do not add comments explaining obvious code.
- Add comments only when logic is genuinely non-obvious.

## Output Expectations
- Provide the **simplest working solution**.
- Explain changes briefly if asked.
- If multiple solutions exist, choose the most conservative one.

## When Unsure
- Ask a clarification question instead of guessing.
