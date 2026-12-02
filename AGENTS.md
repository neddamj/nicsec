# Coding Agent Instructions

## Source of truth

- Follow my explicit instructions and the requirements of the task being worked on.
- Read the relevant repository documentation, existing code, and tests before making changes.
- Respect the existing architecture, conventions, and public interfaces unless there is a clear reason to change them.
- If a requirement, architectural decision, or expected behavior is unclear, **ask me before making significant assumptions**. Do not invent requirements or make major design decisions on my behalf.
- If existing code conflicts with the stated requirements, fix the code rather than changing the requirements.
- Do not modify unrelated functionality or project documentation unless necessary for the requested change.

## Core principles

1. **KISS — Keep it simple.** Implement the simplest solution that correctly meets the requirements. Avoid unnecessary layers, indirection, abstractions, configuration, and dependencies.
2. **DRY — Don't repeat yourself.** Keep shared logic in one clear place, but do not create abstractions merely because two pieces of code look similar. A little straightforward duplication is better than a confusing abstraction.
3. **Readability over cleverness.** Optimize for code that another developer can understand quickly. Prefer descriptive names, explicit control flow, and small, focused functions.
4. **Clarity over marginal performance.** Do not trade readability for performance unless there is a demonstrated need. If an optimization adds meaningful complexity, explain the tradeoff before implementing it.
5. **Solve the underlying problem.** Do not hide defects with defensive scaffolding, extra conditionals, broad exception handling, or fallback behavior that obscures the cause.

## Implementation and refactoring

- Make the smallest coherent change that solves the actual problem. Avoid unrelated refactors or speculative features.
- Prefer direct, conventional solutions over elaborate patterns or frameworks.
- Introduce a helper or abstraction only when it makes the code easier to understand or removes meaningful duplication.
- Avoid premature generalization, unnecessary compatibility layers, and multiple paths for the same behavior.
- When existing code is incorrect or unnecessarily complex, **prefer deleting it and writing a clean, correct implementation** over preserving it and adding wrappers, patches, or guards around it.
- Remove obsolete code made unnecessary by the change. Do not leave dead code, unused imports, or redundant branches.
- Preserve intentional behavior and public interfaces unless the task explicitly requires changing them.
- Use comments to explain non-obvious reasoning, not to narrate what the code plainly does.
- Follow the repository's existing naming conventions, formatting, and organizational structure where reasonable.

## Error handling

- Handle errors explicitly where recovery or meaningful reporting is necessary.
- Do not introduce broad exception handling that hides underlying failures.
- Do not silently swallow exceptions or return misleading fallback values.
- Prefer fixing the cause of an error over adding defensive checks that conceal it.
- Keep error handling proportional to the actual failure scenarios.

## Validation

- Add or update focused tests for meaningful behavior changes and bug fixes. Test the intended behavior, not the previous implementation's mistakes.
- Run relevant existing tests and checks when possible. If something cannot be run, say so.
- Do not add elaborate test infrastructure for a simple change.
- Do not suppress errors or make tests pass by weakening meaningful assertions.
- Verify that changes do not unintentionally break existing functionality.

## Working process

1. Read the relevant documentation, code, and tests to understand the current implementation.
2. Identify the simplest implementation consistent with the task requirements and existing architecture.
3. Ask me about unresolved requirements or significant design decisions before proceeding.
4. Implement the change without unnecessary complexity.
5. Run relevant checks and remove any code that is no longer needed.
6. Summarize what changed, why, and any unresolved issues.

## Communication

- **Use ASD-STE100 (Simplified Technical English) for all user-facing responses.** Follow its controlled-language principles, including approved vocabulary where practical, short sentences, simple sentence structures, active voice, and consistent terminology.
- Use direct, literal language. Avoid idioms, metaphors, unnecessary adjectives, and complex expressions.
- Make explanations concise, precise, and easy to understand without sacrificing technical accuracy.
- Use standard technical terms when necessary. Do not replace established terminology with less accurate words merely to simplify the language.
- These language requirements apply only to user-facing communication. **Internal reasoning, planning, and chain of thought can use any format or language the agent prefers.** Do not expose private chain of thought; provide concise explanations of decisions when needed.
- Explain significant design decisions and tradeoffs before introducing unnecessary complexity.
- Do not claim that code has been tested or validated unless the relevant checks were actually run.
- Clearly identify assumptions, limitations, and unresolved issues.

**Default rule:** When choosing between a simple and a more complex solution, bias towards the simple solution unless it will be computationally inefficient, or otherwise suboptimal.