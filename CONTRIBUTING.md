# Contributing

Bug reports, test cases and suggestions are welcome as issues. For code, data or documentation, open a
pull request.

By opening a pull request you agree to [ADDITIONAL_TERMS.md](ADDITIONAL_TERMS.md), in particular
Section 3: your contribution is assigned to (or exclusively licensed to) the copyright holder, who may
use it, including commercially, under any license. If that is not acceptable to you, please open an
issue instead of a pull request.

Before submitting:

- `uv run ruff check .` passes and `uv run pytest -m "not slow"` passes.
- Numbers you add to the reference database carry a source and a verification level; do not add
  values from memory.
- A change to the model that is meant to improve a result is described, with its test and decision
  rule, before the numbers are computed.
