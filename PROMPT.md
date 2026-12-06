0. Read AGENTS.md and IMPLEMENTATION_PLAN.md.
   If .ralph/last_gate_failure.txt exists, read it first and fix that before anything else.
1. Pick the SINGLE highest-priority unchecked item. Search the codebase before
   assuming it is not implemented. Nested items: pick the first unchecked leaf.
2. Implement it. Only that item. No placeholders or stubs.
3. Run the checks listed in AGENTS.md. Fix failures until green. Never delete or
   weaken a test to make it pass.
4. Tick the item in IMPLEMENTATION_PLAN.md and append what you did in parentheses
   (files, functions, test names, measured numbers). Tick a parent only when all its
   children are ticked. Add newly discovered work as new items.
   Record any operational learning in AGENTS.md.
5. git add -A, then git commit -m "<item>".
Then stop. Do not start a second item.
