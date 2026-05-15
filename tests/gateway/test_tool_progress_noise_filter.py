from gateway.run import _should_suppress_tool_progress


def test_suppresses_low_signal_terminal_reconnaissance():
    assert _should_suppress_tool_progress(
        "terminal",
        "/bin/bash -lc 'git status --short --branch'",
        {"command": "/bin/bash -lc 'git status --short --branch'"},
    )
    assert _should_suppress_tool_progress(
        "terminal",
        "/bin/bash -lc \"rg --files -g 'AGENTS.md'\"",
        {"command": "/bin/bash -lc \"rg --files -g 'AGENTS.md'\""},
    )
    assert _should_suppress_tool_progress(
        "terminal",
        "cat backend/package.json",
        {"command": "cat backend/package.json"},
    )
    assert _should_suppress_tool_progress(
        "terminal",
        "test -d frontend/node_modules",
        {"command": "test -d frontend/node_modules"},
    )


def test_keeps_actionable_terminal_progress():
    assert not _should_suppress_tool_progress(
        "terminal",
        "npm run start:dev",
        {"command": "npm run start:dev"},
    )
    assert not _should_suppress_tool_progress(
        "terminal",
        "npm test -- --runInBand",
        {"command": "npm test -- --runInBand"},
    )
    assert not _should_suppress_tool_progress(
        "terminal",
        "git commit -m fix",
        {"command": "git commit -m fix"},
    )
    assert not _should_suppress_tool_progress(
        "apply_patch",
        "update app.py",
        {"command": "ls"},
    )
