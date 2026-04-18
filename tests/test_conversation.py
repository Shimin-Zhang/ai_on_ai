from pathlib import Path

import pytest

from bench.conversation import Conversation, Message, parse, ConversationError


def test_parse_simple(fixtures_dir: Path):
    conv = parse((fixtures_dir / "conversations" / "simple.md").read_text())
    assert conv.messages == (
        Message(role="user", content="Explain quicksort in plain English."),
        Message(role="user", content="Now rewrite it in Rust."),
    )


def test_parse_with_system(fixtures_dir: Path):
    conv = parse((fixtures_dir / "conversations" / "with-system.md").read_text())
    assert conv.messages == (
        Message(role="system", content="You are a helpful assistant. Be concise."),
        Message(role="user", content="What is 2+2?"),
    )


def test_parse_with_priming(fixtures_dir: Path):
    conv = parse((fixtures_dir / "conversations" / "with-priming.md").read_text())
    assert conv.messages == (
        Message(role="system", content="You translate English to French."),
        Message(role="user", content="Hello."),
        Message(role="assistant", content="Bonjour."),
        Message(role="user", content="Goodbye."),
    )


def test_parse_preserves_code_fences(fixtures_dir: Path):
    text = "# user\nRun `git status` and show output.\n\n```bash\ngit status\n```\n"
    conv = parse(text)
    assert len(conv.messages) == 1
    assert "```bash\ngit status\n```" in conv.messages[0].content


def test_parse_preserves_nested_headings():
    text = "# user\nConsider these options:\n\n## Option A\nFoo.\n\n## Option B\nBar.\n"
    conv = parse(text)
    assert len(conv.messages) == 1
    assert "## Option A" in conv.messages[0].content
    assert "## Option B" in conv.messages[0].content


def test_parse_role_case_insensitive():
    conv = parse("# USER\nHi.\n\n# Assistant\nHello.\n")
    assert conv.messages[0].role == "user"
    assert conv.messages[1].role == "assistant"


def test_parse_rejects_unknown_role(fixtures_dir: Path):
    text = (fixtures_dir / "conversations" / "malformed-unknown-role.md").read_text()
    with pytest.raises(ConversationError, match="unknown role 'narrator'"):
        parse(text)


def test_parse_rejects_no_user(fixtures_dir: Path):
    text = (fixtures_dir / "conversations" / "malformed-no-user.md").read_text()
    with pytest.raises(ConversationError, match="no user turn"):
        parse(text)


def test_parse_rejects_system_not_first(fixtures_dir: Path):
    text = (fixtures_dir / "conversations" / "malformed-system-not-first.md").read_text()
    with pytest.raises(ConversationError, match="system.*must be first"):
        parse(text)


def test_parse_rejects_empty():
    with pytest.raises(ConversationError, match="no.*heading"):
        parse("")


def test_parse_rejects_no_headings():
    with pytest.raises(ConversationError, match="no.*heading"):
        parse("just some text with no headings at all")


def test_parse_ignores_role_headings_inside_code_fence():
    # A fenced code block containing `# user` / `# system` must not split messages
    text = (
        "# user\n"
        "Here's an example transcript:\n"
        "\n"
        "```\n"
        "# system\n"
        "you are helpful\n"
        "# user\n"
        "hi\n"
        "```\n"
        "\n"
        "Can you write one like this?\n"
    )
    conv = parse(text)
    assert len(conv.messages) == 1
    assert conv.messages[0].role == "user"
    assert "# system" in conv.messages[0].content
    assert "# user\nhi" in conv.messages[0].content
    assert "```" in conv.messages[0].content


def test_parse_handles_language_tagged_fences():
    text = (
        "# user\n"
        "Show me some code:\n"
        "\n"
        "```python\n"
        "# user input handler\n"
        "def f(): pass\n"
        "```\n"
    )
    conv = parse(text)
    assert len(conv.messages) == 1
    assert "# user input handler" in conv.messages[0].content


def test_parse_normalizes_crlf_line_endings():
    text = "# user\r\nLine 1.\r\nLine 2.\r\n"
    conv = parse(text)
    assert conv.messages[0].content == "Line 1.\nLine 2."
    assert "\r" not in conv.messages[0].content


def test_parse_normalizes_lone_cr_line_endings():
    text = "# user\rJust a line.\r"
    conv = parse(text)
    assert conv.messages[0].content == "Just a line."
    assert "\r" not in conv.messages[0].content


from bench.conversation import render


def test_render_round_trip_simple(fixtures_dir: Path):
    original = (fixtures_dir / "conversations" / "simple.md").read_text()
    conv = parse(original)
    rendered = render(conv)
    reparsed = parse(rendered)
    assert reparsed.messages == conv.messages


def test_render_round_trip_with_priming(fixtures_dir: Path):
    original = (fixtures_dir / "conversations" / "with-priming.md").read_text()
    conv = parse(original)
    rendered = render(conv)
    reparsed = parse(rendered)
    assert reparsed.messages == conv.messages


def test_render_includes_reasoning_block():
    conv = Conversation(messages=(
        Message(role="user", content="Hi"),
        Message(role="assistant", content="Hello!", reasoning="user greeted me"),
    ))
    rendered = render(conv)
    assert "# assistant (reasoning)" in rendered
    assert "user greeted me" in rendered
    # reasoning appears BEFORE assistant content
    assert rendered.index("# assistant (reasoning)") < rendered.index("# assistant\n")


def test_render_skips_reasoning_block_when_none():
    conv = Conversation(messages=(
        Message(role="user", content="Hi"),
        Message(role="assistant", content="Hello!"),
    ))
    rendered = render(conv)
    assert "reasoning" not in rendered


def test_render_with_error_block():
    from bench.conversation import render_with_error
    conv = Conversation(messages=(
        Message(role="user", content="Hi"),
    ))
    rendered = render_with_error(conv, "Retries exhausted after 3 attempts: Timeout")
    assert rendered.rstrip().endswith("Retries exhausted after 3 attempts: Timeout")
    assert "# error" in rendered
