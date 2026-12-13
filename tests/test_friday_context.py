"""Token-aware context fitting before each model call."""

import friday_ui as ui


def _chunk(content=""):
    class Msg:
        tool_calls = []
        thinking = None

    msg = Msg()
    msg.content = content
    chunk = type("Chunk", (), {})()
    chunk.message = msg
    chunk.prompt_eval_count = None
    chunk.eval_count = None
    return chunk


def _turn(i, size=400):
    return [
        {"role": "user", "content": f"question {i} " + "x" * size},
        {"role": "assistant", "content": f"answer {i} " + "y" * size},
    ]


def test_fit_history_drops_oldest_turns_to_fit_budget(friday):
    messages = []
    for i in range(20):
        messages.extend(_turn(i))
    original_len = len(messages)
    budget = 600

    fitted = friday.fit_history(messages, budget)

    assert sum(friday.msg_tokens(m) for m in fitted) <= budget
    assert len(fitted) < original_len


def test_fit_history_preserves_the_newest_turn(friday):
    messages = []
    for i in range(20):
        messages.extend(_turn(i))

    friday.fit_history(messages, budget=600)

    assert messages[-2]["role"] == "user"
    assert "question 19" in messages[-2]["content"]
    assert "answer 19" in messages[-1]["content"]


def test_fit_history_elides_the_oldest_unprotected_tool_output(friday):
    messages = [
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"function": {"name": "read_file", "arguments": {}}}]},
        {"role": "tool", "tool_name": "read_file", "content": "x" * 2000},
        {"role": "tool", "tool_name": "read_file", "content": "newer " * 10},
        {"role": "tool", "tool_name": "read_file", "content": "newest " * 10},
    ]

    friday.fit_history(messages, budget=700)

    assert messages[2]["content"].startswith("[elided")
    assert messages[3]["content"].startswith("newer")
    assert messages[4]["content"].startswith("newest")


def test_estimate_call_budget_subtracts_overhead(friday, monkeypatch):
    monkeypatch.setitem(friday.state, "ctx", 8192)
    monkeypatch.setitem(friday.state, "prompt_tokens", 0)

    small = friday.estimate_call_budget("system", "context")
    large = friday.estimate_call_budget("system" * 1000, "context")

    assert large < small


def test_estimate_call_budget_shrinks_after_an_oversized_prompt(friday, monkeypatch):
    monkeypatch.setitem(friday.state, "ctx", 8192)
    monkeypatch.setitem(friday.state, "prompt_tokens", 0)
    base = friday.estimate_call_budget("system", "context")

    monkeypatch.setitem(friday.state, "prompt_tokens", 9000)
    shrunk = friday.estimate_call_budget("system", "context")

    assert shrunk < base


def test_stream_reply_fits_history_before_calling_the_model(friday, monkeypatch):
    seen = {}

    def spy(messages, system_text, ctx_text):
        seen["fit"] = True
        seen["context"] = ctx_text
        return messages

    class FakeClient:
        def chat(self, **_kw):
            return iter([_chunk("")])

    monkeypatch.setattr(friday, "fit_for_call", spy)
    monkeypatch.setattr(friday, "system_prompt", lambda: "stable")
    monkeypatch.setattr(friday, "context_message",
                        lambda *_a, **_k: {"role": "system", "content": "volatile"})
    monkeypatch.setattr(friday, "client", FakeClient())

    friday.stream_reply([{"role": "user", "content": "hello"}])

    assert seen["fit"] is True
    assert seen["context"] == "volatile"


def test_stream_reply_bounds_the_answer_length(friday, monkeypatch):
    """A small model at long context will loop; every call must cap its answer."""
    seen = {}

    class FakeClient:
        def chat(self, **kw):
            seen.update(kw)
            return iter([_chunk("hi")])

    monkeypatch.setattr(friday, "system_prompt", lambda: "stable")
    monkeypatch.setattr(friday, "context_message",
                        lambda *_a, **_k: {"role": "system", "content": "volatile"})
    monkeypatch.setattr(friday, "fit_for_call", lambda m, *_a, **_k: m)
    monkeypatch.setattr(friday, "client", FakeClient())

    friday.stream_reply([{"role": "user", "content": "hello"}])

    assert seen["options"]["num_predict"] == friday.MAX_REPLY_TOKENS


def test_chat_once_bounds_the_answer_length(friday, monkeypatch):
    seen = {}

    class FakeClient:
        def chat(self, **kw):
            seen.update(kw)
            return _chunk("hi")

    monkeypatch.setattr(friday, "client", FakeClient())

    friday.chat_once(model="m", messages=[{"role": "user", "content": "hi"}])

    assert seen["options"]["num_predict"] == friday.MAX_REPLY_TOKENS


def test_a_reply_cap_is_smaller_than_the_context(friday):
    assert 0 < friday.MAX_REPLY_TOKENS < friday.state["ctx"]


def test_fitting_for_a_call_does_not_alter_the_saved_chat(friday, monkeypatch):
    """Trimming belongs to the model window, not to the conversation on disk."""
    big = "line of a file\n" * 400
    messages = [
        {"role": "user", "content": "read both"},
        {"role": "tool", "tool_name": "read_file", "content": big},
        {"role": "assistant", "content": ""},
        {"role": "tool", "tool_name": "read_file", "content": big},
        {"role": "tool", "tool_name": "read_file", "content": big},
    ]
    monkeypatch.setitem(friday.state, "ctx", 2000)

    fitted = friday.fit_for_call(messages, "system", "context")

    assert messages[1]["content"] == big
    assert fitted[1]["content"] != big


def test_stream_reply_does_not_shrink_the_callers_history(friday, monkeypatch):
    big = "kept text " * 500
    messages = [{"role": "user", "content": "read it"},
                {"role": "tool", "tool_name": "read_file", "content": big}]
    monkeypatch.setitem(friday.state, "ctx", 2000)

    class FakeClient:
        def chat(self, **_kw):
            return iter([_chunk("ok")])

    monkeypatch.setattr(friday, "system_prompt", lambda: "stable")
    monkeypatch.setattr(friday, "context_message",
                        lambda *_a, **_k: {"role": "system", "content": "volatile"})
    monkeypatch.setattr(friday, "client", FakeClient())

    friday.stream_reply(messages)

    assert messages[1]["content"] == big


def test_ui_run_turn_fits_history_before_streaming(friday, monkeypatch):
    calls = []

    def spy(messages, system_text, ctx_text):
        calls.append((system_text, ctx_text))
        return messages

    class FakeClient:
        def chat(self, **_kw):
            return iter([_chunk("hi")])

    monkeypatch.setitem(ui.STATE, "messages", [])
    monkeypatch.setitem(ui.STATE, "summary", "")
    monkeypatch.setattr(ui, "persist_chat", lambda: None)
    monkeypatch.setattr(ui.F, "auto_image_for", lambda *_a, **_k: ("", "", ""))
    monkeypatch.setattr(ui.F, "auto_web_context", lambda *_a, **_k: "")
    monkeypatch.setattr(ui.F, "needs_web", lambda *_a, **_k: False)
    monkeypatch.setattr(ui.F, "fit_for_call", spy)
    monkeypatch.setattr(ui.F, "context_message",
                        lambda *_a, **_k: {"role": "system", "content": "volatile"})
    monkeypatch.setattr(ui.F, "system_prompt", lambda: "stable")
    monkeypatch.setattr(ui.F, "chat_stream", lambda **_kw: iter([_chunk("hi")]))

    ui.run_turn("hello")

    assert calls and calls[0][0] == "stable"


# ------------------------------------------------- what Ollama really gave us
def test_effective_ctx_never_exceeds_the_loaded_window(friday, monkeypatch):
    """Ollama silently shrinks num_ctx; budgeting against the request loses text."""
    monkeypatch.setitem(friday.state, "ctx", 49152)
    monkeypatch.setattr(friday, "loaded_context", lambda: 32768)

    assert friday.effective_ctx() == 32768


def test_effective_ctx_trusts_the_request_when_nothing_is_loaded(friday, monkeypatch):
    monkeypatch.setitem(friday.state, "ctx", 16384)
    monkeypatch.setattr(friday, "loaded_context", lambda: 0)

    assert friday.effective_ctx() == 16384


def test_estimate_call_budget_plans_against_the_loaded_window(friday, monkeypatch):
    monkeypatch.setitem(friday.state, "ctx", 49152)
    monkeypatch.setitem(friday.state, "prompt_tokens", 0)
    monkeypatch.setattr(friday, "loaded_context", lambda: 16384)

    budget = friday.estimate_call_budget("system", "context")

    assert budget < 16384


# ------------------------------------------------- elision keeps a digest
def test_elided_tool_output_keeps_head_and_tail_and_says_it_was_real(friday):
    """A bare '[elided N chars]' reads as 'that never happened' and invites a re-read."""
    text = "FIRST LINE of the table\n" + "filler " * 400 + "\nLAST LINE total 42"
    messages = [
        {"role": "user", "content": "read it"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"function": {"name": "read_file", "arguments": {}}}]},
        {"role": "tool", "tool_name": "read_file", "content": text},
        {"role": "tool", "tool_name": "read_file", "content": "newer"},
        {"role": "tool", "tool_name": "read_file", "content": "newest"},
    ]

    friday.fit_history(messages, budget=900)

    note = messages[2]["content"]
    assert note.startswith("[elided")
    assert "FIRST LINE" in note
    assert "LAST LINE" in note
    assert "was real" in note


# ------------------------------------------------- thinking must not eat the answer
def test_think_can_be_forced_off_for_one_call(friday, monkeypatch):
    monkeypatch.setitem(friday.state, "think", True)
    monkeypatch.setitem(friday.state, "think_ok", True)

    assert friday.think_kw() == {"think": True}
    assert friday.think_kw(False) == {"think": False}


def test_stream_reply_retries_without_thinking_when_it_answers_nothing(friday, monkeypatch):
    """A thinking model can spend the whole budget reasoning, then emit no answer."""
    calls = []

    class FakeClient:
        def chat(self, **kw):
            calls.append(kw.get("think"))
            return iter([_chunk("" if len(calls) == 1 else "answer")])

    monkeypatch.setitem(friday.state, "think", True)
    monkeypatch.setitem(friday.state, "think_ok", True)
    monkeypatch.setattr(friday, "system_prompt", lambda: "stable")
    monkeypatch.setattr(friday, "context_message",
                        lambda *_a, **_k: {"role": "system", "content": "volatile"})
    monkeypatch.setattr(friday, "fit_for_call", lambda m, *_a, **_k: m)
    monkeypatch.setattr(friday, "client", FakeClient())

    text, native = friday.stream_reply([{"role": "user", "content": "hello"}])

    assert calls == [True, False]
    assert text == "answer"
    assert native == []


# ------------------------------------------------- the thinking switch reaches the call
def _wire_turn(monkeypatch, stream):
    """Point one UI turn at a fake model, with no real screen, web or disk access."""
    monkeypatch.setitem(ui.STATE, "messages", [])
    monkeypatch.setitem(ui.STATE, "summary", "")
    monkeypatch.setattr(ui, "persist_chat", lambda: None)
    monkeypatch.setattr(ui.F, "auto_image_for", lambda *_a, **_k: ("", "", ""))
    monkeypatch.setattr(ui.F, "auto_web_context", lambda *_a, **_k: "")
    monkeypatch.setattr(ui.F, "needs_web", lambda *_a, **_k: False)
    monkeypatch.setattr(ui.F, "context_message",
                        lambda *_a, **_k: {"role": "system", "content": "volatile"})
    monkeypatch.setattr(ui.F, "system_prompt", lambda: "stable")
    monkeypatch.setattr(ui.F, "chat_stream", stream)


def test_chat_stream_forwards_think_off_for_one_call(friday, monkeypatch):
    seen = {}

    class FakeClient:
        def chat(self, **kw):
            seen.update(kw)
            return iter([_chunk("ok")])

    monkeypatch.setattr(friday, "client", FakeClient())
    monkeypatch.setitem(friday.state, "think", True)
    monkeypatch.setitem(friday.state, "think_ok", True)

    list(friday.chat_stream(model="m", messages=[], think=False))

    assert seen["think"] is False


def test_ui_run_turn_retries_without_thinking_when_it_answers_nothing(friday, monkeypatch):
    thinks = []

    def fake_stream(**kw):
        thinks.append(kw.get("think"))
        return iter([_chunk("" if len(thinks) == 1 else "answer")])

    _wire_turn(monkeypatch, fake_stream)
    monkeypatch.setitem(friday.state, "think", True)
    monkeypatch.setitem(friday.state, "think_ok", True)

    text, _trace = ui.run_turn("hello")

    assert thinks == [None, False]
    assert text == "answer"


# ------------------------------------------------- a cut-off answer is finished, not dropped
def _tok_chunk(text, count):
    chunk = _chunk(text)
    chunk.eval_count = count
    return chunk


def test_ui_continues_an_answer_that_hits_the_reply_limit(friday, monkeypatch):
    calls = []

    def fake_stream(**kw):
        calls.append(kw)
        if len(calls) == 1:
            return iter([_tok_chunk("First half of the answer", friday.MAX_REPLY_TOKENS)])
        return iter([_tok_chunk("and the rest.", 3)])

    _wire_turn(monkeypatch, fake_stream)

    text, _trace = ui.run_turn("explain it")

    assert text == "First half of the answer\n\nand the rest."
    assert len(calls) == 2
    joined = " ".join(m.get("content", "") for m in calls[1]["messages"])
    assert "cut off" in joined          # told to continue, not to start over
    assert ui.STATE["messages"][-1]["content"] == text


def test_a_finished_answer_is_not_continued_even_at_the_cap(friday, monkeypatch):
    calls = []

    def fake_stream(**kw):
        calls.append(kw)
        return iter([_tok_chunk("All done.", friday.MAX_REPLY_TOKENS)])

    _wire_turn(monkeypatch, fake_stream)

    text, _trace = ui.run_turn("hi")

    assert text == "All done."
    assert len(calls) == 1


def test_a_reply_that_stops_mid_sentence_is_recognised(friday):
    assert ui._looks_cut_off("the table shows") is True
    assert ui._looks_cut_off("that is the whole answer.") is False
    assert ui._looks_cut_off("") is False
