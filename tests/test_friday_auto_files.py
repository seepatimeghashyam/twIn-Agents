"""Named documents are read before the model speaks, never summarised from names.

The chat that prompted this described "ADLDCO_Unit4_Notes_Solutions.pdf" as a
memory-systems unit. It is actually Unit 4, structure of computers and ISA; the
memory notes are Unit 5. The model never called read_file at all.
"""

import pytest

import friday_ui as ui


def _write(folder, name, text):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def test_path_with_spaces_and_trailing_words_is_resolved(friday, tmp_path):
    notes = tmp_path / "2nd year" / "3rd sem" / "ADLD" / "notes"
    notes.mkdir(parents=True)

    found = friday._path_here(f"{notes} can you read this folder")

    assert found == notes


def test_named_file_is_read_into_the_context(friday, tmp_path):
    notes = tmp_path / "notes"
    _write(notes, "unit 4.txt", "Unit 4 : Structure of Computers and Instruction Set "
                               "Architecture. Addressing modes, stacks, subroutines.")
    _write(notes, "unit 5.txt", "Unit 5 : Memory System. SRAM, DRAM, cache, virtual memory.")
    friday.remember_dir(notes)

    out = friday.auto_file_context("can you summarize unit 4 for me")

    assert out.startswith("[FILES NOW")
    assert "Structure of Computers" in out
    assert "Memory System" not in out


def test_a_unit_deck_reads_the_matching_deck_not_the_neighbour(friday, tmp_path):
    notes = tmp_path / "notes"
    _write(notes, "unit 5a.txt", "Unit 5 : Basic Processing Unit")
    _write(notes, "unit 5b.txt", "Unit 5 : Memory System")
    friday.remember_dir(notes)

    out = friday.auto_file_context("explain unit 5 for me")

    # No exact "unit 5" file: both decks cover the unit, so read both.
    assert "FILE:" in out
    assert out.count("FILE:") == 2


def test_folder_survey_uses_the_real_text_not_the_name(friday, tmp_path):
    notes = tmp_path / "notes"
    _write(notes, "ADLDCO_Unit4_Notes_Solutions_01_01_26.txt",
           "Unit 4 : Structure of Computers and Instruction Set Architecture")
    _write(notes, "ADLDCO_Unit5_Memory_Notes.txt", "Unit 5 : Memory System")

    out = friday.auto_file_context(
        f"{notes} look into the contents of this folder and tell me what is in here")

    assert "ADLDCO_Unit4_Notes_Solutions_01_01_26.txt: Unit 4 : Structure of Computers" in out
    assert "ADLDCO_Unit5_Memory_Notes.txt: Unit 5 : Memory System" in out


def test_folder_survey_tells_the_model_it_can_retrieve_pages(friday, tmp_path):
    notes = tmp_path / "notes"
    _write(notes, "unit 4.txt", "Unit 4 : Structure of Computers")

    out = friday.auto_file_context(f"{notes} summarise every file in this folder")

    assert "search_docs" in out
    assert str(notes) in out


def test_read_all_at_once_after_a_listing_surveys_that_folder(friday, tmp_path):
    notes = tmp_path / "notes"
    _write(notes, "unit 4.txt", "Unit 4 : Structure of Computers")
    _write(notes, "unit 5.txt", "Unit 5 : Memory System")
    friday.remember_dir(notes)

    out = friday.auto_file_context("can you read all at once and summarize them")

    assert "Unit 4 : Structure of Computers" in out
    assert "Unit 5 : Memory System" in out


def test_a_question_about_the_notes_retrieves_real_pages(friday, tmp_path):
    notes = tmp_path / "notes"
    _write(notes, "unit4.txt",
           "A stack frame holds the return address and the local variables of a subroutine.")
    _write(notes, "unit5.txt", "SRAM is fast; DRAM is dense and cheaper per bit.")
    friday.remember_dir(notes)

    out = friday.auto_file_context("what do my notes say about stack frames")

    assert out.startswith("[FILES NOW")
    assert "stack frame" in out.lower()
    assert "[source:" in out
    assert "SRAM" not in out


def test_retrieval_query_drops_the_question_words(friday):
    assert friday._retrieval_query(
        "what do my notes say about stack frames") == "stack frames"


def test_a_concept_question_without_the_material_does_not_retrieve(friday, tmp_path):
    friday.remember_dir(_write(tmp_path, "unit 4.txt", "Unit 4").parent)

    assert friday.auto_file_context("explain 2's complement") == ""


def test_a_fresh_chat_can_still_search_the_indexed_notes(friday, tmp_path):
    notes = tmp_path / "notes"
    _write(notes, "unit4.txt",
           "A stack frame holds the return address and the local variables of a subroutine.")
    friday._ensure_index(notes)

    out = friday.auto_file_context("what do my notes say about stack frames")

    assert "stack frame" in out.lower()
    assert "[source:" in out


def test_a_file_added_mid_session_is_searchable(friday, tmp_path):
    notes = tmp_path / "notes"
    _write(notes, "unit4.txt", "A stack frame holds the return address of a subroutine.")
    friday.remember_dir(notes)
    assert "stack frame" in friday.auto_file_context(
        "what do my notes say about stack frame").lower()

    _write(notes, "unit4b.txt",
           "Subroutine linkage keeps the return address in the link register.")

    out = friday.auto_file_context("what do my notes say about subroutine linkage")

    assert "link register" in out


def test_a_casual_message_reads_nothing(friday, tmp_path):
    friday.remember_dir(_write(tmp_path, "unit 4.txt", "Unit 4").parent)

    assert friday.auto_file_context("hello girl how are you") == ""
    assert friday.auto_file_context("what about gta 6") == ""


def test_a_new_chat_forgets_the_folder(friday, tmp_path):
    friday.remember_dir(_write(tmp_path / "notes", "unit 4.txt", "Unit 4").parent)
    friday._FILE_CACHE.update(key="x", text="cached", at=1.0)

    friday.forget_file_topic()

    assert friday._LAST_DIR["path"] == ""
    assert friday._FILE_CACHE["key"] is None


def test_seed_file_dir_restores_the_folder_from_history(friday, tmp_path):
    notes = tmp_path / "notes"
    _write(notes, "unit 4.txt", "Unit 4")
    history = [
        {"role": "user", "content": "read it"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "read_file",
                          "arguments": {"path": str(notes / "unit 4.txt")}}}]},
    ]

    assert friday.seed_file_dir(history) == str(notes)


class _Fn:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _Call:
    def __init__(self, name, arguments):
        self.function = _Fn(name, arguments)


class _Msg:
    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class _Chunk:
    prompt_eval_count = 12
    eval_count = 4

    def __init__(self, content="", tool_calls=None):
        self.message = _Msg(content, tool_calls)


def _scripted(*texts):
    calls = []

    def stream(**kw):
        calls.append(kw)
        yield _Chunk(texts[len(calls) - 1])

    stream.calls = calls
    return stream


@pytest.fixture
def live_server(friday, monkeypatch):
    """A UI for run_turn with the real context_message, so [FILES NOW] shows up."""
    monkeypatch.setattr(ui, "STATE", {"chat_id": None, "messages": [], "summary": ""})
    monkeypatch.setattr(ui, "persist_chat", lambda: None)
    monkeypatch.setitem(ui.F.state, "tools", True)
    return ui


def test_run_turn_puts_the_file_text_in_the_prompt(live_server, tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    path = _write(notes, "unit 4.txt",
                  "Unit 4 : Structure of Computers and Instruction Set Architecture")
    stream = _scripted("Unit 4 is about the structure of computers and the ISA.")
    monkeypatch.setattr(live_server.F, "chat_stream", stream)

    reply, _ = live_server.run_turn(f"{path} summarize this unit")

    assert "structure of computers" in reply.lower()
    prompt = stream.calls[0]["messages"][-1]["content"]
    assert "[FILES NOW" in prompt
    assert "Structure of Computers and Instruction Set Architecture" in prompt
