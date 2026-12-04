"""Rewinding a live episode (app/guide.py, app/live.py, app/server.py): the
moves a rewind offers, the rules a move of the viewer's own must meet, and
that the guided episode is the parent up to the cut, the chosen turn, and the
loop's own continuation, saved apart from the live run.

No model: a scripted engine stands in for the driver. It answers a greedy call
(one conversation, no temperature) from one list and a sampled call (several
copies of one conversation, a temperature) from another, which is how
`LiveEngine` asks for a rewind's alternatives. The graph is the loop tests'
film graph (conftest).
"""
from __future__ import annotations

import json
import os
import threading
import time

import pytest

from app import guide
from app.guide import GuideError
from app.live import LiveBusy, LiveEngine
from conftest import FILM_GOLD_EDGES, final_answer, tool_call
from graph_reasoner.agent.loop import EpisodeConfig, parse_tool_call, truncate_turn
from graph_reasoner.eval.parse import extract_final_answer


@pytest.fixture(autouse=True)
def _engine_defaults(monkeypatch):
    for name in [k for k in os.environ if k.startswith("GR_LIVE_")]:
        monkeypatch.delenv(name)


class _Tok:
    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)

    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]


class _Engine:
    """`greedy` turns answer a call with no temperature, one per call;
    `sampled` turns answer a call with one, as many as it asks for."""

    def __init__(self, greedy, sampled=()):
        self.greedy, self.sampled = list(greedy), list(sampled)
        self.tokenizer = _Tok()
        self.on_token = None
        self.calls = []

    def generate_chat(self, conversations, max_new_tokens, temperature=None,
                      stop=None, desc=""):
        self.calls.append((len(conversations), temperature, max_new_tokens))
        if temperature is None:
            assert len(conversations) == 1
            return [self.greedy.pop(0)]
        assert all(c == conversations[0] for c in conversations), "samples share one prefix"
        return [self.sampled.pop(0) for _ in conversations]


def _engine(tmp_path, kb, item, greedy, sampled=(), driver="mlx"):
    eng = LiveEngine()
    eng.driver = driver
    eng._graph = kb
    eng._cfg = EpisodeConfig(max_turns=4)
    eng._model = _Engine(greedy, sampled)
    eng._items = [item]
    eng.state = "ready"
    eng.adapter = "models/a,models/b"
    eng.alt_samples, eng.alt_batch = 4, 2
    eng.run_dir = lambda: tmp_path / "live-run"
    eng.guided_dir = lambda: tmp_path / "live-guided"
    return eng


def _ask(eng, question, item_id=None):
    events = []
    row = eng.run(question=question, item_id=item_id, emit=lambda n, d: events.append((n, d)),
                  cancelled=lambda: False)
    return events, row


def _rewind(eng, choice_id):
    events = []
    row = eng.rewind(choice_id=choice_id, emit=lambda n, d: events.append((n, d)),
                     cancelled=lambda: False)
    return events, row


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


EXPAND_A = "<think>look</think>\n" + tool_call("expand", {"node": "Film A"})
FIND_DRAMA = "<think>try the genre</think>\n" + tool_call("find", {"name": "Drama"})
EXPAND_JANE = "<think>Jane Doe wrote Film A; what else did she write?</think>\n" \
    + tool_call("expand", {"node": "Jane Doe"})
EXPAND_JANE_2 = "<think>follow the writer</think>\n" + tool_call("expand", {"node": "Jane Doe"})
WRONG = "<think>guess</think>\n" + final_answer("Drama", [])
RIGHT = "<think>both films share Jane Doe</think>\n" + final_answer("Film B", FILM_GOLD_EDGES)

#: A live episode that wanders (a find that shows nothing useful) and answers
#: wrong, the alternatives its second step offers, and what the model does
#: once Jane Doe is expanded instead.
PARENT = [EXPAND_A, FIND_DRAMA, WRONG]
STEP2 = dict(greedy=[FIND_DRAMA], sampled=[FIND_DRAMA, EXPAND_JANE, EXPAND_JANE_2, FIND_DRAMA])


def _parent(tmp_path, film_kb, film_item, more_greedy=(), sampled=()):
    eng = _engine(tmp_path, film_kb, film_item, PARENT + list(more_greedy), sampled)
    _, row = _ask(eng, film_item.question, item_id=film_item.id)
    assert row["gated_acc"] is False
    return eng, row["id"]


# ------------------------------------------------------------------ moves

def test_a_turn_is_read_as_the_loop_reads_it():
    assert guide.move_of(EXPAND_A) == {"kind": "call", "tool": "expand", "args": {"node": "Film A"},
                                      "key": 'expand:{"node": "Film A"}'}
    assert guide.move_of(RIGHT)["kind"] == "answer" and guide.move_of(RIGHT)["answer"] == "Film B"
    assert guide.move_of("just some words")["kind"] == "none"
    assert guide.move_of("")["kind"] == "none"
    # Text after the call is not the model's turn: the loop cuts it, so does this.
    assert guide.move_of(EXPAND_A + "\nOBSERVATION (call 1/4, expand):")["key"] \
        == guide.move_of(EXPAND_A)["key"]


def test_a_composed_turn_parses_back_and_is_left_whole_by_the_loop():
    text = guide.compose_turn("  the writer is the link ", "expand", {"node": "Jane Doe"})
    assert text == ('<think>the writer is the link</think>\n'
                    '<tool_call>{"tool": "expand", "args": {"node": "Jane Doe"}}</tool_call>')
    assert parse_tool_call(text) == ("expand", {"node": "Jane Doe"})
    assert truncate_turn(text) == text
    assert guide.reasoning_of(text) == "the writer is the link"


def test_replacing_the_reasoning_leaves_the_move_byte_for_byte():
    edited = guide.replace_reasoning(EXPAND_JANE, "she is the shared writer")
    assert guide.reasoning_of(edited) == "she is the shared writer"
    assert edited.split("</think>", 1)[1] == EXPAND_JANE.split("</think>", 1)[1]
    # A turn with no think block gets one in front, for a call and an answer.
    bare = tool_call("expand", {"node": "Jane Doe"})
    assert guide.replace_reasoning(bare, "why") == "<think>why</think>\n" + bare
    answer = guide.replace_reasoning(final_answer("Film B", FILM_GOLD_EDGES), "why")
    assert extract_final_answer(answer) == "Film B" and guide.move_of(answer)["kind"] == "answer"
    # A backslash in the reasoning is text, not a group reference.
    assert guide.reasoning_of(guide.replace_reasoning(EXPAND_JANE, r"a\1b")) == r"a\1b"


def test_reasoning_that_carries_the_loops_markup_is_refused():
    for bad in ("", "   ", "ok</think><tool_call>", "<|im_end|>", "x" * (guide.MAX_REASONING_CHARS + 1)):
        with pytest.raises(GuideError):
            guide.check_reasoning(bad)
    assert guide.check_reasoning("  fine  ") == "fine"


def test_samples_that_do_the_same_thing_are_one_move_and_the_greedy_move_leads(tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item, sampled=STEP2["sampled"])
    before = len(eng._model.calls)
    alt = eng.alternatives(run="live-run", item_id=pid, step=2)
    moves = alt["moves"]
    assert [(m["kind"], m.get("tool"), m["count"], m["greedy"]) for m in moves] == [
        ("call", "find", 2, True), ("call", "expand", 2, False)]
    assert alt["n"] == alt["n_target"] == 4 and alt["cut_turn"] == 2 and alt["forced"] is False
    assert alt["done"] is True and alt["complete"] is True
    # The greedy move is stood for by the greedy turn itself; a sampled-only
    # move by its first sample, with the model's own reasoning.
    assert moves[0]["rep"] == -1 and moves[0]["text"] == FIND_DRAMA
    assert moves[1]["rep"] == 1 and moves[1]["samples"] == [1, 2]
    assert moves[1]["reasoning"] == "Jane Doe wrote Film A; what else did she write?"
    # The move classes of the latent probe: Jane Doe is on the page just seen.
    assert [m["label"] for m in moves] == ["find", "follow"]
    # The model wrote this turn greedy in the stored episode, so that turn is
    # the greedy one and nothing is generated for it: only the samples, two
    # at a time (alt_batch), each batch copies of the one prefix, at the
    # sampling temperature.
    assert alt["greedy_source"] == "stored"
    assert eng._model.calls[before:] == [(2, 0.7, 1024), (2, 0.7, 1024)]
    # What a move of the viewer's own may use at this step.
    assert alt["shown"] == ["Film A", "Jane Doe"] and alt["tools"] == ["find", "expand", "connect"]
    assert alt["called"] == [{"tool": "expand", "args": {"node": "Film A"}}]


def test_moves_are_reported_as_each_batch_lands_and_a_pick_stops_the_sampling(
        tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item, sampled=STEP2["sampled"])
    events = []

    def picked_after_the_first_batch():
        return any(n == "moves" and d["n"] >= 2 for n, d in events)

    last = eng.alternatives(run="live-run", item_id=pid, step=2,
                            emit=lambda n, d: events.append((n, d)),
                            cancelled=picked_after_the_first_batch)
    reports = [d for n, d in events if n == "moves"]
    # The greedy move at once, before any sample; then the grouping after the
    # first batch; then the last report, of what there was when it stopped.
    assert [(d["n"], d["done"]) for d in reports] == [(0, False), (2, False), (2, True)]
    assert [(m["tool"], m["count"], m["greedy"]) for m in reports[0]["moves"]] == [("find", 0, True)]
    assert [(m["tool"], m["count"]) for m in reports[1]["moves"]] == [("find", 1), ("expand", 1)]
    assert last["complete"] is False and last["n_target"] == 4
    assert eng._model.sampled == STEP2["sampled"][2:], "the second batch was never drawn"
    assert not eng._run_lock.locked() and eng._model.on_token is None

    # What was sampled is logged all the same, marked incomplete.
    logged = _lines(tmp_path / "live-guided" / "events.jsonl")[0]
    assert (logged["n"], logged["n_target"], logged["complete"]) == (2, 4, False)
    assert logged["step"] == 2 and logged["cut"] == 2
    assert logged["samples"] == STEP2["sampled"][:2]

    # The pick names the move by its key and the turn the viewer was shown,
    # and is resolved against the samples seen: here both, and before any.
    key = guide.call_key("expand", {"node": "Jane Doe"})
    choice = eng.record_choice(alt_id=last["alt_id"], pick={"key": key, "rep": 1}, n_seen=2)
    assert choice["turn_text"] == EXPAND_JANE and (choice["count"], choice["n"]) == (1, 2)
    assert choice["cut"] == 2
    early = eng.record_choice(alt_id=last["alt_id"], pick={"move": 0}, n_seen=0)
    assert early["turn_text"] == FIND_DRAMA and (early["count"], early["n"]) == (0, 0)
    with pytest.raises(GuideError, match="unknown move"):
        eng.record_choice(alt_id=last["alt_id"], pick={"key": key}, n_seen=0)
    # With the engine's memory of it gone (a restart), the log serves the same pick.
    eng._alts.clear()
    again = eng.record_choice(alt_id=last["alt_id"], pick={"key": key}, n_seen=2)
    assert again["turn_text"] == EXPAND_JANE


def test_the_greedy_turn_is_generated_where_a_person_chose_the_stored_one(
        tmp_path, film_kb, film_item, monkeypatch):
    eng, pid = _parent(tmp_path, film_kb, film_item, sampled=STEP2["sampled"])
    alt = eng.alternatives(run="live-run", item_id=pid, step=2)
    choice = eng.record_choice(alt_id=alt["alt_id"], pick={"move": 1})
    eng._model.greedy = [WRONG]
    _, row = _rewind(eng, choice["choice_id"])
    # Turn 2 of the guided episode is the viewer's pick, not the model's
    # greedy turn: rewinding it asks the model. Its final turn is the model's.
    eng._model.greedy = [FIND_DRAMA]
    eng._model.sampled = list(STEP2["sampled"])
    again = eng.alternatives(run="live-guided", item_id=row["id"], step=2)
    assert again["greedy_source"] == "generated" and eng._model.greedy == []
    assert again["moves"][0]["text"] == FIND_DRAMA and again["moves"][0]["greedy"]
    eng._model.sampled = [WRONG, WRONG, WRONG, WRONG]
    final = eng.alternatives(run="live-guided", item_id=row["id"], step="final")
    assert final["greedy_source"] == "stored" and final["moves"][0]["text"] == WRONG
    # A step that arrives as text, as a query string hands it over, is the same step.
    eng._model.sampled = list(STEP2["sampled"])
    assert eng.alternatives(run="live-run", item_id=pid, step="2")["step"] == 2

    # A choice logged without its step is read from the set it was picked from.
    log = tmp_path / "live-guided" / "events.jsonl"
    rows = _lines(log)
    for r in rows:
        if r["event"] == "choice":
            r.pop("cut")
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    eng._model.greedy = [RIGHT]
    _, row2 = _rewind(eng, choice["choice_id"])
    assert row2["gated_acc"] is True

    # A rewind waits briefly for the model, then says it is busy.
    monkeypatch.setattr("app.live.LOCK_WAIT_S", 0.05)
    with eng._run_lock:
        events, none = _rewind(eng, choice["choice_id"])
    assert none is None and events[0][0] == "failure"


def test_a_greedy_move_no_sample_made_is_still_offered_and_no_move_turns_go_last():
    moves = guide.group_moves(FIND_DRAMA, [EXPAND_JANE, "words only", EXPAND_JANE_2],
                              messages=[], seen_edges=[])
    assert [(m["kind"], m["count"], m["greedy"]) for m in moves] == [
        ("call", 0, True), ("call", 2, False), ("none", 1, False)]


def test_answers_group_by_what_they_say_and_count_the_gate(tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item, more_greedy=[WRONG],
                       sampled=[RIGHT, WRONG, final_answer("film b", FILM_GOLD_EDGES[:1]), RIGHT])
    alt = eng.alternatives(run="live-run", item_id=pid, step="final")
    moves = alt["moves"]
    assert [(m["answer"], m["count"], m["greedy"]) for m in moves] == [
        ("Drama", 1, True), ("Film B", 3, False)]
    # Jane Doe was never expanded at this point, so the Film B edge is not
    # seen: no "Film B" answer passes the gate here, and the panel says so.
    assert moves[1]["gate_pass"] == 0 and moves[1]["rep_gate_pass"] is False
    assert alt["cut_turn"] == 3


def test_answers_worded_differently_are_one_move_when_they_name_the_same_node_first():
    """A model words one answer differently each time. Grouping by text would
    list each wording as its own move, so answers are grouped by the node they
    name first among the seen nodes."""
    seen = FILM_GOLD_EDGES                       # Film A, Jane Doe and Film B are seen
    wordings = [final_answer("Film B.", FILM_GOLD_EDGES),
                final_answer("The movie is **Film B** (also written by Jane Doe)", FILM_GOLD_EDGES),
                final_answer("film b", []),
                final_answer("Jane Doe wrote Film B", FILM_GOLD_EDGES),
                final_answer("Casablanca", [])]
    moves = guide.group_moves(wordings[0], wordings, messages=[], seen_edges=seen)
    assert [(m["node"], m["count"], m["greedy"]) for m in moves] == [
        ("Film B", 3, True), ("Jane Doe", 1, False), (None, 1, False)]
    # The move is stood for by one of its samples, worded as that sample wrote
    # it; two of the three pass the gate (one cites nothing).
    assert moves[0]["answer"] == "Film B." and moves[0]["gate_pass"] == 2
    assert moves[2]["answer"] == "Casablanca" and moves[2]["key"] == "answer:casablanca"
    # Where two names start together the longer one is the node named.
    names = {"clean tube": "clean tube", "clean tube structure": "clean tube structure"}
    assert guide.first_named("Clean  tube structure, the element", names) == "clean tube structure"
    assert guide.first_named("nothing here", names) is None


# ------------------------------------------------- a move of the viewer's own

def _prefix_after_call_1(tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item)
    rec = eng._parent("live-run", pid)
    ep, _, _, cfg = eng._seed(rec, 2)
    calls = [{"tool": c.tool, "args": c.args} for c in ep.calls]
    return dict(messages=ep.messages, calls=calls, tools=("find", "expand", "connect"))


def test_an_own_move_may_name_only_what_the_model_was_shown(tmp_path, film_kb, film_item):
    ctx = _prefix_after_call_1(tmp_path, film_kb, film_item)
    # A shown node passes, rewritten to the spelling shown.
    assert guide.check_own_move("expand", {"node": "jane  doe"}, **ctx) == ("expand", {"node": "Jane Doe"})
    assert guide.check_own_move("connect", {"a": "Film A", "b": "Jane Doe"}, **ctx)[0] == "connect"
    # A node of the graph the model never saw, and one in no graph, are refused.
    for node in ("Hidden Person", "Film B", "Nobody"):
        with pytest.raises(GuideError, match="has not been shown"):
            guide.check_own_move("expand", {"node": node}, **ctx)
    # find is how a new name enters, so it takes any text.
    assert guide.check_own_move("find", {"name": " Film   B "}, **ctx) == ("find", {"name": "Film B"})
    # A relation filter must have been shown too.
    assert guide.check_own_move("expand", {"node": "Jane Doe", "relation": "written_by"}, **ctx)[1] \
        == {"node": "Jane Doe", "relation": "written_by"}
    with pytest.raises(GuideError, match="relation"):
        guide.check_own_move("expand", {"node": "Jane Doe", "relation": "has_genre"}, **ctx)


def test_an_own_move_may_not_repeat_a_call_or_be_malformed(tmp_path, film_kb, film_item):
    ctx = _prefix_after_call_1(tmp_path, film_kb, film_item)
    with pytest.raises(GuideError, match="call 1 of this episode already made"):
        guide.check_own_move("expand", {"node": "Film A"}, **ctx)
    for tool, args, why in (("teleport", {}, "unknown tool"),
                            ("expand", {}, "needs node"),
                            ("expand", {"node": "Jane Doe", "depth": 2}, "not depth"),
                            ("expand", {"node": "Jane Doe", "offset": "x"}, "whole number"),
                            ("expand", {"node": "Jane Doe", "offset": -1}, "negative")):
        with pytest.raises(GuideError, match=why):
            guide.check_own_move(tool, args, **ctx)
    # An empty optional argument is dropped, not sent.
    assert guide.check_own_move("expand", {"node": "Jane Doe", "relation": ""}, **ctx)[1] \
        == {"node": "Jane Doe"}


def test_before_the_first_call_nothing_is_shown(tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item)
    ep, _, _, _ = eng._seed(eng._parent("live-run", pid), 1)
    assert guide.shown_names(ep.messages) == {}
    with pytest.raises(GuideError, match="has not been shown"):
        guide.check_own_move("expand", {"node": "Film A"}, messages=ep.messages, calls=[],
                             tools=("find", "expand", "connect"))


# ------------------------------------------------------------- the rewind

def test_a_rewind_is_the_parent_to_the_cut_the_chosen_turn_and_the_loops_continuation(
        tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item, sampled=STEP2["sampled"])
    live = tmp_path / "live-run"
    before = {p.name: p.read_bytes() for p in live.iterdir()}
    parent = eng._parent("live-run", pid)

    alt = eng.alternatives(run="live-run", item_id=pid, step=2)
    choice = eng.record_choice(alt_id=alt["alt_id"], pick={"move": 1}, whole_graph_shown=True)
    assert choice["turn_text"] == EXPAND_JANE and choice["source"] == "sampled"
    assert choice["reasoning"] == "model" and (choice["count"], choice["n"]) == (2, 4)

    eng._model.greedy = [RIGHT]              # what the model does once Jane Doe is expanded
    events, row = _rewind(eng, choice["choice_id"])
    names = [n for n, _ in events]
    assert names[0] == "start" and names[-1] == "final"
    start, final = events[0][1], events[-1][1]

    # The page gets the kept turns with their per-call edges, then only the
    # new turns: the chosen one, marked, and what the model generated after.
    assert start["prefix"]["n_turns"] == 1 and len(start["prefix"]["calls"]) == 1
    assert len(start["prefix"]["turn_edges"][0]) == 2
    turns = [d for n, d in events if n == "turn"]
    assert [u["k"] for u in turns] == [2]
    assert turns[0]["chosen"] == {"source": "sampled", "reasoning": "model", "count": 2, "n": 4,
                                  "choice_id": choice["choice_id"]}
    assert turns[0]["assistant"] == EXPAND_JANE and turns[0]["gen_ms"] is None
    # The model was asked for the final only: the chosen turn was not generated.
    assert names.count("generating") == 1 and eng._model.greedy == []

    # The record: the parent's messages up to the cut, the chosen turn, the
    # loop's observation for it, and the final; scored by the same metrics.
    guided = tmp_path / "live-guided"
    rec = _lines(guided / "trajectories.jsonl")[0]
    cut = [i for i, m in enumerate(parent["messages"]) if m["role"] == "assistant"][1]
    assert rec["messages"][:cut] == parent["messages"][:cut]
    assert rec["messages"][cut]["content"] == EXPAND_JANE
    assert rec["messages"][cut + 1]["content"].startswith("OBSERVATION (call 2/4, expand):")
    assert rec["messages"][-1]["content"] == RIGHT
    assert row["gated_acc"] is True and row["guided"] is True and row["id"] == rec["id"] != pid
    assert rec["id"].startswith("medium-0000--") and rec["policy"] == parent["policy"]
    assert rec["guide"] == {
        "parent": {"run": "live-run", "id": pid}, "root": {"run": "live-run", "id": pid},
        "cut_turn": 2, "choice_id": choice["choice_id"],
        "human_turns": [{"turn": 2, "source": "sampled", "reasoning": "model", "count": 2, "n": 4,
                         "choice_id": choice["choice_id"]}]}
    assert final["guide"] == rec["guide"] and final["saved"].endswith("live-guided")

    # The live run is untouched, and the guided run aggregates nothing.
    assert {p.name: p.read_bytes() for p in live.iterdir()} == before
    summ = json.loads((guided / "summary.json").read_text())
    assert summ["guided"] is True and summ["aggregate"] == {} and summ["n_episodes"] == 1

    # The log holds what cannot be recomputed: every sample, the choice with
    # the exact turn applied, and the episode that came of it.
    log = _lines(guided / "events.jsonl")
    assert [e["event"] for e in log] == ["alternatives", "choice", "branch"]
    assert log[0]["samples"] == STEP2["sampled"] and log[0]["greedy"] == FIND_DRAMA
    assert log[0]["greedy_source"] == "stored" and log[0]["complete"] is True
    assert log[1]["cut"] == 2 and log[1]["n"] == 4
    assert log[0]["temperature"] == 0.7 and (log[0]["run"], log[0]["id"]) == ("live-run", pid)
    assert log[1]["whole_graph_shown"] is True and log[1]["original_text"] is None
    assert (log[2]["run"], log[2]["id"], log[2]["gated_acc"]) == ("live-guided", rec["id"], True)


def test_a_rewind_of_a_rewind_names_every_human_turn(tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item, sampled=STEP2["sampled"])
    alt = eng.alternatives(run="live-run", item_id=pid, step=2)
    first = eng.record_choice(alt_id=alt["alt_id"], pick={"move": 1})
    eng._model.greedy = [WRONG]
    _, row = _rewind(eng, first["choice_id"])
    assert row["gated_acc"] is False

    # The child's final answer is rewound in turn, with the reasoning edited.
    eng._model.sampled = [RIGHT, WRONG, RIGHT, RIGHT]
    alt2 = eng.alternatives(run="live-guided", item_id=row["id"], step="final")
    right = next(i for i, m in enumerate(alt2["moves"]) if m.get("answer") == "Film B")
    assert alt2["moves"][right]["gate_pass"] == 3       # the Film B edge is seen now
    second = eng.record_choice(alt_id=alt2["alt_id"],
                               pick={"move": right, "reasoning": "Jane Doe wrote both"})
    assert second["reasoning"] == "edited" and second["original_text"] == RIGHT
    assert second["move"]["node"] == "Film B" and second["move"]["answer"] == "Film B"
    events, row2 = _rewind(eng, second["choice_id"])
    assert row2["gated_acc"] is True and row2["id"] not in (pid, row["id"])
    # The chosen turn was the final answer: no model call at all, and the
    # final event carries the mark.
    assert [n for n, _ in events] == ["start", "final"]
    assert events[-1][1]["chosen"]["reasoning"] == "edited"
    rec = _lines(tmp_path / "live-guided" / "trajectories.jsonl")[-1]
    assert rec["final_text"] == "<think>Jane Doe wrote both</think>" + RIGHT.split("</think>", 1)[1]
    assert rec["guide"]["parent"] == {"run": "live-guided", "id": row["id"]}
    assert rec["guide"]["root"] == {"run": "live-run", "id": pid}
    assert [(h["turn"], h["source"], h["reasoning"]) for h in rec["guide"]["human_turns"]] == [
        (2, "sampled", "model"), (3, "sampled", "edited")]
    # The parent lists its branch, and the branch is rewindable in its turn.
    info = eng.guide_info("live-run", eng._parent("live-run", pid))
    assert [c["id"] for c in info["children"]] == [row["id"]] and info["rewindable"] is True


def test_an_own_move_runs_with_the_viewers_reasoning(tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item, sampled=STEP2["sampled"])
    alt = eng.alternatives(run="live-run", item_id=pid, step=2)
    with pytest.raises(GuideError, match="reasoning is empty"):
        eng.record_choice(alt_id=alt["alt_id"], pick={"own": {"tool": "expand", "args": {"node": "Jane Doe"}}})
    with pytest.raises(GuideError, match="has not been shown"):
        eng.record_choice(alt_id=alt["alt_id"], pick={
            "own": {"tool": "expand", "args": {"node": "Hidden Person"}}, "reasoning": "a hunch"})
    choice = eng.record_choice(alt_id=alt["alt_id"], pick={
        "own": {"tool": "expand", "args": {"node": "jane doe"}}, "reasoning": "the writer links them"})
    assert choice["turn_text"] == guide.compose_turn("the writer links them", "expand", {"node": "Jane Doe"})
    # The model also sampled this move, so its count is kept; the source and
    # the reasoning are still the viewer's.
    assert (choice["source"], choice["reasoning"], choice["count"]) == ("own", "user", 2)
    eng._model.greedy = [RIGHT]
    _, row = _rewind(eng, choice["choice_id"])
    rec = _lines(tmp_path / "live-guided" / "trajectories.jsonl")[0]
    assert row["gated_acc"] is True
    assert rec["guide"]["human_turns"][0]["source"] == "own"
    # Refused picks logged nothing.
    assert [e["event"] for e in _lines(tmp_path / "live-guided" / "events.jsonl")] == [
        "alternatives", "choice", "branch"]


def test_a_forced_final_offers_answers_only(tmp_path, film_kb, film_item):
    turns = [EXPAND_A, FIND_DRAMA, tool_call("find", {"name": "Film"}), tool_call("find", {"name": "Jane"}), WRONG]
    eng = _engine(tmp_path, film_kb, film_item, turns, sampled=[WRONG, RIGHT, WRONG, WRONG])
    _, row = _ask(eng, film_item.question, item_id=film_item.id)
    assert row["status"] == "budget"
    alt = eng.alternatives(run="live-run", item_id=row["id"], step="final")
    assert alt["forced"] is True and alt["tools"] == []
    assert eng._model.calls[-1][2] == EpisodeConfig().final_max_tokens   # the forced final's budget
    with pytest.raises(GuideError, match="no tool calls are left"):
        eng.record_choice(alt_id=alt["alt_id"], pick={
            "own": {"tool": "find", "args": {"name": "x"}}, "reasoning": "one more"})


# ------------------------------------------------------- what is refused

def test_an_episode_of_another_model_budget_or_run_is_not_rewound(tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item)
    rec = eng._parent("live-run", pid)
    assert eng.served_mismatch(rec) == []
    assert eng.served_mismatch({**rec, "model": "mlx:other"}) == ["model"]
    assert eng.served_mismatch({**rec, "adapter": "models/c"}) == ["adapter chain"]
    assert eng.served_mismatch({**rec, "policy": {**rec["policy"], "prompt_version": "x"}}) == ["policy"]
    assert eng.served_mismatch({**rec, "kg_fingerprint": "0" * 16}) == ["graph"]
    eng.adapter = "models/other"
    with pytest.raises(GuideError, match="adapter chain"):
        eng.alternatives(run="live-run", item_id=pid, step=1)
    with pytest.raises(LookupError):
        eng.alternatives(run="some-eval-run", item_id=pid, step=1)
    with pytest.raises(LookupError):
        eng.alternatives(run="live-run", item_id="nope", step=1)
    assert eng.guide_info("some-eval-run", rec) == {"rewindable": False}
    assert eng._model.calls == [(1, None, 1024)] * 3, "nothing was generated for a refusal"


def test_a_step_the_episode_does_not_have_and_a_busy_model_are_refused(tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item)
    for step in (0, 3, "x"):
        with pytest.raises(GuideError):
            eng.alternatives(run="live-run", item_id=pid, step=step)
    with eng._run_lock:
        with pytest.raises(LiveBusy):
            eng.alternatives(run="live-run", item_id=pid, step=1)
    assert not eng._run_lock.locked()


def test_a_sampling_waits_for_the_sampling_it_replaces(tmp_path, film_kb, film_item):
    """A viewer who moves the panel to another step leaves the first step's
    sampling holding the model for a moment more. The second sampling waits
    for it, where an episode in the way is refused at once (the test above)."""
    eng, pid = _parent(tmp_path, film_kb, film_item, sampled=STEP2["sampled"])
    eng._run_lock.acquire()
    eng._sampling = True

    def let_go():
        time.sleep(0.2)
        eng._sampling = False
        eng._run_lock.release()

    threading.Thread(target=let_go).start()
    alt = eng.alternatives(run="live-run", item_id=pid, step=2)
    assert alt["moves"] and alt["n"] == len(STEP2["sampled"])
    assert not eng._run_lock.locked() and not eng._sampling


def test_feedback_is_logged_and_the_last_verdict_stands(tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item)
    rec = eng._parent("live-run", pid)
    assert eng.guide_info("live-run", rec)["feedback"] is None
    eng.feedback(run="live-run", item_id=pid, liked=False, note="  wrong film ")
    got = eng.guide_info("live-run", rec)["feedback"]
    assert got["liked"] is False and got["note"] == "wrong film" and got["answer"] == "Drama"
    eng.feedback(run="live-run", item_id=pid, liked=True)
    assert eng.guide_info("live-run", rec)["feedback"]["liked"] is True
    eng.feedback(run="live-run", item_id=pid, liked=None)          # withdrawn
    assert eng.guide_info("live-run", rec)["feedback"] is None
    assert [e["liked"] for e in _lines(tmp_path / "live-guided" / "events.jsonl")] == [False, True, None]
    with pytest.raises(LookupError):
        eng.feedback(run="live-run", item_id="nope", liked=True)


def test_a_mark_is_taken_on_any_episode_the_app_wrote_whichever_machine_ran_it(tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item)
    mine = eng._parent("live-run", pid)
    # The folders of a session another machine logged, copied beside this engine's: the
    # model's episodes under that machine's name, with a summary that says the app wrote it.
    other = tmp_path / "live-gpu--film_core"
    other.mkdir()
    (other / "summary.json").write_text(json.dumps({"live": True}))
    theirs = {**mine, "id": "film-1--20260101-000000", "model": "vllm:other-engine", "answer": "Film B"}
    (other / "trajectories.jsonl").write_text(json.dumps(theirs) + "\n")
    assert eng.guide_info(other.name, theirs) == {
        "feedback": None, "children": [], "rewindable": False, "rewind_blocked": ["model"]}
    eng.feedback(run=other.name, item_id=theirs["id"], liked=True, note="right")
    got = eng.guide_info(other.name, theirs)["feedback"]
    assert (got["liked"], got["note"], got["answer"]) == (True, "right", "Film B")
    # It is logged beside the episode, in that machine's guided run, not in this engine's log.
    beside = tmp_path / "live-gpu-guided--film_core" / "events.jsonl"
    assert [(e["run"], e["id"], e["liked"]) for e in _lines(beside)] == [(other.name, theirs["id"], True)]
    assert not (tmp_path / "live-guided" / "events.jsonl").exists()
    eng.feedback(run=other.name, item_id=theirs["id"], liked=None)
    assert eng.guide_info(other.name, theirs)["feedback"] is None
    # A guided run's marks are in its own log, and its episodes are the first one's branches.
    guided = tmp_path / "live-gpu-guided--film_core"
    child = {**theirs, "id": "film-1--20260101-000100",
             "guide": {"parent": {"run": other.name, "id": theirs["id"]}, "cut_turn": 2}}
    (guided / "trajectories.jsonl").write_text(json.dumps(child) + "\n")
    eng.feedback(run=guided.name, item_id=child["id"], liked=False)
    assert _lines(beside)[-1]["run"] == guided.name
    assert [c["id"] for c in eng.guide_info(other.name, theirs)["children"]] == [child["id"]]
    # It cannot be rewound here, since this engine does not serve that model; and a run the
    # app did not write, or a name that is not a folder beside these, takes no mark.
    with pytest.raises(GuideError, match="model"):
        eng.alternatives(run=other.name, item_id=theirs["id"], step=1)
    stored = tmp_path / "someeval--film_core"
    stored.mkdir()
    (stored / "summary.json").write_text(json.dumps({"model": "m"}))
    (stored / "trajectories.jsonl").write_text(json.dumps(theirs) + "\n")
    for run in (stored.name, "../live-run", "nope", ""):
        with pytest.raises(LookupError):
            eng.feedback(run=run, item_id=theirs["id"], liked=True)
    assert eng.guide_info(stored.name, theirs) == {"rewindable": False}
    with pytest.raises(LookupError):
        eng.feedback(run=other.name, item_id="nope", liked=True)


def test_an_episode_another_engine_ran_is_rewound_where_the_same_weights_are_served(
        tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item, more_greedy=[RIGHT],
                       sampled=[FIND_DRAMA, EXPAND_JANE, EXPAND_JANE_2, FIND_DRAMA])
    mine = eng._parent("live-run", pid)
    assert mine["model"] == f"mlx:{eng.model}"
    # The same episode as another machine stored it: under that machine's folder name, run
    # by the same weights through the other engine.
    other = tmp_path / "live-gpu--film_core"
    other.mkdir()
    (other / "summary.json").write_text(json.dumps({"live": True}))
    theirs = {**mine, "id": f"{film_item.id}--20260101-000000", "model": f"vllm:{eng.model}"}
    (other / "trajectories.jsonl").write_text(json.dumps(theirs) + "\n")
    assert eng.served_mismatch(theirs) == []
    assert eng.served_mismatch({**theirs, "model": "vllm:another-model"}) == ["model"]
    assert eng.guide_info(other.name, theirs)["rewindable"] is True
    alt = eng.alternatives(run=other.name, item_id=theirs["id"], step=2)
    assert [(m["tool"], m["count"]) for m in alt["moves"]] == [("find", 2), ("expand", 2)]
    choice = eng.record_choice(alt_id=alt["alt_id"], pick={"move": 1})
    _, row = _rewind(eng, choice["choice_id"])
    assert row["gated_acc"] is True
    # The guided episode is this machine's: in its guided run, named with its engine, and
    # rewound from the other machine's record, whose folders hold nothing new.
    child = _lines(tmp_path / "live-guided" / "trajectories.jsonl")[-1]
    assert child["model"] == f"mlx:{eng.model}" and child["id"] == row["id"]
    assert child["guide"]["parent"] == {"run": other.name, "id": theirs["id"]}
    assert child["guide"]["root"] == {"run": other.name, "id": theirs["id"]}
    assert child["messages"][:3] == theirs["messages"][:3]
    assert len(_lines(other / "trajectories.jsonl")) == 1
    assert not (tmp_path / "live-gpu-guided--film_core").exists()
    assert [c["id"] for c in eng.guide_info(other.name, theirs)["children"]] == [row["id"]]


# ------------------------------------------------------------ the session

def _stored(rid, turns, guide=None):
    """A stored record with these assistant turns, the last its final answer.
    A turn before the last that parses as no call gets a reminder and no call
    record, as the loop leaves it."""
    messages, calls = [{"role": "user", "content": "question"}], []
    for n, text in enumerate(turns, start=1):
        messages.append({"role": "assistant", "content": text})
        if n == len(turns):
            break
        call = parse_tool_call(text)
        if call:
            calls.append({"tool": call[0], "args": call[1], "turn": n})
            messages.append({"role": "user", "content": f"OBSERVATION (call {len(calls)}/4, {call[0]}):"})
        else:
            messages.append({"role": "user", "content": "reminder"})
    rec = {"id": rid, "messages": messages, "calls": calls, "status": "answered",
           "answer": extract_final_answer(turns[-1])}
    if guide:
        rec["guide"] = guide
    return rec


def _guide(parent, cut_turn, human=None):
    return {"parent": {"run": "guided" if parent != "A" else "live", "id": parent},
            "root": {"run": "live", "id": "A"}, "cut_turn": cut_turn,
            "human_turns": [{"turn": t} for t in (human or [cut_turn])]}


EXPAND_B = "<think>the other film</think>\n" + tool_call("expand", {"node": "Film B"})
FIND_JANE = "<think>who is she</think>\n" + tool_call("find", {"name": "Jane Doe"})


def test_a_session_is_the_tree_of_shared_turns_not_of_parents():
    # Each rewind is made from the episode before it, so the parents are a
    # chain; by their turns, B and C part from A at one step, and D earlier.
    eps = [
        ("live", _stored("A", [EXPAND_A, FIND_DRAMA, EXPAND_JANE, WRONG]), {"gated_acc": False}),
        ("guided", _stored("B", [EXPAND_A, FIND_DRAMA, EXPAND_B, WRONG], _guide("A", 3)), {"gated_acc": False}),
        ("guided", _stored("C", [EXPAND_A, FIND_DRAMA, FIND_JANE, RIGHT], _guide("B", 3)), {"gated_acc": True}),
        ("guided", _stored("D", [EXPAND_A, EXPAND_JANE, RIGHT], _guide("C", 2)), None),
        # rewound from C at its final answer: C's own lane forks, and E's row follows C's
        ("guided", _stored("E", [EXPAND_A, FIND_DRAMA, FIND_JANE, WRONG], _guide("C", 4, [3, 4])), None),
    ]
    tree = guide.session_tree(eps, [])
    got = tree["episodes"]
    assert [e["parent"] for e in got] == [None, 0, 1, 2, 2]
    assert [e["fork"] and (e["fork"]["from"], e["fork"]["step"]) for e in got] == [
        None, (0, 3), (0, 3), (0, 2), (2, 4)]
    assert [e["row"] for e in got] == [0, 1, 2, 4, 3]
    assert [e["cut_step"] for e in got] == [None, 3, 3, 2, 4]
    assert [e["human"] for e in got] == [[], [3], [3], [2], [3, 4]]
    assert got[0]["tools"] == ["expand", "find", "expand"] and got[3]["tools"] == ["expand", "expand"]
    assert [e["gated_acc"] for e in got] == [False, False, True, None, None]
    assert got[0]["guided"] is False and all(e["guided"] for e in got[1:])
    assert all(e["fork"]["echo"] == 0 and not e["fork"]["identical"] for e in got[1:])
    assert tree["panels"] == []


def test_a_turn_reworded_starts_a_lane_that_echoes_the_one_it_left():
    a = _stored("A", [EXPAND_A, FIND_DRAMA, EXPAND_JANE, WRONG])
    # the same call in other words, then the same answer: a lane of its own, all echo
    reworded = _stored("B", [EXPAND_A, FIND_DRAMA, EXPAND_JANE_2, WRONG], _guide("A", 3))
    # the same call in other words, then another call where A answered
    third = "<think>her other films</think>\n" + tool_call("expand", {"node": "Jane Doe"})
    longer = _stored("C", [EXPAND_A, FIND_DRAMA, third, EXPAND_B, WRONG], _guide("A", 3))
    # turn for turn the same: no step of its own
    twin = _stored("D", [EXPAND_A, FIND_DRAMA, EXPAND_JANE, WRONG], _guide("A", 2))
    # a turn that made no call has no step: it counts with the call after it
    stray = _stored("E", [EXPAND_A, "I am not sure.", EXPAND_JANE, RIGHT], _guide("A", 2))
    got = guide.session_tree([("live", a, None)] + [("guided", r, None) for r in (reworded, longer, twin, stray)],
                             [])["episodes"]
    assert got[1]["fork"] == {"from": 0, "step": 3, "echo": 2, "identical": False}
    assert got[2]["fork"] == {"from": 0, "step": 3, "echo": 1, "identical": False}
    assert got[3]["fork"] == {"from": 0, "step": 4, "echo": 1, "identical": True}
    assert got[4]["fork"] == {"from": 0, "step": 2, "echo": 0, "identical": False}
    assert got[4]["tools"] == ["expand", "expand"] and got[4]["human"] == [2]
    assert guide.step_of_turn(stray, 2) == 2 and guide.step_of_turn(stray, 3) == 2
    assert guide.step_of_turn(stray, 4) == 3


def test_a_panel_is_placed_at_the_state_it_sampled_with_what_came_of_it():
    eps = [("live", _stored("A", [EXPAND_A, FIND_DRAMA, WRONG]), None),
           ("guided", _stored("B", [EXPAND_A, EXPAND_JANE, WRONG], _guide("A", 2)), None),
           ("guided", _stored("C", [EXPAND_A, EXPAND_B, RIGHT], _guide("B", 2)), None)]
    move = {"kind": "call", "tool": "expand", "args": {"node": "Jane Doe"}, "key": "k", "count": 2,
            "greedy": False, "label": "follow", "rep": 1, "samples": [1, 2], "cited_edges": []}
    own = {"kind": "call", "tool": "expand", "args": {"node": "Film B"}, "key": "k2"}
    events = [
        {"event": "alternatives", "alt_id": "alt-1", "run": "live", "id": "A", "cut_turn": 2, "n": 4,
         "greedy": FIND_DRAMA, "samples": [FIND_DRAMA, EXPAND_JANE, EXPAND_JANE_2, FIND_DRAMA],
         "moves": [{"kind": "call", "tool": "find", "args": {"name": "Drama"}, "key": "g", "count": 2,
                    "greedy": True, "rep": -1}, move]},
        {"event": "choice", "alt_id": "alt-1", "choice_id": "c1", "source": "sampled", "move": move,
         "count": 2, "n": 4, "reasoning": "model", "turn_text": EXPAND_JANE},
        {"event": "branch", "choice_id": "c1", "run": "guided", "id": "B"},
        # the same step again, opened on B: the same state, though B's own turn there differs
        {"event": "alternatives", "alt_id": "alt-2", "run": "guided", "id": "B", "cut_turn": 2, "n": 4,
         "greedy": FIND_DRAMA, "samples": [], "moves": []},
        {"event": "choice", "alt_id": "alt-2", "choice_id": "c2", "source": "own", "move": own,
         "count": 0, "n": 4, "reasoning": "user",
         "turn_text": "<think>the other film first</think>\n" + tool_call("expand", {"node": "Film B"})},
        {"event": "branch", "choice_id": "c2", "run": "guided", "id": "C"},
        # B's final answer sampled, a move picked and the run stopped: a choice with no episode
        {"event": "alternatives", "alt_id": "alt-3", "run": "guided", "id": "B", "cut_turn": 3, "n": 2,
         "greedy": WRONG, "samples": [WRONG, RIGHT], "moves": []},
        {"event": "choice", "alt_id": "alt-3", "choice_id": "c3", "source": "sampled", "move": {},
         "count": 1, "n": 2, "reasoning": "edited", "turn_text": "<think>mine</think>ANSWER: x"},
        # another session's panel, and a step this episode does not have
        {"event": "alternatives", "alt_id": "alt-4", "run": "live", "id": "Z", "cut_turn": 1},
        {"event": "alternatives", "alt_id": "alt-5", "run": "live", "id": "A", "cut_turn": 9},
        # a verdict changed, and one withdrawn
        {"event": "feedback", "run": "guided", "id": "C", "liked": False, "note": "no"},
        {"event": "feedback", "run": "guided", "id": "C", "liked": True, "note": "yes"},
        {"event": "feedback", "run": "live", "id": "A", "liked": False, "note": "bad"},
        {"event": "feedback", "run": "live", "id": "A", "liked": None, "note": ""},
    ]
    tree = guide.session_tree(eps, events)
    p1, p2, p3 = tree["panels"]
    assert (p1["alt_id"], p1["episode"], p1["step"], p1["on"]) == ("alt-1", 0, 2, 0)
    assert (p2["episode"], p2["step"], p2["on"], p2["state"]) == (1, 2, 0, p1["state"])
    assert (p3["episode"], p3["step"], p3["on"]) == (1, 3, 1) and p3["state"] != p1["state"]
    # a move comes with the reasoning of the turn that stands for it, and not with its samples
    assert [m["reasoning"] for m in p1["moves"]] == ["try the genre", "Jane Doe wrote Film A; what else did she write?"]
    assert "samples" not in p1["moves"][1] and p1["moves"][1]["label"] == "follow"
    assert [(c["source"], c["episode"], c["text"]) for c in p1["choices"]] == [("sampled", 1, None)]
    assert [(c["source"], c["episode"], c["text"]) for c in p2["choices"]] == [("own", 2, "the other film first")]
    assert [(c["reasoning"], c["episode"], c["text"]) for c in p3["choices"]] == [("edited", None, "mine")]
    got = tree["episodes"]
    assert [(e["liked"], e["note"]) for e in got] == [(None, None), (None, None), (True, "yes")]
    assert [e["fork"]["step"] for e in got[1:]] == [2, 2]


def test_any_record_of_a_session_names_the_same_tree(monkeypatch, tmp_path, film_kb, film_item):
    pytest.importorskip("fastapi", reason="the app extras (.[app]) are not installed")
    pytest.importorskip("igraph", reason="the app extras (.[app]) are not installed")
    pytest.importorskip("httpx", reason="fastapi's test client needs httpx")
    from fastapi.testclient import TestClient

    import app.server as srv

    eng, pid = _parent(tmp_path, film_kb, film_item, sampled=STEP2["sampled"] * 2)
    alt = eng.alternatives(run="live-run", item_id=pid, step=2)
    choice = eng.record_choice(alt_id=alt["alt_id"], pick={"move": 1})
    eng._model.greedy = [RIGHT]
    _, row = _rewind(eng, choice["choice_id"])
    eng.alternatives(run="live-run", item_id=pid, step="final")      # looked at, and left
    eng.feedback(run="live-guided", item_id=row["id"], liked=True, note="follows the writer")

    monkeypatch.setattr(srv, "RUNS", tmp_path)
    c = TestClient(srv.app)
    tree = c.get(f"/api/sessions/live-run/{pid}").json()
    assert tree["root"] == {"run": "live-run", "id": pid}
    root, child = tree["episodes"]
    assert (root["run"], root["id"], root["fork"], root["gated_acc"]) == ("live-run", pid, None, False)
    assert (child["run"], child["id"], child["gated_acc"]) == ("live-guided", row["id"], True)
    assert child["fork"] == {"from": 0, "step": 2, "echo": 0, "identical": False}
    assert (child["parent"], child["cut_step"], child["human"]) == (0, 2, [2])
    assert (child["liked"], child["note"]) == (True, "follows the writer")
    assert child["tools"] == ["expand", "expand"] and (root["row"], child["row"]) == (0, 1)
    picked, left = tree["panels"]
    assert (picked["episode"], picked["step"], picked["on"], picked["n"]) == (0, 2, 0, 4)
    assert [m["greedy"] for m in picked["moves"]] == [True, False]
    assert picked["moves"][1]["reasoning"] == "Jane Doe wrote Film A; what else did she write?"
    assert [(x["source"], x["count"], x["n"], x["episode"]) for x in picked["choices"]] == [("sampled", 2, 4, 1)]
    assert (left["step"], left["choices"], left["forced"]) == (3, [], False)
    # The same tree from the guided record, and from the files alone: the
    # route does not ask the engine what it serves.
    assert c.get(f"/api/sessions/live-guided/{row['id']}").json() == tree
    assert c.get("/api/sessions/live-run/nope").status_code == 404
    assert c.get(f"/api/sessions/nope/{pid}").status_code == 404
    # An episode never rewound is a session of one, with no guided run at all.
    solo = tmp_path / "solo"
    solo.mkdir()
    (solo / "trajectories.jsonl").write_text((tmp_path / "live-run" / "trajectories.jsonl").read_text())
    one = c.get(f"/api/sessions/solo/{pid}").json()
    assert len(one["episodes"]) == 1 and one["panels"] == [] and one["episodes"][0]["gated_acc"] is None


def test_sessions_are_listed_one_row_each_with_their_rewinds_and_the_verdict():
    answer = final_answer("Film B", FILM_GOLD_EDGES[:1])

    def ep(run, rid, guide=None, gold="Film B", **row):
        rec = _stored(rid, [EXPAND_B, answer], guide)
        rec.update(question=f"q of {rid.split('--')[0]}", gold_answer=gold, n_calls=1)
        return run, rec, ({"id": rid, **row} if row else None)

    def under(root, parent=None):
        return {"parent": {"run": "live", "id": parent or root}, "root": {"run": "live", "id": root},
                "cut_turn": 1, "human_turns": [{"turn": 1}]}

    episodes = [
        ep("live", "easy-1--20261201-090000", gated_acc=False, gate_pass=True, gate_reason="ok", em_claim=False),
        ep("guided", "easy-1--20261201-090500", under("easy-1--20261201-090000"), gated_acc=True, gate_pass=True),
        ep("guided", "easy-1--20261201-090900", under("easy-1--20261201-090000", "easy-1--20261201-090500"),
           gated_acc=False, gate_pass=False),
        ep("live", "adhoc--20261202-100000", gold="", gated_acc=None, gate_pass=True, gate_reason="ok"),
        ep("guided", "adhoc--20261202-100400", under("adhoc--20261202-100000"), gold="", gate_pass=True),
        ep("live", "easy-2--20261130-080000"),                      # stored with no results row
        # a guided episode whose root's run is not here
        ep("guided", "easy-9--20261203-110000", under("easy-9--20261203-105900"), gated_acc=True),
    ]
    events = [
        {"event": "feedback", "run": "guided", "id": "easy-1--20261201-090900", "liked": False},
        {"event": "feedback", "run": "guided", "id": "easy-1--20261201-090500", "liked": True},
        {"event": "feedback", "run": "live", "id": "adhoc--20261202-100000", "liked": True},
        {"event": "feedback", "run": "live", "id": "adhoc--20261202-100000", "liked": False},
        {"event": "feedback", "run": "live", "id": "easy-2--20261130-080000", "liked": True},
        {"event": "feedback", "run": "live", "id": "easy-2--20261130-080000", "liked": None},   # withdrawn
        {"event": "alternatives", "run": "live", "id": "easy-2--20261130-080000"},
    ]
    orphan, typed, rewound, bare = guide.session_list(episodes, events)

    # The newest question first, by the time in the root's id.
    assert [s["at"] for s in (orphan, typed, rewound, bare)] == [
        "2026-12-03T10:59:00", "2026-12-02T10:00:00", "2026-12-01T09:00:00", "2026-11-30T08:00:00"]
    # One row for a session, however its rewinds were chained: both count, one ended right,
    # and one good mark among its answers marks the session good.
    assert rewound["root"] == rewound["open"] == {"run": "live", "id": "easy-1--20261201-090000"}
    assert (rewound["question"], rewound["graded"], rewound["rewinds"], rewound["rewinds_correct"]) == (
        "q of easy-1", True, 2, 1)
    assert rewound["own"] == {"status": "answered", "n_calls": 1, "gated_acc": False, "gate_pass": True,
                              "gate_reason": "ok", "em_claim": False}
    assert rewound["liked"] is True
    # A typed question has no reference answer, so no rewind of it is counted right; the last
    # verdict on an answer is the one that stands.
    assert (typed["graded"], typed["rewinds"], typed["rewinds_correct"], typed["liked"]) == (False, 1, None, False)
    assert typed["own"]["gated_acc"] is None and typed["own"]["gate_pass"] is True
    # A verdict withdrawn leaves the session unmarked; a record with no results row has no verdict.
    assert (bare["rewinds"], bare["liked"], bare["own"]["gated_acc"], bare["own"]["gate_pass"]) == (0, None, None, None)
    # Guided episodes copied here without the run they grew from: a session all the same,
    # opened on the guided episode, with no episode of the model's own.
    assert orphan["root"] == {"run": "live", "id": "easy-9--20261203-105900"} and orphan["own"] is None
    assert (orphan["open"], orphan["rewinds"], orphan["rewinds_correct"]) == (
        {"run": "guided", "id": "easy-9--20261203-110000"}, 1, 1)
    assert guide.session_list([], events) == []


def test_the_apps_own_runs_are_listed_as_sessions_and_marked_in_the_run_list(
        monkeypatch, tmp_path, film_kb, film_item):
    pytest.importorskip("fastapi", reason="the app extras (.[app]) are not installed")
    pytest.importorskip("igraph", reason="the app extras (.[app]) are not installed")
    pytest.importorskip("httpx", reason="fastapi's test client needs httpx")
    from fastapi.testclient import TestClient

    import app.server as srv

    eng, pid = _parent(tmp_path, film_kb, film_item, sampled=STEP2["sampled"] * 2)
    monkeypatch.setattr(srv, "RUNS", tmp_path)
    c = TestClient(srv.app)
    # A verdict before any rewind: the log is alone in the guided run's folder, and is read.
    eng.feedback(run="live-run", item_id=pid, liked=False)
    assert not (tmp_path / "live-guided" / "trajectories.jsonl").exists()
    (early,) = c.get("/api/sessions").json()["sessions"]
    assert (early["rewinds"], early["liked"]) == (0, False)
    alt = eng.alternatives(run="live-run", item_id=pid, step=2)
    choice = eng.record_choice(alt_id=alt["alt_id"], pick={"move": 1})
    eng._model.greedy = [RIGHT]
    _, row = _rewind(eng, choice["choice_id"])
    eng.feedback(run="live-guided", item_id=row["id"], liked=True)
    # A run the app did not write, as an evaluation leaves one.
    other = tmp_path / "eval-run"
    other.mkdir()
    (other / "trajectories.jsonl").write_text((tmp_path / "live-run" / "trajectories.jsonl").read_text())
    (other / "summary.json").write_text(json.dumps({"model": "m", "aggregate": {}}))

    (session,) = c.get("/api/sessions").json()["sessions"]
    assert session["root"] == session["open"] == {"run": "live-run", "id": pid}
    assert (session["question"], session["graded"]) == (film_item.question, True)
    assert (session["rewinds"], session["rewinds_correct"], session["liked"]) == (1, 1, True)
    assert (session["own"]["gated_acc"], session["own"]["status"]) == (False, "answered")
    assert {r["name"]: r.get("live", False) for r in c.get("/api/runs").json()} == {
        "live-run": True, "live-guided": True, "eval-run": False}
    # A session names its question set, the file its run folder is named after (none, for these names).
    assert session["set"] is None


def test_the_engine_changes_question_set_and_loads_nothing_again(monkeypatch, tmp_path, film_kb, film_item):
    import graph_reasoner.agent.backend as backend

    def more(rid, question):
        return film_item.model_copy(update={"id": rid, "question": question})

    core, train = tmp_path / "film_core.jsonl", tmp_path / "film_train.jsonl"
    core.write_text(film_item.model_dump_json() + "\n")
    train.write_text("".join(more(f"train-{k}", f"training question {k}").model_dump_json() + "\n"
                             for k in (1, 2)))
    monkeypatch.setattr(backend, "eval_benchmark", lambda kind: str(core))
    monkeypatch.setattr(backend, "train_benchmark", lambda kind: str(train))
    eng = _engine(tmp_path, film_kb, film_item, [])
    del eng.run_dir, eng.guided_dir                 # the engine's own names, which follow the set
    eng.backend = "film"
    eng.benchmark = eng.start_benchmark = str(core)
    eng._items = None

    assert [(s["key"], s["label"], s["n"], s["current"]) for s in eng.sets()] == [
        ("film_core", "Benchmark questions", 1, True), ("film_train", "Training questions", 2, False)]
    assert eng.run_dir().name == "live-mac--film_core"
    model, graph = eng._model, eng._graph
    assert [s["current"] for s in eng.use_set("film_train")] == [False, True]
    # Only the questions changed, and with them the folders an episode is stored in.
    assert [q["id"] for q in eng.questions()] == ["train-1", "train-2"]
    assert (eng.run_dir().name, eng.guided_dir().name) == ("live-mac--film_train", "live-mac-guided--film_train")
    assert eng._model is model and eng._graph is graph
    with pytest.raises(LookupError):
        eng.use_set("nope")
    eng._run_lock.acquire()                          # an episode, or a rewind's sampling
    try:
        with pytest.raises(LiveBusy):
            eng.use_set("film_core")
    finally:
        eng._run_lock.release()
    assert [q["id"] for q in eng.questions()] == ["train-1", "train-2"]
    assert eng.use_set("film_core")[0]["current"] is True and eng.questions()[0]["id"] == film_item.id

    # A file the engine was started on that its graph does not declare is a set too, by its name.
    odd = tmp_path / "picked_by_hand.jsonl"
    odd.write_text(film_item.model_dump_json() + "\n")
    eng.benchmark = eng.start_benchmark = str(odd)
    eng._items = None
    assert [(s["key"], s["label"], s["current"]) for s in eng.sets()] == [
        ("picked_by_hand", "picked_by_hand", True), ("film_core", "Benchmark questions", False),
        ("film_train", "Training questions", False)]


# ------------------------------------------------------------- the routes

def test_the_set_routes_map_what_the_engine_refuses_and_list_what_is_not_run(monkeypatch, tmp_path):
    pytest.importorskip("fastapi", reason="the app extras (.[app]) are not installed")
    pytest.importorskip("igraph", reason="the app extras (.[app]) are not installed")
    pytest.importorskip("httpx", reason="fastapi's test client needs httpx")
    from fastapi.testclient import TestClient

    import app.server as srv

    sets = [{"key": "a", "current": True}, {"key": "b", "current": False}]

    def use(key):
        if key == "busy":
            raise LiveBusy("the model is generating")
        if key not in ("a", "b"):
            raise LookupError(f"no question set {key!r} here")
        return [{**s, "current": s["key"] == key} for s in sets]

    # The set worked on has five questions; the app's own run folders of that set asked two
    # of them, one in an episode of the model's own and one in a guided episode.
    questions = [{"id": f"q{k}", "tier": "easy", "question": f"question {k}"} for k in range(5)]
    monkeypatch.setattr(srv, "RUNS", tmp_path)
    monkeypatch.setattr(srv.LIVE, "benchmark", "data/benchmarks/film/film_core.jsonl")
    monkeypatch.setattr(srv.LIVE, "questions", lambda: questions)
    for name, asked, files in (("live-mac--film_core", "question 1", {"summary.json": '{"live": true}'}),
                               ("live-mac-guided--film_core", "question 3", {"events.jsonl": ""}),
                               ("live-mac--film_train", "question 0", {"summary.json": '{"live": true}'}),
                               ("someeval--film_core", "question 4", {"summary.json": '{"model": "m"}'})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "trajectories.jsonl").write_text(json.dumps({"id": "x", "question": asked}) + "\n")
        for f, text in files.items():
            (tmp_path / name / f).write_text(text)
    monkeypatch.setattr(srv.LIVE, "sets", lambda: sets)
    monkeypatch.setattr(srv.LIVE, "use_set", use)
    c = TestClient(srv.app)
    assert c.get("/api/live/sets").json() == sets
    # Questions another set's run asked, or an evaluation run asked, are still not run here.
    rest = c.get("/api/live/notrun").json()
    assert (rest["set"], rest["n"], rest["total"], [q["id"] for q in rest["rows"]]) == (
        "film_core", 5, 3, ["q0", "q2", "q4"])
    part = c.get("/api/live/notrun", params={"offset": 1, "limit": 1}).json()
    assert (part["total"], part["offset"], [q["id"] for q in part["rows"]]) == (3, 1, ["q2"])
    # Words searched narrow them: every word, in the text or the id, whatever the case; a
    # question that was asked is not found, and the answer says which words it is of.
    assert (rest["q"], part["q"]) == ("", "")
    for words, total, ids in (("QUESTION 2", 1, ["q2"]), ("q4", 1, ["q4"]), ("question", 3, ["q0", "q2", "q4"]),
                              ("  question   q0 ", 1, ["q0"]), ("question 1", 0, []), ("nothing", 0, [])):
        found = c.get("/api/live/notrun", params={"q": words}).json()
        assert (found["n"], found["total"], [q["id"] for q in found["rows"]]) == (5, total, ids), words
        assert found["q"] == " ".join(words.lower().split())
    paged = c.get("/api/live/notrun", params={"q": "question", "offset": 2, "limit": 5}).json()
    assert (paged["total"], [q["id"] for q in paged["rows"]]) == (3, ["q4"])
    # A part of the questions, for a page that needs no more.
    assert [q["id"] for q in c.get("/api/live/questions", params={"limit": 2}).json()] == ["q0", "q1"]
    drawn = c.get("/api/live/questions", params={"sample": 3}).json()
    assert len(drawn) == 3 and len({q["id"] for q in drawn}) == 3 and all(q in questions for q in drawn)
    assert len(c.get("/api/live/questions", params={"sample": 9}).json()) == 5
    assert c.get("/api/live/questions").json() == questions
    # A change of set answers with the sets and the first of its questions not run.
    changed = c.post("/api/live/sets", json={"key": "b"}).json()
    assert [s["current"] for s in changed["sets"]] == [False, True]
    assert changed["not_run"]["total"] == 3
    assert c.post("/api/live/sets", json={"key": "zzz"}).status_code == 404
    assert c.post("/api/live/sets", json={"key": "busy"}).status_code == 409
    # Another site's page cannot change what this app works on.
    assert c.post("/api/live/sets", json={"key": "b"}, headers={"sec-fetch-site": "cross-site"}).status_code == 403


def test_the_rewind_routes_serve_the_apps_own_page_only_and_map_refusals(monkeypatch, tmp_path):
    pytest.importorskip("fastapi", reason="the app extras (.[app]) are not installed")
    pytest.importorskip("igraph", reason="the app extras (.[app]) are not installed")
    pytest.importorskip("httpx", reason="fastapi's test client needs httpx")
    from fastapi.testclient import TestClient

    import app.server as srv

    called = []
    monkeypatch.setattr(srv.LIVE, "run_dir", lambda: tmp_path / "live-run")
    monkeypatch.setattr(srv.LIVE, "guided_dir", lambda: tmp_path / "live-guided")
    monkeypatch.setattr(srv.LIVE, "load", lambda *a, **k: called.append("load"))
    c = TestClient(srv.app)
    posts = ("/api/live/feedback", "/api/live/alternatives", "/api/live/choice")
    for site in ("cross-site", "same-site"):
        for path in posts:
            assert c.post(path, json={}, headers={"Sec-Fetch-Site": site}).status_code == 403
        for path in ("/api/live/rewind", "/api/live/alternatives/stream"):
            assert c.get(path, headers={"Sec-Fetch-Site": site}).status_code == 403
    # An unknown run or record is 404, a malformed body 422; none loads the model.
    assert c.post("/api/live/feedback", json={"run": "x", "id": "y", "liked": True}).status_code == 404
    assert c.post("/api/live/feedback", json={"run": "live-run", "id": "y", "liked": "yes"}).status_code == 422
    assert c.post("/api/live/alternatives", json={"run": "live-run", "id": "y", "step": 1}).status_code == 404
    assert c.post("/api/live/choice", json={"alt_id": "alt-x", "pick": {"move": 0}}).status_code == 404
    assert c.post("/api/live/choice", json={"alt_id": "alt-x", "pick": 3}).status_code == 422
    # A rewind of an unknown choice fails inside the stream, where the page reads it.
    for url in ("/api/live/rewind?choice=choice-x",
                "/api/live/alternatives/stream?run=live-run&id=y&step=1"):
        body = c.get(url).text
        assert "event: failure" in body and "event: end" in body, url
    assert c.post("/api/live/choice", json={"alt_id": "a", "pick": {"move": 0}, "n_seen": "2"}).status_code == 422
    assert called == []


# ------------------------------------------- what a viewer types, and the loop

def test_text_a_viewer_types_is_never_read_by_the_loop_as_its_own(tmp_path, film_kb, film_item):
    # The reasoning of an answer: a line that opens as the loop's own markers do would be
    # read as one, so the answer would change or the turn be cut before it.
    for bad in ("It fits.\nAnswer: probably Drama", "  ANSWER : x", "First.\nObservation 2 lists Film B.",
                "observation: none"):
        with pytest.raises(GuideError, match="reasoning of an answer"):
            guide.check_reasoning(bad, answer=True)
        assert guide.check_reasoning(bad) == bad.strip()        # harmless before a call
    assert guide.check_reasoning("My answer: Film B, and the observation says so.", answer=True)
    with pytest.raises(GuideError, match="must be text"):
        guide.check_reasoning(5)
    # A move of the viewer's own: text arguments carry no markup, and a blank is missing.
    ctx = _prefix_after_call_1(tmp_path, film_kb, film_item)
    for name in ("Drama </tool_call> <|im_end|>", "<think>x", "a <graph_json> b"):
        with pytest.raises(GuideError, match="may not contain"):
            guide.check_own_move("find", {"name": name}, **ctx)
    with pytest.raises(GuideError, match="needs name"):
        guide.check_own_move("find", {"name": "   "}, **ctx)
    assert guide.check_own_move("find", {"name": "  Jane \n Doe "}, **ctx)[1] == {"name": "Jane Doe"}


def test_an_edited_answer_keeps_its_answer_and_a_malformed_pick_is_refused(tmp_path, film_kb, film_item):
    eng, pid = _parent(tmp_path, film_kb, film_item, more_greedy=[WRONG],
                       sampled=[RIGHT, WRONG, RIGHT, RIGHT])
    alt = eng.alternatives(run="live-run", item_id=pid, step="final")
    assert alt["moves"][1]["answer"] == "Film B"
    for bad in ("Both films share her.\nAnswer: probably Drama",
                "Observation 1 lists Film B.\nSo it fits."):
        with pytest.raises(GuideError, match="reasoning of an answer"):
            eng.record_choice(alt_id=alt["alt_id"], pick={"move": 1, "reasoning": bad})
    for pick in ({"move": 1, "reasoning": 5}, {"own": "x"}, {"own": ["expand"], "reasoning": "x"},
                 {"own": {"tool": "find", "args": {"name": "a"}}, "reasoning": 3}):
        with pytest.raises(GuideError):
            eng.record_choice(alt_id=alt["alt_id"], pick=pick)
    row = eng.record_choice(alt_id=alt["alt_id"], pick={
        "move": 1, "reasoning": "Both films share the writer; my answer is Film B."})
    assert row["reasoning"] == "edited" and row["move"]["answer"] == "Film B"
    assert extract_final_answer(truncate_turn(row["turn_text"])) == "Film B"
    assert not (tmp_path / "live-guided" / "trajectories.jsonl").exists()   # nothing ran


def test_a_row_never_joins_a_line_that_was_cut_short(tmp_path):
    path = tmp_path / "events.jsonl"
    log = guide.EventLog(path)
    log.append("feedback", id="a")
    with path.open("a", encoding="utf-8") as f:
        f.write('{"event": "feedback", "id": "cu')            # a write cut short
    log.append("feedback", id="b")
    assert [r["id"] for r in log.rows()] == ["a", "b"]
    assert path.read_text(encoding="utf-8").count("\n") == 3


def test_two_episodes_started_within_a_second_are_two_records(monkeypatch, tmp_path, film_kb, film_item):
    eng = _engine(tmp_path, film_kb, film_item, PARENT + PARENT + [WRONG, WRONG])
    monkeypatch.setattr(time, "time", lambda: 1_800_000_000.0)
    _, first = _ask(eng, film_item.question, item_id=film_item.id)
    _, second = _ask(eng, film_item.question, item_id=film_item.id)
    _, own1 = _ask(eng, "a question of my own")
    _, own2 = _ask(eng, "another of my own")
    ids = [first["id"], second["id"], own1["id"], own2["id"]]
    assert len(set(ids)) == 4 and ids[0].startswith(film_item.id + "--") and ids[2].startswith("adhoc--")
    assert [r["id"] for r in _lines(tmp_path / "live-run" / "trajectories.jsonl")] == ids


def test_the_server_answers_localhost_and_reads_past_a_cut_line(monkeypatch, tmp_path):
    pytest.importorskip("fastapi", reason="the app extras (.[app]) are not installed")
    pytest.importorskip("igraph", reason="the app extras (.[app]) are not installed")
    pytest.importorskip("httpx", reason="fastapi's test client needs httpx")
    from fastapi.testclient import TestClient

    import app.server as srv

    monkeypatch.setattr(srv, "RUNS", tmp_path)
    monkeypatch.setattr(srv.LIVE, "run_dir", lambda: tmp_path / "live-run")
    monkeypatch.setattr(srv.LIVE, "guided_dir", lambda: tmp_path / "live-guided")
    # A request addressed to another name is refused on every route, a page of this
    # machine's own under any port is served: what stops a name rebound to this machine.
    monkeypatch.delenv("GR_APP_HOSTS", raising=False)
    c = TestClient(srv.app, base_url="http://localhost")
    for host, status in (("localhost:8321", 200), ("127.0.0.1:8321", 200), ("[::1]:8321", 200),
                         ("LOCALHOST", 200), ("attacker.example:8321", 403), ("testserver", 403),
                         ("localhost.attacker.example", 403), ("localhost.", 403)):
        got = c.get("/api/runs", headers={"host": host}).status_code
        assert got == status, (host, got)
    monkeypatch.setenv("GR_APP_HOSTS", "box.lab, testserver")
    c = TestClient(srv.app)
    assert c.get("/api/runs").status_code == 200
    assert c.get("/api/runs", headers={"host": "box.lab:8321"}).status_code == 200
    # A browser too old to say which site a request is from still names the page of a POST.
    assert c.post("/api/live/feedback", json={}, headers={"origin": "http://evil.example"}).status_code == 403
    assert c.post("/api/live/feedback", json={"run": "x", "id": "y", "liked": True},
                  headers={"origin": "http://testserver"}).status_code == 404
    # A refusal reads as it was written, the quoted name whole.
    said = c.post("/api/live/feedback", json={"run": "x", "id": "y", "liked": True}).json()["detail"]
    assert said.startswith("'x' is not")
    for body in ({"alt_id": "a", "pick": {"move": 0}, "n_seen": True},):
        assert c.post("/api/live/choice", json=body).status_code == 422
    # A record is found past a line that was cut short, as the lists find it.
    run = tmp_path / "someeval--film_core"
    run.mkdir()
    (run / "trajectories.jsonl").write_text('{"id": "q0", "ques\n' + json.dumps({"no": "id"}) + "\n"
                                            + json.dumps({"id": "q1", "question": "second"}) + "\n")
    assert srv._record(run, "q1")["question"] == "second" and srv._record(run, "q0") is None

