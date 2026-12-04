"""Rewinding a live episode: the moves a rewind offers, the turn a choice
becomes, and the log of what the viewer did.

A rewind cuts a finished episode before one of its turns and asks the model
for that turn again, several times: once greedy and N times sampled. A *move*
is what a turn does (the call it makes, or the answer it gives); the samples
are grouped by move, and a move's count out of N is its share. The viewer picks
a sampled move, whose reasoning is the model's own unless they edit it, or
makes a move of their own, which may name only nodes the model has been shown
and must come with reasoning they typed. The episode then runs on from the
chosen turn and is stored as a *guided* episode.

This module holds the parts with no episode in them: reading a turn as a move
(`move_of`, `group_moves`), the names a prefix has shown (`shown_names`),
building the chosen turn in the policy's own shape (`compose_turn`,
`replace_reasoning`), the rules a move of the viewer's own must meet
(`check_own_move`), the `guide` block a guided record carries (`guide_block`),
the event log (`EventLog`), and a session read back as a tree
(`session_tree`): the model's episode, the guided episodes rewound from it,
and every sampling of a turn on the way; `session_list` is every session as
one row. Nothing here starts, applies or closes an episode: app/live.py does,
through the rollout loop.

The event log is `events.jsonl` in the guided run folder, one JSON object per
line, appended as things happen: `feedback` (a like or a dislike of a final
answer), `alternatives` (every sampled turn a rewind showed), `choice` (the
move picked and the exact turn applied) and `branch` (the guided episode that
came of it). Every line names the run and the record it is about.

Tests: tests/test_app_guide.py.
"""
from __future__ import annotations

import json
import re
import secrets
import threading
import time
from pathlib import Path

from graph_reasoner.agent.gate import edge_dicts, gate_assertion
from graph_reasoner.agent.loop import (_ANSWER_RE, _FORGED_OBS_RE, is_answer, parse_tool_call,
                                       truncate_turn)
from graph_reasoner.agent.prompts import parse_observation_header
from graph_reasoner.agent.tools import TOOLS
from graph_reasoner.eval.parse import extract_final_answer, extract_graph_json
from graph_reasoner.kg.serialize import normalize, parse_edge_line
from graph_reasoner.latent.moves import FOUND_RE, intent_of

#: The longest reasoning a viewer may type or leave after an edit, in characters.
MAX_REASONING_CHARS = 2000
#: The longest name a viewer may pass to `find`.
MAX_FIND_CHARS = 200
#: Markup the loop reads in an assistant turn; text a viewer types may not
#: carry it.
_RESERVED = ("<think", "</think", "<tool_call", "</tool_call", "<graph_json",
             "</graph_json", "<|im_")
#: Line openings the loop reads in a turn that makes no call: an answer line
#: and an observation line. The reasoning of an answer may not carry either.
_RESERVED_LINES = ((_ANSWER_RE, "a line that starts with ANSWER:"),
                   (_FORGED_OBS_RE, "a line that starts with OBSERVATION"))
#: The arguments of each tool that name a node of the graph.
NODE_ARGS = {"expand": ("node",), "connect": ("a", "b")}

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_BODY_RE = re.compile(r"<tool_call>|<graph_json>|^\s*ANSWER\s*:", re.IGNORECASE | re.MULTILINE)


class GuideError(ValueError):
    """A choice the rules refuse; the message is shown to the viewer."""


# ---------------------------------------------------------------- moves

def call_key(tool: str, args: dict) -> str:
    """The signature the loop counts repeats by (agent/loop.py, `advance`)."""
    return f"{tool}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"


def first_named(answer: str, names: dict[str, str]) -> str | None:
    """The node an answer names first, among `names` (normalized name ->
    spelling): the earliest mention in the answer, the longer name where two
    start together. None when it names none of them."""
    text, best = normalize(answer or ""), None
    for key, spelling in names.items():
        at = text.find(key) if key else -1
        if at >= 0 and (best is None or (at, -len(key)) < best[:2]):
            best = (at, -len(key), spelling)
    return best[2] if best else None


def move_of(text: str, names: dict[str, str] | None = None) -> dict:
    """What an assistant turn does, read as the loop reads it: `call` (a tool
    and its arguments), `answer` (a final answer with no call), or `none` (an
    empty or malformed turn). `key` is equal for two turns that do the same.

    Two calls are the same when the tool and the arguments are. Two answers
    are the same when they name the same node first, among `names` (the nodes
    seen at that point); an answer that names none of them, or one read
    without `names`, is keyed by its normalized text."""
    text = truncate_turn(text or "")
    if is_answer(text):
        answer = extract_final_answer(text)
        node = first_named(answer, names or {})
        return {"kind": "answer", "answer": answer, "node": node,
                "key": "answer:" + normalize(node or answer)}
    call = parse_tool_call(text)
    if call is None:
        return {"kind": "none", "key": "none"}
    tool, args = call
    return {"kind": "call", "tool": tool, "args": args, "key": call_key(tool, args)}


def reasoning_of(text: str) -> str:
    """The reasoning of a turn: the inside of its first think block, or, in a
    turn with none, whatever precedes the call or the answer."""
    m = _THINK_RE.search(text or "")
    if m:
        return m.group(1).strip()
    body = _BODY_RE.search(text or "")
    return (text or "")[: body.start() if body else None].strip()


def body_of(text: str) -> str:
    """A turn without its reasoning: the call or the answer, as written."""
    m = _THINK_RE.search(text or "")
    if m:
        return (text[: m.start()] + text[m.end():]).strip()
    body = _BODY_RE.search(text or "")
    return (text or "")[body.start() if body else 0:].strip()


def replace_reasoning(text: str, reasoning: str) -> str:
    """The same turn with other reasoning: the first think block's inside is
    replaced, or a think block is put first in a turn that has none. The call
    or the answer is left byte for byte as it was."""
    block = f"<think>{reasoning.strip()}</think>"
    if _THINK_RE.search(text):
        return _THINK_RE.sub(lambda _m: block, text, count=1)
    body = _BODY_RE.search(text)
    rest = text[body.start():] if body else text
    return f"{block}\n{rest.lstrip()}"


def compose_turn(reasoning: str, tool: str, args: dict) -> str:
    """A tool-call turn in the shape the policy writes: a think block, then
    one call block whose JSON is spaced as the policy's is."""
    call = json.dumps({"tool": tool, "args": args}, ensure_ascii=False)
    return f"<think>{reasoning.strip()}</think>\n<tool_call>{call}</tool_call>"


def check_reasoning(reasoning: str, *, answer: bool = False) -> str:
    """The reasoning as it will be written, or GuideError: it may not be
    empty, over-long, or carry markup the loop reads. `answer`: it is the
    reasoning of a final answer, where the loop also reads two kinds of line
    (`_RESERVED_LINES`)."""
    if reasoning is not None and not isinstance(reasoning, str):
        raise GuideError("the reasoning must be text")
    text = (reasoning or "").strip()
    if not text:
        raise GuideError("the reasoning is empty")
    if len(text) > MAX_REASONING_CHARS:
        raise GuideError(f"the reasoning is over {MAX_REASONING_CHARS} characters")
    low = text.lower()
    hit = next((t for t in _RESERVED if t in low), None)
    if hit:
        raise GuideError(f"the reasoning may not contain {hit}…: the loop reads that markup")
    line = next((what for rx, what in _RESERVED_LINES if answer and rx.search(text)), None)
    if line:
        raise GuideError(f"the reasoning of an answer may not contain {line}, "
                         "which the loop reads as its own")
    return text


def page_names(obs: str) -> dict[str, str]:
    """The nodes one observation names, normalized name -> the spelling shown:
    both ends of every edge line and every find hit, the names
    `latent.moves.page_nodes` collects."""
    out: dict[str, str] = {}
    for line in (obs or "").split("\n"):
        edge = parse_edge_line(line)
        if edge:
            out.setdefault(normalize(edge[0]), edge[0])
            out.setdefault(normalize(edge[2]), edge[2])
        found = FOUND_RE.match(line)
        if found:
            out.setdefault(normalize(found.group(1)), found.group(1))
    return out


def _observations(messages: list[dict]) -> list[str]:
    return [m.get("content", "") for m in messages
            if m.get("role") == "user" and parse_observation_header(m.get("content", ""))]


def shown_names(messages: list[dict]) -> dict[str, str]:
    """Every node a prefix has shown the model, normalized name -> spelling,
    in the order shown. Only an observation shows a node: before the first
    call nothing has been shown."""
    out: dict[str, str] = {}
    for obs in _observations(messages):
        for key, name in page_names(obs).items():
            out.setdefault(key, name)
    return out


def group_moves(greedy: str, samples: list[str], *, messages: list[dict],
                seen_edges: list[dict], anchor: str | None = None) -> list[dict]:
    """The moves a rewind offers, from one greedy turn and the sampled ones.

    Samples that do the same thing are one move. Each move carries its `count`
    among the samples, the indices of those `samples`, a `label` (the move
    classes of `latent.moves.intent_of`), whether the greedy turn makes it
    (`greedy`), and one turn that stands for it: the greedy turn where it
    makes this move, else the first sample that does (for an answer, the first
    that passes the gate). `rep` is that turn's index in `samples`, or -1 for
    the greedy turn; `text` and `reasoning` are its text and its reasoning. An
    answer also says how many of its samples pass the gate against the seen
    set of the rewind point, and names the node its answers have in common
    (`node`; see `move_of`).

    Order: the greedy move, then by count, then by first appearance; turns
    that make no move (`kind` "none") last.
    """
    pages = _observations(messages)
    last = set(page_names(pages[-1])) if pages else set()
    earlier = {normalize(anchor or "")}
    for obs in pages[:-1]:
        earlier |= set(page_names(obs))

    def gate_ok(text: str) -> bool:
        cited = extract_graph_json(text)
        return gate_assertion(extract_final_answer(text),
                              edge_dicts(cited.edges if cited else None),
                              seen_edges)["gate_pass"]

    seen_nodes: dict[str, str] = {}
    for e in seen_edges:
        for name in (e["source"], e["target"]):
            seen_nodes.setdefault(normalize(name), name)

    moves: dict[str, dict] = {}
    texts = [truncate_turn(s or "") for s in samples]
    for i, text in enumerate(texts):
        move = move_of(text, seen_nodes)
        slot = moves.setdefault(move["key"], {**move, "count": 0, "samples": [],
                                              "greedy": False, "rep": i})
        slot["count"] += 1
        slot["samples"].append(i)
    greedy_text = truncate_turn(greedy or "")
    g = move_of(greedy_text, seen_nodes)
    slot = moves.setdefault(g["key"], {**g, "count": 0, "samples": [], "greedy": False, "rep": -1})
    slot["greedy"], slot["rep"] = True, -1

    for move in moves.values():
        if move["kind"] == "answer":
            passing = [i for i in move["samples"] if gate_ok(texts[i])]
            move["gate_pass"] = len(passing)
            if move["rep"] != -1 and passing:
                move["rep"] = passing[0]
        text = greedy_text if move["rep"] == -1 else texts[move["rep"]]
        if move["kind"] == "answer":
            move["answer"] = extract_final_answer(text)    # as the turn that stands for it words it
        move["text"] = text
        move["reasoning"] = reasoning_of(text)
        move["label"] = intent_of(text, last, earlier)
        if move["kind"] == "answer":
            cited = extract_graph_json(text)
            move["cited_edges"] = edge_dicts(cited.edges if cited else None)
            move["rep_gate_pass"] = gate_ok(text)
    return sorted(moves.values(), key=lambda m: (
        m["kind"] == "none", not m["greedy"], -m["count"],
        m["samples"][0] if m["samples"] else -1))


# ------------------------------------------------- a move of the viewer's own

def check_own_move(tool: str, args: dict, *, messages: list[dict], calls: list[dict],
                   tools: tuple[str, ...]) -> tuple[str, dict]:
    """A viewer's own call, cleaned, or GuideError.

    A node argument must be a node an observation named, and is rewritten to
    the spelling shown; a relation filter must appear in an observation;
    `find` takes any text. The call may not repeat one the episode already
    made.
    """
    if tool not in tools or tool not in TOOLS:
        raise GuideError(f"unknown tool {tool!r}; this episode offers {', '.join(tools)}")
    spec = TOOLS[tool]
    if not isinstance(args, dict):
        raise GuideError("the arguments must be an object")
    # Text is taken with its white space collapsed, and may not carry markup
    # the loop reads.
    args = {k: " ".join(v.split()) if isinstance(v, str) else v for k, v in args.items()}
    args = {k: v for k, v in args.items() if v not in (None, "")}
    for k, v in args.items():
        hit = next((t for t in _RESERVED if isinstance(v, str) and t in v.lower()), None)
        if hit:
            raise GuideError(f"{tool}'s {k} may not contain {hit}…: the loop reads that markup")
    unknown = [k for k in args if k not in spec.args]
    if unknown:
        raise GuideError(f"{tool} takes {', '.join(spec.args)}, not {', '.join(unknown)}")
    missing = [k for k in spec.required if k not in args]
    if missing:
        raise GuideError(f"{tool} needs {', '.join(missing)}")
    for name in spec.int_args:
        if name in args:
            try:
                args[name] = int(args[name])
            except (TypeError, ValueError):
                raise GuideError(f"{tool}'s {name} must be a whole number") from None
            if args[name] < 0:
                raise GuideError(f"{tool}'s {name} may not be negative")

    shown = shown_names(messages)
    for name in NODE_ARGS.get(tool, ()):
        key = normalize(str(args[name]))
        if key not in shown:
            raise GuideError(
                f"{args[name]!r} has not been shown to the model at this step. A move of "
                "your own may name only nodes an observation has shown; use find for a new name.")
        args[name] = shown[key]
    if tool == "find":
        args["name"] = " ".join(str(args["name"]).split())
        if len(args["name"]) > MAX_FIND_CHARS:
            raise GuideError(f"the name is over {MAX_FIND_CHARS} characters")
    if "relation" in args:
        args["relation"] = " ".join(str(args["relation"]).split())
        seen_text = normalize("\n".join(_observations(messages)))
        if normalize(args["relation"]) not in seen_text:
            raise GuideError(f"the relation {args['relation']!r} has not been shown to the "
                             "model at this step")

    key = call_key(tool, args)
    for i, c in enumerate(calls, start=1):
        if call_key(c["tool"], dict(c.get("args") or {})) == key:
            raise GuideError(f"call {i} of this episode already made that call")
    return tool, args


# ------------------------------------------------------------ the record

def guide_block(parent: dict, parent_run: str, cut_turn: int, choice: dict) -> dict:
    """The `guide` block of a guided record: where it was rewound from, and
    every turn a person chose. `human_turns` keeps the parent's entries before
    the cut (the turns after it were generated again) and adds this choice, so
    a rewind of a rewind names each human-chosen turn. `root` is the unguided
    episode the line of rewinds started from."""
    prev = parent.get("guide") or {}
    here = {"run": parent_run, "id": parent["id"]}
    human = [h for h in prev.get("human_turns", []) if int(h["turn"]) < int(cut_turn)]
    human.append({"turn": int(cut_turn), "source": choice["source"],
                  "reasoning": choice["reasoning"], "count": choice.get("count"),
                  "n": choice.get("n"), "choice_id": choice["choice_id"]})
    return {"parent": here, "root": prev.get("root") or here, "cut_turn": int(cut_turn),
            "choice_id": choice["choice_id"], "human_turns": human}


# --------------------------------------------------------------- the log

def new_id(prefix: str) -> str:
    """`<prefix>-<yyyymmdd>-<hhmmss>-<6 hex>`: sortable, and unique within a second."""
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def app_wrote(d: Path) -> bool:
    """Whether a run folder is one the app wrote, on this machine or another:
    its summary says `live`, or it holds an event log."""
    try:
        live = bool(json.loads((Path(d) / "summary.json").read_text()).get("live"))
    except (OSError, json.JSONDecodeError, AttributeError):
        live = False
    return live or (Path(d) / "events.jsonl").exists()


def read_jsonl(path: Path) -> list[dict]:
    """A JSON Lines file's rows; a missing file is empty and a line that does
    not parse (a write cut short) is skipped."""
    rows: list[dict] = []
    if not Path(path).exists():
        return rows
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


class EventLog:
    """`events.jsonl`: append-only, one line per thing the viewer did."""

    _lock = threading.Lock()

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append(self, event: str, **fields) -> dict:
        row = {"event": event, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **fields}
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # The row starts a line of its own, also where the last write
            # was cut short.
            lead = ""
            if self.path.exists() and self.path.stat().st_size:
                with self.path.open("rb") as f:
                    f.seek(-1, 2)
                    lead = "" if f.read(1) == b"\n" else "\n"
            with self.path.open("a", encoding="utf-8") as f:
                f.write(lead + json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def rows(self) -> list[dict]:
        return read_jsonl(self.path)

    def find(self, event: str, key: str, value: str) -> dict | None:
        """The last `event` row whose `key` is `value`."""
        return next((r for r in reversed(self.rows())
                     if r.get("event") == event and r.get(key) == value), None)

    def feedback_for(self, run: str, item_id: str) -> dict | None:
        """The viewer's standing verdict on a record: its last feedback row,
        or None when there is none or the last one cleared it."""
        row = next((r for r in reversed(self.rows())
                    if r.get("event") == "feedback" and r.get("run") == run
                    and r.get("id") == item_id), None)
        return row if row and row.get("liked") is not None else None


# ------------------------------------------------------------ the session

def _assistant_turns(rec: dict) -> list[str]:
    return [m.get("content", "") for m in rec.get("messages", []) if m.get("role") == "assistant"]


def step_of_turn(rec: dict, turn: int) -> int:
    """The step of a record its assistant turn `turn` (1-based) belongs to, as
    the page counts steps: call k is step k and the final answer is the step
    after the last call. A turn that made no call (malformed, or empty) has no
    step of its own and counts with the call that follows it."""
    return sum(1 for c in rec.get("calls") or [] if int(c.get("turn") or 0) < turn) + 1


def _step_moves(rec: dict) -> list[str]:
    """What each step of a record does, as a key equal for two steps that do
    the same: a call by its tool and arguments, the final answer by its
    normalized text."""
    return [call_key(str(c.get("tool")), dict(c.get("args") or {})) for c in rec.get("calls") or []] \
        + ["answer:" + normalize(rec.get("answer") or "")]


def session_tree(episodes: list[tuple[str, dict, dict | None]], events: list[dict]) -> dict:
    """A session as a tree: the model's own episode and every guided episode
    rewound from it, directly or through another, laid over one another where
    their turns are the same.

    `episodes` is `(run, record, results row)` for each, the root first and
    the guided ones in the order they were stored; `events` is the event log's
    rows. The tree is the tree of shared turns, not of parents: two rewinds
    made at one step of one episode are siblings there. Each episode after the
    first carries `fork`: the episode whose turns it shares longest (`from`,
    an index into `episodes`; of several, the earliest), and the first step
    that is its own (`step`). An episode that repeats another turn for turn
    has no step of its own; its fork is at the final answer and says
    `identical`.

    Turns are the same when their text is. A turn that makes the same call in
    other words starts a lane of its own, and `echo` counts how many of an
    episode's own steps, from the fork on, still make the move the episode it
    left makes at that step.

    `row` is where an episode's lane goes when the tree is drawn: an episode
    is followed by the episodes that fork from it, oldest first.

    A *panel* is one sampling of a turn (an `alternatives` row), with what was
    picked from it and the episode that came of the pick, where one did.
    `state` numbers the point of the tree it sampled, so two panels opened on
    different episodes at the same prefix carry the same number; `on` is the
    episode that prefix's last turn belongs to, and `step` the step sampled.
    """
    index = {(run, rec.get("id")): i for i, (run, rec, _) in enumerate(episodes)}
    verdict: dict[tuple, dict] = {}
    picks: dict[str, list[dict]] = {}
    came: dict[str, dict] = {}
    for e in events:
        kind = e.get("event")
        if kind == "feedback":
            verdict[(e.get("run"), e.get("id"))] = e
        elif kind == "choice":
            picks.setdefault(e.get("alt_id"), []).append(e)
        elif kind == "branch":
            came[e.get("choice_id")] = e

    # The tree of shared turns. A node is a prefix of assistant turns; node 0
    # is the question, before any turn.
    owner = [0]
    after: dict[tuple[int, str], int] = {}
    paths: list[list[int]] = []
    out: list[dict] = []
    for i, (run, rec, row) in enumerate(episodes):
        turns = _assistant_turns(rec)
        path = [0]
        for text in turns:
            nxt = after.get((path[-1], text))
            if nxt is None:
                break
            path.append(nxt)
        shared = len(path) - 1
        fork = None
        if i:
            left, at = owner[path[-1]], step_of_turn(rec, shared + 1)
            mine, theirs = _step_moves(rec)[at - 1:], _step_moves(episodes[left][1])[at - 1:]
            echo = next((k for k, (a, b) in enumerate(zip(mine, theirs)) if a != b),
                        min(len(mine), len(theirs)))
            fork = {"from": left, "step": at, "echo": echo, "identical": shared == len(turns)}
        for text in turns[shared:]:
            owner.append(i)
            after[(path[-1], text)] = len(owner) - 1
            path.append(len(owner) - 1)
        paths.append(path)

        guide = rec.get("guide") or {}
        parent = guide.get("parent") or {}
        fb = verdict.get((run, rec.get("id"))) or {}
        out.append({
            "run": run, "id": rec.get("id"), "guided": bool(guide),
            "tools": [c.get("tool") for c in rec.get("calls") or []],
            "status": rec.get("status"), "answer": rec.get("answer"),
            "gated_acc": (row or {}).get("gated_acc"), "gate_pass": (row or {}).get("gate_pass"),
            "liked": fb.get("liked"), "note": fb.get("note") if fb.get("liked") is not None else None,
            "parent": index.get((parent.get("run"), parent.get("id"))),
            "cut_step": step_of_turn(rec, int(guide["cut_turn"])) if guide.get("cut_turn") else None,
            "human": sorted({step_of_turn(rec, int(h["turn"])) for h in guide.get("human_turns") or []}),
            "fork": fork,
        })

    forks: dict[int, list[int]] = {}
    for i, ep in enumerate(out):
        if ep["fork"]:
            forks.setdefault(ep["fork"]["from"], []).append(i)
    order: list[int] = []
    stack = [0] if out else []
    while stack:
        i = stack.pop()
        order.append(i)
        stack.extend(reversed(forks.get(i, [])))
    for row, i in enumerate(order):
        out[i]["row"] = row

    panels: list[dict] = []
    for e in events:
        i = index.get((e.get("run"), e.get("id")))
        if e.get("event") != "alternatives" or i is None:
            continue
        cut_turn, path = int(e.get("cut_turn") or 0), paths[i]
        if not 1 <= cut_turn < len(path):
            continue
        greedy, samples = e.get("greedy") or "", e.get("samples") or []
        moves = []
        for m in e.get("moves") or []:
            rep = m.get("rep", -1)
            text = greedy if rep == -1 else (samples[rep] if 0 <= rep < len(samples) else "")
            moves.append({**{k: m[k] for k in ("kind", "tool", "args", "answer", "node", "key",
                                               "count", "greedy", "label", "gate_pass") if k in m},
                          "reasoning": reasoning_of(truncate_turn(text))})
        chosen = []
        for c in picks.get(e.get("alt_id"), []):
            b = came.get(c.get("choice_id"))
            chosen.append({
                "choice_id": c.get("choice_id"), "at": c.get("at"), "source": c.get("source"),
                "move": c.get("move"), "count": c.get("count"), "n": c.get("n"),
                "reasoning": c.get("reasoning"),
                # The words a person wrote; the model's own are with its move.
                "text": reasoning_of(c.get("turn_text") or "") if c.get("reasoning") != "model" else None,
                "episode": index.get((b.get("run"), b.get("id"))) if b else None})
        panels.append({
            "alt_id": e.get("alt_id"), "at": e.get("at"), "episode": i,
            "step": step_of_turn(episodes[i][1], cut_turn),
            "state": path[cut_turn - 1], "on": owner[path[cut_turn - 1]],
            "n": e.get("n"), "n_target": e.get("n_target"), "complete": e.get("complete"),
            "temperature": e.get("temperature"), "forced": e.get("forced"),
            "greedy_source": e.get("greedy_source"), "moves": moves, "choices": chosen})
    return {"episodes": out, "panels": panels}


def _asked_at(item_id: str) -> str | None:
    """When an episode was started, read off its id (`<item>--<yyyymmdd>-<hhmmss>`,
    the clock of the machine that ran it), as `yyyy-mm-ddThh:mm:ss`."""
    m = re.search(r"--(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})$", item_id or "")
    return "{}-{}-{}T{}:{}:{}".format(*m.groups()) if m else None


def session_list(episodes: list[tuple[str, dict, dict | None]], events: list[dict]) -> list[dict]:
    """Every session as one row, the newest question first: what was asked,
    what the model's own episode came to, the rewinds made from it and how
    many of them ended right, and the viewer's verdict.

    `episodes` is `(run, record, results row)` for every episode of the app's
    own runs, the model's and the guided ones, in any order; `events` is the
    rows of their event logs. A session is an episode of the model's own and
    the guided episodes whose `guide.root` names it. A guided episode whose
    root is not among them (its run was not copied here) still makes a
    session, one with no episode of the model's own (`own` is None).

    `open` is the record a row opens: the model's own episode, or the first
    guided one where there is none. `liked` is the verdict on the session as
    a whole: True when any of its answers was marked good, False when one was
    marked not good and none good, None when none was marked. `rewinds_correct`
    counts the guided episodes whose stored verdict is right, and is None for
    a question with no reference answer, where nothing stores one.
    """
    verdict: dict[tuple, bool | None] = {}
    for e in events:
        if e.get("event") == "feedback":
            verdict[(e.get("run"), e.get("id"))] = e.get("liked")

    sessions: dict[tuple, dict] = {}
    for run, rec, row in episodes:
        guide = rec.get("guide") or {}
        root = guide.get("root") or {"run": run, "id": rec.get("id")}
        s = sessions.setdefault((root.get("run"), root.get("id")),
                                {"root": {"run": root.get("run"), "id": root.get("id")},
                                 "first": None, "guided": [], "marks": []})
        if guide:
            s["guided"].append((run, rec, row))
        else:
            s["first"] = (run, rec, row)
        s["marks"].append(verdict.get((run, rec.get("id"))))

    out = []
    for s in sessions.values():
        guided = sorted(s["guided"], key=lambda e: e[1].get("id") or "")
        run, rec, row = s["first"] or guided[0]
        graded = bool(rec.get("gold_answer"))
        own = None
        if s["first"]:
            r = row or {}
            own = {"status": rec.get("status"), "n_calls": rec.get("n_calls"),
                   **{k: r.get(k) for k in ("gated_acc", "gate_pass", "gate_reason", "em_claim")}}
        marks = [m for m in s["marks"] if m is not None]
        out.append({
            "root": s["root"], "open": {"run": run, "id": rec.get("id")},
            "question": rec.get("question"), "at": _asked_at(s["root"]["id"] or ""),
            "graded": graded, "own": own, "rewinds": len(guided),
            "rewinds_correct": sum(1 for _, _, r in guided if (r or {}).get("gated_acc"))
            if graded else None,
            "liked": True if True in marks else (False if marks else None),
        })
    out.sort(key=lambda s: (s["at"] or "", s["root"]["id"] or ""), reverse=True)
    return out


__all__ = ["GuideError", "EventLog", "MAX_REASONING_CHARS", "MAX_FIND_CHARS", "NODE_ARGS",
           "call_key", "first_named", "move_of", "reasoning_of", "body_of", "replace_reasoning",
           "compose_turn",
           "check_reasoning", "page_names", "shown_names", "group_moves", "check_own_move",
           "guide_block", "new_id", "read_jsonl", "step_of_turn", "session_tree",
           "session_list"]
