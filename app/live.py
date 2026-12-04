"""Live mode: the served chain on this machine, driving one fresh episode
through the rollout loop and streaming it to the browser turn by turn.

`LiveEngine` holds a lazily loaded model, a loaded graph, and one episode at
a time. The model is an eval driver's: `LocalMLXModel` (`mlx:`) on a Mac, or
`LocalVLLMModel` (`vllm:`) on a machine with an NVIDIA GPU, chosen by what is
installed unless GR_LIVE_DRIVER names one (`default_driver`). The mlx driver
streams each turn's text as it decodes; the vLLM driver returns a turn whole,
so the page shows it when it is done, and a stop takes effect between turns.
The episode runs through `drive_episode`, so budgets, repeats, forced finals
and the seen update happen in `advance()` as in a scored run: greedy,
`plain_chatml`, 20 tool calls unless the viewer announces another budget,
1,024 tokens a turn. Each turn's edges are the seen set's own growth; the
replay parser runs on the same record and every turn event says whether the
two agree. A benchmark question is scored with `agentic_metrics`; a typed
question has no gold, so only the gate verdict is reported and its row
carries `gated_acc: null`. A finished episode is appended as a
`trajectory_record` to `data/runs/live-mac--<benchmark>/` (mlx) or
`live-gpu--<benchmark>/` (vLLM), where the Feedback tab lists it.

A finished episode of the served chain can be rewound (app/guide.py has the
rules). `alternatives` rebuilds the episode cut before one of its turns
(`seed_episode`) and asks the model for that turn again, GR_LIVE_ALT_SAMPLES
times sampled, a batch at a time, reporting the moves after each batch; the
greedy turn is the stored one where the model wrote it, and is generated
where a person chose that turn. A pick made while the sampling runs stops it.
`record_choice` turns the viewer's pick into the turn's text; `rewind`
rebuilds the same cut and runs the episode on through `drive_episode`,
handing the loop the chosen turn as the first one generated, so it is applied
by the loop like any other. A rewound episode is a *guided* episode: it is
stored in a run folder of its own, `live-mac-guided--` or
`live-gpu-guided--<benchmark>`, with a `guide` block naming its parent and
every human-chosen turn, and never enters the live run's aggregate. The same
folder's `events.jsonl` logs every like, every set of alternatives shown and
every choice.

Environment overrides: GR_LIVE_DRIVER, GR_LIVE_MODEL, GR_LIVE_ADAPTER,
GR_LIVE_CHAT_TEMPLATE, GR_LIVE_BENCHMARK, GR_LIVE_KB (default: the graph the
benchmark's substrate declares), GR_LIVE_MAX_TURNS, GR_LIVE_MAX_MODEL_LEN,
GR_LIVE_ALT_SAMPLES, GR_LIVE_ALT_TEMPERATURE, GR_LIVE_ALT_BATCH.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable

from app import guide as guide_rules
from app.attribution import attribute_turn_edges, edge_key
from app.guide import EventLog, GuideError

REPO = Path(__file__).resolve().parent.parent

# The served 4B stack (configs/README.md, "The served stacks"): the recipe's
# names for (tsmc, 4b) at the paper's picks, which tests/test_recipe.py pins to
# graph_reasoner.recipe. Load order is training order: each adapter is a delta
# on the merge before it.
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_ADAPTER = ",".join([
    "models/traj_sft_4b_flash20g2/final",
    "models/traj_grpo_4b_flash20d1/checkpoint-120",
    "models/traj_grpo_4b_flash20d2/checkpoint-120",
])
DEFAULT_CHAT_TEMPLATE = "plain_chatml"
DEFAULT_BENCHMARK = "data/benchmarks/tsmc/tsmc_core_agentic.jsonl"
DEFAULT_MAX_TURNS = 20
#: The drivers live mode can serve through, with the run each one's episodes
#: are appended to.
RUN_NAMES = {"mlx": "live-mac", "vllm": "live-gpu"}
MAX_QUESTION_CHARS = 500
# A viewer may announce another budget, up to MAX_BUDGET. The chain was
# trained and scored at 20 calls and conditions its search on the announced
# budget, so every record carries the budget it ran under. Two harness limits
# leave room for a longer one: the seen-edge cap scales with it (`edges_for`)
# and the driver keeps a context of DEFAULT_MAX_MODEL_LEN tokens.
MAX_BUDGET = 200
DEFAULT_MAX_MODEL_LEN = 131072
# Seen edges allowed per announced call, the ratio of EpisodeConfig's
# defaults (400 edges, 20 calls). The cap is not announced to the policy.
EDGES_PER_CALL = 20
# A rewind's alternatives: how many times the turn is sampled, at what
# temperature, and how many samples the MLX driver draws at a time (vLLM
# takes them all in one call).
DEFAULT_ALT_SAMPLES = 16
DEFAULT_ALT_TEMPERATURE = 0.7
MLX_ALT_BATCH = 4
#: How many sets of alternatives are kept in memory for a pick to be resolved
#: against; older ones are read back from the event log.
ALTS_KEPT = 8
#: How long a rewind, or a question, waits for a sampling to let go of the
#: model, in seconds.
LOCK_WAIT_S = 15
#: The suffix a live record's id carries: `<item>--<yyyymmdd>-<hhmmss>`.
_STAMP_RE = re.compile(r"^(.*)--\d{8}-\d{6}$")


def default_driver() -> str:
    """`mlx` where mlx-lm is installed (Apple silicon), else `vllm` where vLLM
    is (a CUDA machine), else `mlx`, whose missing package the status then
    names."""
    import importlib.util
    if importlib.util.find_spec("mlx_lm") is not None:
        return "mlx"
    if importlib.util.find_spec("vllm") is not None:
        return "vllm"
    return "mlx"


def edges_for(max_turns: int, default: int) -> int:
    """The seen-edge cap for an announced budget: `default`, or
    EDGES_PER_CALL edges per call when that is larger."""
    return max(int(default), EDGES_PER_CALL * int(max_turns))
# Presentation only: what the status strip calls each graph. A graph without
# an entry is shown by its backend name.
GRAPH_LABELS = {
    "tsmc": "Semiconductor knowledge graph",
    "biograph": "Biomaterials knowledge graph",
    "pfas": "PFAS knowledge graph",
    "matprop": "Materials-properties knowledge graph",
}

Emit = Callable[[str, dict], None]


def _shown(path: Path) -> str:
    """A path for the UI: repo-relative when it is in the repo, else as is."""
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


class LiveCancelled(Exception):
    """The client went away mid-episode."""


class LiveBusy(Exception):
    """The one model this machine serves is generating for someone else."""


class LiveEngine:
    """One model, one graph, one episode at a time."""

    def __init__(self) -> None:
        env = os.environ.get
        # Checked when the model loads, so a bad value is reported in the
        # status rather than stopping the server.
        self.driver = env("GR_LIVE_DRIVER") or default_driver()
        self.model = env("GR_LIVE_MODEL", DEFAULT_MODEL)
        self.adapter = env("GR_LIVE_ADAPTER", DEFAULT_ADAPTER) or None
        self.chat_template = env("GR_LIVE_CHAT_TEMPLATE", DEFAULT_CHAT_TEMPLATE) or None
        # None until the graph loads: then the file the benchmark's substrate
        # declares (agent.backend.resolve_kb), unless GR_LIVE_KB names one.
        self.kb_path = env("GR_LIVE_KB") or None
        self.backend: str | None = None
        self.benchmark = env("GR_LIVE_BENCHMARK", DEFAULT_BENCHMARK)
        # The question file the engine started on. `benchmark` is the one it
        # works on now, which `use_set` changes among `sets`.
        self.start_benchmark = self.benchmark
        self._items_by: dict[str, list] = {}
        self.max_turns = int(env("GR_LIVE_MAX_TURNS", str(DEFAULT_MAX_TURNS)))
        self.max_model_len = int(env("GR_LIVE_MAX_MODEL_LEN", str(DEFAULT_MAX_MODEL_LEN)))
        self.alt_samples = int(env("GR_LIVE_ALT_SAMPLES", str(DEFAULT_ALT_SAMPLES)))
        self.alt_temperature = float(env("GR_LIVE_ALT_TEMPERATURE", str(DEFAULT_ALT_TEMPERATURE)))
        # 0: the driver's default, MLX_ALT_BATCH on mlx and all at once on vLLM.
        self.alt_batch = int(env("GR_LIVE_ALT_BATCH", "0"))
        self.state = "cold"          # cold | loading | ready | error
        self.detail = ""
        self.load_s: float | None = None
        self._run_lock = threading.Lock()
        self._sampling = False        # the run lock is held by a rewind's sampling, not an episode
        # Alternatives being sampled, or just sampled, by id (see `alternatives`).
        self._alts: dict[str, dict] = {}
        self._alts_lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._model = None
        self._graph = None
        self._items: list | None = None
        self._cfg = None

    # ------------------------------------------------------------ status

    @property
    def model_str(self) -> str:
        """The model as a run records it: the driver's prefix and the base."""
        return f"{self.driver}:{self.model}"

    def status(self) -> dict:
        graph = self._graph
        return {
            "state": self.state, "detail": self.detail, "load_s": self.load_s,
            "driver": self.driver, "model": self.model_str, "adapter": self.adapter,
            "chat_template": self.chat_template, "max_turns": self.max_turns,
            "max_budget": MAX_BUDGET, "max_model_len": self.max_model_len,
            "kb_path": self.kb_path, "benchmark": self.benchmark,
            # Set once the graph is loaded, before the model: the map is
            # keyed by this fingerprint.
            "kg_fingerprint": graph.fingerprint() if graph is not None else None,
            "backend": graph.name if graph is not None else None,
            "graph_label": (GRAPH_LABELS.get(graph.name, f"{graph.name} knowledge graph")
                            if graph is not None else None),
            "busy": self._run_lock.locked(),
            "run_dir": _shown(self.run_dir()),
            "guided_dir": _shown(self.guided_dir()),
            "alt_samples": self.alt_samples, "alt_temperature": self.alt_temperature,
        }

    def run_dir(self) -> Path:
        from graph_reasoner.benchmarks import run_dir_name
        return REPO / "data" / "runs" / run_dir_name(RUN_NAMES.get(self.driver, "live"), self.benchmark)

    def guided_dir(self) -> Path:
        """Where guided episodes and the event log go: a run of its own, the
        live run's name with `-guided`."""
        from graph_reasoner.benchmarks import run_dir_name
        return REPO / "data" / "runs" / run_dir_name(
            RUN_NAMES.get(self.driver, "live") + "-guided", self.benchmark)

    def events(self) -> EventLog:
        return EventLog(self.guided_dir() / "events.jsonl")

    def _items_of(self, path: str) -> list:
        """A question file's items, read once."""
        if path not in self._items_by:
            from graph_reasoner.benchmarks import load_benchmark
            self._items_by[path] = load_benchmark(REPO / path)
        return self._items_by[path]

    def items(self) -> list:
        if self._items is None:
            self._items = self._items_of(self.benchmark)
        return self._items

    # ------------------------------------------------------ question sets

    def sets(self) -> list[dict]:
        """The question files the engine can work on, one at a time: the one
        it was started on, and the evaluation and the training questions its
        graph declares (agent.backend), where the file is there. Each has run
        folders of its own, named after it (`run_dir`, `guided_dir`). `key` is
        the file's stem, and `current` marks the set the engine works on now."""
        from graph_reasoner.agent.backend import eval_benchmark, train_benchmark
        from graph_reasoner.agent.eval import infer_backend_kind

        def where(path: str) -> Path:
            return (REPO / path).resolve()

        kind = self.backend or infer_backend_kind(self.start_benchmark,
                                                  self._items_of(self.start_benchmark))
        named: dict[Path, tuple[str, str]] = {}
        for label, declared in (("Benchmark questions", eval_benchmark),
                                ("Training questions", train_benchmark)):
            try:
                named.setdefault(where(declared(kind)), (declared(kind), label))
            except ValueError:
                continue
        out, seen = [], set()
        for path in [self.start_benchmark, *(p for p, _ in named.values())]:
            at = where(path)
            if at in seen or not at.exists():
                continue
            seen.add(at)
            out.append({"key": Path(path).stem, "path": path,
                        "label": named[at][1] if at in named else Path(path).stem,
                        "n": len(self._items_of(path)),
                        "current": at == where(self.benchmark)})
        return out

    def use_set(self, key: str) -> list[dict]:
        """Work on another of the engine's question sets. Only the questions
        change; nothing is loaded again. Refused while the model is
        generating."""
        target = next((s for s in self.sets() if s["key"] == key), None)
        if target is None:
            raise LookupError(f"no question set {key!r} here")
        if not self._run_lock.acquire(blocking=False):
            raise LiveBusy("the model is generating; change the question set when it is done")
        try:
            self.benchmark = target["path"]
            self._items = self._items_of(target["path"])
            with self._alts_lock:
                self._alts.clear()            # a sampling belongs to the set it was made in
        finally:
            self._run_lock.release()
        return self.sets()

    def questions(self) -> list[dict]:
        """The benchmark's questions, for the ask box's completion list. A
        picked question is scored against its gold; a typed one is gated
        only."""
        return [{"id": it.id, "tier": it.tier, "question": it.question}
                for it in self.items()]

    # ----------------------------------------------------------- loading

    def load_graph(self) -> None:
        """Load the graph and the default episode config. The map needs
        nothing else, so this runs before the model loads."""
        if self._graph is not None:
            return
        from graph_reasoner.agent.backend import load_backend, resolve_kb
        from graph_reasoner.agent.eval import infer_backend_kind

        kind = infer_backend_kind(self.benchmark, self.items())
        self.kb_path = resolve_kb(kind, self.kb_path)
        self._graph = load_backend(kind, str(REPO / self.kb_path))
        self.backend = kind
        self._cfg = self._config_for(self.max_turns)

    @staticmethod
    def _config_for(max_turns: int):
        """The episode config for an announced budget: the harness default
        with that budget and the seen-edge cap it scales to (`edges_for`).
        The server's default budget and a viewer's budget both go through
        here, so the same budget gets the same cap either way."""
        from dataclasses import replace
        from graph_reasoner.agent.loop import EpisodeConfig

        base = EpisodeConfig()
        return replace(base, max_turns=int(max_turns),
                       max_edges_seen=edges_for(int(max_turns), base.max_edges_seen))

    def load(self, emit: Emit | None = None) -> None:
        """Graph, then model. Idempotent; blocks until ready or failed."""
        with self._load_lock:
            if self.state == "ready":
                return
            self.state = "loading"
            started = time.monotonic()

            def step(detail: str) -> None:
                self.detail = detail
                if emit:
                    emit("status", self.status())

            try:
                if self.driver not in RUN_NAMES:
                    raise ValueError(f"GR_LIVE_DRIVER={self.driver!r}: live serves "
                                     f"through {' or '.join(RUN_NAMES)}")
                step("loading the knowledge graph")
                self.load_graph()
                self._model = self._load_model(step)
                self.load_s = round(time.monotonic() - started, 1)
                self.state = "ready"
                step(f"ready in {self.load_s}s")
            except Exception as exc:          # surfaced to the UI, not hidden
                self.state = "error"
                self.detail = f"{type(exc).__name__}: {exc}"
                if emit:
                    emit("status", self.status())
                raise

    def _load_model(self, step: Callable[[str], None]):
        """The driver's engine over the chain, under the paper's template and
        this engine's context window."""
        import importlib.util
        if self.driver == "mlx":
            if importlib.util.find_spec("mlx_lm") is None:
                raise ModuleNotFoundError(
                    "live needs an engine: on Apple silicon install the train and mlx extras "
                    "(uv pip install -e '.[train,mlx]' -c launch/constraints-mac.txt), on a "
                    "CUDA machine build the environment with launch/setup.sh and set "
                    "GR_LIVE_DRIVER=vllm")
            step(f"loading {self.model} on Metal (the first time fetches the base model from the "
                 "Hub, about 9 GB, unless it is cached, and merges the adapter chain, about 8 GB "
                 "on disk, which takes a few minutes)")
            from graph_reasoner.eval.local_model import LocalMLXModel
            return LocalMLXModel(self.model, adapter=self.adapter,
                                 chat_template=self.chat_template,
                                 max_model_len=self.max_model_len)
        if importlib.util.find_spec("vllm") is None:
            raise ModuleNotFoundError(
                "live on a GPU needs vLLM: build the environment with launch/setup.sh")
        step(f"loading {self.model} with vLLM (the first time fetches the base model from the Hub, "
             "about 9 GB, unless it is cached, and merges the adapter chain, about 8 GB on disk, "
             "which takes a few minutes)")
        from graph_reasoner.eval.local_model import LocalVLLMModel
        return LocalVLLMModel(self.model, adapter=self.adapter,
                              chat_template=self.chat_template,
                              max_model_len=self.max_model_len)

    def close(self) -> None:
        """Stop the model's engine, when its driver runs one in its own
        process (vLLM); the server calls this as it stops."""
        close = getattr(self._model, "close", None)
        if close is not None:
            close()
        self._model = None
        self.state = "cold"

    def load_in_background(self) -> None:
        if self.state in ("cold", "error"):
            threading.Thread(target=self._load_quietly, daemon=True).start()

    def _load_quietly(self) -> None:
        try:
            self.load()
        except Exception:
            pass                               # state/detail already carry it

    # ----------------------------------------------------------- episode

    def _item_for(self, question: str, item_id: str | None):
        """A benchmark item (by id, else by exact question text), or an
        ad-hoc item with no gold. The id gets a timestamp no stored record
        carries (`_fresh_id`), so a question asked twice is two records."""
        from graph_reasoner.schema import BenchmarkItem

        q = " ".join((question or "").split())
        for it in self.items():
            if (item_id and it.id == item_id) or (not item_id and it.question == q):
                return it.model_copy(update={"id": self._fresh_id(it.id)}), True
        if item_id:
            raise ValueError(f"unknown benchmark item {item_id!r}")
        if not q:
            raise ValueError("empty question")
        if len(q) > MAX_QUESTION_CHARS:
            raise ValueError(f"question over {MAX_QUESTION_CHARS} characters")
        return BenchmarkItem(
            id=self._fresh_id("adhoc"), tier="adhoc", question=q, gold_answer="",
            gold_path={"nodes": [], "edges": []}, subgraph_edges=[],
            subgraph_text="", meta={"kb_answer_set": [], "live": True},
        ), False

    def run(self, *, question: str, item_id: str | None, emit: Emit,
            cancelled: Callable[[], bool], max_turns: int | None = None) -> dict | None:
        """One episode, start to record. Returns the results row, or None if
        the engine is busy or the client went away. Events go to
        `emit(name, payload)`.

        `max_turns` is the budget the viewer announced; None means the
        default. It is validated before anything loads and reaches the
        episode through its own EpisodeConfig, so the record's `policy`
        carries the budget it ran under."""
        if max_turns is not None and not (1 <= int(max_turns) <= MAX_BUDGET):
            raise ValueError(f"budget must be 1..{MAX_BUDGET} calls, got {max_turns}")
        # A sampling that is letting go of the model (`alternatives`) is
        # waited for; an episode is not.
        sampling = self._sampling
        if not self._run_lock.acquire(timeout=LOCK_WAIT_S if sampling else 0):
            emit("failure", {"message": (
                "the model is still loading; ask again when the status says ready"
                if self.state == "loading" else
                "the model is still sampling a rewind; ask again when it is done"
                if sampling else
                "an episode is already running on the one model this machine serves; wait for it")})
            return None
        try:
            # The question is checked before the model loads, so a bad one is
            # refused at once on a cold engine.
            item, graded = self._item_for(question, item_id)
            self.load(emit)
            cfg = self._cfg
            if max_turns is not None and int(max_turns) != cfg.max_turns:
                cfg = self._config_for(int(max_turns))
            return self._run_locked(item, graded, emit, cancelled, cfg)
        except LiveCancelled:
            return None
        finally:
            self._run_lock.release()

    def _run_locked(self, item, graded: bool, emit: Emit,
                    cancelled: Callable[[], bool], cfg) -> dict:
        from graph_reasoner.agent.loop import start_episode

        ep = start_episode(item, self._graph, cfg)
        return self._drive_and_report(ep, item, graded, cfg, emit, cancelled)

    def _drive_and_report(self, ep, item, graded: bool, cfg, emit: Emit,
                          cancelled: Callable[[], bool], *,
                          first_turn: str | None = None, guide: dict | None = None,
                          chosen: dict | None = None) -> dict:
        """Drive an episode to its end, streaming what changes, then score and
        save it. `ep` is a fresh episode, or one rebuilt at a rewind point
        (`seed_episode`): then `first_turn` is the turn the viewer chose, which
        the loop receives as its first generation, `guide` is the record's
        `guide` block and `chosen` what the page shows on that turn's card. A
        guided episode is saved to the guided run."""
        from graph_reasoner.agent.eval import local_generate_seam
        from graph_reasoner.agent.loop import drive_episode, trajectory_record

        graph, engine = self._graph, self._model
        model_str = self.model_str
        # Only the mlx driver reports tokens as it decodes; the others return
        # a turn whole, counted afterwards with the same tokenizer.
        streams = self.driver == "mlx"
        started = time.monotonic()

        def record() -> dict:
            return trajectory_record(ep, item, graph, cfg, model=model_str,
                                     adapter=self.adapter)

        # A rewound episode starts with turns already taken: the page draws
        # them from the same per-call attribution replay uses.
        prefix = None
        if ep.n_turns:
            rec0 = record()
            turn_edges, _, focus = attribute_turn_edges(rec0)
            prefix = {"calls": rec0["calls"], "turn_edges": turn_edges, "call_focus": focus,
                      "n_edges_seen": len(ep.seen), "n_turns": ep.n_turns}
        emit("start", {
            "id": ep.item_id, "tier": ep.tier, "question": ep.question,
            "graded": graded, "anchor": item.meta.get("anchor"),
            "gold_answer": item.gold_answer if graded else None,
            "gold_path_edges": [e.model_dump() for e in item.gold_path.edges],
            "kb_answer_set": sorted(ep.answer_names),
            "backend": graph.name, "kg_fingerprint": graph.fingerprint(),
            "model": model_str, "adapter": self.adapter,
            "chat_template": self.chat_template, "max_turns": cfg.max_turns,
            "messages": list(ep.messages),
            "prefix": prefix, "guide": guide,
        })

        # The observer's cursor into the episode. `flush` reports every turn
        # advance() has added since the last generate call. It starts at the
        # episode's own counts, so a rewound episode reports only new turns.
        seen = {"msgs": len(ep.messages), "calls": ep.n_calls,
                "edges": len(ep.seen), "turns": ep.n_turns}
        chosen_turn = ep.n_turns + 1 if first_turn is not None else None
        pending = [first_turn] if first_turn is not None else []
        gen_ms: dict[int, int] = {}
        gen_tok: dict[int, int] = {}
        ntok = {"n": 0}

        def flush() -> None:
            while seen["turns"] < ep.n_turns:
                msgs = ep.messages[seen["msgs"]:]
                # The turn is the first assistant message not yet reported;
                # the user message after it is its observation or nudge.
                a = next((i for i, m in enumerate(msgs) if m["role"] == "assistant"), None)
                if a is None:
                    return
                text = msgs[a]["content"]
                obs = next((m["content"] for m in msgs[a + 1:] if m["role"] == "user"), None)
                seen["msgs"] = len(ep.messages)
                seen["turns"] += 1
                turn = seen["turns"]
                if ep.n_calls > seen["calls"]:
                    seen["calls"] = ep.n_calls
                    k = ep.n_calls
                    c = ep.calls[-1]
                    # ep.seen is an insertion-ordered dict that only grows,
                    # so the entries past the cursor are this call's new edges.
                    new_edges = [{"source": e.source, "relation": e.relation,
                                  "target": e.target}
                                 for e in list(ep.seen.values())[seen["edges"]:]]
                    seen["edges"] = len(ep.seen)
                    parsed, _, focus = attribute_turn_edges(record())
                    agrees = ({edge_key(e) for e in parsed[k - 1]}
                              == {edge_key(e) for e in new_edges})
                    emit("turn", {
                        "kind": "call", "turn": turn, "k": k,
                        "assistant": text, "observation": obs,
                        "call": {"turn": c.turn, "tool": c.tool, "args": c.args,
                                 "ok": c.ok, "error": c.error, "n_edges": c.n_edges,
                                 "n_new_edges": c.n_new_edges,
                                 "cum_edges_seen": c.cum_edges_seen,
                                 "repeat_of": c.repeat_of},
                        "new_edges": new_edges, "focus": focus[k - 1],
                        "attribution_agrees": agrees,
                        "n_edges_seen": len(ep.seen), "status": ep.status,
                        "forced_next": ep.forced_pending,
                        "gen_ms": gen_ms.get(turn), "n_tokens": gen_tok.get(turn),
                        "elapsed_ms": int((time.monotonic() - started) * 1000),
                        # Set on the one turn a person chose.
                        "chosen": chosen if turn == chosen_turn else None,
                    })
                elif ep.final_text and text == ep.final_text:
                    pass                       # the final event carries it
                else:
                    emit("turn", {
                        "kind": "empty" if not text else "malformed",
                        "turn": turn, "k": ep.n_calls, "assistant": text,
                        "observation": obs, "gen_ms": gen_ms.get(turn),
                        "n_tokens": gen_tok.get(turn),
                        "elapsed_ms": int((time.monotonic() - started) * 1000),
                    })

        seam = local_generate_seam(engine, cfg)
        tick = {"at": 0.0, "n": 0}

        def on_token(_i: int, tokens: list[int]) -> None:
            if cancelled():
                raise LiveCancelled()
            ntok["n"] = len(tokens)          # every token, so the count is exact
            now = time.monotonic()
            if len(tokens) - tick["n"] >= 6 or now - tick["at"] > 0.15:
                tick["at"], tick["n"] = now, len(tokens)
                emit("delta", {"turn": ep.n_turns + 1,
                               "text": engine.tokenizer.decode(tokens),
                               "n_tokens": len(tokens)})

        def generate(conversations, max_new_tokens):
            flush()
            if cancelled():
                raise LiveCancelled()
            turn = ep.n_turns + 1
            if pending:
                # The viewer's turn stands in for this generation: the loop
                # applies it as it applies any turn, and the model is not asked.
                return [pending.pop()]
            emit("generating", {"turn": turn, "k": ep.n_calls + 1,
                                "forced": ep.forced, "max_new_tokens": max_new_tokens})
            tick["at"], tick["n"] = time.monotonic(), 0
            ntok["n"] = 0
            t0 = time.monotonic()
            out = seam(conversations, max_new_tokens)
            gen_ms[turn] = int((time.monotonic() - t0) * 1000)
            gen_tok[turn] = (ntok["n"] if streams else
                             len(engine.tokenizer.encode(out[0], add_special_tokens=False)))
            return out

        if streams:
            engine.on_token = on_token
        try:
            drive_episode(ep, graph, generate, cfg)
        finally:
            if streams:
                engine.on_token = None
        flush()

        rec = record()
        _, checks, _ = attribute_turn_edges(rec)
        seen_keys = {edge_key(e) for e in rec["seen_edges"]}
        cited = [{**e, "in_seen": edge_key(e) in seen_keys} for e in rec["cited_edges"]]
        row = self._score(ep, item, graded)
        # The budget this episode announced, on the row as well as in the
        # record's policy block: two rows of one run can differ here.
        row["max_turns"] = cfg.max_turns
        if guide is not None:
            rec["guide"] = guide
            row["guided"] = True
        out_dir = self._save(rec, row, graded, guided=guide is not None)
        emit("final", {
            "id": ep.item_id, "status": ep.status, "answer": rec["answer"],
            "final_text": rec["final_text"], "cited_edges": cited,
            "result": row, "checks": checks, "graded": graded,
            "n_calls": ep.n_calls, "n_turns": ep.n_turns,
            "n_edges_seen": len(ep.seen), "wall_ms": ep.wall_ms,
            "gen_ms_total": sum(gen_ms.values()),
            "gen_tokens_total": sum(gen_tok.values()),
            "saved": _shown(out_dir), "guide": guide,
            # Set when the turn a person chose was the final answer itself.
            "chosen": chosen if chosen_turn == ep.n_turns else None,
        })
        return row

    # ------------------------------------------------------------- rewind

    def _own_dir(self, run: str) -> Path:
        """The folder of a run the app wrote: one of this engine's two, or one
        beside them that the app wrote on another machine or under another
        question set (`guide.app_wrote`). LookupError for any other, a stored
        evaluation run included."""
        mine = {d.name: d for d in (self.run_dir(), self.guided_dir())}
        if run in mine:
            return mine[run]
        d = self.run_dir().parent / run
        if run and Path(run).name == run and d.is_dir() and guide_rules.app_wrote(d):
            return d
        raise LookupError(f"{run!r} is not a run this app wrote")

    def _log_beside(self, run: str) -> EventLog:
        """The event log a run's marks are in, which is the one beside it: a
        guided run's own, and for a run of the model's episodes its guided
        twin's (`<tag>-guided--<set>`)."""
        from graph_reasoner.benchmarks import RUN_SEP, split_run_name

        if run in (self.run_dir().name, self.guided_dir().name):
            return self.events()
        d = self._own_dir(run)
        tag, stem = split_run_name(run)
        if stem is None or tag.endswith("-guided") or (d / "events.jsonl").exists():
            return EventLog(d / "events.jsonl")
        return EventLog(d.parent / f"{tag}-guided{RUN_SEP}{stem}" / "events.jsonl")

    def _records(self, run: str) -> list[dict]:
        """The stored records of a run the app wrote, on this machine or
        another; any other run is refused, a stored evaluation run included."""
        return guide_rules.read_jsonl(self._own_dir(run) / "trajectories.jsonl")

    def _parent(self, run: str, item_id: str) -> dict:
        rec = next((r for r in reversed(self._records(run)) if r.get("id") == item_id), None)
        if rec is None:
            raise LookupError(f"no episode {item_id!r} in {run!r}")
        return rec

    @staticmethod
    def _weights(model) -> str:
        """A record's model without the engine that served it: `mlx:` and
        `vllm:` are two ways to run the same weights."""
        tag, sep, name = str(model or "").partition(":")
        return name if sep and tag in RUN_NAMES else str(model or "")

    def served_mismatch(self, rec: dict) -> list[str]:
        """What a stored record was run with that this engine does not serve,
        by name: the model (whichever engine ran it), the adapter chain, the
        policy block (prompt, tools, budgets) and the graph. A rewind needs
        all four to be the record's own. The graph is compared once it is
        loaded."""
        diff = []
        if self._weights(rec.get("model")) != self.model:
            diff.append("model")
        if rec.get("adapter") != self.adapter:
            diff.append("adapter chain")
        budget = (rec.get("policy") or {}).get("max_turns")
        if not budget or rec.get("policy") != self._config_for(int(budget)).policy_dict():
            diff.append("policy")
        if self._graph is not None and rec.get("kg_fingerprint") != self._graph.fingerprint():
            diff.append("graph")
        return diff

    def _check_served(self, rec: dict) -> None:
        diff = self.served_mismatch(rec)
        if diff:
            raise GuideError("this episode cannot be rewound here: its "
                             f"{' and '.join(diff)} differ from what this app serves")

    def _seed(self, rec: dict, cut: int | None):
        """The episode of a stored record, live again and cut before assistant
        turn `cut` (None: before its final turn), with a new id for what runs
        on from there. Returns `(ep, item, graded, cfg)`."""
        from graph_reasoner.agent.loop import seed_episode

        stamped = _STAMP_RE.match(str(rec.get("id") or ""))
        known = {it.id for it in self.items()}
        item_id = stamped.group(1) if stamped and stamped.group(1) in known else None
        item, graded = self._item_for(rec.get("question") or "", item_id)
        item = item.model_copy(update={"id": self._fresh_id(_STAMP_RE.match(item.id).group(1))})
        cfg = self._config_for(int(rec["policy"]["max_turns"]))
        ep = seed_episode(rec, item, cfg, cut=cut, episode_id=item.id)
        return ep, item, graded, cfg

    def _fresh_id(self, base: str) -> str:
        """`<base>--<stamp>` for a new episode, at the first second from now
        that no stored live or guided record already carries."""
        taken = {r.get("id") for d in (self.run_dir(), self.guided_dir())
                 for r in guide_rules.read_jsonl(d / "trajectories.jsonl")}
        at = time.time()
        while True:
            candidate = f"{base}--{time.strftime('%Y%m%d-%H%M%S', time.localtime(at))}"
            if candidate not in taken:
                return candidate
            at += 1

    @staticmethod
    def _cut_for(rec: dict, step) -> int | None:
        """The assistant turn a step names: a call number, or "final" for the
        final answer (None, `seed_episode`'s own default)."""
        if step in ("final", None):
            return None
        calls = rec.get("calls") or []
        try:
            k = int(step)
        except (TypeError, ValueError):
            raise GuideError(f"unknown step {step!r}") from None
        if not 1 <= k <= len(calls):
            raise GuideError(f"this episode has no call {k}")
        return int(calls[k - 1]["turn"])

    def _sample_turns(self, ep, cfg, n: int, temperature: float, *, greedy: str | None = None,
                      on_batch: Callable[[str, list[str]], None] | None = None,
                      cancelled: Callable[[], bool] | None = None
                      ) -> tuple[str | None, list[str], bool]:
        """The turn an episode owes, generated again: one greedy turn (unless
        `greedy` hands over the turn the model already wrote there) and `n`
        sampled ones, through the seam a run generates with, so the render,
        the stop and the token budget are a run's own.

        The samples are drawn a batch at a time and `on_batch(greedy,
        samples_so_far)` is called after the greedy turn and after every
        batch. `cancelled()` stops the sampling: between batches, and on the
        mlx driver between tokens, where the batch under way is dropped.
        Returns `(greedy, samples, complete)`; `greedy` is None when it was
        cancelled before there was a greedy turn."""
        from dataclasses import replace
        from graph_reasoner.agent.eval import local_generate_seam
        from graph_reasoner.agent.loop import max_tokens_for

        budget = max_tokens_for(ep, cfg)
        watch = cancelled is not None and self.driver == "mlx"

        def stop_between_tokens(_i: int, _tokens: list[int]) -> None:
            if cancelled():
                raise LiveCancelled()

        out: list[str] = []
        if watch:
            self._model.on_token = stop_between_tokens
        try:
            if greedy is None:
                greedy = local_generate_seam(self._model, cfg)([ep.messages], budget)[0] or ""
            if on_batch:
                on_batch(greedy, out)
            sample = local_generate_seam(self._model, replace(cfg, temperature=temperature))
            batch = self.alt_batch or (MLX_ALT_BATCH if self.driver == "mlx" else n)
            while len(out) < n and not (cancelled is not None and cancelled()):
                out += [s or "" for s in sample([ep.messages] * min(batch, n - len(out)), budget)]
                if on_batch:
                    on_batch(greedy, out)
        except LiveCancelled:
            pass
        finally:
            if watch:
                self._model.on_token = None
        return greedy, out, len(out) >= n

    @staticmethod
    def _stored_greedy(rec: dict, cut_turn: int) -> str | None:
        """The turn a stored episode has at `cut_turn`, where the model wrote
        it greedy: then it is the greedy turn of that state already and need
        not be generated again. None where a person chose that turn, or the
        episode was sampled."""
        if (rec.get("policy") or {}).get("temperature") is not None:
            return None
        human = (rec.get("guide") or {}).get("human_turns") or []
        if any(int(h["turn"]) == cut_turn for h in human):
            return None
        turns = [m.get("content", "") for m in rec.get("messages", []) if m.get("role") == "assistant"]
        return turns[cut_turn - 1] if 0 < cut_turn <= len(turns) else None

    def alternatives(self, *, run: str, item_id: str, step, emit: Emit | None = None,
                     cancelled: Callable[[], bool] | None = None) -> dict | None:
        """The moves the model makes at one step of a stored episode: the
        greedy turn and up to `alt_samples` sampled ones, grouped by move,
        logged whole, and returned with the names the model has been shown
        there.

        With `emit`, the moves are reported as they come, as `moves` events:
        first the greedy move alone, then the grouping after every batch of
        samples, the last one marked `done`. `cancelled()` stops the sampling
        early (the viewer picked, or left); what was sampled until then is
        logged all the same. Returns the last report, or None when it was
        cancelled before any. Raises LiveBusy when the model is generating an
        episode, or is still sampling another step after `LOCK_WAIT_S`,
        LookupError for an unknown episode, GuideError for one that cannot be
        rewound here."""
        from graph_reasoner.agent.gate import edge_dicts
        from graph_reasoner.agent.tools import available_tools

        # A sampling left behind at another step is waited for; an episode
        # is not.
        wait = LOCK_WAIT_S if self._sampling else 0
        if not self._run_lock.acquire(timeout=wait):
            raise LiveBusy("the model is busy with another question; try again when it is done")
        self._sampling = True
        try:
            rec = self._parent(run, item_id)
            self.load(emit)
            self._check_served(rec)
            cut = self._cut_for(rec, step)
            # One spelling in the log, however the step arrived (a query
            # string hands a call number over as text).
            step = "final" if cut is None else int(step)
            ep, item, _, cfg = self._seed(rec, cut)
            cut_turn = ep.n_turns + 1
            stored = self._stored_greedy(rec, cut_turn)
            alt_id = guide_rules.new_id("alt")
            seen_edges = edge_dicts(ep.seen.values())
            fixed = {
                "alt_id": alt_id, "run": run, "id": item_id, "step": step,
                "cut_turn": cut_turn, "forced": ep.forced, "n_target": self.alt_samples,
                "temperature": self.alt_temperature,
                "greedy_source": "stored" if stored is not None else "generated",
                # What a move of the viewer's own may use: the tools still
                # open (none once the final answer is forced), the nodes
                # shown so far, and the calls already made.
                "tools": [] if ep.forced else list(available_tools(cfg.tool_cfg)),
                "shown": list(guide_rules.shown_names(ep.messages).values()),
                "called": [{"tool": c.tool, "args": c.args} for c in ep.calls],
            }

            def report(greedy: str, samples: list[str], done: bool) -> dict:
                moves = guide_rules.group_moves(greedy, samples, messages=ep.messages,
                                                seen_edges=seen_edges,
                                                anchor=item.meta.get("anchor"))
                return {**fixed, "n": len(samples), "moves": moves, "done": done}

            def on_batch(greedy: str, samples: list[str]) -> None:
                # Kept in memory too, so a pick made while the sampling runs
                # is resolved against the samples the viewer had seen.
                with self._alts_lock:
                    self._alts[alt_id] = {"run": run, "id": item_id, "cut": cut,
                                          "cut_turn": cut_turn, "forced": ep.forced,
                                          "greedy": greedy, "samples": list(samples)}
                    for old in list(self._alts)[:-ALTS_KEPT]:
                        del self._alts[old]
                if emit:
                    emit("moves", report(greedy, samples, False))

            t0 = time.monotonic()
            greedy, samples, complete = self._sample_turns(
                ep, cfg, self.alt_samples, self.alt_temperature, greedy=stored,
                on_batch=on_batch, cancelled=cancelled)
            if greedy is None:
                return None
            gen_ms = int((time.monotonic() - t0) * 1000)
            last = {**report(greedy, samples, True), "complete": complete, "gen_ms": gen_ms}
            self.events().append(
                "alternatives", alt_id=alt_id, run=run, id=item_id, step=step, cut=cut,
                cut_turn=cut_turn, forced=ep.forced, n=len(samples), n_target=self.alt_samples,
                complete=complete, greedy_source=fixed["greedy_source"],
                temperature=self.alt_temperature, model=self.model_str, adapter=self.adapter,
                gen_ms=gen_ms, greedy=greedy, samples=samples,
                moves=[{k: v for k, v in m.items() if k not in ("text", "reasoning")}
                       for m in last["moves"]])
            if emit:
                emit("moves", last)
            return last
        finally:
            self._sampling = False
            self._run_lock.release()

    def record_choice(self, *, alt_id: str, pick: dict, n_seen: int | None = None,
                      whole_graph_shown: bool = False) -> dict:
        """Turn the viewer's pick into the turn that will be applied, and log
        it. `pick` names a sampled move, by `key` or by `move` (its place in
        the list), with `reasoning` when the viewer edited it, or carries a
        move of the viewer's own, `{"own": {"tool", "args"}, "reasoning":
        text}`. `n_seen` is how many samples the list the viewer picked from
        was grouped from: a pick made while the sampling still ran is
        resolved against those, whatever landed after. Raises GuideError for
        a pick the rules refuse."""
        from graph_reasoner.agent.gate import edge_dicts
        from graph_reasoner.agent.loop import parse_tool_call, truncate_turn
        from graph_reasoner.agent.tools import available_tools
        from graph_reasoner.eval.parse import extract_final_answer

        log = self.events()
        with self._alts_lock:
            alt = dict(self._alts.get(alt_id) or {})
        alt = alt or log.find("alternatives", "alt_id", alt_id)
        if not alt:
            raise LookupError(f"no alternatives {alt_id!r}")
        rec = self._parent(alt["run"], alt["id"])
        ep, item, _, cfg = self._seed(rec, alt["cut"])
        samples = list(alt["samples"])
        if n_seen is not None:
            samples = samples[: max(0, int(n_seen))]
        n = len(samples)
        moves = guide_rules.group_moves(alt["greedy"], samples, messages=ep.messages,
                                        seen_edges=edge_dicts(ep.seen.values()),
                                        anchor=item.meta.get("anchor"))
        original = None
        if not isinstance(pick, dict):
            raise GuideError("the pick must be an object")
        if pick.get("reasoning") is not None and not isinstance(pick["reasoning"], str):
            raise GuideError("the reasoning must be text")
        if "own" in pick:
            if alt["forced"]:
                raise GuideError("no tool calls are left at this step: pick one of the answers")
            own = pick["own"] or {}
            if not isinstance(own, dict):
                raise GuideError("a move of your own is an object with a tool and its arguments")
            tool, args = guide_rules.check_own_move(
                str(own.get("tool") or ""), own.get("args") or {}, messages=ep.messages,
                calls=[{"tool": c.tool, "args": c.args} for c in ep.calls],
                tools=available_tools(cfg.tool_cfg))
            text = guide_rules.compose_turn(guide_rules.check_reasoning(pick.get("reasoning")),
                                            tool, args)
            # The turn is read back as the loop will read it: the same call.
            if parse_tool_call(truncate_turn(text)) != (tool, args):
                raise GuideError("the loop would not read this turn as the call it makes: "
                                 "take the markup out of what was typed")
            move = guide_rules.move_of(text)
            # A move the model also sampled keeps that count; one it never
            # sampled has none.
            count = next((m["count"] for m in moves if m["key"] == move["key"]), 0)
            source, reasoning = "own", "user"
        else:
            if "key" in pick:
                picked = next((m for m in moves if m["key"] == pick["key"]), None)
            else:
                try:
                    picked = moves[int(pick["move"])]
                except (KeyError, IndexError, TypeError, ValueError):
                    picked = None
            if picked is None:
                raise GuideError("unknown move")
            if picked["kind"] == "none":
                raise GuideError("that turn makes no move")
            # The turn that stands for the move: the one the viewer was shown
            # where the pick says which, else the list's own.
            rep = picked["rep"]
            shown = pick.get("rep")
            if isinstance(shown, int) and ((shown == -1 and picked["greedy"])
                                           or shown in picked["samples"]):
                rep = shown
            text = truncate_turn(alt["greedy"] if rep == -1 else samples[rep])
            source, reasoning, count = "sampled", "model", picked["count"]
            edit = pick.get("reasoning")
            if edit is not None and edit.strip() != guide_rules.reasoning_of(text):
                original = text
                text = guide_rules.replace_reasoning(text, guide_rules.check_reasoning(
                    edit, answer=picked["kind"] == "answer"))
                reasoning = "edited"
                # The edited turn is read back as the loop will read it: the
                # same move, and for an answer the same words.
                was, now = truncate_turn(original), truncate_turn(text)
                if (guide_rules.body_of(text) != guide_rules.body_of(original)
                        or guide_rules.move_of(now)["key"] != guide_rules.move_of(was)["key"]
                        or extract_final_answer(now) != extract_final_answer(was)):
                    raise GuideError("the edited reasoning changed what the turn does")
            move = dict(picked)
            if move["kind"] == "answer":
                move["answer"] = extract_final_answer(text)     # as this turn words it
        choice = log.append(
            "choice", choice_id=guide_rules.new_id("choice"), alt_id=alt_id,
            run=alt["run"], id=alt["id"], cut=alt["cut"], cut_turn=alt["cut_turn"],
            source=source,
            move={k: move.get(k) for k in ("kind", "tool", "args", "answer", "node", "key")
                  if k in move},
            count=count, n=n, reasoning=reasoning, turn_text=text, original_text=original,
            whole_graph_shown=bool(whole_graph_shown))
        return choice

    def rewind(self, *, choice_id: str, emit: Emit,
               cancelled: Callable[[], bool]) -> dict | None:
        """Run a stored episode on from a logged choice: rebuild it at the
        cut, hand the loop the chosen turn, stream and save the rest as a
        guided episode. Returns its results row, or None if the engine is
        busy or the client went away. A pick stops the sampling it was made
        from, so the lock is waited for briefly, until that has let go."""
        log = self.events()
        choice = log.find("choice", "choice_id", choice_id)
        if choice is None:
            raise LookupError(f"no choice {choice_id!r}")
        if "cut" in choice:
            cut = choice["cut"]
        else:                     # a choice logged without its step: read the set it was picked from
            alt = log.find("alternatives", "alt_id", choice.get("alt_id"))
            if alt is None:
                raise LookupError(f"choice {choice_id!r} names no step")
            cut = alt["cut"]
        if not self._run_lock.acquire(timeout=LOCK_WAIT_S):
            emit("failure", {"message": "the model is busy with another question; wait for it"})
            return None
        try:
            rec = self._parent(choice["run"], choice["id"])
            self.load(emit)
            self._check_served(rec)
            ep, item, graded, cfg = self._seed(rec, cut)
            block = guide_rules.guide_block(rec, choice["run"], choice["cut_turn"], choice)
            chosen = {k: choice.get(k) for k in ("source", "reasoning", "count", "n", "choice_id")}
            row = self._drive_and_report(ep, item, graded, cfg, emit, cancelled,
                                         first_turn=choice["turn_text"], guide=block,
                                         chosen=chosen)
            log.append("branch", choice_id=choice_id, run=self.guided_dir().name,
                       id=ep.item_id, parent=block["parent"], status=ep.status,
                       gate_pass=row.get("gate_pass"), gated_acc=row.get("gated_acc"))
            return row
        except LiveCancelled:
            return None
        finally:
            self._run_lock.release()

    def feedback(self, *, run: str, item_id: str, liked: bool | None, note: str = "") -> dict:
        """Log the viewer's verdict on a stored episode's final answer: liked,
        disliked, or None to withdraw it. It is taken on any episode the app
        wrote, whichever machine ran it, and logged beside that episode."""
        rec = next((r for r in reversed(guide_rules.read_jsonl(
            self._own_dir(run) / "trajectories.jsonl")) if r.get("id") == item_id), None)
        if rec is None:
            raise LookupError(f"no episode {item_id!r} in {run!r}")
        return self._log_beside(run).append(
            "feedback", run=run, id=item_id, liked=liked, note=(note or "").strip()[:2000],
            answer=rec.get("answer"), guided="guide" in rec)

    def guide_info(self, run: str, rec: dict) -> dict:
        """What the page needs beside a stored record: the viewer's standing
        verdict, the guided episodes rewound from it, and whether it can be
        rewound here. The first two are the same for any run the app wrote,
        on whichever machine; the third asks whether this engine serves what
        ran the episode. Empty for a run the app did not write."""
        try:
            log = self._log_beside(run)
        except LookupError:
            return {"rewindable": False}
        here = {"run": run, "id": rec.get("id")}
        # Guided episodes are in the guided run of the machine that ran them:
        # the one beside the record, and this engine's.
        folders = {d.name: d for d in (log.path.parent, self.guided_dir())}
        children = [{"run": name, "id": r["id"],
                     "cut_turn": (r.get("guide") or {}).get("cut_turn"),
                     "answer": r.get("answer")}
                    for name, d in folders.items()
                    for r in guide_rules.read_jsonl(d / "trajectories.jsonl")
                    if (r.get("guide") or {}).get("parent") == here]
        diff = self.served_mismatch(rec)
        return {"feedback": log.feedback_for(run, rec.get("id")), "children": children,
                "rewindable": not diff, "rewind_blocked": diff}

    # ----------------------------------------------------------- scoring

    @staticmethod
    def _score(ep, item, graded: bool) -> dict:
        """The eval's metrics row for a benchmark question. An ad-hoc one
        gets the gate verdict alone: with no gold, its correctness fields are
        null, not False."""
        from graph_reasoner.agent.gate import edge_dicts, gate_assertion, gated_fields
        from graph_reasoner.eval.parse import extract_final_answer, extract_graph_json

        if graded:
            from graph_reasoner.agent.metrics import agentic_metrics
            row = {"id": ep.item_id, "tier": ep.tier}
            row.update(agentic_metrics(ep, item))
            return row
        cited = extract_graph_json(ep.final_text)
        answer = extract_final_answer(ep.final_text)
        verdict = gate_assertion(answer, edge_dicts(cited.edges if cited else None),
                                 edge_dicts(ep.seen.values()))
        fields = gated_fields(verdict)
        return {
            "id": ep.item_id, "tier": ep.tier, "status": ep.status,
            "answer": answer, "format_ok": cited is not None,
            "em_claim": None, "gated_acc": None,
            "n_turns": ep.n_turns, "n_calls": ep.n_calls,
            "n_tool_errors": ep.n_tool_errors, "n_malformed": ep.n_malformed,
            "n_repeats": ep.n_repeats, "n_edges_seen": len(ep.seen),
            **fields,
        }

    def _save(self, rec: dict, row: dict, graded: bool, guided: bool = False) -> Path:
        """Append to the live run dir and rewrite its summary, so the episode
        is listed in the Feedback tab. The aggregate covers benchmark
        questions at the default budget. A guided episode goes to the guided
        run instead, whose summary carries no aggregate."""
        from graph_reasoner.agent.eval import timing_block, write_jsonl
        from graph_reasoner.agent.metrics import aggregate_agentic

        out = self.guided_dir() if guided else self.run_dir()
        out.mkdir(parents=True, exist_ok=True)
        write_jsonl(out / "trajectories.jsonl", [rec], mode="a")
        write_jsonl(out / "results.jsonl", [row], mode="a")
        rows = []
        with (out / "results.jsonl").open(encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if guided:
            graph = self._graph
            summary = {
                "model": self.model_str, "benchmark": self.benchmark, "agentic": True,
                "live": True, "guided": True, "adapter": self.adapter,
                "backend": graph.name, "kg_fingerprint": graph.fingerprint(),
                "kb_path": self.kb_path, "chat_template": self.chat_template,
                "policy": self._cfg.policy_dict(),
                "n_episodes": len(rows),
                "n_gate_pass": sum(1 for r in rows if r.get("gate_pass")),
                "not_a_benchmark": ("guided episodes: each was rewound from a live episode "
                                    "and has at least one turn a person chose (the record's "
                                    "`guide` block names them), so no row here is a read of "
                                    "the policy and nothing is aggregated; events.jsonl logs "
                                    "the alternatives shown, the choices and the feedback"),
                "aggregate": {},
            }
            (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
            return out
        gold_rows = [r for r in rows if r.get("gated_acc") is not None]
        # Only graded rows at the default budget are comparable to a scored
        # run; every budget also gets its own bucket.
        default_budget = self._cfg.max_turns
        default_rows = [r for r in gold_rows if r.get("max_turns") == default_budget]
        budgets = sorted({r.get("max_turns") for r in gold_rows if r.get("max_turns") is not None})
        graph = self._graph
        summary = {
            "model": self.model_str, "benchmark": self.benchmark, "agentic": True,
            "live": True, "adapter": self.adapter,
            "backend": graph.name, "kg_fingerprint": graph.fingerprint(),
            "kb_path": self.kb_path,
            "chat_template": self.chat_template,
            "timing": {**timing_block("batched", sequential=True,
                                      concurrency=1, batch_size=None,
                                      n_episodes=len(rows)),
                       "note": "one live episode at a time from app/live.py; "
                               "wall_ms is that episode's own clock"},
            # The default policy. An episode's own budget is in its record's
            # `policy.max_turns` and its row's `max_turns`.
            "policy": self._cfg.policy_dict(),
            "max_turns_seen": sorted({r.get("max_turns") for r in rows
                                      if r.get("max_turns") is not None}),
            "n_episodes": len(rows), "n_graded": len(gold_rows),
            "not_a_benchmark": ("hand-picked questions, one greedy read each, at whatever "
                                "budget the viewer announced; the README and the "
                                "paper own the numbers"),
            "aggregate_over": f"benchmark questions at the default budget ({default_budget} calls) only",
            "aggregate": aggregate_agentic(default_rows) if default_rows else {},
            "aggregate_by_budget": {
                str(b): aggregate_agentic([r for r in gold_rows if r.get("max_turns") == b])
                for b in budgets},
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
        return out


ENGINE = LiveEngine()
