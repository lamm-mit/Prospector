# Prospector app

The app is one page with two modes, live and replay, which the top-level
README introduces under "Serving Prospector". Live mode is the default, and
`#replay` in the URL opens replay mode, whose tab reads Feedback: it is
where a stored episode is replayed, marked and rewound. A finished live episode can be
rewound and run on from a move the viewer picks ("Rewinding an episode").

The two modes are two views, and the tabs only switch which one is in front.
Each comes back as it was left: its episode at the step on view, the place
its transcript was scrolled to, an observation left open, its camera, a
rewind panel with what was typed into it. An episode running in live mode
keeps running while replay is in front, and so does a rewind's sampling; the
Live tab then carries a dot that beats until the work ends, and holds, after
an episode, until it is looked at. Reloading or closing the page ends a
running episode as Stop does. Only Reset takes live mode back to its
starting screen.

    python -m uvicorn app.server:app --port 8321
    open http://localhost:8321          # or http://localhost:8321/#live

Live mode needs a model engine: mlx-lm in the `.venv-mac` environment on a
Mac, or vLLM in the `.venv` that `launch/setup.sh` builds on a machine with
an NVIDIA GPU. Setup in the top-level README builds both. In a `.venv` with
only `.[dev,app]`, the server starts and replay mode works, and live mode
reports in its status pill which engine is missing.

Stop the server with Ctrl+C. On a GPU machine it then stops live mode's
vLLM engine, which runs in a process of its own and would otherwise keep the
card's memory.

The server listens on localhost only. To use it on a remote GPU machine,
forward the port from your own computer and open the address there:

    ssh -L 8321:localhost:8321 <machine>
    open http://localhost:8321

The server also answers only requests addressed to this machine by name
(`localhost`, `127.0.0.1` or `::1`, which the port forward keeps), so that a
page of another site cannot reach it under a name made to point here.
`GR_APP_HOSTS` names other host names to answer to, separated by commas,
for a server reached under a name of its own.

## Replay mode, the Feedback tab

Replay mode has a list in a panel at its left, and the record picked from
it beside it. The app's own episodes are listed as sessions, the newest
question first: one row for a question asked in live mode, with what the
model's own episode came to, how many episodes were rewound from it and how
many of those ended right, and the viewer's mark, 👍 when an answer of the
session was marked good. The line over the rows counts the questions asked,
those not run, and the sessions not marked yet. A session's episodes are stored in two run folders,
the model's own and the guided ones ("Rewinding an episode"); the list shows
one row for both. A click on a row opens the session on the model's answer
with the whole episode on screen, and the row of the record on screen is
outlined, so every entry can be checked in turn. An episode of the app's own
opens that way however it is reached: by its row, by its address, or by a
reload of the page. Under the sessions come the
questions of the set the app works on that were never asked,
marked "not run", in the set's order. The list is shown fifty rows a page,
and a line under the rows says which of how many these are ("51–100 of
3,971"), with a button to the page before and one to the next; a record
that comes on screen turns the list to its page. A click on a question not
run shows the question and a button, "Run this question", with the budget
beside it: the calls announced to the policy, as live mode's box sets them,
the trained budget unless another is typed, and kept for the next question
run there. Nothing runs by a click on a row. The button runs the episode
there, in the tab: it streams
into the pane beside the list as an episode asked in live mode streams
there, with a Stop button over it, and when it ends it is the tab's record,
to be marked or rewound, and its row a session at the head of the list. An
episode stopped half way is not stored, and leaves its question picked: the
button, "Run this question again", stands under what is left of the episode. A
click on a session's row while an episode runs shows that session, and the
episode runs on in live mode, whose tab shows a dot.
A search box over the rows narrows the list to the rows that have every
word typed, in the question's text or its id, whatever the case; the list
follows a moment after the typing stops, the line over the rows says how
many were found, and Escape in the box empties it. Beside that line, a
button counts the sessions not marked yet, and a press shows only those: a
session marked while it is pressed keeps its row, so the list holds still
while it is worked through and the button counts what is left, and a second
press shows every question again. Neither changes the record on screen, and
a change of list empties both.
`☰ Questions`, over the
transcript, hides the panel and brings it back, and says where the record is
in the list; Shift+↑ and Shift+↓ open the row before and the next, and
Shift+↓ opens the first row shown where the list was narrowed past the
record. In a
window under 1,100 pixels wide the panel lies over the transcript, under the
bar that holds `☰ Questions`; a pick, the button or Escape puts it away.

The app works on one question set at a time: the file it was started on
(`GR_LIVE_BENCHMARK`), or another its graph declares, the benchmark's
questions and the training questions, where the file is there. A menu over
the rows offers them with their sizes. A pick changes the set for the whole
app without loading anything again: the list shows that set's sessions and
its questions not run, live mode starts over with that set's sample
questions, and an episode is stored under the set it was asked from, since
each set has run folders of its own (`live-mac--<set>` and
`live-mac-guided--<set>`, or `live-gpu…`). A pick is refused, and says so,
while the model is generating. A link to a record of another set changes the
set too. `GET /api/live/sets` lists the sets and `POST /api/live/sets` with
a `key` picks one.

The set is the server's, so a window can be left on another than the engine
works on: the app was started again, or a second window picked another set.
Before a window asks for an episode, a rewind's samples or a mark to be
stored, it puts the engine back on its own set, so each window goes on
working on the list it shows. Where the model is busy with the other set's
question, the window says so and what was asked is not done.

A large set is thousands of questions, and the page reads a part of it.
`GET /api/live/notrun?offset=&limit=&q=` returns the questions of the set
worked on that no episode of the app's has asked, a part at a time, with
their count, narrowed to those that have every word of `q` where one is
given; the list reads the part its page shows, and a change of set answers with
the first 200. `GET /api/live/questions` takes `limit`, for the first of them, and
`sample`, for that many drawn at random: live mode completes the ask box
over the first 500 and shows four drawn from the whole set. A question typed
in full is still known as a question of the set, since the server knows it
by its text.

Where `data/runs/` also holds runs an evaluation wrote (folders that carry a
`trajectories.jsonl`), the same menu lists them under the sets, newest
first. Such a run is
listed as its questions in the run's order, each with its stored verdict,
and a row opens the question at its start, to be replayed. Replay always
shows a record where its list has one: a list asked for without one opens
its first row.
`#replay/<run>/<item>` in the address names a record, `#replay/<run>` a
stored run's list and `#replay/@<set>` a question set's; `#replay` alone is
the set the app works on. A stored run's record named by an address opens as
its row opens it, on the question.

The arrow keys step through an episode, and the space bar plays
it. A click on a card, or on a segment of the strip along the foot of the
page, goes to that step in either mode; the strip also shows the episodes
rewound from this one ("A session as a tree"). A step that has been reached stays on screen when the view goes
back before it, dimmed, so any step can be clicked from the answer; ⏮ folds
the episode away to be unfolded again. The transcript matches each assistant turn to its observation by call
number, so a malformed or empty turn appears as a note at the step where it
happened. A run that served an adapter chain is labeled `Prospector-<size>`,
and any other run by the model string it stored.

Replay re-runs no tool. The server parses each call's new edges from the
recorded observation text and keeps only those in the record's own
`seen_edges`. A seen edge that the parser misses raises a warning badge. The
✓/✗ marks and the answer card show the verdicts stored in the run's
`results.jsonl`. The card says them in words. Its pill reads "correct" for
a row whose `gated_acc` is true. Below the answer, one line says whether it
matches a reference answer (the answer rule against the gold answer set),
and one whether its evidence checks out (the gate), with the reason when it
does not. A row that stores no verdict reads "not scored".

## The map

The map draws the whole graph under the episode's seen subgraph. Its
legend folds away at a click on its title, and starts folded where the map
is narrow. The layout
packs the graph's Louvain communities as discs on a spiral, largest first,
and force-lays each community inside its own disc. Edges between communities
are drawn faintly. The server computes the layout from the backend's own
graph on the first request and caches it in `app/cache/`, keyed by the graph
fingerprint that the trajectory records. Node positions stay fixed across
episodes and runs.

Replay mode frames the whole map, live mode follows the seen subgraph, and ⛶
switches between the two framings. The page labels the current step's nodes,
the nodes the model called a tool on, the anchor and, at the final step, the
gold answer. A label sits on whichever side of its node is free, and one
that would cover another label or a marked node is left out; the node the
model just acted on always keeps its name. Hovering shows any other node's
name and a seen edge's relation.
Seen edges on the gold path, the legend's "reference path", are dashed gold, and the anchor has an ochre
ring. At the final step the map draws the gate's check: cited edges that were
seen turn teal, and cited edges never seen appear red and dotted. A gold
answer that the episode reached is then filled green.

The server finds the graph file by fingerprint, trying the run's own
`kb_path`, then live mode's graph, then every registered graph's default
file. A fingerprint that matches no file gets no map. A graph over 40,000
nodes or 60,000 edges is drawn as its 40,000 best-connected nodes. The layout
uses every edge among them, and the map draws a fixed sample of at most
60,000 of those edges. A node of the episode that is not on the map is still
drawn, off the layout. The page draws the episode with Cytoscape.js 3.33.1
(MIT license), vendored as `static/vendor/cytoscape.min.js`, and the grey map
under it on a canvas of its own. Cytoscape holds only the nodes and edges an
episode touches, so a camera move redraws those and places a bitmap of the
map's edges under them; at rest the edges in view are drawn again, sharp.

## Live mode

Live mode serves the Prospector-4B chain that `configs/README.md` lists under
"The served stacks". The server loads the chain through one of the drivers
of `scripts/run_agent_eval.py`: `LocalMLXModel` (`mlx:`) on a Mac, or
`LocalVLLMModel` (`vllm:`) on a GPU machine, whichever engine is installed
unless `GR_LIVE_DRIVER` names one. It runs the chain under the paper's
protocol: greedy decoding, `plain_chatml`, 20 tool calls and 1,024 tokens a
turn. Each episode runs through `drive_episode`, so `advance()` applies
budgets, repeats and forced finals as in a scored run. The server streams
what changed to the page between generate calls.

- The graph loads before the model, so the map appears first. The model loads
  on the first entry to live mode and stays resident, and its first load
  merges the adapter chain. The status strip names the graph and the chain,
  and its pill shows the serving status.
- The transcript pane offers four questions of the set the app works on as
  one-click starts. The ask box takes any question and offers that set's
  questions as completions. Reset, beside the ask box, returns to this starting screen:
  it stops an episode that is running and closes a rewind panel, and a
  finished episode it leaves behind is stored and in replay mode. A question of the set is graded against its gold answer. A
  question outside the set is ad hoc. The gate alone checks an ad-hoc
  question, and its answer card says "no reference answer" in ochre.
- Each tool call appears as a card when the loop applies it. On a Mac, the
  model's text streams into a dashed card during decoding, and the Stop
  button aborts an episode between tokens. The vLLM driver returns a turn
  whole, so on a GPU machine the card shows the turn when it is done, and
  Stop takes effect between turns. A stopped episode is not saved.
- The server runs one episode at a time. A second question asked during an
  episode is refused with a message. One asked while a rewind's sampling is
  still letting go of the model waits for it.
- A finished episode's URL is its replay link, `#replay/<run>/<id>`. A link
  with `?q=…&budget=…` fills the ask box and the budget box without starting
  an episode.
- The `?` in the header explains the tools, the seen contract and the gate.

The `budget` box sets the tool-call budget announced to the model, up to 200
calls. The chain was trained and scored at 20 calls, and a different budget
is a different policy, so every record and results row carries the budget it
ran under. The seen-edge cap is 400 edges up to 20 calls and 20 edges per
call above that, which is 2,000 edges at 100 calls.

The server appends every finished episode to `data/runs/live-mac--<benchmark>/`
on a Mac, or `data/runs/live-gpu--<benchmark>/` on a GPU machine, as a
`trajectory_record` and a results row, and replay mode lists it at once.
Live mode takes a call's new edges from the growth of the seen set, and each
turn event says whether the replay parser agrees. The run's summary
aggregates the benchmark questions at the default budget, adds one aggregate
per budget, and carries a `not_a_benchmark` note. An ad-hoc question's row
carries `gated_acc: null` and enters no aggregate.

## Rewinding an episode

A finished episode that the served chain ran can be rewound from any of its
steps, in live mode or in the Feedback tab, and the rewind stays where it
was opened. One opened in the Feedback tab keeps that tab's frame, the list
beside it: the panel opens over the transcript there, the episode that runs
on from the pick streams there with a Stop button over it, and when it ends
the guided episode is the tab's record, in its session's row. Closing the
panel, or picking another row of the list, gives the record back as it was;
a rewind stopped half way leaves a note with a link back to the episode it
was made from. What live mode showed is let go by a rewind opened in the
Feedback tab, since one model samples and runs both. While an episode runs
the rewind buttons are hidden, since the model is taken. `↺ rewind` on a call, or on the final
answer, cuts the episode before that turn and asks the model for the turn
again, `GR_LIVE_ALT_SAMPLES` times, sampled at `GR_LIVE_ALT_TEMPERATURE`.
The greedy turn is the one the stored episode has there, where the model
wrote it, and is generated only where a person chose that turn. The panel
lists the moves those turns make, and fills in as the samples come: the
model's own move at once, then the list after every `GR_LIVE_ALT_BATCH`
samples. Until the last sample is in, a line under the list says it is still
loading, over a bar that moves. A move can be picked from the first moment,
and running on from it stops the sampling: at once with MLX, and with vLLM
at the end of the batch it is drawing. Two
turns make the same move when they call the same tool with the same
arguments. A model words one answer differently each time it writes it, so
two answers are the same move when they name the same node first, among the
nodes seen at that step; an answer that names none of them is grouped by its
text. A move's count among the samples is how often the model made it. The
greedy move is listed first. An expand is labeled `follow` when its node is
on the page just seen and `backtrack` when it is on an earlier one. An
answer says how many of its samples pass the gate, and the panel shows the
wording of the one sample that will be applied. Once the budget is spent no
call can run: a sampled turn that makes one anyway is listed with `no calls
left`, and picking it gives the episode that turn as its answer.

The viewer picks one of two things.

- **A sampled move.** The reasoning box holds the model's own reasoning for
  it, which can be edited. The call or the answer is not changed: the edited
  turn is read back as the loop will read it, and refused if it no longer
  makes the same move. The reasoning of an answer may not open a line with
  `ANSWER:` or `OBSERVATION`, which the loop reads as its own.
- **A move of their own**, one tool call. A node argument must be a node an
  observation has shown the model up to that step: the box completes over
  those names, and a click on a seen node of the map or on a name in an
  observation fills it (shift-click adds a second node, for a connect). A
  relation filter must have been shown too. `find` takes any text, since a
  find is how a new name enters an episode, and before the first
  observation it is the only tool offered. The call may not repeat one the
  episode already made. The reasoning is required, because the model gave
  none for a move it did not make. Nothing typed, in the reasoning or in an
  argument, may carry the markup the loop reads (a think or tool-call tag, a
  chat token).

While a move is picked, the map shows only what the model has seen and
frames it: the rest of the graph, the gold path's marks and the legend are
hidden, and a checkbox brings the graph back. A seen node the episode has
not expanded carries a dashed ring, and the node a move of the viewer's own
names is ringed in blue. Every seen node carries its name where there is
room for it without covering a node, and a hover names any other.

The panel does not hold the view. `↺ rewind` on another step moves the panel
there, and the sampling it leaves behind is waited for. Any other step asked
for, by a click on its card, the scrubber or an arrow key, closes the panel
and goes to that step. Cancelling (✕ or Esc) returns to where the viewer was
before the first panel. Each panel that sampled leaves its `alternatives`
line in the log, picked from or not.

The episode then runs on from the chosen turn, with the turns it keeps left
on screen. The loop applies that turn as
it applies a generated one, so budgets, repeats and the seen update are a
scored run's, and every later turn is the model's own, greedy. The result is
a guided episode, stored in `data/runs/live-mac-guided--<benchmark>/` on a
Mac or `data/runs/live-gpu-guided--<benchmark>/` on a GPU machine, a run of
its own:

- `trajectories.jsonl` and `results.jsonl` hold the record and the row a
  live episode gets. The record adds a `guide` block: `parent` and `root`
  (the episode it was rewound from, and the unguided one the line of rewinds
  started from), `cut_turn`, and `human_turns`, one entry per turn a person
  chose, with its source (`sampled` or `own`), whose reasoning it carries
  (`model`, `edited` or `user`) and its count among the samples. The row
  adds `guided: true`.
- `summary.json` aggregates nothing. A guided episode is not a read of the
  policy, and the live run's aggregate never includes one.
- `events.jsonl` logs what the viewer did, one JSON object per line:
  `feedback`, `alternatives` (the text of the greedy turn and of every
  sampled turn, the moves, and whether the sampling ran to its end or was
  stopped before it; with vLLM, which draws a batch in one call, it runs to
  the end of the batch), `choice` (the move, the exact turn applied, how many samples
  had landed when it was picked, and whether the whole graph was showing)
  and `branch` (the guided episode that came of it).

A guided episode can be rewound in turn. Replay marks a turn a person chose
in blue, links a guided episode to the one it was rewound from, and lists an
episode's branches; the strip along the foot draws them all ("A session as a
tree").

The final answer of a live or guided episode takes a 👍 or a 👎 with an
optional note, logged as `feedback`; a second click withdraws it. A mark is
a judgement of a stored answer and asks nothing of the model, so it is taken
on any episode the app wrote, on whichever machine its folders are. It is
logged in the event log beside that episode (the guided run of the same
name: `live-gpu-guided--<set>` for an episode of `live-gpu--<set>`), so a
session keeps its marks when its folders are copied to another machine.

An episode the app wrote can be rewound wherever the app serves what ran
it: the same model, adapter chain, policy (prompt, tools and budgets) and
graph. The engine is not part of that. An episode run with vLLM on a GPU
machine is rewound by an app that serves the same chain with MLX on a Mac,
and the other way round. The guided episode is stored in the guided run of
the machine that ran it on, names that machine's engine in its `model`, and
names the episode it was rewound from wherever that one is stored.

## A session as a tree

An episode and every episode rewound from it, directly or through another
rewind, are one session. The strip along the foot of the page draws the
session of the episode on screen as a tree, in both modes. An episode that
was never rewound is a strip of one lane, the scrubber of that episode.

- **Lanes.** Each episode is a lane over one axis of steps: the question,
  the calls, the answer. A lane starts at the first step whose turn is its
  own, so what two episodes share is drawn once, and a line joins a lane to
  the one it leaves. The tree follows the turns, not the order of the
  rewinds: two rewinds made at one step lie side by side there, whichever
  episode was on screen when each was made.
- **The episode on screen** is one path through the tree, in full colour,
  and the strip steps along it. A click on another lane opens that lane's
  episode in replay at the step clicked, with the whole episode on screen. A
  lane ends in its name, the time of day in the episode's id, with the
  viewer's 👍 or 👎; a click on the name opens the episode on its answer.
  The colour of a lane's last segment is the stored verdict.
- **The same turn** means the same text, since the model's next turn depends
  on every word before it. A turn that makes the same call in other words
  therefore starts a lane of its own, and its steps are drawn hollow for as
  long as they make the moves of the lane it left. A rewind that picks the
  model's own move gives such a lane where the run that follows words a turn
  differently.
- **A person's part.** A blue bar over a segment marks a turn a person
  chose. A diamond marks a point where a rewind sampled the model's turn:
  filled where an episode was run from a pick, hollow where none was. A
  click on it lists every sampling made at that point, read from the log:
  the moves and their counts, the reasoning each came with (a click on a
  move), what was picked, and the episode that came of it. Nothing is
  generated for the list.
- **A running episode** has a lane from its first new turn on, hung where
  the rewind was made, and takes its place in the stored tree when it ends.

`GET /api/sessions` returns the list's rows, read off the files of every run
folder the app wrote. `GET /api/sessions/<run>/<id>` returns the tree, the same for any record of
a session (`app/guide.py`, `session_tree`). It reads the record's own run
folder and every run folder that holds an `events.jsonl`, and does not ask
what the app serves: a session logged on another machine is drawn once its
run folders are under `data/runs/`, and is marked and rewound as any other
where the app serves the model that ran it.

## Overrides

Environment variables override live mode's defaults, and `app/live.py` reads
them when the server starts. The benchmark file decides the substrate, whose
default graph live mode loads unless `GR_LIVE_KB` names another file.

| variable | sets | default |
|---|---|---|
| `GR_LIVE_DRIVER` | the driver, `mlx` or `vllm` | `mlx` where mlx-lm is installed, else `vllm` where vLLM is |
| `GR_LIVE_MODEL` | the base model | `Qwen/Qwen3.5-4B` |
| `GR_LIVE_ADAPTER` | the adapter chain, in load order | the 4B chain of "The served stacks" |
| `GR_LIVE_CHAT_TEMPLATE` | the chat template | `plain_chatml` |
| `GR_LIVE_BENCHMARK` | the question set the app starts on, and the substrate | `data/benchmarks/tsmc/tsmc_core_agentic.jsonl` |
| `GR_LIVE_KB` | the graph file | the substrate's default graph |
| `GR_LIVE_MAX_TURNS` | the default budget | 20 calls |
| `GR_LIVE_MAX_MODEL_LEN` | the driver's context length | 131,072 tokens |
| `GR_LIVE_ALT_SAMPLES` | how many times a rewind samples the turn | 16 |
| `GR_LIVE_ALT_TEMPERATURE` | the temperature of those samples | 0.7 |
| `GR_LIVE_ALT_BATCH` | how many of them are generated at once, and so how often the panel's list is refreshed | 4 with MLX, all of them with vLLM |
| `GR_APP_HOSTS` | host names the server answers to beside `localhost` | none |
