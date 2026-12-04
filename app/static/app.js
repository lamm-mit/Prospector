/* Prospector frontend: the Live tab and the Feedback tab, whose view the
   code, the address and these comments call replay. Renders what a
   trajectory record contains: transcript cards from `messages`, graph
   growth from per-call edge batches, grounding from the server's in_seen
   flags. No tool semantics live here.

   Replay gets a complete record and steps through it. Live gets the same
   record one server-sent event at a time (`start`, a `turn` per tool call
   with that call's new edges, then `final`) and grows the same structures,
   so every control works on a live episode. The server appends the finished
   episode to data/runs, and the URL becomes its replay link.

   A finished episode of the served chain can be rewound (the "rewind"
   section): the page asks the server for the moves the model makes at one
   step, the viewer picks one or makes their own, and the continuation
   streams in as a live episode that starts with the turns kept. The rules
   are the server's (app/guide.py); the page only collects the pick.

   The whole-graph map is built once per graph and kept across items and
   modes; an episode only resets the traverse drawn on top. The grey map is
   a canvas of its own (the "backdrop" section) and Cytoscape holds only the
   nodes and edges an episode touches. Node positions never change. The
   camera has two framings, the whole map (replay's default) and following
   the traverse (live's default); ⛶ switches.

   The strip along the foot scrubs through the episode on screen and, for an
   episode that was rewound, shows its whole session as a tree of lanes (the
   "scrubber" section), which the server reads off the log (/api/sessions).

   Replay has a list in a panel at its left (the "lists" section): the
   app's own episodes as sessions, a row each, or a stored run's questions.
   A row opens its record beside the list, and a button over the transcript
   shows and hides the panel.

   Live and Replay are two views of one page, and one transcript and one map
   show whichever is in front. The other is parked whole (the "views"
   section) and comes back as it was left; an episode streaming into Live
   keeps running behind Replay, and what it sent meanwhile is applied when
   Live is shown again. Only Reset takes Live back to its starting screen. */
"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  mode: null,
  traj: null, step: 0, maxStep: 0, hasFinal: true, playing: null,
  shown: 0,                 // the furthest step revealed so far: cards up to it stay on screen
  cy: null, bg: null, bgFp: null,
  gctx: null,               // graph context for incremental adds
  fitW: 0,                  // container width when the map was last fitted
  fitWhole: true,           // camera: the whole map, or follow the traverse
  openAt: null,             // where the next record loaded opens: a step (it was reached from the strip), or "end" (by a link)
  tree: null,               // the session tree of the record on screen (/api/sessions), or none
  strip: null,              // what the strip draws: lanes, the path on view, sampled points (stripModel)
  cam: null,                // where a camera move is heading ({zoom, pan}), while it runs
  hover: false,             // the pointer is over an element Cytoscape holds
  follow: true,             // transcript: keep the newest card in view
  userScrollAt: 0,          // when the reader last scrolled by hand (wheel, touch, drag)
  stopped: false,
  src: null,                // the stored record on screen ({run, id}), once there is one
  rw: null,                 // an open rewind panel: its step, the moves so far, the pick
  veiled: false,            // the map is showing the model's view only
  link: location.hash,      // the hash of the view on screen: its record's link, or none
  views: { live: null, replay: null },   // the view not on screen, parked whole (parkView)
  pending: null,            // a parked view being put back, while its map loads
  epoch: 0,                 // counts changes of view: work begun under one must not land in the other
  replay: { run: null, item: null },
  // What the Feedback tab lists (the "lists" section)
  list: { key: null, kind: null,
          runs: [], sessions: [], sets: [],   // what the server has: runs, the app's sessions, its question sets
          asked: [],                          // the sessions of the list shown
          full: [], all: [],                  // a stored run's questions: all of them, and those shown
          query: "",                          // the words searched: the list shows the rows that have them
          unmarked: false, queue: new Set(),  // only the sessions not marked: those to work through, by root
          tail: false,                        // the questions not run are among the rows shown
          seq: 0, chip: false,                // the latest shaping of the list; the bar's note is the filter's button
          rest: { set: "", n: 0, total: 0, offset: 0, rows: [] },   // the questions not run, as last read
          restAt: new Map(),                  // those in hand, by their place among them
          here: false,                        // they are this list's (the set worked on)
          count: 0, page: 0,                  // rows in all, and the page shown
          pick: null,                         // a question picked that has no episode: {id, at, row}
          budget: null,                       // the budget the tab last ran a question with, if not the trained one
          head: ["", ""], menu: false, pending: null,
          open: window.innerWidth >= 1200,    // the panel is shown; narrower, it starts hidden
          marked: null, followed: "" },       // what the panel last brought into view
  live: { es: null, running: false, questions: [], samples: [], status: null,
          host: null,       // "replay" while an episode the Feedback tab runs is on screen, in that tab's frame
          poll: null, idlePoll: null,
          chain: Promise.resolve(), startedAt: 0, genMs: [], genTok: [], msTotal: 0, tokTotal: 0,
          budgetTouched: false, kept: false,
          gen: 0,           // counts episodes started: an event of an episode left behind is void
          over: false,      // the running episode's stream has ended, and Live has not shown it yet
          wake: [] },       // what waits for Live to be on screen again (liveShown)
};

/* An episode is streaming into the view on screen. */
const streaming = () => state.live.running && state.mode === "live";
/* This page's own episode holds the model, in front or behind Replay. */
const liveBusy = () => state.live.running && !state.live.over;

// Graph colours, on the palette of the paper's figures: teal for a seen edge
// (darker when cited), ochre for what is new this turn and the anchor's
// ring, green for the answer, red for a cited edge never seen, gold for the
// gold path. The map underneath is grey.
const P = {
  mapNode: "#CBD3D2", mapEdge: "#DDE3E2", mapInter: "#E8ECEB",
  edge: "#6FA0A7", fresh: "#B8732A", freshLabel: "#7A4710",
  active: "#6FA3AA", labelText: "#15181A", labelBg: "#FFFFFF",
  backbone: "#FFFFFF", teal: "#0B6875", route: "#7FAAB0", routeArrow: "#6A9AA1",
  anchorBorder: "#9A5A15", anchorFill: "#FFFFFF",
  answer: "#1B6E45", cited: "#0B6875", halluc: "#9C3327",
  gold: "#B08A3E", you: "#2F5D9E",
};

/* A run that served an adapter chain is labelled Prospector plus the model
   size read off its model string; any other run (an API model, an untrained
   base) by the model string it stored. */
const modelSize = (m) => ((m || "").match(/(\d+(?:\.\d+)?B)(?![\w.])/i) || [])[1] || "";
const modelLabel = (m, adapter) => !adapter ? (m || "model")
  : (modelSize(m) ? `Prospector-${modelSize(m).toUpperCase()}` : "Prospector");
/* The map's size for the meta bar; a large graph is drawn as its
   best-connected nodes, and says so. */
const mapSize = (bg) => bg.n_graph
  ? `map of the ${bg.n.toLocaleString()} best-connected of ${bg.n_graph.toLocaleString()} nodes`
  : `map ${bg.n} nodes / ${bg.m} edges`;

const BLANK = () => ({ calls: [], turn_edges: [], call_focus: [],
                       cited_edges: [], gold_path_edges: [], kb_answer_set: [], anchor: "" });

async function jget(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

/* A piece of an address, as one piece of a request's path: decoded and
   encoded again whole, so a slash, a query or dots in it name nothing but
   themselves. */
function seg(piece) {
  let text = String(piece == null ? "" : piece);
  try { text = decodeURIComponent(text); } catch (_) { /* as it stands */ }
  return /^\.{1,2}$/.test(text) ? "-" : encodeURIComponent(text);
}

/* POST a JSON body; a refusal's `detail` is the message the viewer reads. */
async function jpost(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
                               body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : `${url}: ${r.status}`);
  return data;
}

/* ---------------------------------------------------------------- text */

function esc(s) {
  // Quotes too: the result goes into attributes as well as text.
  return (s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

/* The two marks the policy writes, **bold** and `code`, applied after
   escaping so nothing else in its text can become markup. */
function md(s) {
  return esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`([^`\n]+)`/g, "<code>$1</code>");
}

/* A final answer as the model laid it out: a block a line, a list item with
   its marker hung, a blank line a gap. Only the layout is read off the
   text; `md` still makes the two marks. */
function prose(s) {
  return (s || "").replace(/\s+$/, "").split("\n").map(line => {
    if (!line.trim()) return '<div class="gap"></div>';
    const m = /^(\s*)(?:([-*•]|\d+[.)])\s+)?(.*)$/.exec(line);
    const d = `d${Math.min(3, Math.floor(m[1].length / 2))}`;
    return m[2] ? `<div class="li ${d}"><i>${esc(/\d/.test(m[2]) ? m[2] : "•")}</i><span>${md(m[3])}</span></div>`
                : `<div class="${d}">${md(m[3])}</div>`;
  }).join("");
}
/* Long enough, or laid out in lines: set lighter than a one-line claim. */
const isLong = (s) => (s || "").length > 280 || /\n/.test((s || "").trim());

/* A live record's id is `<item>--<yyyymmdd>-<hhmmss>`: the item and the
   time of day, for display. */
function idParts(id) {
  const m = /^(.*?)--(\d{8})-(\d{2})(\d{2})(\d{2})$/.exec(id || "");
  if (!m) return { base: id || "", time: null };
  return { base: m[1], time: `${m[3]}:${m[4]}` };
}

/* --------------------------------------------------------------- lists */

/* What the Feedback tab lists, a row each, in a panel at the left that the
   button over the transcript shows and hides. The app's own episodes are
   listed as sessions (/api/sessions): a question, what the model's own
   episode came to, the episodes rewound from it and the viewer's verdict
   in one row, whichever of the app's run folders each is stored in. After
   them come the questions of the set that were never asked, marked not
   run; one of those shows its question and a button that runs it, there
   in the tab. A run an evaluation wrote is listed as its questions.

   The list is shown a page at a time, and the line under it says which
   rows of how many. The sessions are all in hand; the questions not run
   are read as their page is shown (/api/live/notrun).

   The app works on one question set at a time (/api/live/sets): the
   benchmark's questions or the training questions of its graph, each with
   run folders of its own. The menu over the list offers the sets, and a
   pick changes the set the whole app works on, Live's questions included;
   the list then shows that set's sessions and questions.

   A click on a row opens its record beside the list, and the row of the
   record on screen is marked. A list asked for without a record opens its
   first row. Where there are stored runs as well, the menu lists them
   too. */
const SESSIONS = "@sessions";           // the app's own list with no set named: the set worked on now
const isOwn = (key) => !!key && key[0] === "@";       // a list of the app's own: "@" and its set's key
const listLink = (key) => `#replay/${key}`;
const curSet = () => state.list.sets.find(x => x.current) || state.list.sets[0] || { key: "" };
const PAGE = 50;                        // rows on a page of the list
const BUDGET_TIP = $("budget").closest("label").title;   // what Live's budget box says of itself
const pageOf = (k) => Math.floor(k / PAGE);
const NO_REST = { set: "", n: 0, total: 0, offset: 0, rows: [] };
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
/* A time `yyyy-mm-ddThh:mm:ss`, by the clock of the machine that ran the
   episode, as day, month and time of day. */
const whenWords = (at) => {
  const m = /^\d{4}-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(at || "");
  return m ? `${+m[2]} ${MONTHS[+m[1] - 1]} ${m[3]}:${m[4]}` : "";
};
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
/* The Feedback tab is in front: its own view, or an episode it runs. */
const inFeedback = () => state.mode === "replay" || !!state.live.host;

/* The key of the list a run's records are in: the app's own runs are in
   the list of their set. `run` is a run's name as a link carries it. */
function listKeyOf(run) {
  const name = decodeURIComponent(run || "");
  if (run === SESSIONS) return `@${curSet().key}`;
  if (isOwn(run)) return run;
  if (!state.list.runs.some(r => r.live && r.name === name)) return run;
  // One of the app's run folders, named `<kind>--<its set's key>`.
  const set = name.split("--")[1];
  return `@${set || curSet().key}`;
}

function fillRuns(key) {
  const sel = $("run-select"), L = state.list;
  const stored = L.runs.filter(r => !r.live);
  // A set the engine does not offer but a session was stored under is listed
  // too.
  const known = new Set(L.sets.map(x => x.key));
  const past = [...new Set(L.sessions.map(r => r.set).filter(k => k && !known.has(k)))];
  sel.innerHTML =
    L.sets.map(x => `<option value="@${esc(x.key)}">${esc(x.label)} (${x.n.toLocaleString()})</option>`).join("") +
    past.map(k => `<option value="@${esc(k)}">${esc(k)}</option>`).join("") +
    stored.map(r => `<option value="${encodeURIComponent(r.name)}">${esc(r.name)}</option>`).join("");
  sel.value = key;
  if (sel.value !== key) sel.value = `@${curSet().key}`;   // a run that is not there
  sel.onchange = () => pickList(sel.value);
  L.menu = sel.options.length > 1;
  sel.classList.toggle("hidden", !L.menu);            // a menu of one is no choice
}

/* The questions not run, as far as they were read: `rest` is what the
   server last said of them, and `restAt` the rows in hand by their place
   among them. A fresh reading replaces both. */
function takeRest(rest) {
  const L = state.list;
  L.rest = rest;
  L.restAt = new Map(rest.rows.map((q, j) => [rest.offset + j, { notRun: true, id: q.id, tier: q.tier, question: q.question }]));
}

/* The questions not run are read for the words searched (`for`), which the
   server narrows them to; a part of them further on, from `offset`. */
const restUrl = (query, offset, limit) => {
  const args = [];
  if (offset !== undefined) args.push(`offset=${offset}`, `limit=${limit}`);
  if (query) args.push(`q=${encodeURIComponent(query)}`);
  return `/api/live/notrun${args.length ? `?${args.join("&")}` : ""}`;
};
async function readRest() {
  const query = state.list.query;
  return { ...(await jget(restUrl(query))), for: query };
}

/* The words searched, as a test of a row: each is in the row's question or
   its id, whatever the case. The server tests the questions not run the
   same way. */
function wordsTest(query) {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return () => true;
  return (r) => {
    const text = `${r.question || ""} ${(r.root && r.root.id) || r.id || ""}`.toLowerCase();
    return words.every(w => text.includes(w));
  };
}
const epKey = (e) => `${e.run}/${e.id}`;

/* Have the engine work on the set a list of the app's own belongs to, if it
   is one of its sets and not the one it works on already. Live starts over
   with the new set's questions. False when the model is busy: the set
   changes when it is done. */
async function useSet(key) {
  const L = state.list, want = key.slice(1);
  if (!isOwn(key) || want === curSet().key || !L.sets.some(x => x.key === want)) return true;
  try {
    // The answer carries the new set's first questions not run: one request.
    const now = await jpost("/api/live/sets", { key: want });
    L.sets = now.sets;
    takeRest(now.not_run);
  } catch (_) { return false; }
  dropLive();
  state.live.questions = []; state.live.samples = [];
  return true;
}

/* Put the engine back on this window's question set, where it has left it
   (the app was started again, or another window changed the set): the
   list's set in the Feedback tab, in Live the one last worked on. Called
   before the window asks for an episode, a rewind's samples or a verdict to
   be stored. False when the model is busy with another set's question. */
const ELSEWHERE = "the model is busy with a question of another set: try when it is done";
async function holdSet() {
  const L = state.list;
  const want = inFeedback() && isOwn(L.key) ? L.key.slice(1) : curSet().key;
  if (!want) return true;
  let sets;
  try { sets = await jget("/api/live/sets"); } catch (_) { return true; }   // the request that follows says why
  const cur = sets.find(x => x.current);
  if (!cur || cur.key === want || !sets.some(x => x.key === want)) return true;
  try {
    const now = await jpost("/api/live/sets", { key: want });
    L.sets = now.sets;
    if (!L.query) takeRest(now.not_run);   // a search's rows are read again with the list
    return true;
  } catch (_) { return false; }
}

/* The panel says that its list is being read: the rows dim under a moving
   bar and the line over them says what is coming. `renderList` ends it. */
function listBusy(what) {
  $("list-pane").classList.add("loading");
  if (what) { $("bar-count").textContent = what; $("bar-note").textContent = ""; }
}

/* A pick in the menu: another set, which the whole app then works on, or a
   stored run to look at. */
async function pickList(key) {
  const L = state.list, sel = $("run-select");
  listBusy(`loading ${(sel.selectedOptions[0] ? sel.selectedOptions[0].textContent : "").replace(/ \([\d,]+\)$/, "")}…`);
  if (!isOwn(key)) { location.hash = listLink(key); return; }
  // One change of set at a time: a pick made while another is on its way
  // waits for it, and gives way to a later one.
  const before = L.picking;
  let done;
  L.picking = new Promise((res) => { done = res; });
  try {
    await before;
    if (sel.value !== key) return;
    const ep = state.epoch;
    if (!(await useSet(key))) {
      sel.value = L.key;                // the menu goes back to the list on screen
      renderList();
      barNote("the model is busy: try when it is done");
      setTimeout(() => barNote(L.head[1]), 2600);
      return;
    }
    if (ep !== state.epoch) return;
    fillRuns(key);
    L.pending = loadList(key);
    await L.pending;
    if (ep === state.epoch) openFirst();
  } finally { done(); }
}

/* The tab's loads belong to the view that asked for them: one that lands
   after the viewer has moved to Live is dropped (`epoch`). `want` is what a
   link names: a record ({run, item}), a list ({run}), or nothing, which is
   the set the app works on. */
async function loadRuns(want) {
  const ep = state.epoch, L = state.list;
  const [runs, ses, sets, rest] = await Promise.all([jget("/api/runs"), jget("/api/sessions"),
                                                     jget("/api/live/sets").catch(() => []),
                                                     readRest().catch(() => NO_REST)]);
  if (ep !== state.epoch) return;
  L.runs = runs; L.sessions = ses.sessions; L.sets = sets;
  takeRest(rest);
  const key = want && want.run ? listKeyOf(want.run) : `@${curSet().key}`;
  // A link to another of the engine's sets: the app works on it, if it can.
  await useSet(key);
  if (ep !== state.epoch) return;
  fillRuns(key);
  const record = !!(want && want.run && want.item);
  L.pending = loadList($("run-select").value);
  if (record) loadItem(want.run, want.item);
  await L.pending;
  if (record || ep !== state.epoch) return;
  // A question that was picked before a visit to Live is picked still (a
  // change of list has dropped it: loadList).
  if (L.pick) pickQuestion(L.pick.at, L.pick.row);
  else openFirst();
}

/* Take a list as the one shown: its sessions or its questions, its count,
   and the page it was on (a list just changed to starts at its first, with
   nothing searched). */
async function loadList(key) {
  const ep = state.epoch, L = state.list;
  let all = [];
  if (!isOwn(key)) {
    try { all = await jget(`/api/runs/${seg(key)}/items`); } catch (_) { /* an empty list */ }
    if (ep !== state.epoch) return;
  }
  if (key !== L.key) {
    L.pick = null; L.page = 0;
    L.query = ""; L.unmarked = false; L.queue = new Set();
    $("list-search").value = "";
  }
  L.key = key; L.kind = isOwn(key) ? "sessions" : "items"; L.full = all;
  if (await shapeList()) renderList();
}

/* The rows the list shows, of what is in hand: its sessions and questions
   not run, or a stored run's questions, narrowed to the words searched and,
   for sessions, to those not marked. The questions not run are read again
   when those in hand are of other words. False when the view changed
   meanwhile, or the list was shaped again: then this shaping is not shown. */
async function shapeList() {
  const L = state.list, ep = state.epoch, seq = ++L.seq, has = wordsTest(L.query);
  const still = () => ep === state.epoch && seq === L.seq;
  if (L.kind === "sessions") {
    const set = L.key.slice(1), cur = curSet().key;
    if (!L.unmarked && set === cur && (L.rest.set !== set || (L.rest.for || "") !== L.query)) {
      listBusy();
      let rest = null;
      try { rest = await readRest(); } catch (_) { /* the list goes without them */ }
      if (!still()) return false;
      if (rest) takeRest(rest);
    }
    // A session whose run folder names no set goes with the set worked on.
    let asked = L.sessions.filter(r => (r.set || cur) === set && has(r));
    if (L.unmarked) {
      // Those not marked when the button was pressed, and those first seen
      // since; one marked meanwhile keeps its row.
      asked.forEach(r => { if (r.liked === null) L.queue.add(epKey(r.root)); });
      asked = asked.filter(r => L.queue.has(epKey(r.root)));
    }
    L.asked = asked;
    // The questions in hand are those of the set worked on, and of the words searched.
    L.here = set === cur && L.rest.set === set && (L.rest.for || "") === L.query;
    L.tail = L.here && !L.unmarked;     // a question not run has no answer to mark
    L.count = L.asked.length + (L.tail ? L.rest.total : 0);
  } else {
    L.all = L.full.filter(has);
    L.asked = []; L.here = L.tail = false; L.count = L.all.length;
  }
  // The question picked is found again where the rows in hand have it.
  if (L.pick) {
    L.pick.at = -1;
    if (L.tail) for (const [o, r] of L.restAt) if (r.id === L.pick.id) { L.pick.at = L.asked.length + o; break; }
  }
  L.page = Math.max(0, Math.min(L.page, pageOf(Math.max(0, L.count - 1))));
  await ensurePage(L.page);
  return still();
}

/* The list narrowed anew, by the search box or the button of the sessions
   not marked: from its first page, with the record on screen left as it is. */
async function narrowList() {
  state.list.page = 0;
  listBusy();
  if (await shapeList()) { renderList(); $("list-rows").scrollTop = 0; }
}

/* The search box: the list follows a moment after the typing stops, or at
   once at Enter. */
let searchTimer = null;
function searchList(now) {
  clearTimeout(searchTimer);
  const go = () => {
    const L = state.list, query = $("list-search").value.trim().replace(/\s+/g, " ");
    if (query === L.query) return;
    L.query = query;
    narrowList();
  };
  if (now) go(); else searchTimer = setTimeout(go, 250);
}

/* The note at the right of the line over the rows. For sessions it is the
   count of those not marked, and a button that shows only them. */
function barNote(text) {
  const L = state.list, note = $("bar-note"), chip = L.chip && text === L.head[1];
  note.textContent = text;
  note.classList.toggle("chip", chip);
  note.classList.toggle("on", chip && L.unmarked);
  note.disabled = !chip;
  note.setAttribute("aria-pressed", String(chip && L.unmarked));
  note.title = !chip ? "" : L.unmarked ? "show every question again" : "show only the sessions whose answer you have not marked";
}

/* Row k of the list, where it is in hand: a session, or a question not
   run, or a stored run's question. */
function rowAt(k) {
  const L = state.list;
  if (L.kind !== "sessions") return L.all[k];
  return k < L.asked.length ? L.asked[k] : (L.tail ? L.restAt.get(k - L.asked.length) : undefined);
}

/* Read what a page shows of the questions not run, unless it is in hand. */
async function ensurePage(p) {
  const L = state.list;
  if (L.kind !== "sessions" || !L.tail) return;
  const ran = L.asked.length, rest = L.rest;
  const from = Math.max(0, p * PAGE - ran), to = Math.min(rest.total, (p + 1) * PAGE - ran);
  let need = false;
  for (let o = from; o < to && !need; o++) need = !L.restAt.has(o);
  if (!need) return;
  listBusy();
  let part;
  try { part = await jget(restUrl(rest.for || "", from, to - from)); } catch (_) { return; }
  if (L.rest !== rest || part.set !== rest.set) return;    // read again meanwhile
  part.rows.forEach((q, j) => L.restAt.set(from + j, { notRun: true, id: q.id, tier: q.tier, question: q.question }));
}

/* Show another page of the list, from its top. */
async function showPage(p) {
  const L = state.list, ep = state.epoch, seq = L.seq;
  p = Math.max(0, Math.min(p, pageOf(Math.max(0, L.count - 1))));
  await ensurePage(p);
  if (ep !== state.epoch || seq !== L.seq) return;      // the list was shaped again meanwhile
  L.page = p;
  renderList();
  $("list-rows").scrollTop = 0;
}

/* The lists read again around the record on screen: back in the tab, where
   every episode run since is a new session; after a verdict, which its row
   shows; or for a record its list does not have yet. */
async function refreshPickers() {
  const ep = state.epoch, L = state.list, src = state.src;
  if (!src && !L.key) return;
  try {
    const [runs, ses, sets, rest] = await Promise.all([jget("/api/runs"), jget("/api/sessions"),
                                                       jget("/api/live/sets").catch(() => []),
                                                       readRest().catch(() => NO_REST)]);
    if (ep !== state.epoch || (src ? !sameEp(state.src, src) : !!state.src)) return;
    L.runs = runs; L.sessions = ses.sessions; L.sets = sets;
    takeRest(rest);
    fillRuns(src ? listKeyOf(encodeURIComponent(src.run)) : L.key);
    L.pending = loadList($("run-select").value);
    await L.pending;
  } catch (_) { /* the lists stay as they were */ }
}

/* Where the record on screen is in the list, or -1. A session is found by
   its root, so a rewind is its session's row. With no record, it is the
   question picked that has none yet, if one is. */
function listIndex() {
  const L = state.list, src = state.src;
  if (!src) return L.kind === "sessions" && L.pick ? L.pick.at : -1;
  if (L.kind === "sessions") {
    const root = (state.tree && state.tree.root) || src;
    return L.asked.findIndex(r => sameEp(r.root, root) || sameEp(r.open, src));
  }
  return decodeURIComponent(L.key || "") === src.run ? L.all.findIndex(r => r.id === src.id) : -1;
}

/* What the model's own episode of a session came to, in the card's words:
   [class, words]. */
function ownWords(r) {
  const o = r.own;
  if (!o) return ["", "not stored here"];
  if (o.gate_reason === DECLINED) return ["bad", "no answer"];
  if (!r.graded)
    return o.gate_pass === true ? ["", "evidence checks out"]
      : o.gate_pass === false ? ["bad", "evidence fails the check"] : ["", "not scored"];
  if (o.gated_acc === true) return ["ok", "correct"];
  if (o.gated_acc === false)
    return ["bad", o.em_claim === true && o.gate_pass === false ? "unsupported"
      : o.em_claim === false && o.gate_pass === true ? "wrong answer" : "not correct"];
  return ["", "not scored"];
}

function sessionRow(r, i) {
  if (r.notRun)
    return `<button class="row notrun" data-i="${i}">
    <span class="row-q">${esc(r.question || "(no question)")}</span>
    <span class="row-mark none" title="not run yet">▷</span>
    <span class="row-sub">not run · ${esc(r.id)}${r.tier ? ` · ${esc(r.tier)}` : ""}</span>
  </button>`;
  const n = r.rewinds, [cls, words] = ownWords(r);
  const rw = !n ? ""
    : ` · <span class="row-rw">${plural(n, "rewind")}${r.rewinds_correct === null ? "" : `, ${r.rewinds_correct} correct`}</span>`;
  const [mark, mcls, tip] = r.liked === true ? ["👍", "up", "an answer of this session was marked good"]
    : r.liked === false ? ["👎", "down", "marked not good"] : ["○", "none", "not marked yet"];
  return `<button class="row" data-i="${i}">
    <span class="row-q">${esc(r.question || "(no question)")}</span>
    <span class="row-mark ${mcls}" title="${tip}">${mark}</span>
    <span class="row-sub">${r.graded ? "" : "your own question · "}<span title="what the model's own episode came to">model: <span class="${cls}">${words}</span></span>${rw}
      <span class="row-when" title="by the clock of the machine that ran it">${whenWords(r.at)}</span></span>
  </button>`;
}

function itemRow(r, i) {
  const v = verdict(r), words = verdictWords(v).replace(/^[✓✗] /, "");
  const [mark, cls] = v === null ? ["·", "none"] : (v ? ["✓", "ok"] : ["✗", "bad"]);
  return `<button class="row" data-i="${i}">
    <span class="row-q">${esc(r.question || "(no question)")}</span>
    <span class="row-mark ${cls}" title="${words}">${mark}</span>
    <span class="row-sub">${esc(r.id)}${r.tier ? ` · ${esc(r.tier)}` : ""} · ${r.n_calls ?? "?"} calls · <span class="${cls}">${words}</span></span>
  </button>`;
}

/* The panel: the line over the rows, the page of rows in hand, and under
   them which rows of how many these are, with the way to the other pages. */
function renderList() {
  const L = state.list, n = L.count;
  // Narrowed, the line says how many rows were found, whatever they are.
  const narrowed = !!L.query || (L.kind === "sessions" && L.unmarked);
  const found = `${n.toLocaleString()} found`;
  let none;
  if (L.kind === "sessions") {
    const ran = L.asked.length, rest = n - ran;
    const open = L.asked.filter(r => r.liked === null).length;
    L.chip = L.unmarked || open > 0;
    L.head = [narrowed ? found : `${ran} asked${rest ? `, ${rest.toLocaleString()} not run` : ""}`,
              L.chip ? `${open} not marked` : (ran ? "all marked" : "")];
    none = narrowed ? "No question found." : "No questions yet.";
  } else {
    const scored = L.all.filter(r => verdict(r) !== null).length, right = L.all.filter(r => verdict(r) === true).length;
    L.chip = false;
    L.head = [narrowed ? found : plural(n, "question"), n ? (scored ? `${right} correct` : "not scored") : ""];
    none = narrowed ? "No question found." : "This run has no episodes.";
  }
  const a = L.page * PAGE, b = Math.min(n, a + PAGE), rows = [];
  for (let k = a; k < b; k++) {
    const r = rowAt(k);
    if (r) rows.push(L.kind === "sessions" ? sessionRow(r, k) : itemRow(r, k));
  }
  $("list-pane").classList.remove("loading");
  $("bar-count").textContent = L.head[0];
  barNote(L.head[1]);
  // Rows read again stay where the viewer had scrolled them.
  const box = $("list-rows"), top = box.scrollTop;
  box.innerHTML = n ? rows.join("") : `<div class="placeholder">${none}</div>`;
  box.scrollTop = top;
  $("list-foot").classList.toggle("hidden", n <= PAGE);
  $("page-text").textContent = n ? `${(a + 1).toLocaleString()}–${b.toLocaleString()} of ${n.toLocaleString()}` : "";
  $("page-prev").disabled = L.page <= 0;
  $("page-next").disabled = b >= n;
  syncListNav();
}

/* A list asked for without a record: its first row, or, of an empty list,
   what the panel says, over the map of the graph this machine serves. */
function openFirst() {
  const L = state.list, r = rowAt(0);
  if (r && r.notRun) return pickQuestion(0);
  if (r) {
    const ep = L.kind === "sessions" ? r.open : { run: decodeURIComponent(L.key), id: r.id };
    state.openAt = L.kind === "sessions" ? "end" : null;
    return loadItem(encodeURIComponent(ep.run), encodeURIComponent(ep.id));
  }
  stopPlay();
  clearView(L.kind === "sessions" ? "Ask a question in Live, and it is listed here with the rewinds made from it." : "This run has no episodes.");
  state.replay = { run: null, item: null };
  setLink(listLink(L.key));
  syncListNav();
  listMap();
}

/* The button that runs the question picked, with its budget beside it:
   the one this tab last ran with, or the one the policy was trained at.
   `again`: under an episode of that question that was stopped or failed. */
function runRow(again) {
  const L = state.list, busy = liveBusy(), st = state.live.status || {};
  const calls = L.budget || st.max_turns || 20;
  const says = busy ? "The model is busy with an episode in Live."
    : again ? "It starts again from the question."
    : "The model answers it here, and it becomes a session of the list.";
  return `<div class="run-row" data-again="${again ? 1 : 0}"><button class="run-q"${busy ? " disabled" : ""}>Run this question${again ? " again" : ""}</button>
    <label class="run-budget" title="${BUDGET_TIP}"><span>budget</span><input id="run-budget" type="number" min="1" max="${st.max_budget || 200}" step="1" value="${calls}"></label>
    <span>${says}</span></div>`;
}

/* A question never run, picked in the list: the question in the pane, and
   a button that runs it. Nothing runs by a click on a row. */
function pickQuestion(k, row) {
  const L = state.list, q = row || rowAt(k);
  if (!q) return;
  stopPlay();
  clearView("");
  state.replay = { run: null, item: null };
  L.pick = { id: q.id, at: k, row: q };   // the question itself: the list may be narrowed past it
  setLink(listLink(L.key));
  setMeta("a question of the set that has not been run");
  $("transcript").innerHTML = `<div class="card q">
    <div class="label">${esc(q.id)}${q.tier ? ` · tier ${esc(q.tier)}` : ""} · not run</div>
    <div class="question">${md(q.question)}</div></div>` + runRow(false);
  syncListNav();
  listMap();
  // The trained budget and the limit, where the server has not said yet.
  if (!state.live.status) jget("/api/live/status").then(now => {
    state.live.status = state.live.status || now;
    const box = $("run-budget");
    if (box && !L.budget) { box.value = now.max_turns || 20; box.max = now.max_budget || 200; }
  }).catch(() => {});
}

/* Run the question picked, where it stands: the episode streams into this
   tab, under the list, as one asked in Live streams there. It is Live's
   own machinery that runs it (`host`): the tab keeps its frame meanwhile,
   and takes the finished episode as its record (adoptHosted). */
function runQuestion() {
  const L = state.list, q = L.pick && L.pick.row;
  if (!q || !q.notRun || liveBusy()) return;
  // The budget beside the button, kept for the next question run here.
  const calls = clampBudget($("run-budget") ? $("run-budget").value : "");
  const st = state.live.status || {};
  L.budget = calls === (st.max_turns || 20) ? null : calls;
  setMode("live", { host: true });
  whenLive(() => ask(q, calls));
}

/* What the tab ran with Live's machinery has ended on screen, or a rewind
   panel it opened was closed: what is there becomes the tab's own view, as
   it stands, with nothing loaded again. A stored episode is its record (a
   rewind's is the guided episode, in its session's row). A question's run
   that was stopped or failed leaves its question picked, to be run again; a
   rewind's leaves the note that says so, with its link back to the episode
   it was made from. */
function adoptHosted() {
  const L = state.list, src = state.src;
  state.live.host = null;
  clearInterval(state.live.idlePoll);
  state.epoch += 1;
  state.mode = "replay";
  state.views.replay = null; state.views.live = null;
  state.replay = src ? { run: encodeURIComponent(src.run), item: encodeURIComponent(src.id) } : { run: null, item: null };
  if (src) L.pick = null;
  setLink(src ? epLink(src) : listLink(L.key));
  chrome();
  syncRewindable();
  syncListNav();
  syncDots();
  // The list and the session's tree are read again, as they are now.
  if (src) { refreshPickers(); refreshTree(); }
  // A question's run that stored nothing: the button again, under what is
  // left of it on screen.
  else if (L.pick && !document.querySelector("#transcript .run-row")) {
    $("transcript").insertAdjacentHTML("beforeend", runRow(true));
    scrollTo(document.querySelector("#transcript .run-row"));
  }
}

/* The map of the graph this machine serves, behind a Feedback tab that has
   no record to show, as Live's starting screen has it. */
async function listMap() {
  if (state.cy) return;
  const ep = state.epoch, seq = loadSeq;
  const still = () => ep === state.epoch && seq === loadSeq && !state.cy && !state.traj;
  try {
    const st = await jget("/api/live/status");
    if (!still() || !st.kg_fingerprint) return;
    const bg = await jget(`/api/graph/${encodeURIComponent(st.kg_fingerprint)}`).catch(() => null);
    if (!still() || !bg) return;
    buildMap(bg, st.kg_fingerprint);
    resetTraverse(BLANK());
  } catch (_) { /* no map */ }
}

/* Open a row of the list: a session on its model's answer, with the whole
   episode on screen, to be checked; a run's question at its start, to be
   replayed; a question not run, to be read and run. A row on another page
   has its page shown first. */
async function openRow(k) {
  const L = state.list;
  if (k < 0 || k >= L.count) return;
  if (!rowAt(k)) await showPage(pageOf(k));
  const r = rowAt(k);
  if (!r) return;
  if (r.notRun) return pickQuestion(k);
  if (L.kind === "sessions") openEpisode(r.open, "end");
  else openEpisode({ run: decodeURIComponent(L.key), id: r.id }, null);
}

/* The row before or after the record on screen (Shift with ↑ or ↓). Where
   the list was narrowed past that record, ↓ opens the first row shown. */
function stepList(d) {
  const L = state.list, i = listIndex();
  if (i >= 0) openRow(i + d);
  else if (d > 0 && L.count) openRow(L.page * PAGE);
}

/* The panel and the bar over the transcript follow the view: the panel is
   the tab's, shown or hidden as the viewer left it; the bar's button says
   where the record on screen is in the list, and stops an episode the tab
   is running; and the record's row is marked. When the record changes, the
   list turns to its page and brings its row into view; a page the viewer
   turns to stays. */
function syncListNav() {
  const L = state.list, here = inFeedback(), open = here && L.open;
  const i = here ? listIndex() : -1;
  $("pane-bar").classList.toggle("hidden", !here);
  $("list-pane").classList.toggle("hidden", !open);
  document.querySelector("main").classList.toggle("with-list", open);
  const b = $("btn-list");
  b.classList.toggle("on", open);
  b.setAttribute("aria-pressed", String(open));
  b.title = open ? "hide the list" : "show the list";
  $("btn-stop").classList.toggle("hidden", !(state.live.host && liveBusy()));
  $("list-pos").textContent = i >= 0 ? `${(i + 1).toLocaleString()} of ${L.count.toLocaleString()}` : "";
  const who = state.src ? `${state.src.run}/${state.src.id}` : (L.pick ? `pick/${L.pick.id}` : "");
  const moved = who !== L.followed;
  // A record its list does not have yet (an episode just stored) is followed
  // once the list has it.
  if (i >= 0 || !who) L.followed = who;
  if (moved && i >= 0 && pageOf(i) !== L.page) { showPage(pageOf(i)); return; }
  let cur = null;
  $("list-rows").querySelectorAll(".row[data-i]").forEach((el) => {
    const on = +el.dataset.i === i;
    el.classList.toggle("on", on);
    if (on) cur = el;
  });
  if (cur && open && (moved || L.marked !== open)) cur.scrollIntoView({ block: "nearest", behavior: "instant" });
  L.marked = open;
}

/* Show what a link to the tab names: a record, or a list. A record of the
   list in hand is opened without reading the lists again. */
function route(w) {
  if (w && w.run && w.item && state.list.key && listKeyOf(w.run) === state.list.key)
    return loadItem(w.run, w.item);
  return loadRuns(w).catch(() => {});
}

/* A record put back on screen, as the server has it now, for the two things
   the other view can have changed meanwhile: the episodes rewound from it
   and the viewer's verdict. Both are updated where they stand. */
async function refreshRecord() {
  const src = state.src, t = state.traj, ep = state.epoch;
  if (!src || !t || !state.hasFinal || state.live.running) return;
  let now;
  try { now = await jget(`/api/runs/${encodeURIComponent(src.run)}/items/${encodeURIComponent(src.id)}`); }
  catch (_) { return; }
  if (ep !== state.epoch || state.traj !== t) return;
  t.children = now.children || [];
  const q = document.querySelector("#transcript .card.q");
  if (q) {
    const old = q.querySelector(".lineage");
    if (old) old.remove();
    q.insertAdjacentHTML("beforeend", lineage(t));
  }
  const fb = document.querySelector("#transcript .fb");
  const same = (a, b) => (a ? a.liked : null) === (b ? b.liked : null) && ((a && a.note) || "") === ((b && b.note) || "");
  if (fb && "feedback" in now && !same(t.feedback, now.feedback)) {
    t.feedback = now.feedback;
    fb.outerHTML = feedbackRow(t);
  }
}

/* The URL names the record on screen when there is one, and each view has
   its own: this sets it for the view in front. */
function setLink(hash) {
  state.link = hash || "";
  history.replaceState(null, "", hash || location.pathname);
}

let loadSeq = 0;
function showLoading(msg) { $("loading-text").textContent = msg; $("loading").classList.remove("hidden"); }
function hideLoading() { $("loading").classList.add("hidden"); }

async function loadItem(run, id) {
  if (state.mode !== "replay") return;
  stopPlay();
  const seq = ++loadSeq, ep = state.epoch;
  // Still the load in hand: no newer selection, and the same view.
  const fresh = () => seq === loadSeq && ep === state.epoch;
  showLoading("loading trajectory…");
  let t, tree;
  try {
    // The record and the tree of its session together, so the strip is
    // drawn once, at its full height.
    [t, tree] = await Promise.all([jget(`/api/runs/${seg(run)}/items/${seg(id)}`),
                                   jget(`/api/sessions/${seg(run)}/${seg(id)}`).catch(() => null)]);
    if (!fresh()) return;
    // The map is keyed by the graph fingerprint the trajectory records; an
    // unmatched fingerprint gets no background.
    await prepareGraph(t, t.kg_fingerprint, run);
  } catch (err) {
    if (fresh()) {
      hideLoading(); state.openAt = null;
      clearView(/: 404$/.test(String(err.message)) ? "That record is not here: it may have been moved or deleted."
                : `That record could not be read (${String(err.message)}).`);
      state.replay = { run: null, item: null };
      setLink(state.list.key ? listLink(state.list.key) : "#replay");
      syncListNav();
    }
    return;
  }
  if (!fresh()) return;
  state.traj = t;
  state.tree = tree;
  state.hasFinal = true;
  state.stopped = false;
  state.fitWhole = true;                // a stable frame while scrubbing
  state.maxStep = t.calls.length + 1;   // last step reveals the answer
  state.step = 0; state.shown = 0;
  state.replay = { run, item: id };
  state.list.pick = null;
  state.src = { run: decodeURIComponent(run), id: decodeURIComponent(id) };
  setLink(`#replay/${run}/${id}`);        // the item's own link
  const bg = state.bg;
  const meta = `${modelLabel(t.model, t.adapter)} · ${t.n_edges_seen} edges seen · ${t.n_calls} calls · ${t.status}` +
               (bg ? ` · ${mapSize(bg)}` : " · no map (fingerprint unmatched)");
  setMeta(meta);
  showChecks(t.checks);
  buildTranscript(t);
  buildScrubber(t);
  hideLoading();
  syncRewindable();
  // An episode of the app's own opens on its answer, to be checked, with
  // the whole episode on screen: from its row, from a link between an
  // episode and its rewinds, and from its address alone (a reload). From
  // the strip it opens on the step clicked. A stored run's question opens
  // on the question, to be stepped through, unless a link led to it.
  const at = state.openAt === null && isOwn(listKeyOf(run)) ? "end" : state.openAt;
  state.openAt = null;
  if (at !== null) state.shown = state.maxStep;
  setStep(at === null ? 0 : at === "end" ? state.maxStep : at);
  // The record's place in its list, once the list is read; a session the
  // list does not have yet (asked in Live since) has the lists read again.
  syncListNav();
  Promise.resolve(state.list.pending).then(() => {
    if (state.traj !== t || state.mode !== "replay") return;
    syncListNav();
    if (listIndex() < 0) refreshPickers();
  });
}

function setMeta(text) { $("meta-text").textContent = text; $("meta-text").title = text; }

function showChecks(checks) {
  const badge = $("check-badge");
  if (checks && !checks.attribution_exact) {
    badge.classList.remove("hidden");
    badge.textContent = `attribution inexact (${checks.n_unattributed} unattributed)`;
    badge.title = JSON.stringify(checks);
  } else badge.classList.add("hidden");
}

/* ---------------------------------------------------------- transcript */

function assistantParts(content) {
  const think = [...content.matchAll(/<think>([\s\S]*?)<\/think>/g)].map(m => m[1].trim());
  const calls = [...content.matchAll(/<tool_call>([\s\S]*?)<\/tool_call>/g)].map(m => m[1].trim());
  return { think, calls };
}

function questionCard(t) {
  const { base, time } = idParts(t.id);
  const who = !base || base === "adhoc" ? "your question" : esc(base);
  const tier = t.tier && t.tier !== "adhoc" ? ` · tier ${esc(t.tier)}` : "";
  return `<div class="card q" data-step="0">
    <div class="label">${who}${tier}${time ? ` · ${time}` : ""}</div>
    <div class="question">${md(t.question)}</div>${lineage(t)}</div>`;
}

/* A guided record's line of descent: the episode it was rewound from, and
   the episodes rewound from it, each a link to its replay. */
function lineage(t) {
  const link = (x) => `<a href="${epLink(x)}">${esc(epName(x.id))}</a>`;      // named as its lane on the strip is
  const out = [];
  if (t.guide) out.push(`guided · rewound from ${link(t.guide.parent)} at turn ${t.guide.cut_turn}`);
  const kids = t.children || [];
  if (kids.length) out.push(`rewound ${kids.length === 1 ? "once" : kids.length + " times"}: ${kids.map(link).join(", ")}`);
  return out.length ? `<div class="lineage">${out.join(" · ")}</div>` : "";
}

/* Who chose an assistant turn of a guided record: its `guide.human_turns`
   entry for turn `a` (1-based), or undefined for a turn the model generated
   unprompted. */
const humanTurn = (t, a) => ((t.guide && t.guide.human_turns) || []).find(h => h.turn === a);
const nAssistant = (t) => (t.messages || []).filter(m => m.role === "assistant").length;

function pickTag(h) {
  if (!h) return "";
  const share = h.n ? `${h.count} of ${h.n}` : "";
  const text = h.source === "own"
    ? `your own move${h.count ? ` · the model sampled it ${share}` : " · the model did not sample it"}`
    : `your pick · sampled ${share}${h.reasoning === "edited" ? " · reasoning edited" : ""}`;
  return `<div class="pick">${esc(text)}</div>`;
}

/* An observation's text with its node names marked, so a rewind can take a
   click on one. The two line shapes are the tools' own: an edge line
   (kg/serialize.py, render_edge_line) and a find hit (agent/tools.py,
   tool_find). The server decides what a move may name; a mark is only a
   handle. */
const EDGE_LINE = /^(.+?) --\[(.+?)\]--> (.+)$/;
const FOUND_LINE = /^  (.+?)  (\[.*connections\])$/;
const nameMark = (s) => `<span class="nm" data-n="${esc(s)}">${esc(s)}</span>`;
function obsHtml(obs) {
  return (obs || "").split("\n").map(line => {
    let m = EDGE_LINE.exec(line);
    if (m) return `${nameMark(m[1])} --[${esc(m[2])}]--&gt; ${nameMark(m[3])}`;
    m = FOUND_LINE.exec(line);
    if (m) return `  ${nameMark(m[1])}  ${esc(m[2])}`;
    return esc(line);
  }).join("\n");
}

const REWIND_BTN = (step, what) =>
  `<button class="rw-btn" data-rw="${step}" title="rewind: choose ${what} again">↺ rewind</button>`;

/* One tool-call card. `total` is the call count in replay and the announced
   budget while live; the label says which. */
function callCard(k, total, meta, assistant, obs, nNew, live, human) {
  const { think, calls } = assistantParts(assistant || "");
  return `<div class="card${human ? " picked" : ""}" data-step="${k}">
    <div class="label">${live ? `call ${k} · budget ${total}` : `call ${k} of ${total}`}
      <span class="tool-tag tt-${esc(meta.tool || "x")}">${esc(meta.tool || "?")}</span>${meta.ok === false ? ' <span class="err">error</span>' : ""}${REWIND_BTN(k, "this move")}</div>
    ${pickTag(human)}
    ${think.map(x => `<div class="think">${md(x)}</div>`).join("")}
    ${calls.map(x => `<div class="toolcall">${esc(x)}</div>`).join("")}
    <details class="obs"><summary>observation · +${nNew} edges</summary><pre>${obsHtml(obs)}</pre></details>
    <div class="callmeta"><b>+${nNew}</b> new edges · ${meta.cum_edges_seen ?? "?"} seen so far${meta.repeat_of ? " · repeat" : ""}</div>
  </div>`;
}

/* A turn that made no call (malformed or empty), shown at the current step
   with the loop's reminder. */
function noteCard(kind, step, assistant, obs) {
  return `<div class="card note" data-step="${step}">
    <div class="label">${esc(kind)} turn · no call</div>
    ${assistant ? `<div class="toolcall">${esc(assistant)}</div>` : '<div class="think">(empty)</div>'}
    <details class="obs"><summary>reminder</summary><pre>${esc(obs || "")}</pre></details>
  </div>`;
}

/* The stored verdict of a results row: gated_acc, the headline. null means
   the question has no reference answer (an ad-hoc live question has no
   gold); its card is tinted ochre, not red. Nothing is recomputed here. */
function verdict(r) {
  r = r || {};
  return r.gated_acc ?? null;
}

function verdictOf(t) {
  return verdict(t.result);
}

/* The page's words for the stored fields, so no card or tooltip prints a
   field name. `gated_acc` is "correct": the evidence check (the gate,
   agent/gate.py) passed and the answer matches a reference answer (the gold
   answer set). A row's own fields say which half failed. */
const verdictWords = (v) =>
  v === null || v === undefined ? "not scored" : (v ? "✓ correct" : "✗ not correct");
const CORRECT_TIP = "the evidence checks out and the answer matches a reference answer (stored as gated_acc)";
const EVIDENCE_TIP = "the evidence check (the gate): the answer cites at least one edge, every cited edge was returned by a tool, and the answer names a node of a cited edge";
const EVIDENCE_FAILS = {
  no_citation: "the answer cites no edge",
  hallucinated_citation: "it cites an edge no tool returned",
  answer_not_in_cited: "the answer names no node of a cited edge",
};
const DECLINED = "voluntary_abstention";

/* [class, words, tooltip] of the answer card's pill. No stored verdict has
   two causes: a question with no reference answer, and a run whose rows
   carry none. */
function verdictPill(v, res, graded) {
  if (v === null) return graded
    ? ["none", "not scored", "this run stores no verdict for this answer"]
    : ["none", "no reference answer", "this question is not from the benchmark, so only the evidence is checked"];
  if (v) return ["ok", "✓ correct", CORRECT_TIP];
  if (res.gate_reason === DECLINED) return ["bad", "✗ no answer", "the model declined to answer"];
  if (res.em_claim === true && res.gate_pass === false)
    return ["bad", "✗ unsupported", "the answer matches a reference answer, but its evidence fails the check"];
  if (res.em_claim === false && res.gate_pass === true)
    return ["bad", "✗ wrong answer", "the evidence checks out, but the answer matches no reference answer"];
  return ["bad", "✗ not correct", "correct means: " + CORRECT_TIP];
}

/* The reference answers a benchmark question accepts, against the stored
   answer rule (em_claim). A question can accept several: the card names the
   first and counts the rest, and the tooltip lists them. */
function referenceLine(t, res) {
  if (!t.gold_answer)
    return '<div class="check none">No reference answer: only the evidence is checked</div>';
  const all = t.kb_answer_set || [];
  const others = Math.max(0, all.length - 1);
  const m = res.em_claim;
  const words = m === true ? (others ? "✓ Matches a reference answer" : "✓ Matches the reference answer")
    : m === false ? (others ? "✗ Matches no reference answer" : "✗ Does not match the reference answer")
    : "Reference answer";
  const more = others
    ? `<span title="${esc(all.join(" · "))}">, or ${others} other${others === 1 ? "" : "s"}</span>` : "";
  return `<div class="check ${m === true ? "ok" : m === false ? "bad" : "none"}">${words}: <b>${esc(t.gold_answer)}</b>${more}</div>`;
}

function evidenceLine(res) {
  if (res.gate_reason === undefined) return "";
  if (res.gate_pass)
    return `<div class="check ok" title="${EVIDENCE_TIP}">✓ Evidence checks out: every cited edge was returned by a tool</div>`;
  if (res.gate_reason === DECLINED)
    return '<div class="check none">The model declined to answer, so its evidence is not checked</div>';
  return `<div class="check bad" title="${EVIDENCE_TIP}">✗ Evidence fails the check: ${esc(EVIDENCE_FAILS[res.gate_reason] || res.gate_reason)}</div>`;
}

function answerCard(t) {
  const cited = t.cited_edges || [];
  const res = t.result || {};
  const v = verdictOf(t);
  const cls = v === null ? "ungraded" : (v ? "" : "wrong");
  const [pillCls, pill, pillTip] = verdictPill(v, res, !!t.gold_answer);
  const human = humanTurn(t, nAssistant(t));
  return `<div class="card answer ${cls}${human ? " picked" : ""}" data-step="${t.calls.length + 1}">
    <div class="label"><span>final answer${t.status && t.status !== "answered" ? ` · ${esc(t.status)}` : ""}</span><span class="verdict ${pillCls}" title="${esc(pillTip)}">${pill}</span>${REWIND_BTN("final", "the final answer")}</div>
    ${pickTag(human)}
    <div class="final${isLong(t.answer) ? " long" : ""}">${prose(t.answer || "(none)")}</div>
    ${referenceLine(t, res)}
    ${evidenceLine(res)}
    <div class="cites">${cited.map(e =>
      `<div class="${e.in_seen ? "ok" : "bad"}">${e.in_seen ? "✓" : "✗ never returned by a tool:"} ${esc(e.source)} —[${esc(e.relation)}]→ ${esc(e.target)}</div>`).join("") || "<span class='nocite'>no cited edges</span>"}</div>
    ${feedbackRow(t)}
  </div>`;
}

/* The viewer's verdict on the final answer. Only an episode of this app's
   own live or guided run takes one (the server sends `feedback` for those,
   null until there is a verdict); a second click on the lit button
   withdraws it. The row is updated in place, never rebuilt, so a note being
   typed keeps its text and its focus. */
function feedbackRow(t) {
  if (!("feedback" in t)) return "";
  const fb = t.feedback, liked = fb ? fb.liked : null;
  return `<div class="fb">
    <button class="fb-btn${liked === true ? " on" : ""}" data-fb="up" title="a good answer">👍<span>Good</span></button>
    <button class="fb-btn${liked === false ? " on" : ""}" data-fb="down" title="not a good answer">👎<span>Not good</span></button>
    <span class="fb-saved" aria-live="polite"></span>
    <input class="fb-note${liked === null ? " hidden" : ""}" maxlength="500" spellcheck="false"
           placeholder="Why? (optional)" value="${esc((fb && fb.note) || "")}">
  </div>`;
}

/* A rewind that stops or fails leaves nothing stored: a link back to the
   episode it was rewound from. */
function backLink(t) {
  const from = t && t.guide && t.guide.parent;
  return from ? `<div class="lineage"><a href="#replay/${encodeURIComponent(from.run)}/${encodeURIComponent(from.id)}">back to the episode it was rewound from</a></div>` : "";
}

function stoppedCard(t) {
  return `<div class="card note" data-step="${t.calls.length}">
    <div class="label">stopped · after ${plural(t.calls.length, "call")} · nothing saved</div>${backLink(t)}</div>`;
}

/* The header every observation starts with (agent/prompts.py,
   OBSERVATION_HEADER_RE): the call number, the budget and the tool. */
const OBS_HEAD = /OBSERVATION \(call (\d+)\/\d+, \w+\):/;

/* The cards of every assistant turn but a final answer. `partial` is a
   record with no final turn yet (the turns a rewind keeps); `live` labels a
   call against the budget, as a streaming episode does. */
function turnCards(t, partial, live) {
  const cards = [];
  // Each assistant turn is paired with the call number in the header of the
  // observation after it, not with its position: a malformed or empty turn
  // gets a reminder and no call record. A turn whose reply has no header
  // made no call and is shown as a note.
  let k = 0, a = 0;
  const msgs = t.messages || [];
  for (let i = 0; i < msgs.length; i++) {
    const m = msgs[i];
    if (m.role !== "assistant") continue;
    a += 1;
    const isLast = !msgs.slice(i + 1).some(x => x.role === "assistant");
    if (isLast && !partial) break;           // final answer gets its own card
    const obs = msgs[i + 1] && msgs[i + 1].role === "user" ? msgs[i + 1].content : "";
    const head = OBS_HEAD.exec(obs);
    if (!head) {
      cards.push(noteCard(m.content ? "malformed" : "empty", k, m.content, obs));
      continue;
    }
    k = +head[1];
    cards.push(callCard(k, live ? t.max_turns : t.calls.length, t.calls[k - 1] || {}, m.content, obs,
                        (t.turn_edges[k - 1] || []).length, live, humanTurn(t, a)));
  }
  return cards;
}

function buildTranscript(t) {
  $("transcript").innerHTML = [questionCard(t), ...turnCards(t, false, false), answerCard(t)].join("");
}

/* ------------------------------------------------------------ scrubber */

/* The strip under the panes is the session's tree. A session is the model's
   own episode and every episode rewound from it. Each is a lane over one
   axis of steps, and a lane begins where its turns stop being another's, so
   what two episodes share is drawn once. The episode on view is one path
   through the tree, lit, and the strip scrubs along it; a click on another
   lane opens that lane's episode at that step. A diamond marks a point where
   a rewind sampled the model's turn (filled where an episode was run from
   it) and opens what was sampled there. An episode never rewound is a strip
   of one lane.

   The server reads the tree off the log and lays it out (app/guide.py,
   session_tree); here it is only drawn. `state.tree` is the tree of the
   record on screen. An episode still streaming is not stored yet: it gets a
   lane from what has arrived, hung where its rewind was made. */

const TOOL_SEG = (tool) => (["find", "expand", "connect"].includes(tool) ? tool : "find");
const finalSeg = (v) => (v === null || v === undefined ? "seg-q" : (v ? "seg-final-ok" : "seg-final-bad"));
const sameEp = (a, b) => !!a && !!b && a.run === b.run && a.id === b.id;
const epLink = (e) => `#replay/${encodeURIComponent(e.run)}/${encodeURIComponent(e.id)}`;
/* An episode's name on the strip: the time of day in its id, to the
   second. */
const epName = (id) => { const m = /--\d{8}-(\d{2})(\d{2})(\d{2})$/.exec(id || ""); return m ? `${m[1]}:${m[2]}:${m[3]}` : (id || ""); };
const verdictMark = (v) => (v === null || v === undefined ? "" : (v ? "✓" : "✗"));

/* Whose lane each step of an episode lies on: path[s] is the episode that
   holds step s of episode `i` (the question is step 0). */
function treePath(eps, i, memo) {
  if (memo[i]) return memo[i];
  const e = eps[i];
  const p = e.fork ? treePath(eps, e.fork.from, memo).slice(0, e.fork.step) : [];
  for (let s = e.fork ? e.fork.step : 0; s <= e.tools.length + 1; s++) p[s] = i;
  return (memo[i] = p);
}

/* The steps of the episode on screen a person chose, from its guide block. */
function humanSteps(t) {
  return ((t.guide && t.guide.human_turns) || []).map(h => {
    const k = t.calls.findIndex(c => c.turn === h.turn);
    return k >= 0 ? k + 1 : (state.hasFinal && h.turn === nAssistant(t) ? t.calls.length + 1 : null);
  }).filter(x => x !== null);
}

/* What the strip draws for the episode on screen: the lanes, the path of
   that episode through them (`cur[s]` is the lane step s lies on), and the
   points a rewind sampled. */
function stripModel(t) {
  const eps = state.tree ? state.tree.episodes : [], memo = {};
  const tail = state.hasFinal ? null : streaming() ? "live" : state.stopped ? "stopped" : null;
  // The lane of an episode the tree does not hold: one streaming, stopped or
  // failed, or one that has just ended and is not read back yet.
  const own = (from, start, row) => ({
    ep: -1, row, from, start, tools: t.calls.map(c => c.tool), echo: 0, human: [],
    final: state.hasFinal ? finalSeg(verdictOf(t)) : null, tail, name: epName(t.id) });
  const me = state.hasFinal && state.src ? eps.findIndex(e => sameEp(e, state.src)) : -1;
  const parent = me < 0 && t.guide && t.guide.parent ? eps.findIndex(e => sameEp(e, t.guide.parent)) : -1;
  if (me < 0 && parent < 0) {
    const lane = own(null, 0, 0);
    return { lanes: [lane], cur: Array(t.calls.length + 2).fill(0), me: 0, human: new Set(humanSteps(t)), states: [] };
  }
  const lanes = eps.map((e, i) => ({
    ep: i, row: e.row, from: e.fork ? e.fork.from : null, start: e.fork ? e.fork.step : 0,
    tools: e.tools, echo: e.fork ? e.fork.echo : 0, twin: !!(e.fork && e.fork.identical),
    human: e.human || [], final: finalSeg(e.gated_acc), tail: null, name: epName(e.id), e }));
  let cur, at = me, human;
  if (me >= 0) { cur = treePath(eps, me, memo); human = new Set(eps[me].human || []); }
  else {
    // Hung on the lane that holds the last turn it keeps, under that lane
    // and all that already hangs from it: where the stored tree will put it.
    const kept = Math.min(t.kept === undefined ? t.calls.length : t.kept, t.calls.length);
    const pp = treePath(eps, parent, memo), from = pp[kept] === undefined ? parent : pp[kept];
    const under = (i) => { let j = i; while (j !== null && j !== from) j = eps[j].fork ? eps[j].fork.from : null; return j === from; };
    const row = Math.max(...eps.filter((_, i) => under(i)).map(e => e.row)) + 1;
    lanes.forEach(L => { if (L.row >= row) L.row += 1; });
    at = lanes.push(own(from, kept + 1, row)) - 1;
    cur = pp.slice(0, kept + 1);
    for (let s = kept + 1; s <= t.calls.length + 1; s++) cur[s] = at;
    human = new Set(humanSteps(t));
  }
  // Panels by the point they sampled; several can share one.
  const states = [];
  ((state.tree && state.tree.panels) || []).forEach(p => {
    let st = states.find(x => x.state === p.state);
    if (!st) states.push(st = { state: p.state, on: p.on, step: p.step, panels: [], ran: false });
    st.panels.push(p);
    if (p.choices.some(c => c.episode !== null)) st.ran = true;
  });
  return { lanes, cur, me: at, human, states };
}

function clearScrubber() {
  const seg = $("scrub-seg");
  seg.innerHTML = ""; seg.className = ""; seg.style.removeProperty("--cols");
  state.strip = null;
  hideSamples();
}

function buildScrubber(t) {
  const seg = $("scrub-seg"), m = state.strip = stripModel(t);
  const multi = m.lanes.length > 1, parts = [];
  const rowOf = (li) => m.lanes[li].row + 1;
  let cols = 1;
  m.lanes.forEach((L, li) => {
    const n = L.tools.length, row = rowOf(li), mine = li === m.me;
    const at = (s) => `data-lane="${li}" style="grid-row:${row};grid-column:${s + 1}"`;
    const on = (s) => m.cur[s] === li;
    const picked = (s) => (on(s) ? m.human.has(s) : s >= L.start && L.human.includes(s));
    const echo = (s) => s >= L.start && s < L.start + L.echo;
    const cls = (s) => `${on(s) ? " on" : ""}${echo(s) ? " echo" : ""}${picked(s) ? " picked" : ""}`;
    // What a hover says: the step, then what sets this segment apart.
    const more = (s) => (on(s) ? "" : ` · episode ${L.name}`) +
      (echo(s) ? (L.twin ? " · the same turn as on the lane it left" : " · the same move as on the lane it left, in other words") : "") +
      (picked(s) ? " · chosen by a person" : "") + (on(s) ? "" : " — click to open this episode here");
    if (L.start === 0) parts.push(`<div class="seg seg-q${cls(0)}" data-step="0" ${at(0)} title="question"></div>`);
    for (let s = Math.max(1, L.start); s <= n; s++) {
      const tool = L.tools[s - 1];
      parts.push(`<div class="seg seg-${TOOL_SEG(tool)}${cls(s)}" data-step="${s}" ${at(s)} title="call ${s}: ${esc(tool || "?")}${esc(more(s))}"></div>`);
    }
    let end = n;
    if (L.final) {
      end = n + 1;
      const v = verdictWords(L.final === "seg-q" ? null : L.final === "seg-final-ok");
      parts.push(`<div class="seg ${L.final}${cls(end)}" data-step="${end}" ${at(end)} title="final answer · ${v}${esc(more(end))}"></div>`);
    } else if (L.tail) {
      end = n + 1;
      parts.push(L.tail === "live" ? `<div class="seg seg-live" ${at(end)} title="generating…"></div>`
                                   : `<div class="seg seg-stopped" ${at(end)} title="stopped"></div>`);
    }
    cols = Math.max(cols, end + 1);
    if (L.from !== null) parts.push(
      `<i class="fork${on(L.start) ? " on" : ""}" style="grid-row:${rowOf(L.from)} / ${row + 1};grid-column:${L.start + 1}"></i>`);
    if (multi) {
      const e = L.e || {};
      const thumb = e.liked === true ? " 👍" : e.liked === false ? " 👎" : "";
      const tip = L.ep < 0 ? (L.tail === "live" ? "running now" : "not stored")
        : `${e.guided ? "a rewind" : "the model's own episode"} · ${n} calls · ${verdictWords(e.gated_acc)}` +
          `${e.liked === true ? " · liked" : e.liked === false ? " · disliked" : ""}${e.note ? ` · “${e.note}”` : ""}` +
          (mine ? "" : " — click to open it on its answer");
      parts.push(`<span class="lane-tag${mine ? " on" : ""}" ${at(end + 1)} title="${esc(tip)}">${esc(L.name)}${thumb}</span>`);
    }
  });
  m.states.forEach(st => {
    const k = st.panels.length;
    parts.push(`<button class="pstate${st.ran ? " ran" : ""}" data-state="${st.state}" style="grid-row:${rowOf(st.on)};grid-column:${st.step + 1}"
      title="the model's turn here was sampled${k > 1 ? ` in ${k} rewinds` : ""}${st.ran ? ", and an episode run from a pick" : ", and nothing run from it"} — click to see what it does here"></button>`);
  });
  seg.style.setProperty("--cols", cols);
  seg.className = `${multi ? "tree" : ""}${cols > 42 ? " dense" : ""}`;   // a long budget is a bar, not buttons
  seg.innerHTML = parts.join("");
  updateScrubber();
}

function updateScrubber() {
  document.querySelectorAll("#scrub-seg .seg").forEach(el => {
    const s = +el.dataset.step, on = el.classList.contains("on");
    el.classList.toggle("played", on && s < state.step);
    el.classList.toggle("current", on && s === state.step);
  });
  // A tree with more lanes than the strip is tall: the step on view stays in sight.
  const box = $("scrub-seg"), cur = box.querySelector(".seg.current");
  if (cur && box.scrollHeight > box.clientHeight + 1) {
    const b = box.getBoundingClientRect(), r = cur.getBoundingClientRect();
    if (r.top < b.top + 2) box.scrollTop -= b.top - r.top + 6;
    else if (r.bottom > b.bottom - 2) box.scrollTop += r.bottom - b.bottom + 6;
  }
}

/* The tree of the record on screen, read again: after an episode has been
   stored, a rewind sampled, a verdict given, or a visit to the other view. */
async function refreshTree() {
  const src = state.src, t = state.traj, ep = state.epoch;
  if (!src || !t) return;
  let tree;
  try { tree = await jget(`/api/sessions/${encodeURIComponent(src.run)}/${encodeURIComponent(src.id)}`); }
  catch (_) { return; }
  if (ep !== state.epoch || state.traj !== t || !sameEp(state.src, src)) return;
  state.tree = tree;
  buildScrubber(t);
  updateScrubber();
}

/* Open a stored record in Replay at a step: a step number, or "end" for its
   answer. The address changes, so the browser's back button returns. */
function openEpisode(ep, at) {
  state.openAt = at;
  hideSamples();
  if (epLink(ep) !== location.hash) { location.hash = epLink(ep); return; }
  // The address names it already (a stopped rewind keeps its parent's link):
  // no change of hash to act on.
  if (state.mode !== "replay") setMode("replay", { want: parseReplayHash() });
  else route(parseReplayHash());
}

/* A click on the strip: a step of the episode on view, a step or the name
   of another lane's episode, or a sampled point. */
$("scrub-seg").addEventListener("click", (e) => {
  const m = state.strip;
  if (!m) return;
  const st = e.target.closest(".pstate");
  if (st) { e.stopPropagation(); return showSamples(st); }
  const tag = e.target.closest(".lane-tag"), seg = e.target.closest(".seg[data-step]");
  const el = tag || seg;
  if (!el) return;
  const L = m.lanes[+el.dataset.lane];
  if (seg && seg.classList.contains("on")) return goStep(+seg.dataset.step);
  if (+el.dataset.lane === m.me) return goStep(state.maxStep);
  if (L && L.e) openEpisode(L.e, seg ? +seg.dataset.step : "end");
});

/* ------------------------------------------------- what a rewind sampled */

/* A point of the tree a rewind sampled, read back from the log: each time
   the model's turn there was sampled, the moves it made and how often, what
   was picked, and the episode that came of the pick. Nothing here asks the
   model. */
function showSamples(el) {
  const m = state.strip, st = m && m.states.find(x => String(x.state) === el.dataset.state);
  const box = $("samples");
  if (!st) return;
  if (!box.classList.contains("hidden") && box.dataset.state === el.dataset.state) return hideSamples();
  const eps = state.tree.episodes;
  const where = st.step === 1 ? "The model's first turn" : `The model's turn after call ${st.step - 1}`;
  const k = st.panels.length;
  box.innerHTML = `<div class="sp-title"><span>${where}</span><button class="sp-close" title="close (Esc)">✕</button></div>
    <div class="sp-sub">Sampled in ${k === 1 ? "one rewind" : k + " rewinds"}, as logged. A move's count is how many of the samples made it; click a move for the reasoning it came with.</div>
    ${st.panels.map(p => samplePanel(p, eps)).join("")}`;
  box.dataset.state = el.dataset.state;
  box.classList.remove("hidden");
  // Over the strip, by the diamond, inside the window.
  const r = el.getBoundingClientRect(), foot = document.querySelector("footer").getBoundingClientRect();
  box.style.bottom = `${window.innerHeight - foot.top + 8}px`;
  box.style.left = `${Math.max(12, Math.min(r.left - 28, window.innerWidth - box.offsetWidth - 12))}px`;
  document.querySelectorAll("#scrub-seg .pstate").forEach(x => x.classList.toggle("open", x === el));
}

function hideSamples() {
  $("samples").classList.add("hidden");
  document.querySelectorAll("#scrub-seg .pstate.open").forEach(x => x.classList.remove("open"));
}

function samplePanel(p, eps) {
  const clock = (p.at || "").slice(11, 19);
  const short = p.complete === false ? ` (stopped at ${p.n} of ${p.n_target})` : "";
  const rows = p.moves.map(mv => {
    const tag = mv.kind === "call" ? mv.tool : mv.kind;
    const took = p.choices.some(c => c.source === "sampled" && c.move && c.move.key === mv.key);
    return `<details class="sp-move${took ? " picked" : ""}${mv.kind === "none" ? " dead" : ""}">
      <summary><span class="tool-tag tt-${esc(tag)}">${esc(tag)}</span>
        <span class="rw-args${mv.kind === "answer" && !mv.node ? " wordy" : ""}" title="${esc(moveText(mv))}">${esc(moveText(mv))}</span>
        <span class="rw-meta">${took ? '<span class="sp-took">picked</span>' : ""}${moveMeta(mv, p)}</span></summary>
      <div class="sp-why">${mv.reasoning ? md(mv.reasoning) : "(no reasoning)"}</div></details>`;
  }).join("");
  const outs = p.choices.map(c => {
    const child = c.episode === null ? null : eps[c.episode];
    const went = child
      ? `ran on as <a class="sp-go" data-ep="${c.episode}" href="${epLink(child)}">${esc(epName(child.id))} ${verdictMark(child.gated_acc)}</a>`
      : "the run was stopped, and nothing stored";
    const share = c.n ? (c.count ? `sampled ${c.count} of ${c.n}` : `never sampled in ${c.n}`) : "";
    const what = c.source === "own"
      ? `A move of the viewer's own: <b>${esc(c.move && c.move.kind === "call" ? `${c.move.tool} ` : "")}${esc(moveText(c.move || {}))}</b> · ${share}`
      : `Picked <b>${esc(moveText(c.move || {}))}</b> · ${share}${c.reasoning === "edited" ? " · reasoning edited" : ""}`;
    return `<div class="sp-out">${what} · ${went}${c.text ? `<div class="sp-why you">${md(c.text)}</div>` : ""}</div>`;
  }).join("") || '<div class="sp-out none">Nothing was picked here.</div>';
  return `<div class="sp">
    <div class="sp-head">${esc(clock)} · ${p.n} sample${p.n === 1 ? "" : "s"}${short} at temperature ${p.temperature} · on episode ${esc(epName(eps[p.episode].id))}</div>
    <div class="sp-rows">${rows}</div>${outs}</div>`;
}

$("samples").addEventListener("click", (e) => {
  e.stopPropagation();
  if (e.target.closest(".sp-close")) return hideSamples();
  const go = e.target.closest(".sp-go");
  if (!go || !state.tree) return;
  e.preventDefault();
  const child = state.tree.episodes[+go.dataset.ep];
  // On the turn that was picked, the first of its own.
  if (child) openEpisode(child, child.cut_step || "end");
});

/* --------------------------------------------------------------- graph */

/* Cytoscape element id, and the key the highlight sets join on. It is the
   raw strings, not the scorer's canonical key (kg.serialize.edge_key, which
   the server uses for in_seen): only highlighting depends on it, never a
   verdict. */
const eid = (e) => `${e.source}␟${e.relation}␟${e.target}`;

/* Elements for one batch of traverse edges at `step`. An endpoint is added
   the first time an edge names it: a map node at the map's place and size,
   revealed at this step; a name the map does not hold (no map loaded, a
   node off a capped map, or a cited name that is not in the graph) around
   the point resetTraverse chose, the traverse's centroid or the map's
   centre while there is none. */
function traverseEls(edges, step, halluc) {
  const g = state.gctx;
  const els = [];
  const ensureNode = (name) => {
    if (g.placed.has(name)) return;
    g.placed.add(name);
    const i = bd.at.get(name);
    const data = { id: name, label: name, step,
                   anchor: name.toLowerCase() === g.anchor ? 1 : 0,
                   answer: g.answers.has(name.toLowerCase()) ? 1 : 0 };
    if (i !== undefined) {
      // A map node that is only the end of a cited edge never seen is not
      // revealed by it: it stays a grey map node.
      els.push({ data: { ...data, s: bd.r[i] * 2, step: halluc ? 0 : step },
                 position: { x: bd.x[i], y: bd.y[i] }, classes: "bg", grabbable: false });
      return;
    }
    g.stray += 1;
    els.push({ data: { ...data, s: 8, stray: 1 },
               position: { x: g.cx + 260 * Math.cos(g.stray * 2.4), y: g.cy0 + 260 * Math.sin(g.stray * 2.4) },
               classes: "bg", grabbable: false });
  };
  edges.forEach(e => {
    ensureNode(e.source); ensureNode(e.target);
    if (halluc) {
      els.push({ classes: "hid off",
                 data: { id: "h:" + eid(e), source: e.source, target: e.target,
                         label: e.relation, step, halluc: 1 } });
    } else {
      els.push({ classes: "hid",     // born hidden: no first-paint flash
                 data: { id: eid(e), source: e.source, target: e.target,
                         label: e.relation, step,
                         gold: g.goldKeys.has(eid(e)) ? 1 : 0, cited: 0 } });
    }
  });
  return els;
}

function addTraverse(step, edges) { if (state.cy) { state.cy.add(traverseEls(edges, step, false)); bdOwn(); } }
function addHalluc(edges) { if (state.cy) { state.cy.add(traverseEls(edges, state.maxStep, true)); bdOwn(); } }
function markCited(edges) {
  if (!state.cy) return;
  edges.forEach(e => { const el = state.cy.getElementById(eid(e)); if (el.length) el.data("cited", 1); });
}

/* The map for a graph, or the same one if it is already up: the backdrop is
   built once and every episode draws on top. `keepView` leaves the camera
   where it is (a rewind carries on from the view its move was picked in).
   False if the viewer changed view while the map loaded: it is then not
   this caller's to draw on. */
async function prepareGraph(t, fp, run, keepView) {
  if (!state.cy || state.bgFp !== fp) {
    const ep = state.epoch;
    showLoading("loading the knowledge-graph map…");
    // The run names its own graph file; the server also tries every
    // registered substrate's.
    const url = `/api/graph/${encodeURIComponent(fp)}` + (run ? `?run=${run}` : "");
    const bg = fp ? await jget(url).catch(() => null) : null;
    if (ep !== state.epoch) return false;
    buildMap(bg, fp);
    keepView = false;
  }
  resetTraverse(t, keepView);
  return true;
}

/* ------------------------------------------------------------- backdrop */

/* The grey map under the traverse, on a canvas of its own, so that a
   camera move does not redraw the whole graph. The map's edges are drawn
   once into a bitmap that each frame only places under Cytoscape's view,
   and its nodes are one filled path a frame. When the view comes to rest
   zoomed in past the bitmap's resolution, the edges in view are drawn
   again from their coordinates, sharp. Cytoscape holds the nodes an
   episode touches, and the backdrop leaves those out (`own`). */
const nodeSize = (s) => Math.max(12, Math.min(22, s));
const BMP_MAX = 2400;      // the edge bitmap's long side, in pixels
const GRID = 96;           // the hover grid's cell, in map units
const bd = { canvas: $("backdrop"), ctx: null, dpr: 1, n: 0, x: null, y: null, r: null, ids: [],
             at: new Map(), own: null, edges: null, ext: null, bmp: null, scale: 1,
             grid: new Map(), key: "", timer: 0, veiled: false };

function bdBuild(bg) {
  const N = bg ? bg.nodes : [], n = N.length;
  Object.assign(bd, { n, x: new Float32Array(n), y: new Float32Array(n), r: new Float32Array(n),
                      ids: N.map(v => v.id), at: new Map(), own: new Uint8Array(n),
                      edges: null, ext: null, bmp: null, grid: new Map(), key: "" });
  if (!n) return bdResize();
  let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
  N.forEach((v, i) => {
    const r = nodeSize(v.s) / 2;
    bd.x[i] = v.x; bd.y[i] = v.y; bd.r[i] = r; bd.at.set(v.id, i);
    x1 = Math.min(x1, v.x - r); y1 = Math.min(y1, v.y - r);
    x2 = Math.max(x2, v.x + r); y2 = Math.max(y2, v.y + r);
    const cell = `${Math.floor(v.x / GRID)},${Math.floor(v.y / GRID)}`;
    if (!bd.grid.has(cell)) bd.grid.set(cell, []);
    bd.grid.get(cell).push(i);
  });
  bd.ext = { x1, y1, x2, y2, w: x2 - x1, h: y2 - y1 };
  const E = bg.edges, m = E.length;
  bd.edges = { a: new Uint32Array(m), b: new Uint32Array(m), inter: new Uint8Array(m) };
  E.forEach(([a, b], i) => {
    bd.edges.a[i] = a; bd.edges.b[i] = b; bd.edges.inter[i] = N[a].c !== N[b].c ? 1 : 0; });
  bd.scale = Math.min(1, BMP_MAX / Math.max(bd.ext.w, bd.ext.h));
  const c = document.createElement("canvas");
  c.width = Math.ceil(bd.ext.w * bd.scale); c.height = Math.ceil(bd.ext.h * bd.scale);
  const ctx = c.getContext("2d");
  ctx.setTransform(bd.scale, 0, 0, bd.scale, -x1 * bd.scale, -y1 * bd.scale);
  bdEdges(ctx, null);
  bd.bmp = c;
  bdResize();
}

/* The map's edges onto `ctx`, in map coordinates: those between
   communities first and fainter. Each is its own stroke, so that where
   edges cross the lines add up, as the clusters do. `v` is the box in view;
   an edge wholly to one side of it is skipped. */
function bdEdges(ctx, v) {
  const { a, b, inter } = bd.edges, X = bd.x, Y = bd.y;
  for (const pass of [1, 0]) {
    ctx.lineWidth = pass ? 0.6 : 1;
    ctx.strokeStyle = pass ? P.mapInter : P.mapEdge;
    ctx.globalAlpha = pass ? 0.45 : 0.8;
    for (let i = 0; i < a.length; i++) {
      if (inter[i] !== pass) continue;
      const x1 = X[a[i]], y1 = Y[a[i]], x2 = X[b[i]], y2 = Y[b[i]];
      if (v && ((x1 < v.x1 && x2 < v.x1) || (x1 > v.x2 && x2 > v.x2) ||
                (y1 < v.y1 && y2 < v.y1) || (y1 > v.y2 && y2 > v.y2))) continue;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
}

/* Draw the backdrop under Cytoscape's current view: the edge bitmap placed
   and scaled, or with `sharp` the edges in view from their coordinates,
   then the nodes Cytoscape does not hold. */
function bdDraw(sharp) {
  const cy = state.cy, c = bd.canvas, ctx = bd.ctx;
  if (!ctx) return;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, c.width, c.height);
  if (!cy || !bd.n) return;
  const z = cy.zoom(), pan = cy.pan(), k = bd.dpr;
  ctx.setTransform(z * k, 0, 0, z * k, pan.x * k, pan.y * k);
  const v = { x1: -pan.x / z, y1: -pan.y / z, x2: (c.width / k - pan.x) / z, y2: (c.height / k - pan.y) / z };
  if (sharp) bdEdges(ctx, v);
  else ctx.drawImage(bd.bmp, bd.ext.x1, bd.ext.y1, bd.bmp.width / bd.scale, bd.bmp.height / bd.scale);
  const X = bd.x, Y = bd.y, R = bd.r, own = bd.own;
  ctx.globalAlpha = 0.8; ctx.fillStyle = P.mapNode;
  ctx.beginPath();
  for (let i = 0; i < bd.n; i++) {
    const x = X[i], y = Y[i], r = R[i];
    if (own[i] || x + r < v.x1 || x - r > v.x2 || y + r < v.y1 || y - r > v.y2) continue;
    ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, 6.2832);
  }
  ctx.fill();
  ctx.globalAlpha = 1;
}

/* Redraw the backdrop if Cytoscape's view has changed since it was drawn.
   It runs on Cytoscape's own `render` event, so the two layers move in the
   same frame. */
function bdSync() {
  const cy = state.cy;
  if (!cy || !bd.ctx) return;
  const z = cy.zoom(), p = cy.pan();
  const key = `${z}|${p.x}|${p.y}|${bd.canvas.width}|${bd.canvas.height}`;
  if (key === bd.key) return;
  bd.key = key;
  bdDraw(false);
  clearTimeout(bd.timer);
  if (bd.n && z * bd.dpr > bd.scale * 1.15)
    bd.timer = setTimeout(() => { if (bd.key === key) bdDraw(true); }, 140);
}

/* Size the backdrop's canvas to its pane, at the screen's pixel density. */
function bdResize() {
  const c = bd.canvas;
  bd.dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(c.clientWidth * bd.dpr), h = Math.round(c.clientHeight * bd.dpr);
  if (!bd.ctx || c.width !== w || c.height !== h) {
    c.width = w; c.height = h;
    bd.ctx = c.getContext("2d");
    bd.ctx.imageSmoothingQuality = "high";
  }
  bd.key = "";
  bdSync();
}

/* Tell the backdrop which map nodes Cytoscape now holds, so that each node
   is drawn once. */
function bdOwn() {
  if (!bd.n) return;
  bd.own.fill(0);
  if (state.cy) state.cy.nodes().forEach(n => { const i = bd.at.get(n.id()); if (i !== undefined) bd.own[i] = 1; });
  bd.key = "";
  bdSync();
}

/* The map node under a point (map coordinates), or -1: the nearest whose
   disc, grown by `slack`, holds the point. A node Cytoscape holds is its
   own to report. */
function bdHit(x, y, slack) {
  let best = -1, bestD = Infinity;
  const cx = Math.floor(x / GRID), cy0 = Math.floor(y / GRID);
  for (let i = cx - 1; i <= cx + 1; i++) for (let j = cy0 - 1; j <= cy0 + 1; j++) {
    for (const k of bd.grid.get(`${i},${j}`) || []) {
      if (bd.own[k]) continue;
      const d = Math.hypot(bd.x[k] - x, bd.y[k] - y);
      if (d <= bd.r[k] + slack && d < bestD) { best = k; bestD = d; }
    }
  }
  return best;
}

/* Hover: a node's name, a traverse edge's relation. */
function showTip(text, x, y) {
  const tip = $("tip");
  tip.textContent = text;
  tip.style.left = x + "px"; tip.style.top = y + "px";
  tip.classList.remove("hidden");
}
function hideTip() { $("tip").classList.add("hidden"); }
$("cy").addEventListener("mousemove", (e) => {
  if (!state.cy || !bd.n || state.hover) return;
  if (bd.veiled || e.buttons) return hideTip();
  const box = $("cy").getBoundingClientRect(), z = state.cy.zoom(), p = state.cy.pan();
  const i = bdHit((e.clientX - box.left - p.x) / z, (e.clientY - box.top - p.y) / z, 3 / z);
  if (i < 0) hideTip(); else showTip(bd.ids[i], bd.x[i] * z + p.x, bd.y[i] * z + p.y);
});
$("cy").addEventListener("mouseleave", () => { if (!state.hover) hideTip(); });

/* ------------------------------------------------------------- traverse */

function buildMap(bg, fp) {
  if (state.cy) { state.cy.destroy(); state.cy = null; }
  state.bg = bg; state.bgFp = fp;
  bdBuild(bg);
  state.cy = cytoscape({
    container: $("cy"),
    elements: [],
    layout: { name: "preset" },      // positions come from the server; nothing moves
    style: [
      { selector: "node.bg", style: {
          // A node of the episode that is not revealed yet looks as the
          // backdrop draws a map node. Cytoscape parses only 3- and 6-digit
          // hex colours; alpha goes in opacity.
          "background-color": P.mapNode, "background-opacity": 0.8,
          "width": "data(s)", "height": "data(s)",
          "z-compound-depth": "bottom",
          "label": "" } },
      { selector: "node.active", style: {
          "background-color": P.active,
          "underlay-color": P.active, "underlay-opacity": 0.14,
          "underlay-padding": 5,
          "label": "", "z-index": 9, "z-compound-depth": "top",
          "transition-property": "background-color",
          "transition-duration": "250ms" } },
      { selector: "node.backbone", style: {
          "shape": "diamond",
          "background-color": P.backbone,
          "border-width": 3, "border-color": P.teal,
          "underlay-color": P.teal, "underlay-opacity": 0.14,
          "underlay-padding": 7, "z-index": 11 } },
      { selector: "edge.route-e", style: {
          "curve-style": "unbundled-bezier",
          "control-point-distances": 130, "control-point-weights": 0.5,
          "line-color": P.route, "width": 2, "opacity": 0.85,
          "target-arrow-shape": "triangle", "target-arrow-color": P.routeArrow,
          "mid-target-arrow-shape": "triangle", "mid-target-arrow-color": P.routeArrow,
          "arrow-scale": 2.6, "label": "",
          "z-index": 12, "z-compound-depth": "top", "events": "no" } },
      { selector: "node.active.lab, node.chosen", style: {
          "label": "data(label)", "color": P.labelText, "font-size": 10.5,
          "text-wrap": "ellipsis", "text-max-width": 140,
          "text-background-color": P.labelBg, "text-background-opacity": 0.88,
          "text-background-padding": 3, "text-background-shape": "roundrectangle",
          "text-valign": "bottom", "text-margin-y": 5, "z-index": 10 } },
      // A rewind's pick: a seen node the episode has not expanded yet, and
      // the node or nodes the viewer's own move names.
      { selector: "node.frontier", style: {
          "border-width": 2, "border-style": "dashed", "border-color": P.fresh } },
      { selector: "node.chosen", style: {
          "border-width": 4, "border-style": "solid", "border-color": P.you,
          "underlay-color": P.you, "underlay-opacity": 0.18, "underlay-padding": 8, "z-index": 13 } },
      { selector: "node.active[anchor = 1]", style: {
          "border-width": 3, "border-color": P.anchorBorder, "background-color": P.anchorFill } },
      { selector: "node.answer-on", style: {
          "background-color": P.answer, "color": P.answer } },
      { selector: "edge", style: {
          "line-color": P.edge, "width": 1.6, "curve-style": "straight",
          "label": "", "z-index": 8, "opacity": 1,
          "z-compound-depth": "top",
          "transition-property": "line-color, opacity",
          "transition-duration": "250ms" } },
      { selector: "edge.fresh, edge.labelled", style: {
          "label": "data(label)", "font-size": 8.5, "color": P.freshLabel,
          "text-rotation": "autorotate",
          "text-background-color": P.labelBg, "text-background-opacity": 0.88,
          "text-background-padding": 2, "text-background-shape": "roundrectangle" } },
      { selector: "edge.fresh", style: {
          "line-color": P.fresh, "width": 2.2,
          "underlay-color": P.fresh, "underlay-opacity": 0.14, "underlay-padding": 4 } },
      // A rewind over many nodes: the last call's relation labels give way.
      { selector: "edge.quiet", style: { "label": "" } },
      { selector: "edge[gold = 1]", style: { "line-style": "dashed", "line-color": P.gold } },
      // The model's view (veilMap): the gold path's mark is the viewer's
      // knowledge, not the model's.
      { selector: "edge.nogold", style: { "line-style": "solid", "line-color": P.edge } },
      { selector: "edge.cited-on", style: {
          "line-color": P.cited, "width": 3,
          "underlay-color": P.cited, "underlay-opacity": 0.14, "underlay-padding": 4 } },
      { selector: "edge.halluc-on", style: { "line-color": P.halluc, "line-style": "dotted" } },
      // A label that found no room (placeLabels): a hover still names it.
      { selector: ".crowd", style: { "label": "" } },
      { selector: "edge.hid", style: { "opacity": 0, "events": "no" } },
      { selector: ".off", style: { "display": "none" } },
      // The model's view: a node of the episode it has not seen is hidden,
      // as the backdrop is (veilMap).
      { selector: ".veil", style: { "display": "none" } },
      { selector: "node.veil.active", style: { "display": "element" } },
    ],
    wheelSensitivity: 0.2,
  });
  state.hover = false; state.cam = null;
  state.cy.on("render", bdSync);
  // Hover over what Cytoscape holds: a node's name, unless its label
  // already shows it whole, and a traverse edge's relation.
  state.cy.on("mouseover", "node", (ev) => {
    const n = ev.target, r = n.renderedPosition();
    state.hover = true;
    if (labelShown(n) && measure(n.data("label")) <= LABEL_MAX) hideTip();
    else showTip(n.id(), r.x, r.y);
  });
  state.cy.on("mouseover", "edge", (ev) => {
    state.hover = true;
    showTip(ev.target.data("label") || "", ev.renderedPosition.x, ev.renderedPosition.y);
  });
  state.cy.on("mousemove", "edge", (ev) => {
    if (state.hover) showTip(ev.target.data("label") || "", ev.renderedPosition.x, ev.renderedPosition.y);
  });
  state.cy.on("mouseout", "node, edge", () => { state.hover = false; hideTip(); });
  // While a rewind panel is open, a click on a seen node names it for a move
  // of the viewer's own; shift-click adds a second node, for a connect.
  state.cy.on("tap", "node", (ev) => {
    if (!state.rw || !state.rw.alt || !ev.target.hasClass("active")) return;
    pickNode(ev.target.id(), !!(ev.originalEvent && ev.originalEvent.shiftKey));
  });
  state.veiled = false; bd.veiled = false; bd.canvas.classList.remove("veiled");
  // Labels are sized in screen pixels. Cytoscape fonts are in model units,
  // so they are recomputed on zoom; while the viewer zooms by hand they are
  // also laid out again, and a camera move was laid out for where it ends.
  let rafPending = false;
  state.cy.on("zoom", () => {
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => {
      rafPending = false;
      if (state.cy.animated()) syncLabels(); else placeLabels();
    });
  });
}

/* Draw a record's traverse on the map: whatever the last one left goes,
   and the record's batches are added, each node at the step that first
   reveals it. The view is then fitted to the whole map, unless `keepView`. */
function resetTraverse(t, keepView) {
  const cy = state.cy;
  if (!cy) return;
  state.hover = false; hideTip();         // a hover's name must not outlive its map
  const answers = new Set((t.kb_answer_set || []).map(s => s.toLowerCase()));
  const anchor = (t.anchor || "").toLowerCase();
  // Where a name the map does not hold is put: around the centroid of the
  // map nodes the traverse reveals, or the map's centre while there are none.
  let sx = 0, sy = 0, known = 0;
  const met = new Set();
  t.turn_edges.forEach(batch => batch.forEach(e => [e.source, e.target].forEach(n => {
    const i = met.has(n) ? undefined : bd.at.get(n);
    met.add(n);
    if (i !== undefined) { sx += bd.x[i]; sy += bd.y[i]; known += 1; }
  })));
  const mid = bd.ext ? [(bd.ext.x1 + bd.ext.x2) / 2, (bd.ext.y1 + bd.ext.y2) / 2] : [2000, 2000];
  state.gctx = {
    placed: new Set(), stray: 0, anchor, answers,
    goldKeys: new Set((t.gold_path_edges || []).map(eid)),
    cx: known ? sx / known : mid[0], cy0: known ? sy / known : mid[1],
  };
  cy.stop();
  state.cam = null;
  cy.batch(() => {
    cy.elements().remove();
    const els = [];
    t.turn_edges.forEach((batch, k) => els.push(...traverseEls(batch, k + 1, false)));
    els.push(...traverseEls((t.cited_edges || []).filter(e => !e.in_seen), t.calls.length + 1, true));
    cy.add(els);
  });
  bdOwn();
  markCited((t.cited_edges || []).filter(e => e.in_seen));
  if (!keepView) fitMap();
}

/* ---------------------------------------------------------------- camera */

/* The camera has two framings and never changes the layout: the whole map,
   or the traverse revealed so far. A view is a zoom and a pan; a move eases
   to one, and the labels are laid out for where it ends. */

/* The view that fits `box` (map units) in the pane, `px` and `py` screen
   pixels clear at the sides and at top and bottom; `foot` more pixels are
   left clear at the bottom, for what lies over the map there. */
function fitView(box, px, py, foot = 0) {
  const W = $("cy").clientWidth, H = $("cy").clientHeight - foot;
  if (!box || W <= 2 * px || H <= 2 * py) return null;
  const zoom = Math.min((W - 2 * px) / Math.max(box.w, 1), (H - 2 * py) / Math.max(box.h, 1));
  return { zoom, pan: { x: (W - zoom * (box.x1 + box.x2)) / 2, y: (H - zoom * (box.y1 + box.y2)) / 2 } };
}

/* The whole map; without one, whatever the episode has drawn. */
function wholeBox() {
  if (bd.ext) return bd.ext;
  const bb = state.cy.elements().boundingBox();
  return state.cy.elements().length ? bb : null;
}

function fitMap() {
  if (!state.cy) return;
  const view = fitView(wholeBox(), 30, 30);
  state.cy.stop(); state.cam = null;
  if (view) state.cy.viewport(view);
  state.fitW = $("cy").clientWidth;
  placeLabels();
}

function moveCamera(view) {
  const cy = state.cy;
  if (!view) return null;
  // A move that interrupts another carries on at speed: no second slow start.
  const easing = cy.animated() ? "ease-out-cubic" : "ease-in-out-cubic";
  cy.stop();
  state.cam = view;
  cy.animate({ zoom: view.zoom, pan: view.pan, duration: 600, easing,
               complete: () => { if (state.cam === view) { state.cam = null; placeLabels(); } } });
  return view;
}

/* Follow the traverse: the nodes revealed so far (and, at the end, the ends
   of a cited edge never seen), padded to a minimum box, with room at the
   sides for a label. Returns the view the camera is heading for. */
function frameTraverse() {
  if (!state.cy) return null;
  const nodes = state.cy.nodes(".active").union(state.cy.edges(".halluc-on").connectedNodes());
  if (!nodes.length) return null;
  let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
  nodes.forEach(n => {
    const p = n.position();
    x1 = Math.min(x1, p.x); y1 = Math.min(y1, p.y); x2 = Math.max(x2, p.x); y2 = Math.max(y2, p.y);
  });
  const MIN_W = 560, MIN_H = 400;           // map units: a few hops' worth of map
  const w = Math.max(x2 - x1, MIN_W), h = Math.max(y2 - y1, MIN_H);
  const cx = (x1 + x2) / 2, cy0 = (y1 + y2) / 2;
  // During a rewind the hint lies along the foot of the map.
  const view = moveCamera(fitView({ x1: cx - w / 2, y1: cy0 - h / 2, x2: cx + w / 2, y2: cy0 + h / 2, w, h },
                                  110, 70, state.rw ? 56 : 0));
  if (view) placeLabels(view);
  return view;
}

function frameWhole() {
  if (state.cy) placeLabels(moveCamera(fitView(wholeBox(), 30, 30)));
}

// A fit before the pane has a size does not frame the map: refit once it
// has a width. A later resize tells Cytoscape and the backdrop the new size.
new ResizeObserver(() => {
  bdResize();
  if (!state.cy) return;
  state.cy.resize();
  if (state.fitW === 0 && $("cy").clientWidth > 0) fitMap(); else placeLabels();
}).observe($("graph-pane"));

/* ---------------------------------------------------------------- labels */

/* A label is a fixed size on screen. Cytoscape's sizes are in map units, so
   syncLabels sets them again on every zoom, with the backbone diamonds, a
   rewind's rings and the route's arrows; evidence edge widths are left in
   map units. */
const LABEL_PX = 13, LABEL_MAX = 170, LABEL_PAD = 3.2;
const measure = (() => {
  const ctx = document.createElement("canvas").getContext("2d");
  ctx.font = `${LABEL_PX}px "Helvetica Neue", Helvetica, sans-serif`;   // Cytoscape's default face
  const memo = new Map();
  return (s) => { if (!memo.has(s)) memo.set(s, ctx.measureText(s).width); return memo.get(s); };
})();
const diamondSize = (z) => Math.max(14, Math.min(240, 15 / z));    // a backbone node, in map units
const ringSize = (z) => Math.max(11, Math.min(200, 12 / z));       // a ringed or a chosen node
const labelShown = (n) => (n.hasClass("chosen") || (n.hasClass("active") && n.hasClass("lab"))) && !n.hasClass("crowd");
/* The side of its node a label sits on (placeLabels chooses): how Cytoscape
   is told, and the gap in screen pixels. */
const SIDES = {
  b: { v: "bottom", h: "center", mx: 0, my: 5 },
  t: { v: "top", h: "center", mx: 0, my: -5 },
  r: { v: "center", h: "right", mx: 6, my: 0 },
  l: { v: "center", h: "left", mx: -6, my: 0 },
};

/* The properties syncLabels sets on a node itself to keep it a fixed size on
   screen (a backbone node, and during a rewind a ringed or a chosen one),
   to be cleared when the node stops being one. */
const BACKBONE_SIZE = "width height border-width";

function syncLabels() {
  if (!state.cy) return;
  const z = state.cy.zoom();
  const f = Math.min(140, LABEL_PX / z);
  const cap = (v) => Math.max(-46, Math.min(46, v));
  state.cy.batch(() => {
    state.cy.elements(".lab, .chosen, edge.fresh").forEach(el => {
      el.style({ "font-size": f,
                 "text-background-padding": Math.min(34, LABEL_PAD / z),
                 "text-max-width": Math.min(1500, LABEL_MAX / z) });
      if (!el.isNode()) return;
      const side = SIDES[el.scratch("_side") || "b"];
      el.style({ "text-valign": side.v, "text-halign": side.h,
                 "text-margin-x": cap(side.mx / z), "text-margin-y": cap(side.my / z) });
    });
    const d = diamondSize(z);
    state.cy.nodes(".backbone").forEach(el =>
      el.style({ "width": d, "height": d,
                 "border-width": Math.max(2, Math.min(30, 2.5 / z)) }));
    // A rewind's ringed and chosen nodes keep one size on screen, whatever the
    // zoom.
    const r = ringSize(z);
    state.cy.nodes(".frontier, .chosen").not(".backbone").forEach(el =>
      el.style({ "width": r, "height": r,
                 "border-width": Math.max(1.5, Math.min(26, (el.hasClass("chosen") ? 3.2 : 1.8) / z)) }));
    state.cy.edges(".route-e").forEach(el =>
      el.style({ "width": Math.max(2, Math.min(26, 2.2 / z)),
                 "control-point-distances": Math.max(60, Math.min(900, 70 / z)) }));
  });
}

/* Decide which labels show and on which side of its node each one sits, so
   that none covers another or a marked node. Nodes are taken in order of
   interest: the viewer's pick, the node just acted on, the answer, the
   anchor, the route, then what the last call brought in. A label that fits
   on no side is left out, and a hover still names its node. The relation
   names on the last call's edges take what room is left. `view` is the zoom
   and pan to lay out for; without one, where the camera is heading, or
   where it is. */
function placeLabels(view) {
  const cy = state.cy;
  if (!cy) return;
  view = view || (cy.animated() && state.cam) || { zoom: cy.zoom(), pan: cy.pan() };
  const z = view.zoom, pan = view.pan;
  const W = $("cy").clientWidth, H = $("cy").clientHeight;
  const at = (n) => { const p = n.position(); return [p.x * z + pan.x, p.y * z + pan.y]; };
  const half = (n) => (n.hasClass("backbone") ? diamondSize(z)
                       : n.hasClass("frontier") || n.hasClass("chosen") ? ringSize(z)
                       : n.data("s")) * z / 2;
  const taken = [];                        // boxes on screen: [x1, y1, x2, y2]
  const free = (b) => !taken.some(o => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1]);
  const inside = (b) => b[0] >= 4 && b[1] >= 4 && b[2] <= W - 4 && b[3] <= H - 4;
  const t = state.traj;
  const focus = new Set((t && t.call_focus && t.call_focus[state.step - 1]) || []);
  const rank = (n) => n.hasClass("chosen") ? 6 : focus.has(n.id()) ? 5 : n.hasClass("answer-on") ? 4
    : n.data("anchor") === 1 ? 3 : n.hasClass("backbone") ? 2 : 1;
  const h = LABEL_PX * 1.2 + 2 * LABEL_PAD;
  cy.batch(() => {
    // What no label may cover: the marked nodes, and a rewind's ringed ones,
    // which are there to be clicked.
    cy.nodes(".active.backbone, .chosen, .frontier, .active.answer-on, .active[anchor = 1]").forEach(n => {
      const [x, y] = at(n), r = half(n) + 1;
      taken.push([x - r, y - r, x + r, y + r]);
    });
    cy.nodes(".chosen, .active.lab").sort((a, b) => rank(b) - rank(a) || b.data("s") - a.data("s")).forEach(n => {
      const [x, y] = at(n), r = half(n);
      const w = Math.min(LABEL_MAX, measure(n.data("label") || "")) + 2 * LABEL_PAD;
      const box = { b: [x - w / 2, y + r + 2, x + w / 2, y + r + 2 + h],
                    t: [x - w / 2, y - r - 2 - h, x + w / 2, y - r - 2],
                    r: [x + r + 3, y - h / 2, x + r + 3 + w, y + h / 2],
                    l: [x - r - 3 - w, y - h / 2, x - r - 3, y + h / 2] };
      // The side it had comes first, so a label moves only when it must.
      const was = n.scratch("_side") || "b";
      const order = [was, ..."btrl".split("").filter(s => s !== was)];
      let side = order.find(s => free(box[s]) && inside(box[s])) || order.find(s => free(box[s]));
      if (!side && rank(n) >= 5) side = was;       // the pick and the node acted on always show
      n.toggleClass("crowd", !side);
      if (side) { n.scratch("_side", side); taken.push(box[side]); }
    });
    // A relation's name lies along its edge: its room is a row of small
    // boxes along the edge's middle.
    cy.edges(".fresh").forEach(e => {
      const [x1, y1] = at(e.source()), [x2, y2] = at(e.target());
      const w = measure(e.data("label") || "") + 2 * LABEL_PAD, len = Math.hypot(x2 - x1, y2 - y1);
      const ux = (x2 - x1) / (len || 1), uy = (y2 - y1) / (len || 1);
      const boxes = [];
      for (let d = -w / 2 + h / 2; d <= w / 2 - h / 2 + 0.01; d += h) {
        const cx = (x1 + x2) / 2 + d * ux, cy0 = (y1 + y2) / 2 + d * uy;
        boxes.push([cx - h / 2, cy0 - h / 2, cx + h / 2, cy0 + h / 2]);
      }
      const ok = !e.hasClass("quiet") && len > 0 && boxes.every(free);
      e.toggleClass("crowd", !ok);
      if (ok) taken.push(...boxes);
    });
  });
  syncLabels();
}

/* Each card's place against the step: the current one, one after it that
   has been revealed already (it stays on screen, dimmed, and takes a click),
   or one not reached yet (hidden, so a replay unfolds). */
function markCards() {
  document.querySelectorAll("#transcript .card").forEach(c => {
    const s = +c.dataset.step;
    c.classList.toggle("future", s > state.shown);
    c.classList.toggle("later", s > state.step && s <= state.shown);
    c.classList.toggle("current", s === state.step && !c.classList.contains("gen"));
  });
}

/* Show the episode as it stood after step `k`. `keep` is a card to hold
   still on screen while the others open and fold around it: the one the
   viewer has just clicked. */
function setStep(k, keep) {
  state.step = Math.max(0, Math.min(state.maxStep, k));
  state.shown = Math.max(state.shown, state.step);
  const t = state.traj;
  if (!t || !state.cy) return;

  const top = keep && keep.isConnected ? keep.getBoundingClientRect().top : null;
  markCards();
  // Only the current step's observation is open; the rest fold to their
  // edge count.
  document.querySelectorAll("#transcript details.obs").forEach(d => {
    d.open = +d.closest(".card").dataset.step === state.step;
  });
  if (top !== null) {
    const tr = $("transcript");
    tr.scrollTo({ top: tr.scrollTop + keep.getBoundingClientRect().top - top, behavior: "instant" });
  }
  const cur = document.querySelector("#transcript .card.current");
  if (cur && (!streaming() || state.follow)) scrollTo(cur);

  stepOnMap();
  updateScrubber();
  if (state.fitWhole || !frameTraverse()) placeLabels();
  stepLabel();
}

/* The map as the episode stood after the step on view: what is revealed,
   the backbone and its route, the marks of the last call and of the answer. */
function stepOnMap() {
  const t = state.traj;
  // "Final" only once the answer exists: while an episode is live, the head
  // step is the latest call, and the answer nodes must not light up early.
  const final = state.hasFinal && state.step === state.maxStep;
  const freshNames = new Set();
  if (state.step >= 1 && state.step <= t.calls.length)
    (t.turn_edges[state.step - 1] || []).forEach(e => {
      freshNames.add(e.source); freshNames.add(e.target); });
  // The backbone: nodes the policy operated on, numbered by first call.
  const backbone = new Map();
  (t.call_focus || []).slice(0, Math.min(state.step, t.calls.length)).forEach((fs, k) => {
    (fs || []).forEach(n => { if (!backbone.has(n)) backbone.set(n, k + 1); });
  });
  // The route: arrows thread the backbone nodes in visit order. Only route
  // edges carry arrowheads; an observed edge never does.
  state.cy.remove(".route-e");
  const ordered = [...backbone.entries()].sort((a, b) => a[1] - b[1]).map(x => x[0]);
  for (let i = 0; i + 1 < ordered.length; i++) {
    state.cy.add({ group: "edges", classes: "route-e",
                   data: { id: `route:${i}`, source: ordered[i], target: ordered[i + 1] } });
  }
  state.cy.batch(() => {
    state.cy.elements().forEach(el => {
      if (el.hasClass("route-e")) return;
      const s = el.data("step");
      if (el.isNode()) {
        const revealed = s > 0 && s <= state.step;
        const bb = backbone.get(el.id());
        el.toggleClass("active", revealed);
        // A node that leaves the backbone gives back the size syncLabels set
        // on it, or it stays a ringed disc on the map.
        if (el.hasClass("backbone") && !(revealed && bb)) el.removeStyle(BACKBONE_SIZE);
        el.toggleClass("backbone", revealed && !!bb);
        el.toggleClass("answer-on", revealed && final && el.data("answer") === 1);
        const label = bb ? `${bb} · ${el.id()}` : el.id();
        if (el.data("label") !== label) el.data("label", label);
        // Labelled: backbone nodes (numbered by call), the current step's
        // nodes, the anchor, and the answer at the end.
        el.toggleClass("lab", revealed && (
          !!bb || freshNames.has(el.id()) || el.data("anchor") === 1 ||
          (final && el.data("answer") === 1)));
        return;
      }
      const on = s <= state.step && !(el.data("halluc") && !final);
      el.toggleClass("off", !!el.data("halluc") && !final);
      el.toggleClass("hid", !on);
      el.toggleClass("fresh", on && s === state.step && !el.data("halluc"));
      el.toggleClass("cited-on", final && el.data("cited") === 1);
      el.toggleClass("halluc-on", final && el.data("halluc") === 1);
    });
  });
}

function stepLabel() {
  const t = state.traj;
  $("step-label").textContent = !t ? "–"
    : state.hasFinal && state.step === state.maxStep ? `final · ${t.n_edges_seen} edges · answer`
    : state.step === 0 ? `question`
    : `call ${state.step}/${t.calls.length} (${(t.calls[state.step-1]||{}).tool || ""})`;
}

/* ----------------------------------------------------- transcript scroll */

/* A scroll is smooth, or a jump in a hidden tab, where a smooth scroll
   does not run. */
const glide = () => (document.hidden ? "instant" : "smooth");
function scrollTo(el) { el.scrollIntoView({ block: "nearest", behavior: glide() }); }
function scrollToEnd() {
  const el = $("transcript");
  el.scrollTo({ top: el.scrollHeight, behavior: glide() });
}
// While an episode streams, a reader who scrolls up keeps their place and
// the "latest" chip announces new cards. Only a hand scroll changes
// `follow`: the page's own smooth scrolls fire the same scroll events, so
// the decision keys on a recent gesture (wheel, touch or mouse down).
{
  const el = $("transcript");
  const gesture = () => { state.userScrollAt = Date.now(); };
  el.addEventListener("wheel", gesture, { passive: true });
  el.addEventListener("touchmove", gesture, { passive: true });
  el.addEventListener("mousedown", gesture);
  el.addEventListener("scroll", () => {
    if (!streaming() || Date.now() - state.userScrollAt > 1000) return;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 48;
    state.follow = atBottom;
    $("latest").classList.toggle("hidden", atBottom);
  });
}
$("latest").onclick = () => { state.follow = true; $("latest").classList.add("hidden"); scrollToEnd(); };

/* ---------------------------------------------------------------- live */

const parseLink = (hash) => {
  const p = (hash || "").slice(1).split("/");
  return p[0] === "replay" ? { run: p[1] || null, item: p[2] || null } : null;
};
const parseReplayHash = () => parseLink(location.hash);
const modeFromHash = () => (location.hash.startsWith("#replay") ? "replay" : "live");

/* --------------------------------------------------------------- views */

/* Live and Replay each keep what they show. Leaving one parks it: its
   state, its cards as they stand (an open observation, a half-typed
   reasoning, the place scrolled to), its camera. Coming back puts all of it
   on screen again and draws its episode on the map. */

/* Take the view on screen off it and return it, to be kept. `copy` leaves
   it on screen as well: the record a rewind takes from Replay into Live
   stays in Replay too. */
function parkView(copy) {
  const tr = $("transcript");
  // A view put back and left again before its map came keeps what it was
  // parked with; only its cards have to come off the screen again.
  let v = state.pending;
  state.pending = null;
  if (!v) {
    const cy = state.cy;
    v = { traj: state.traj, src: state.src, step: state.step, shown: state.shown, maxStep: state.maxStep,
          hasFinal: state.hasFinal, stopped: state.stopped, follow: state.follow, fitWhole: state.fitWhole,
          rw: copy ? null : state.rw, veiled: !copy && state.veiled, tree: state.tree,
          link: state.link, meta: $("meta-text").textContent,
          badge: $("check-badge").classList.contains("hidden") ? null
            : { text: $("check-badge").textContent, title: $("check-badge").title },
          latest: !$("latest").classList.contains("hidden"),
          loading: $("loading").classList.contains("hidden") ? null : $("loading-text").textContent,
          fp: state.bgFp, run: state.mode === "replay" ? state.replay.run : undefined,
          // Where the camera is, or is heading; good for a pane of this size.
          cam: cy ? (state.cam || { zoom: cy.zoom(), pan: { ...cy.pan() } }) : null,
          w: $("cy").clientWidth, h: $("cy").clientHeight, top: tr.scrollTop };
  }
  v.nodes = document.createDocumentFragment();
  if (copy) v.nodes.append(...[...tr.childNodes].map(x => x.cloneNode(true)));
  else {
    v.nodes.append(...tr.childNodes);
    state.rw = null;                    // the panel goes with its view, still listening
    veilMap(false);
    hideLoading();
  }
  return v;
}

/* Put a parked view back on screen. Its map may have to be loaded first
   (the other view can have been on another graph). */
async function restoreView(v) {
  state.pending = v;
  Object.assign(state, { traj: v.traj, src: v.src, step: v.step, shown: v.shown, maxStep: v.maxStep,
                         hasFinal: v.hasFinal, stopped: v.stopped, follow: v.follow,
                         fitWhole: v.fitWhole, rw: v.rw, tree: v.tree });
  const tr = $("transcript"), t = v.traj;
  tr.replaceChildren(v.nodes);
  // The pane's own classes first (they change the cards' heights), then the
  // place it was scrolled to.
  syncRewindable();
  tr.scrollTo({ top: v.top, behavior: "instant" });
  setLink(v.link);
  setMeta(v.meta);
  const badge = $("check-badge");
  badge.classList.toggle("hidden", !v.badge);
  if (v.badge) { badge.textContent = v.badge.text; badge.title = v.badge.title; }
  $("latest").classList.toggle("hidden", !v.latest);
  await prepareGraph(t || BLANK(), (t && t.kg_fingerprint) || v.fp, v.run, true);
  if (state.pending !== v) return false;     // left again while the map loaded
  state.pending = null;
  if (v.loading) showLoading(v.loading); else hideLoading();
  if (t) { buildScrubber(t); stepOnMap(); updateScrubber(); }
  else clearScrubber();
  stepLabel();
  const cy = state.cy;
  if (cy) {
    cy.stop(); state.cam = null;
    // The camera it was left with, if the pane is still the size it was
    // framed for; in a resized one, its framing again.
    if (v.cam && v.w === $("cy").clientWidth && v.h === $("cy").clientHeight) cy.viewport(v.cam);
    else if (state.fitWhole || !t || !frameTraverse()) fitMap();
    state.fitW = $("cy").clientWidth;
  }
  if (v.veiled) veilMap(true);
  // A rewind panel's marks on the map; both lay the labels out again.
  markFrontier();
  markChosen();
  return true;
}

/* Let go of the Live view parked behind Replay, and of what runs there: a
   rewind opened in Replay takes Live over. Never called on an episode still
   running, which the rewind buttons wait for. */
function dropLive() {
  const v = state.views.live;
  state.views.live = null;
  state.live.gen += 1;                  // what its streams sent and Live never showed is void
  if (v && v.rw && v.rw.es) { v.rw.es.close(); v.rw.sampling = false; }
  if (state.live.es) { state.live.es.close(); state.live.es = null; }
  if (state.live.running) finishLive();
}

/* Resolves once Live is on screen, at once if it is. What Live's streams
   deliver passes through here, so it is applied in order and only to
   Live's own cards and map, however long Replay was in front. */
function liveShown() {
  if (state.mode === "live" && !state.pending) return undefined;
  return new Promise(res => state.live.wake.push(res));
}
function whenLive(fn) {
  state.live.chain = state.live.chain.then(liveShown).then(fn).catch(err => console.error(err));
}
function wakeLive() {
  const w = state.live.wake;
  state.live.wake = [];
  w.forEach(res => res());
}

/* The Live tab says what goes on behind Replay: its dot beats while an
   episode or a rewind's sampling runs there, and holds once the episode has
   ended and waits to be seen. */
const LIVE_TITLE = "the served model, on this machine, right now";
function syncDots() {
  const b = document.querySelector('.mode-btn[data-mode="live"]');
  const v = state.mode === "replay" ? state.views.live : null;
  const sampling = !!(v && v.rw && v.rw.sampling);
  const running = !!v && liveBusy(), ended = !!v && state.live.running && state.live.over;
  b.classList.toggle("busy", running || sampling);
  b.classList.toggle("news", ended);
  b.title = running ? "an episode is running in Live: click to watch it"
    : sampling ? "a rewind is being sampled in Live: click to go back to it"
    : ended ? "the episode in Live has ended: click to see it" : LIVE_TITLE;
}

/* The tabs and the header's controls: the view in front, or the Feedback
   tab while it runs an episode with Live's machinery. */
function chrome() {
  const shown = state.live.host ? "replay" : state.mode;
  document.querySelectorAll(".mode-btn").forEach(b => b.classList.toggle("on", b.dataset.mode === shown));
  $("live-controls").classList.toggle("hidden", shown !== "live");
  $("live-pill").classList.toggle("hidden", state.mode !== "live");
}

/* Show the other view. A tab only switches: each view comes back as it was
   left. `want` is a record a link or the address bar names ({run, item}):
   Replay then shows that record. `host`: the Feedback tab runs an episode
   or a rewind with Live's machinery, and keeps its frame over it (chrome,
   adoptHosted). `carry` takes the record on screen from Replay into Live,
   for a rewind: the model's status and the Stop button are there. */
function setMode(mode, { want, carry, host } = {}) {
  if (mode === state.mode) return;
  const from = state.mode;
  // A link has already changed the address; a tab has not, and the view
  // being left still names its record there.
  const link = want ? location.hash : state.link;
  stopPlay();
  state.epoch += 1;
  if (from) state.views[from] = parkView(carry);
  state.mode = mode;
  state.live.host = null;
  chrome();
  clearInterval(state.live.idlePoll);
  const v = state.views[mode];
  state.views[mode] = null;
  if (mode === "live") {
    // `host`: the Feedback tab runs an episode. It takes Live over, from an
    // empty view, and the tab keeps its frame over it.
    if (host && !carry) {
      state.views.live = v; dropLive();
      state.live.host = "replay"; chrome();
      clearView(""); setLink(""); liveEnter(true); wakeLive();
    }
    else if (carry) {
      state.views.live = v; dropLive();
      if (host) { state.live.host = "replay"; chrome(); }
      liveEnter(true); wakeLive();
    }
    else if (v) {
      // Whatever becomes of putting it back, Live's streams must not be left
      // waiting for it.
      restoreView(v).then(ok => { if (ok) { wakeLive(); refreshRecord(); refreshTree(); } })
        .catch(err => { console.error(err); state.pending = null; wakeLive(); });
      liveEnter(true);
    } else {
      // Live is the default, so its starting screen has no hash.
      clearView("");
      setLink("");
      liveEnter();
    }
  } else {
    const named = want && want.run && want.item ? want : null;
    const listed = !!(want && want.run && !want.item);     // the address names a list
    const same = !named || (named.run === state.replay.run && named.item === state.replay.item);
    if (v && v.traj && same && !listed) {
      restoreView(v).then(ok => {
        if (!ok) return;
        // Reached by a link: on its answer. From the strip: on the step clicked.
        const at = state.openAt;
        state.openAt = null;
        if (at !== null) { state.shown = state.maxStep; setStep(at === "end" ? state.maxStep : at); }
        syncListNav();
        refreshPickers();
        refreshRecord();
        refreshTree();
      }).catch(err => { console.error(err); state.pending = null; });
    } else {
      // No record of Replay's to put back: what a link names; or, by its
      // tab, the list Replay was left on (read again: Live may have added to
      // it) or the record it was still loading; or else the sessions, where
      // an episode just run in Live is the first row.
      const at = named || listed ? link : (v && v.link.startsWith("#replay") ? v.link : "#replay");
      clearView("");
      setLink(at);
      loadRuns(parseLink(state.link)).catch(() => {});
    }
  }
  syncListNav();
  syncDots();
}

/* Forget the episode on screen. The map stays up; a different graph
   rebuilds it on the next load. */
function clearView(placeholder) {
  if (state.rw && state.rw.es) state.rw.es.close();
  state.rw = null;
  veilMap(false);
  if (state.cy) resetTraverse(BLANK());
  state.traj = null; state.src = null; state.step = 0; state.shown = 0; state.maxStep = 0; state.stopped = false;
  state.tree = null;
  state.follow = true; $("latest").classList.add("hidden");
  $("transcript").innerHTML = placeholder
    ? `<div class="placeholder">${esc(placeholder)}</div>` : "";
  clearScrubber();
  $("step-label").textContent = "–";
  syncRewindable();
  setMeta(state.bg && state.mode === "live" ? mapMeta() : "");
  $("check-badge").classList.add("hidden");
}

function mapMeta() {
  const st = state.live.status || {};
  const graph = st.graph_label || `${st.backend || ""} knowledge graph`;
  return `${graph} · ${mapSize(state.bg)} · ${modelLabel(st.model, st.adapter)}`;
}

/* The empty state of live mode: four of the benchmark's questions, drawn
   at random, each a one-click ask. */
function renderSamples() {
  const qs = state.live.samples || [];
  if (state.mode !== "live" || state.live.host || state.traj || !qs.length) return;
  const pick = qs.slice(0, 4);
  $("transcript").innerHTML = `<div class="samples-title">Sample questions</div>` +
    pick.map(q => `<button class="sample" data-id="${esc(q.id)}">${esc(q.question)}<small>${esc(q.id)} · ${esc(q.tier)}</small></button>`).join("");
  $("transcript").querySelectorAll(".sample").forEach(b => b.onclick = () => {
    const q = qs.find(x => x.id === b.dataset.id);
    if (!q) return;
    $("q-input").value = q.question;
    ask(q);
  });
}

/* Live comes on screen: the model's status, the questions, the map. `keep`:
   the view has its own content already (it was parked, or a rewind brought
   a record over from replay), so the ask box does not take the focus. */
async function liveEnter(keep) {
  try {
    // The ask box completes over the first of a large set's questions, and
    // the samples are drawn by the server from all of them. The completions
    // are read once for a set (a change of set empties them).
    const had = state.live.questions;
    const [st, qs, pick] = await Promise.all([jget("/api/live/status"),
                                              had.length ? had : jget("/api/live/questions?limit=500"),
                                              jget("/api/live/questions?sample=4")]);
    if (state.mode !== "live") return;        // gone again before the server answered
    state.live.questions = qs; state.live.samples = pick;
    $("q-list").innerHTML = qs.map(q =>
      `<option value="${esc(q.question)}">${esc(q.id)} · ${esc(q.tier)}</option>`).join("");
    renderPill(st);
    // A starting screen that was parked comes back with the questions it had.
    if (!document.querySelector("#transcript .sample")) renderSamples();
    if (st.state === "cold") warmModel();     // start loading now, not on the first ask
    else if (st.state === "loading") pollStatus();
    // Poll while idle, so a second viewer sees that the model is busy.
    clearInterval(state.live.idlePoll);
    state.live.idlePoll = setInterval(async () => {
      if (state.mode !== "live" || state.live.running) return;
      try { renderPill(await jget("/api/live/status")); } catch (_) { /* next tick */ }
    }, 5000);
    await showMap(st);
  } catch (err) {
    renderPill({ state: "error", detail: String(err) });
  }
  if (!keep) $("q-input").focus();
}

/* The map goes up as soon as the server reports the graph's fingerprint,
   before any question and before the model is loaded. */
async function showMap(st) {
  if (state.mode !== "live" || !st.kg_fingerprint || state.traj) return;
  if (state.cy && state.bgFp === st.kg_fingerprint) { if (!$("meta-text").textContent) setMeta(mapMeta()); return; }
  if (!(await prepareGraph(BLANK(), st.kg_fingerprint))) return;
  hideLoading();
  if (!state.traj) setMeta(mapMeta());
}

function renderPill(st) {
  state.live.status = st;
  const pill = $("live-pill");
  pill.className = `pill ${st.state}`;
  const chain = (st.adapter || "").split(",").filter(Boolean)
    .map(a => a.split("/").slice(-2).join("/")).join(" → ");
  const size = modelSize(st.model) || "model";
  pill.textContent = {
    cold: `${size} not loaded · click to load`,
    loading: `loading the ${size}… ${st.detail || ""}`,
    ready: `${size} served ${st.driver === "vllm" ? "with vLLM on this machine's GPU" : "with MLX on this Mac"}${st.load_s ? `, ready in ${st.load_s}s` : ""}${st.busy ? (state.rw && state.rw.es ? " · sampling" : (state.live.running ? "" : " · busy")) : ""}`,
    error: `${st.detail || "error"} · click to retry`,
  }[st.state] || st.state;
  pill.title = `${st.model || ""}\n+ ${chain}\n${st.chat_template || ""} · trained budget ${st.max_turns ?? "?"} calls\nrecords → ${st.run_dir || ""}` +
    (st.busy ? "\nbusy: the one model this machine serves is generating (a question, or the samples of a rewind)" : "");
  const b = $("budget");
  if (!state.live.budgetTouched && st.max_turns) b.value = st.max_turns;
  if (st.max_budget) b.max = st.max_budget;
}

async function warmModel() {
  try { renderPill(await (await fetch("/api/live/load", { method: "POST" })).json()); }
  catch (err) { renderPill({ state: "error", detail: String(err) }); return; }
  pollStatus();
}

function pollStatus() {
  clearInterval(state.live.poll);
  state.live.poll = setInterval(async () => {
    try {
      const st = await jget("/api/live/status");
      renderPill(st);
      showMap(st).catch(() => {});
      if (st.state !== "loading") clearInterval(state.live.poll);
    } catch (_) { clearInterval(state.live.poll); }
  }, 1000);
}

/* A budget as typed, held to what the server takes: at least one call, at
   most its limit; nothing readable is the budget the policy was trained at. */
function clampBudget(v) {
  const st = state.live.status || {}, n = Math.round(parseFloat(v));
  if (!Number.isFinite(n)) return st.max_turns || 20;
  return Math.max(1, Math.min(st.max_budget || +$("budget").max || 200, n));
}

/* Ask what is in the box, or `item`, a question of the served set (the
   Feedback list runs one it has no episode for). */
function ask(item, calls) {
  // An episode whose stream has ended is whole, and only waits to be shown.
  if (state.live.running && state.live.over) return;
  if (state.live.running) return stopLive("stopped");
  const q = item ? item.question : $("q-input").value.trim();
  if (!q) return;
  const match = item || state.live.questions.find(x => x.question === q);
  // The budget in Live's box, or the one the Feedback tab's own box gave
  // (`calls`), which leaves Live's as it is.
  const budget = clampBudget(calls === undefined ? $("budget").value : calls);
  if (calls === undefined) $("budget").value = budget;
  const url = `/api/live/stream?question=${encodeURIComponent(q)}&max_turns=${budget}` +
              (match ? `&item=${encodeURIComponent(match.id)}` : "");
  // The record on screen is left behind, and so is its link. A run in the
  // Feedback tab keeps that tab's address, so a reload comes back to its list.
  setLink(state.live.host ? listLink(state.list.key) : "");
  startLive(url, q, { item: match });
}

/* Back to where Live starts: the sample questions over the whole map. The
   episode on screen is left behind (a finished one is stored, and in
   Replay); one still running is stopped, and a rewind panel closed. */
function resetLive() {
  stopLive();
  clearView("");
  setLink("");
  $("q-input").value = "";
  renderSamples();
  $("q-input").focus();
  // Four other questions for the next time, drawn by the server.
  jget("/api/live/questions?sample=4").then(pick => { state.live.samples = pick; }).catch(() => {});
}

/* Start an episode and listen for it. A fresh question clears the view. A
   rewind (`kept`: how many calls it keeps) leaves those calls' cards and
   the map as they are while it starts, so nothing goes blank between the
   pick and the first new turn; `start` then redraws the same turns from the
   server's record. */
function startLive(url, question, { item, kept } = {}) {
  stopPlay();
  const old = state.traj, rewind = kept !== undefined && !!old;
  if (!rewind) clearView("");
  const cut = (a) => (rewind ? (a || []).slice(0, kept) : []);
  const t = { id: rewind ? old.id : (item ? item.id : ""), tier: rewind ? old.tier : (item ? item.tier : ""),
              question, calls: cut(old && old.calls), turn_edges: cut(old && old.turn_edges),
              call_focus: cut(old && old.call_focus), cited_edges: [], messages: [],
              gold_path_edges: rewind ? old.gold_path_edges || [] : [],
              kb_answer_set: rewind ? old.kb_answer_set || [] : [], anchor: rewind ? old.anchor || "" : "",
              model: "", n_edges_seen: rewind ? old.n_edges_seen : 0, n_calls: rewind ? kept : 0,
              status: "running", result: null,
              kept: rewind ? kept : undefined,      // the calls a rewind keeps: where its lane leaves the tree
              guide: rewind && state.src ? { parent: state.src } : null };
  state.traj = t; state.hasFinal = false; state.stopped = false;
  state.maxStep = state.step = state.shown = t.calls.length;
  state.fitWhole = false;                 // the camera follows the search
  state.follow = true;
  state.userScrollAt = 0;                 // the click that started this was not a scroll
  state.live.running = true; state.live.kept = rewind;
  state.live.over = false;
  const gen = ++state.live.gen;
  state.live.genMs = []; state.live.genTok = [];
  state.live.msTotal = 0; state.live.tokTotal = 0;
  state.live.chain = Promise.resolve();
  state.live.startedAt = performance.now();
  $("btn-ask").textContent = "Stop"; $("btn-ask").classList.add("stop");
  $("q-input").disabled = true; $("budget").disabled = true;
  if (rewind) {
    // The turn chosen again and everything after it go; a card stands in
    // for the move until the server has applied it.
    document.querySelectorAll("#transcript > :not(.q)").forEach(c => {
      if (!c.classList.contains("card") || +c.dataset.step > kept) c.remove(); });
    $("transcript").insertAdjacentHTML("beforeend",
      `<div class="card gen" data-step="${kept}"><div class="label">running on from your move…</div><div class="run-bar"></div></div>`);
    scrollTo(document.querySelector("#transcript .card.gen"));
    $("latest").classList.add("hidden"); $("check-badge").classList.add("hidden");
    buildScrubber(t); updateScrubber();
  } else {
    $("transcript").innerHTML = questionCard(t);
    showLoading("starting an episode…");
  }
  syncRewindable();
  const open = () => {
    const es = new EventSource(url);
    state.live.es = es;
    // Events are applied in order, one at a time, even when a handler awaits
    // (the map fetch in `start`): a turn must never race the graph it lands on.
    // They are applied while Live is on screen; behind Replay the episode
    // runs on and its events wait here, in order, for the viewer to come back.
    const on = (name, fn) => es.addEventListener(name, (e) => {
      const data = JSON.parse(e.data);
      whenLive(() => { if (gen === state.live.gen) return fn(data); });
    });
    // The stream is closed the moment it ends, wherever the viewer is, so that
    // the EventSource does not connect again.
    const over = () => {
      es.close();
      if (state.live.es !== es) return;
      state.live.es = null; state.live.over = true;
      syncRewindable(); syncDots();
      syncListNav();                    // the bar's Stop goes: nothing is left to stop
      if (state.mode !== "replay") return;
      // Behind the Feedback tab: the episode is a new session of its list,
      // and a button that waited for the model is free again.
      refreshPickers();
      const row = document.querySelector("#transcript .run-row");
      if (row && state.list.pick) row.outerHTML = runRow(row.dataset.again === "1");
    };
    es.addEventListener("end", over);
    on("status", (st) => { renderPill(st); $("loading-text").textContent = st.detail || st.state; });
    on("start", liveStart);
    on("generating", liveGenerating);
    on("delta", liveDelta);
    on("turn", liveTurn);
    on("final", liveFinal);
    on("failure", (d) => { notice(`✗ ${d.message}`, backLink(state.traj)); finishLive(); });
    on("end", () => finishLive());
    es.onerror = () => {
      over();
      whenLive(() => {
        if (gen !== state.live.gen || !state.live.running) return;
        notice("connection lost", backLink(state.traj));
        finishLive();
      });
    };
  };
  // The engine is on this window's question set before it is asked (holdSet).
  holdSet().then((ok) => {
    if (gen !== state.live.gen) return; // stopped meanwhile
    if (ok) return open();
    whenLive(() => { if (gen === state.live.gen) { notice(`✗ ${ELSEWHERE}`, backLink(state.traj)); finishLive(); } });
  });
  syncDots();
  syncListNav();                        // the bar's Stop, for an episode the Feedback tab runs
}

function stopLive(why) {
  state.live.gen += 1;                  // nothing more of this episode is applied
  if (state.live.es) { state.live.es.close(); state.live.es = null; }
  if (!state.live.running) return;
  const t = state.traj;
  if (why && t) {
    state.stopped = true;
    document.querySelectorAll("#transcript .card.gen").forEach(c => c.remove());
    $("transcript").insertAdjacentHTML("beforeend", stoppedCard(t));
  }
  finishLive();
}

function finishLive() {
  state.live.running = false; state.live.over = false;
  if (state.live.es) { state.live.es.close(); state.live.es = null; }
  $("btn-ask").textContent = "Ask"; $("btn-ask").classList.remove("stop");
  $("q-input").disabled = false; $("budget").disabled = false;
  $("latest").classList.add("hidden");
  document.querySelectorAll("#transcript .card.gen").forEach(c => c.remove());
  hideLoading();
  if (state.traj && !state.hasFinal) buildScrubber(state.traj);
  syncRewindable(); syncDots();
  // Now, and once more when a stopped episode has let go of the model.
  const again = () => jget("/api/live/status").then(renderPill).catch(() => {});
  again();
  setTimeout(again, 1500);
  if (state.live.host) adoptHosted();   // the Feedback tab ran it: it is that tab's now
}

function notice(text, extra) {
  $("transcript").insertAdjacentHTML("beforeend", `<div class="notice">${esc(text)}${extra || ""}</div>`);
}

function liveMeta(extra) {
  const t = state.traj, st = state.live.status || {};
  const gen = state.live.genMs, tok = state.live.genTok;
  const genS = gen.reduce((a, b) => a + b, 0) / 1000;
  const avg = gen.length ? (genS / gen.length).toFixed(1) : null;     // per tool-call turn
  // The rate covers the whole episode once the final's totals are in;
  // until then, the turns so far.
  const msT = state.live.msTotal || genS * 1000, tokT = state.live.tokTotal || tok.reduce((a, b) => a + b, 0);
  const tps = msT > 0 && tokT ? Math.round(tokT / (msT / 1000)) : null;
  const elapsed = ((performance.now() - state.live.startedAt) / 1000).toFixed(1);
  const graph = st.graph_label || `${st.backend || ""} knowledge graph`;
  setMeta(`${graph} · ${modelLabel(t.model || st.model, t.adapter || st.adapter)} · ${t.chat_template || ""} · budget ${t.max_turns || ""} · ` +
          `${t.n_edges_seen} edges seen · ${t.calls.length} calls` +
          (avg ? ` · ${avg} s/turn` : "") + (tps ? ` · ${tps} tok/s` : "") + ` · ${elapsed} s` +
          (extra ? ` · ${extra}` : ""));
}

async function liveStart(s) {
  const t = state.traj;
  Object.assign(t, { id: s.id, tier: s.tier, question: s.question, anchor: s.anchor || "",
                     gold_answer: s.gold_answer, gold_path_edges: s.gold_path_edges || [],
                     kb_answer_set: s.kb_answer_set || [], kg_fingerprint: s.kg_fingerprint,
                     model: s.model, adapter: s.adapter, chat_template: s.chat_template,
                     max_turns: s.max_turns, messages: s.messages || [], graded: s.graded,
                     guide: s.guide || null });
  // A rewind starts with the turns it keeps: their calls and per-call edges
  // arrive with `start`, and are drawn as replay draws a stored record.
  const pre = s.prefix;
  if (pre) Object.assign(t, { calls: pre.calls, turn_edges: pre.turn_edges, call_focus: pre.call_focus,
                              n_calls: pre.calls.length, n_edges_seen: pre.n_edges_seen });
  await prepareGraph(t, s.kg_fingerprint, undefined, state.live.kept);
  // The viewer can have gone to Replay while the map loaded: the rest waits
  // for them, and the view put back has drawn the map by then.
  await liveShown();
  if (state.traj !== t) return;
  $("transcript").innerHTML = [questionCard(t), ...turnCards(t, true, true)].join("");
  state.maxStep = t.calls.length;
  buildScrubber(t);
  liveMeta();
  hideLoading();
  setStep(state.maxStep);
}

function liveGenerating(g) {
  document.querySelectorAll("#transcript .card.gen").forEach(c => c.remove());
  const label = g.forced ? "final answer · budget spent · generating…" : `call ${g.k} · generating…`;
  $("transcript").insertAdjacentHTML("beforeend",
    `<div class="card gen" data-step="${state.maxStep}"><div class="label">${esc(label)}</div><div class="stream"></div></div>`);
  if (state.follow) scrollTo(document.querySelector("#transcript .card.gen"));
  else $("latest").classList.remove("hidden");
}

function liveDelta(d) {
  const el = document.querySelector("#transcript .card.gen .stream");
  if (el) el.innerHTML = md((d.text || "").replace(/<\/?think>/g, ""));
}

function liveTurn(u) {
  const t = state.traj;
  document.querySelectorAll("#transcript .card.gen").forEach(c => c.remove());
  if (u.gen_ms) state.live.genMs.push(u.gen_ms);
  if (u.n_tokens) state.live.genTok.push(u.n_tokens);
  if (u.kind !== "call") {
    t.messages.push({ role: "assistant", content: u.assistant });
    if (u.observation) t.messages.push({ role: "user", content: u.observation });
    $("transcript").insertAdjacentHTML("beforeend", noteCard(u.kind, state.maxStep, u.assistant, u.observation));
    liveMeta();
    return;
  }
  const atHead = state.step >= state.maxStep;
  const k = u.k;
  t.calls.push(u.call);
  t.turn_edges.push(u.new_edges);
  t.call_focus.push(u.focus || []);
  t.messages.push({ role: "assistant", content: u.assistant });
  if (u.observation) t.messages.push({ role: "user", content: u.observation });
  t.n_calls = k; t.n_edges_seen = u.n_edges_seen;
  // Map nodes this call revealed learn their step now (replay knows it at
  // build; live learns it as the seen set grows).
  if (state.cy) u.new_edges.forEach(e => [e.source, e.target].forEach(n => {
    const el = state.cy.getElementById(n);
    if (el.length && !(el.data("step") > 0)) el.data("step", k);
  }));
  addTraverse(k, u.new_edges);
  $("transcript").insertAdjacentHTML("beforeend",
    callCard(k, t.max_turns, u.call, u.assistant, u.observation, u.new_edges.length, true,
             humanTurn(t, nAssistant(t))));
  state.maxStep = k;
  if (u.attribution_agrees === false) {
    const badge = $("check-badge");
    badge.classList.remove("hidden");
    badge.textContent = `call ${k}: parser and seen set disagree`;
  }
  buildScrubber(t);
  liveMeta();
  state.shown = Math.max(state.shown, k);
  if (atHead) setStep(k); else { markCards(); updateScrubber(); }
  if (!state.follow) $("latest").classList.remove("hidden");
}

function liveFinal(f) {
  const t = state.traj;
  document.querySelectorAll("#transcript .card.gen").forEach(c => c.remove());
  Object.assign(t, { status: f.status, answer: f.answer, final_text: f.final_text,
                     cited_edges: f.cited_edges || [], result: f.result,
                     n_edges_seen: f.n_edges_seen, n_calls: f.n_calls, checks: f.checks,
                     guide: f.guide || null,
                     // Now a stored record of the served chain: it takes a
                     // verdict and can be rewound.
                     feedback: null, children: [], rewindable: true });
  t.messages.push({ role: "assistant", content: f.final_text });
  state.hasFinal = true;
  state.maxStep = t.calls.length + 1;
  state.live.msTotal = f.gen_ms_total || 0; state.live.tokTotal = f.gen_tokens_total || 0;
  markCited(t.cited_edges.filter(e => e.in_seen));
  addHalluc(t.cited_edges.filter(e => !e.in_seen));
  $("transcript").insertAdjacentHTML("beforeend", answerCard(t));
  showChecks(f.checks);
  buildScrubber(t);
  liveMeta(`${(f.wall_ms / 1000).toFixed(1)} s wall · saved to ${f.saved}`);
  setStep(state.maxStep);
  // The episode is now a stored record; the URL becomes its replay link.
  const run = (f.saved || "").split("/").pop();
  if (run && f.id) {
    setLink(`#replay/${encodeURIComponent(run)}/${encodeURIComponent(f.id)}`);
    state.src = { run, id: f.id };
    refreshTree();                      // it is in its session's tree now
  }
  syncRewindable();
}

/* -------------------------------------------------------------- feedback */

/* A click sets the verdict, and a second click on the lit button withdraws
   it; a change to the note is saved onto the standing verdict. Every save
   sends the note as the box holds it. */
async function sendFeedback(liked, fromNote) {
  const t = state.traj, src = state.src, row = document.querySelector("#transcript .fb");
  if (!t || !src || !row) return;
  const before = t.feedback || null, cur = before ? before.liked : null;
  const next = fromNote ? cur : (cur === liked ? null : liked);
  if (next === null && fromNote) return;
  const box = row.querySelector(".fb-note");
  if (next === null) box.value = "";    // a withdrawn verdict takes its note with it
  const note = box.value.trim();
  const paint = (v) => {
    row.querySelector('[data-fb="up"]').classList.toggle("on", v === true);
    row.querySelector('[data-fb="down"]').classList.toggle("on", v === false);
    box.classList.toggle("hidden", v === null);
  };
  t.feedback = next === null ? null : { ...(before || {}), liked: next, note };
  paint(next);
  const saved = row.querySelector(".fb-saved");
  saved.className = "fb-saved";
  const send = async () => {
    if (!(await holdSet())) throw new Error(ELSEWHERE);
    await jpost("/api/live/feedback", { run: src.run, id: src.id, liked: next,
                                        note: next === null ? "" : note });
  };
  try {
    // One after another, in the order they were made: the last click stands.
    await (state.marks = (state.marks || Promise.resolve()).catch(() => {}).then(send));
    saved.textContent = next === null ? "withdrawn" : "saved";
    saved.classList.add("show");
    refreshTree();                      // the lane's name carries the verdict
    if (inFeedback()) refreshPickers();  // and so does its session's row
    setTimeout(() => saved.classList.remove("show"), 1600);
  } catch (err) {
    // Not stored: the buttons show the verdict that is. A note being typed stays, to send again.
    t.feedback = before;
    paint(cur);
    if (!fromNote) box.value = before ? before.note || "" : "";
    saved.textContent = `not saved: ${err.message}`;
    saved.classList.add("show", "err");
  }
}

/* ---------------------------------------------------------------- rewind */

/* The rewind buttons show on a finished, stored episode the served chain
   can continue, and hide while one streams, in front or behind Replay: the
   model is taken. They stay while a panel is open: another step's button
   moves the panel there. Reset is live whenever Live shows anything but its
   starting screen. */
function syncRewindable() {
  const t = state.traj;
  $("transcript").classList.toggle("rewindable",
    !!(t && t.rewindable && state.hasFinal && state.src && !liveBusy()));
  $("transcript").classList.toggle("rw-on", !!state.rw);
  document.body.classList.toggle("rw-open", !!state.rw);
  $("btn-new").disabled = !(state.traj || state.live.running);
}

/* While a move is being picked the map shows what the model has seen and
   nothing else: the rest of the graph and the gold path's marks are hidden,
   so the pick is made from the model's view. The panel's checkbox brings
   them back, and the choice records which it was. */
function veilMap(on) {
  if (!state.cy || state.veiled === on) return;
  state.veiled = on;
  state.cy.batch(() => {
    state.cy.nodes().toggleClass("veil", on);
    state.cy.edges("[gold = 1]").toggleClass("nogold", on);
  });
  bd.veiled = on;
  bd.canvas.classList.toggle("veiled", on);
}

/* Past this many seen nodes the last call's relation names are dropped
   from the map, to leave the room to the nodes' own names. */
const NAME_ALL_UP_TO = 24;

/* Ring the seen nodes the episode has not expanded up to the rewind point,
   and have every seen node ask for its name: placeLabels shows the ones
   that fit, and a hover names any of the rest. */
function markFrontier() {
  if (!state.cy) return;
  const alt = state.rw && state.rw.alt;
  const on = !!alt && alt.tools.length > 0;
  const done = new Set(((alt && alt.called) || []).filter(c => c.tool === "expand")
    .map(c => String((c.args || {}).node || "").toLowerCase()));
  const seen = state.cy.nodes(".active");
  state.cy.batch(() => {
    state.cy.nodes(".frontier").removeStyle(BACKBONE_SIZE).removeClass("frontier");
    state.cy.edges(".quiet").removeClass("quiet");
    if (!on) return;
    seen.forEach(n => { if (!done.has(n.id().toLowerCase())) n.addClass("frontier"); });
    seen.addClass("lab");
    if (seen.length > NAME_ALL_UP_TO) state.cy.edges(".fresh").addClass("quiet");
  });
  placeLabels();
}

/* Mark on the map the node or nodes the viewer's own move names. */
function markChosen() {
  if (!state.cy) return;
  const rw = state.rw, own = rw && rw.selKey === "own" && $("rw-a");
  const names = !own ? [] : [$("rw-a").value, $("rw-tool").value === "connect" ? $("rw-b").value : ""]
    .map(x => x.trim()).filter(Boolean);
  const seen = state.cy.nodes(".active");
  state.cy.batch(() => {
    state.cy.nodes(".chosen").removeStyle(BACKBONE_SIZE).removeClass("chosen");
    // The node of that very name; only without one, a node that differs in
    // case (a graph can hold two names that differ only in case).
    names.forEach(name => {
      const exact = seen.filter(n => n.id() === name);
      (exact.length ? exact : seen.filter(n => n.id().toLowerCase() === name.toLowerCase())).addClass("chosen");
    });
  });
  placeLabels();
}

/* Bring the whole panel into view when it fits the pane. When it is taller,
   show the end the viewer is working at: its top when it opens, its foot
   (the reasoning and the Run button) once they are picking. */
function showPanel(end) {
  const p = $("rw-panel");
  if (!p) return;
  const fits = p.offsetHeight <= $("transcript").clientHeight - 24;
  p.scrollIntoView({ block: fits ? "nearest" : (end ? "end" : "start"), behavior: glide() });
}

/* Open the panel on a step and listen for its moves. The server reports
   them as they come: the greedy move at once (the stored turn, where the
   model wrote it), then the grouping after every batch of samples. A move
   can be picked from the first report on; the pick stops the sampling. */
function openRewind(step, back) {
  const t = state.traj, src = state.src;
  if (!t || !src || !t.rewindable || liveBusy()) return;
  // Where a cancel returns to: where the viewer was before the first panel,
  // however many steps they have tried since.
  back = back || (state.rw && state.rw.back) || { step: state.step, fitWhole: state.fitWhole };
  closeRewind(true);
  stopPlay();
  // Live's machinery samples and runs a rewind. One opened in the Feedback
  // tab stays in that tab's frame (`host`), as a question run there does.
  if (state.mode !== "live") setMode("live", { carry: true, host: state.mode === "replay" });
  const k = step === "final" ? t.calls.length + 1 : step;
  const rw = state.rw = { step, k, alt: null, es: null, built: false, selKey: null, selRep: null,
                          dirty: false, whole: false, own: "", back,
                          sampling: true };   // its stream is open: the model is at work for it
  syncRewindable();
  setStep(k - 1);                       // the state the move was made from
  const what = step === "final" ? "the final answer" : `call ${step}`;
  const html = `<div class="card rw" id="rw-panel">
    <div class="label"><span>rewind · ${what}</span><button class="rw-close" title="cancel (Esc)">✕</button></div>
    <div class="rw-status"><span id="rw-status-text">Asking the model for this turn again…</span><div class="run-bar"></div></div></div>`;
  const at = document.querySelector(`#transcript .card[data-step="${k}"]:not(.note)`);
  if (at) { at.insertAdjacentHTML("beforebegin", html); at.classList.add("rw-at"); }
  else $("transcript").insertAdjacentHTML("beforeend", html);
  $("rw-panel").querySelector(".rw-close").onclick = () => closeRewind();
  showPanel();
  // The map goes to the model's view and frames what it has seen.
  veilMap(true);
  state.fitWhole = false;
  frameTraverse();
  // A step that could not be read (the model is busy, the connection
  // dropped) says so, and offers the same step again.
  const fail = (msg) => {
    const el = $("rw-panel") && $("rw-panel").querySelector(".rw-status, .rw-progress");
    if (!el) return;
    el.classList.remove("on");
    el.innerHTML = `<div class="rw-failed"><span class="err">✗ ${esc(msg)}</span><button class="rw-retry">try again</button></div>`;
    el.querySelector(".rw-retry").onclick = () => openRewind(step, rw.back);
  };
  const enc = encodeURIComponent;
  const sample = () => {
    const es = rw.es = new EventSource(
      `/api/live/alternatives/stream?run=${enc(src.run)}&id=${enc(src.id)}&step=${enc(step)}`);
    const stop = () => {
      es.close();
      rw.sampling = false; syncDots();
      if (rw.es !== es) return;
      rw.es = null;
      jget("/api/live/status").then(renderPill).catch(() => {});   // the sampling has ended
    };
    // As an episode's events are (startLive): applied while Live is on
    // screen, kept in order behind Replay, and the stream let go the moment
    // it ends so that it does not ask again.
    const on = (name, fn) => es.addEventListener(name, (e) => {
      const data = JSON.parse(e.data);
      whenLive(() => { if (state.rw === rw) fn(data); });
    });
    const over = () => { es.close(); rw.sampling = false; syncDots(); };
    es.addEventListener("end", over);
    on("status", (st) => {                // a cold model loads first
      renderPill(st);
      if (!rw.alt && $("rw-status-text")) $("rw-status-text").textContent = st.detail || st.state;
    });
    on("moves", (alt) => {
      rw.alt = alt;
      if (alt.done) { stop(); refreshTree(); }     // logged: the strip marks the point sampled
      if (rw.built) updateRewind(); else buildRewind();
    });
    on("failure", (d) => { stop(); fail(d.message); });
    on("end", stop);
    es.onerror = () => {
      over();
      whenLive(() => { if (state.rw === rw && rw.es) { stop(); if (!rw.alt) fail("connection lost"); else updateRewind(); } });
    };
  };
  // The engine is on this record's question set before it is asked (holdSet).
  holdSet().then((ok) => whenLive(() => {
    if (state.rw !== rw) return;        // closed meanwhile
    if (ok) return sample();
    rw.sampling = false; syncDots();
    fail(ELSEWHERE);
  }));
}

/* Close the panel. Unless another panel or a run follows at once (`quiet`),
   the view takes the framing it had before the panel, at the step it had
   then, or at `to`, the step the viewer has asked for instead. */
function closeRewind(quiet, to, keep) {
  const p = $("rw-panel");
  if (p) p.remove();
  document.querySelectorAll("#transcript .rw-at").forEach(c => c.classList.remove("rw-at"));
  const rw = state.rw;
  if (!rw) return;
  // Stops the sampling; what there is, is logged once the model lets go,
  // and the strip reads it then.
  if (rw.es) { rw.es.close(); setTimeout(refreshTree, 2500); }
  rw.sampling = false;
  state.rw = null;
  veilMap(false);
  markFrontier();
  markChosen();
  syncRewindable();
  state.fitWhole = rw.back.fitWhole;
  if (quiet) return;
  setStep(to === undefined ? rw.back.step : to, keep);
  if (state.fitWhole) frameWhole();
  jget("/api/live/status").then(renderPill).catch(() => {});
  // A panel the Feedback tab opened, closed with nothing run: the record is
  // the tab's own again.
  if (state.live.host && !state.live.running) adoptHosted();
}

/* A move in words: what is called on, or what is answered. */
function moveText(m) {
  // Answers that name the same node first are one move; the panel shows the
  // node, and the wording of the turn that stands for them underneath.
  if (m.kind === "answer") return m.node || m.answer || "(no answer)";
  if (m.kind !== "call") return "a turn that makes no valid move";
  const a = m.args || {};
  if (m.tool === "find") return `“${a.name ?? ""}”`;
  if (m.tool === "connect") return `${a.a ?? "?"} ↔ ${a.b ?? "?"}`;
  const extra = [a.relation ? `relation ${a.relation}` : "", a.offset ? `offset ${a.offset}` : ""].filter(Boolean);
  return [a.node ?? JSON.stringify(a), ...extra].join(" · ");
}

/* The list of sampled moves, as the samples so far group. A row is the move
   and, to its right, what is known about it; in a narrow pane that second
   part moves under the move as a whole. */
function moveRows(alt) {
  return alt.moves.map((m, i) => {
    const tag = m.kind === "call" ? m.tool : m.kind;
    // An answer that names no seen node is listed by its own words: two lines
    // of them, and the whole of it below once it is picked.
    const wordy = m.kind === "answer" && !m.node;
    return `<label class="rw-move${m.kind === "none" ? " dead" : ""}">
      <input type="radio" name="rw-move" value="${i}"${m.kind === "none" ? " disabled" : ""}>
      <span class="tool-tag tt-${esc(tag)}">${esc(tag)}</span>
      <span class="rw-args${wordy ? " wordy" : ""}" title="${esc(moveText(m))}">${esc(moveText(m))}</span>
      <span class="rw-meta">${moveMeta(m, alt)}</span>
    </label>`;
  }).join("");
}

/* What is known about a sampled move, for the end of its row: its class,
   whether it is the model's own, how its answers fare at the gate, and its
   share of the samples. `alt` is the sampling it belongs to. */
function moveMeta(m, alt) {
  const pct = alt.n ? Math.round(100 * m.count / alt.n) : 0;
  // With the budget spent no call can run: a turn that makes one anyway is
  // taken as the answer as it stands, and the row says so.
  const stuck = alt.forced && m.kind === "call";
  const lab = stuck
    ? '<span class="rw-gate bad" title="no tool calls are left at this step: a turn that calls one is taken as the answer as it stands">no calls left</span>'
    : ["follow", "backtrack", "fresh"].includes(m.label) ? `<span class="rw-lab">${esc(m.label)}</span>` : "";
  const gate = m.kind === "answer" && m.count
    ? `<span class="rw-gate ${m.gate_pass ? "ok" : "bad"}" title="in how many of these samples the evidence checks out: they cite an edge, cite only edges a tool returned, and name a node of one">evidence ${m.gate_pass}/${m.count}</span>` : "";
  const greedy = !m.greedy ? "" : alt.greedy_source === "stored"
    ? '<span class="rw-greedy" title="the move the model made at this step of the episode, decoding greedy">its move</span>'
    : '<span class="rw-greedy" title="the move the model makes at this step without sampling">greedy</span>';
  const share = alt.n
    ? `<span class="rw-count">${m.count} of ${alt.n}</span><span class="rw-bar"><i style="width:${pct}%"></i></span>` : "";
  return `${lab}${greedy}${gate}${share}`;
}

/* Under the list: how far the sampling is. While it runs the list is not
   complete, and the line and its moving bar say so. */
function progressText(alt, sampling) {
  if (sampling) return alt.n
    ? `${alt.n} of ${alt.n_target} sampled, more coming · pick now, or wait for the rest`
    : `Still loading: asking the model for this turn ${alt.n_target} more times, to list what else it does here. You can already pick.`;
  return alt.n < alt.n_target ? `stopped at ${alt.n} of ${alt.n_target} samples` : `${alt.n} samples`;
}

/* Build the panel on the first report. */
function buildRewind() {
  const rw = state.rw, alt = rw.alt, p = $("rw-panel");
  // Before anything has been shown there is no node to name: only a find.
  const tools = alt.shown.length ? alt.tools : alt.tools.filter(x => x === "find");
  const own = tools.length ? `
    <label class="rw-move own"><input type="radio" name="rw-move" value="own">
      <span class="rw-args">A move of your own</span></label>
    <div class="rw-own hidden">
      <div class="rw-own-row">
        <select id="rw-tool">${tools.map(x => `<option${x === (alt.shown.length ? "expand" : "find") ? " selected" : ""}>${esc(x)}</option>`).join("")}</select>
        <input id="rw-a" list="rw-names" autocomplete="off" spellcheck="false">
      </div>
      <input id="rw-b" list="rw-names" autocomplete="off" spellcheck="false" placeholder="second node">
      <div class="rw-own-row" id="rw-opt">
        <input id="rw-rel" autocomplete="off" spellcheck="false" placeholder="relation filter (optional)">
        <input id="rw-off" type="number" min="0" step="40" placeholder="offset">
      </div>
      <datalist id="rw-names">${alt.shown.map(x => `<option value="${esc(x)}">`).join("")}</datalist>
      <div class="rw-hint">${alt.shown.length
        ? "Only nodes the model has been shown, from the map or an observation. <code>find</code> takes any text."
        : "The model has been shown no node yet, so the move can only be a <code>find</code>, for any text."}</div>
    </div>` : `<div class="rw-hint">No tool calls are left at this step: the model can only answer.</div>`;
  p.querySelector(".rw-status").outerHTML = `
    <div class="rw-moves">
      <div class="rw-rows" id="rw-rows"></div>
      <div class="rw-progress" id="rw-progress"></div>
      ${own}
    </div>
    <div class="rw-written hidden" id="rw-written"></div>
    <label class="rw-reason"><span class="rw-reason-head"><b id="rw-reason-label">Reasoning</b><i id="rw-reason-hint"></i></span>
      <textarea id="rw-think" rows="3" maxlength="2000" spellcheck="false"></textarea></label>
    <div class="rw-err" id="rw-err" role="alert"></div>
    <div class="rw-foot">
      <label class="rw-whole" title="By default the map shows only what the model has seen at this step, so the move is picked from its view. The choice records whether the whole graph was showing."><input type="checkbox" id="rw-whole"> show the whole graph</label>
      <button id="rw-run" disabled>Run from here</button>
    </div>`;
  rw.built = true;
  p.querySelector('.rw-move.own input')?.addEventListener("change", () => selectMove("own"));
  p.querySelectorAll("#rw-a, #rw-b, #rw-rel, #rw-off").forEach(el => el.oninput = syncRun);
  $("rw-think").oninput = () => { rw.dirty = true; syncRun(); };
  if ($("rw-tool")) $("rw-tool").onchange = () => { syncOwn(); syncRun(); };
  $("rw-whole").onchange = (e) => { veilMap(!e.target.checked); rw.whole = e.target.checked; };
  $("rw-run").onclick = runRewind;
  if ($("rw-tool")) syncOwn();
  updateRewind();
  markFrontier();
  const hint = $("map-hint");
  hint.innerHTML = "<b>The model's view at this step.</b> " + (alt.shown.length
    ? "Click a node to expand it, shift-click a second to connect them. A dashed ring marks a node not yet expanded."
    : "It has seen nothing yet: its first move can only be a find.");
  hint.classList.toggle("hidden", !tools.length);
  showPanel();
}

/* Redraw the list for a new report, keeping the viewer's pick: the same
   move stays selected though its place in the list may change, and text
   they typed is not replaced. */
function updateRewind() {
  const rw = state.rw, alt = rw.alt, rows = $("rw-rows");
  if (!rows) return;
  // Was the panel's foot in view? Then keep it there as the list grows.
  const pane = $("transcript").getBoundingClientRect(), foot = $("rw-run").getBoundingClientRect();
  const footSeen = foot.bottom <= pane.bottom + 2 && foot.top >= pane.top;
  rows.innerHTML = moveRows(alt);
  rows.querySelectorAll('input[name="rw-move"]').forEach(r => r.onchange = () => selectMove(r.value));
  const prog = $("rw-progress");
  prog.classList.toggle("on", !!rw.es);
  prog.innerHTML = `<span>${esc(progressText(alt, !!rw.es))}</span>` + (rw.es
    ? `<div class="run-bar"><i style="width:${Math.round(100 * alt.n / alt.n_target)}%"></i></div>` : "");
  if (rw.selKey !== "own") {
    let at = alt.moves.findIndex(m => m.key === rw.selKey && m.kind !== "none");
    // Nothing picked yet: the model's own move, the first in the list.
    if (at < 0 && rw.selKey === null) at = alt.moves.findIndex(m => m.kind !== "none");
    if (at < 0) { rw.selKey = null; syncRun(); }
    else {
      rows.querySelector(`input[value="${at}"]`).checked = true;
      // The turn that stands for the move can change as samples land (an
      // answer prefers a sample that passes the gate): follow it unless
      // they have typed.
      if (rw.selKey !== alt.moves[at].key || (!rw.dirty && rw.selRep !== alt.moves[at].rep)) selectMove(String(at));
      // Edited: the pick keeps the turn they edited, so that turn's wording is shown.
      else showWritten(rw.dirty && rw.selMove ? rw.selMove : alt.moves[at]);
    }
  }
  if (footSeen) showPanel(true);
}

/* An answer is applied as one of its samples wrote it: show that wording. */
function showWritten(m) {
  const w = $("rw-written");
  const on = !!(m && m.kind === "answer");
  w.classList.toggle("hidden", !on);
  if (!on) return;
  const n = (m.cited_edges || []).length;
  w.innerHTML = `<span>the answer, as it will be applied</span><div class="rw-ans">${prose(m.answer || "(none)")}</div>` +
    `<small>cites ${n} edge${n === 1 ? "" : "s"} · ${m.rep_gate_pass ? "its evidence checks out" : "its evidence fails the check"}</small>`;
}

function selectMove(v) {
  const rw = state.rw, ta = $("rw-think"), ownBox = $("rw-panel").querySelector(".rw-own");
  if (rw.selKey === "own") rw.own = ta.value;      // keep what the viewer typed
  const m = v === "own" ? null : rw.alt.moves[+v];
  rw.selKey = m ? m.key : "own";
  rw.selRep = m ? m.rep : null;
  rw.selMove = m || null;               // the move as picked: its wording is the one applied
  rw.dirty = false;
  if (ownBox) ownBox.classList.toggle("hidden", !!m);
  if (!m) {
    $("rw-rows").querySelectorAll("input").forEach(r => { r.checked = false; });
    ta.value = rw.own;
    ta.placeholder = "Why this move? The model gave no reasoning for it.";
    $("rw-reason-label").textContent = "Your reasoning";
    $("rw-reason-hint").textContent = "required";
  } else {
    const ownRadio = $("rw-panel").querySelector(".rw-move.own input");
    if (ownRadio) ownRadio.checked = false;
    ta.value = m.reasoning || "";
    ta.placeholder = "";
    $("rw-reason-label").textContent = "Reasoning";
    $("rw-reason-hint").textContent = "the model's own, for this move · edit it if you like";
  }
  showWritten(m);
  syncRun();
  if (!m) showPanel(true);               // the own-move form opened under the list
}

function syncOwn() {
  const tool = $("rw-tool").value;
  $("rw-a").placeholder = { find: "a name to search for", expand: "node to expand", connect: "first node" }[tool] || "";
  $("rw-b").classList.toggle("hidden", tool !== "connect");
  $("rw-opt").classList.toggle("hidden", tool !== "expand");
  // find takes free text; the other two complete over the shown names.
  if (tool === "find") $("rw-a").removeAttribute("list"); else $("rw-a").setAttribute("list", "rw-names");
}

function syncRun() {
  const rw = state.rw, btn = $("rw-run");
  if (!rw || !btn) return;
  $("rw-err").textContent = "";
  markChosen();
  if (rw.sending || rw.selKey === null) { btn.disabled = true; return; }
  if (rw.selKey !== "own") { btn.disabled = false; return; }
  const tool = $("rw-tool").value;
  btn.disabled = !($("rw-a").value.trim() && (tool !== "connect" || $("rw-b").value.trim())
                   && $("rw-think").value.trim());
}

/* A node named by a click, on the map or in an observation: it becomes the
   node of an expand, or with shift the second node of a connect. */
function pickNode(name, second) {
  const rw = state.rw;
  const radio = $("rw-panel") && $("rw-panel").querySelector('input[name="rw-move"][value="own"]');
  if (!rw || !rw.alt || !radio) return;
  if (rw.selKey !== "own") { radio.checked = true; selectMove("own"); }
  const tool = $("rw-tool"), a = $("rw-a");
  if (second && a.value.trim() && a.value !== name) { tool.value = "connect"; $("rw-b").value = name; }
  else { tool.value = "expand"; a.value = name; }
  syncOwn();
  syncRun();
  showPanel(true);
  $("rw-think").focus({ preventScroll: true });
}

/* Send the pick, then run on from it. The pick is resolved against the
   samples in the list it was made from (`n_seen`), so it may be sent while
   the sampling still runs; closing the stream then stops the sampling, and
   the rewind starts once the model is free. */
async function runRewind() {
  const rw = state.rw, alt = rw.alt, reasoning = $("rw-think").value;
  let pick;
  if (rw.selKey === "own") {
    const tool = $("rw-tool").value, args = {};
    if (tool === "find") args.name = $("rw-a").value.trim();
    else if (tool === "connect") { args.a = $("rw-a").value.trim(); args.b = $("rw-b").value.trim(); }
    else {
      args.node = $("rw-a").value.trim();
      if ($("rw-rel").value.trim()) args.relation = $("rw-rel").value.trim();
      if ($("rw-off").value !== "") args.offset = +$("rw-off").value;
    }
    pick = { own: { tool, args }, reasoning };
  } else pick = { key: rw.selKey, rep: rw.selRep, reasoning };
  $("rw-run").disabled = true;
  rw.sending = true;                    // one send at a time: the button stays off meanwhile
  // Still the panel the click was made in, on the record it was opened on:
  // a panel closed, or left behind the other tab, runs nothing.
  const t = state.traj;
  const here = () => state.rw === rw && state.traj === t && state.mode === "live";
  try {
    // The set may have been changed since the samples were taken (holdSet);
    // they are in its log, where the engine finds them once it is back.
    if (!(await holdSet())) throw new Error(ELSEWHERE);
    if (!here()) return;
    const r = await jpost("/api/live/choice", { alt_id: alt.alt_id, pick, n_seen: alt.n,
                                                whole_graph_shown: rw.whole });
    if (!here()) return;
    const question = t.question;
    closeRewind(true);
    startLive(`/api/live/rewind?choice=${encodeURIComponent(r.choice_id)}`, question, { kept: rw.k - 1 });
  } catch (err) {
    rw.sending = false;
    if (!here() || !$("rw-err")) return;
    $("rw-err").textContent = err.message;
    $("rw-run").disabled = false;
    showPanel(true);                     // the message, and the button under it
  } finally { rw.sending = false; }
}

/* ------------------------------------------------------------ controls */

function stopPlay() {
  if (state.playing) { clearInterval(state.playing); state.playing = null; $("btn-play").textContent = "▶"; }
}

/* A step the viewer asks for, by a card, the scrubber or a key. Any step
   can be asked for at any time: with a rewind panel open, the panel is
   dropped and the view goes there. `keep`: see setStep. */
function goStep(k, keep) {
  stopPlay();
  if (state.rw) closeRewind(false, k, keep); else setStep(k, keep);
}

/* Back to the question with the episode folded away, to unfold again. */
function restart() {
  if (state.rw) closeRewind(true);
  stopPlay();
  state.shown = 0;
  setStep(0);
  if (state.fitWhole) frameWhole();
}

function togglePlay() {
  if (state.playing) return stopPlay();
  if (state.rw) closeRewind(false, state.step);
  if (state.step >= state.maxStep) { state.shown = 0; setStep(0); }
  $("btn-play").textContent = "⏸";
  state.playing = setInterval(() => {
    if (state.step >= state.maxStep) return stopPlay();
    setStep(state.step + 1);
  }, 1300);
}

$("btn-reset").onclick = restart;
$("btn-prev").onclick = () => goStep(state.step - 1);
$("btn-next").onclick = () => goStep(state.step + 1);
$("btn-play").onclick = togglePlay;
$("btn-fit").onclick = () => {
  state.fitWhole = !state.fitWhole;
  if (state.fitWhole) frameWhole(); else frameTraverse();
};
document.querySelectorAll(".mode-btn").forEach(b => b.onclick = () => {
  if (!state.live.host) return setMode(b.dataset.mode);
  // An episode the Feedback tab is running is on screen. Feedback is where
  // the viewer is; Live shows the same episode in its own frame.
  if (b.dataset.mode === "replay") return;
  state.live.host = null;
  chrome();
  syncListNav();
});
// An episode whose stream has ended is whole and stored, and only waits to
// be shown: there is nothing left to stop.
$("btn-stop").onclick = () => { if (!state.live.over) stopLive("stopped"); };
$("page-prev").onclick = () => showPage(state.list.page - 1);
$("page-next").onclick = () => showPage(state.list.page + 1);
$("btn-ask").onclick = () => ask();
$("btn-new").onclick = resetLive;
$("btn-list").onclick = () => { state.list.open = !state.list.open; syncListNav(); };
$("list-search").value = "";             // a reload may have put the last search back in the box
$("list-search").addEventListener("input", () => searchList(false));
$("list-search").addEventListener("keydown", (e) => {
  if (e.key === "Enter") searchList(true);
  // Escape empties a search; with none, it does what it does elsewhere.
  if (e.key === "Escape" && e.target.value) { e.stopPropagation(); e.target.value = ""; searchList(true); }
});
// Only the sessions not marked, and back: each press starts from those not marked then.
$("bar-note").onclick = () => {
  const L = state.list;
  if (L.kind !== "sessions" || !L.chip) return;
  L.unmarked = !L.unmarked;
  L.queue = new Set();
  narrowList();
};
$("list-rows").addEventListener("click", (e) => {
  const row = e.target.closest(".row[data-i]");
  if (!row) return;
  const k = +row.dataset.i, r = rowAt(k);
  // A rewind panel the tab has open is put away by a pick in the list.
  if (state.live.host && state.rw && !state.live.running) closeRewind();
  // While the tab runs an episode, a question not run waits for it: its
  // pane is the one the episode is streaming into.
  if (state.live.host && r && r.notRun) return;
  // In a narrow window the list lies over the transcript: a pick puts it away.
  if (window.innerWidth <= 1100) state.list.open = false;
  openRow(k);
});

// The legend folds away at a click on its title, to free the map under it.
$("legend").querySelector(".legend-title").onclick = () => $("legend").classList.toggle("folded");
if ($("graph-pane").clientWidth < 760) $("legend").classList.add("folded");
// The transcript's own buttons: a verdict on the answer, a rewind of a turn,
// and, while a rewind panel is open, a node name in an observation.
$("transcript").addEventListener("click", (e) => {
  // A link to a stored record. One to the record the URL already names (a
  // stopped rewind points back at its parent, whose link the URL kept)
  // changes no hash, so the record is loaded by hand.
  const link = e.target.closest('a[href^="#replay/"]');
  if (link) state.openAt = "end";        // a record reached by a link opens on its answer
  if (link && link.getAttribute("href") === location.hash) {
    e.preventDefault();
    if (state.mode !== "replay") setMode("replay", { want: parseReplayHash() });
    else route(parseReplayHash());
    return;
  }
  if (e.target.closest(".run-q")) return runQuestion();
  if (e.target.closest(".run-budget")) return;       // its box is typed into, not a step to go to
  const fb = e.target.closest(".fb-btn");
  if (fb) return sendFeedback(fb.dataset.fb === "up");
  const rw = e.target.closest(".rw-btn");
  if (rw) return openRewind(rw.dataset.rw === "final" ? "final" : +rw.dataset.rw);
  const nm = e.target.closest(".nm");
  if (nm && state.rw && state.rw.alt && !nm.closest(".card.future, .card.later")) return pickNode(nm.dataset.n, e.shiftKey);
  // Anywhere else on a card: go to its step. Not on its controls, not while
  // text is being selected, and with a rewind panel open not inside an
  // observation, where a click is for a node's name.
  const card = e.target.closest(".card[data-step]");
  if (!card || card.classList.contains("gen") || card.classList.contains("current")) return;
  if (e.target.closest("button, a, input, textarea, select, summary, label")) return;
  if (state.rw && e.target.closest("details.obs")) return;
  if (String(window.getSelection())) return;
  goStep(+card.dataset.step, card);
});
$("transcript").addEventListener("change", (e) => {
  if (e.target.classList.contains("fb-note")) sendFeedback(null, true);
});
$("transcript").addEventListener("keydown", (e) => {
  if (e.target.id === "run-budget" && e.key === "Enter") { e.preventDefault(); return runQuestion(); }
  if (e.target.classList.contains("fb-note") && e.key === "Enter") e.target.blur();
});
$("q-input").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); ask(); } });
$("budget").addEventListener("input", () => { state.live.budgetTouched = true; });
$("budget").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); ask(); } });
$("live-pill").onclick = () => {
  const st = state.live.status || {};
  if (st.state === "cold" || st.state === "error") warmModel();
};
// The about panel: a click on ? toggles it, anything else closes it.
$("btn-about").onclick = (e) => {
  e.stopPropagation();
  const open = $("about").classList.toggle("hidden");
  $("btn-about").classList.toggle("on", !open);
};
$("about").addEventListener("click", (e) => e.stopPropagation());
document.addEventListener("click", () => { $("about").classList.add("hidden"); $("btn-about").classList.remove("on"); hideSamples(); });
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    $("about").classList.add("hidden"); $("btn-about").classList.remove("on");
    // The list of samples first, if it is open; then, in a narrow window, the
    // list lying over the transcript; the rewind panel on the next press.
    if (!$("samples").classList.contains("hidden")) hideSamples();
    else if (window.innerWidth <= 1100 && inFeedback() && state.list.open) { state.list.open = false; syncListNav(); }
    else if (state.rw) closeRewind();
  }
  if (["SELECT", "INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
  // Shift with ↑ or ↓: the row before or after in Replay's list.
  if (e.shiftKey && (e.key === "ArrowUp" || e.key === "ArrowDown") && state.mode === "replay"
      && (state.src || state.list.pick)) {
    e.preventDefault();
    return stepList(e.key === "ArrowUp" ? -1 : 1);
  }
  if (e.key === "ArrowRight") goStep(state.step + 1);
  if (e.key === "ArrowLeft") goStep(state.step - 1);
  if (e.key === "Home") goStep(0);
  if (e.key === "End") goStep(state.maxStep);
  // Space plays, but not while a rewind panel is open.
  if (e.key === " " && !state.rw) { e.preventDefault(); togglePlay(); }
});

// The hash selects replay and carries what it shows: a record
// (#replay/run/item), a stored run's list (#replay/run), a question set's
// list (#replay/@set). A hash set after load is honoured, and so are the
// browser's back and forward.
window.addEventListener("hashchange", () => {
  const mode = modeFromHash(), w = parseReplayHash();
  if (mode !== state.mode) return setMode(mode, { want: w || {} });
  if (mode !== "replay") return;
  state.link = location.hash;
  // A record other than the one on screen, or a list.
  if (!(w && w.item) || w.run !== state.replay.run || w.item !== state.replay.item) route(w);
});
// A live link can carry the question and budget (?q=…&budget=…). It fills
// the box and waits for the viewer: a link does not start an episode.
{
  const params = new URLSearchParams(location.search);
  if (params.get("q")) $("q-input").value = params.get("q");
  if (params.get("budget")) { $("budget").value = params.get("budget"); state.live.budgetTouched = true; }
}
setMode(modeFromHash(), { want: parseReplayHash() || {} });
