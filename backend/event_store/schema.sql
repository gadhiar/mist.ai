-- MIST Event Store Schema
-- Layer 1: Immutable conversation event storage.
-- Applied idempotently via EventStore.initialize().

PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

-- Conversation session lifecycle
CREATE TABLE IF NOT EXISTS conversation_sessions (
    session_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,                -- ISO-8601
    ended_at TEXT,                           -- ISO-8601, NULL if still active
    turn_count INTEGER DEFAULT 0,
    input_modality TEXT DEFAULT 'voice',     -- 'voice', 'text', 'api'
    origin TEXT NOT NULL DEFAULT 'real'      -- 'real', 'test', 'seed'
);

-- Individual conversation turns (immutable after creation)
CREATE TABLE IF NOT EXISTS conversation_turn_events (
    event_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES conversation_sessions(session_id),
    turn_index INTEGER NOT NULL,
    timestamp TEXT NOT NULL,                 -- ISO-8601

    -- Raw conversation data (NEVER changes)
    user_utterance TEXT NOT NULL,
    system_response TEXT NOT NULL,

    -- Context window (what the LLM actually saw)
    context_window TEXT,                     -- JSON: [{"role": "user", "content": "..."}, ...]

    -- RAG context (what retrieval injected)
    retrieval_context TEXT,                  -- JSON: {"doc_chunks": [...], "graph_facts": [...]}

    -- Tool usage
    tool_calls TEXT,                         -- JSON: [{"name": "...", "args": {...}, "result_summary": "..."}]

    -- Audio reference
    audio_hash TEXT,                         -- SHA-256 of audio file in archive
    audio_format TEXT,                       -- "wav", "opus"
    audio_duration_ms INTEGER,
    audio_sample_rate INTEGER,

    -- Model metadata
    stt_model TEXT,
    tts_model TEXT,
    llm_model TEXT,
    llm_parameters TEXT,                     -- JSON: {"temperature": 0.7, "top_p": 1.0, ...}

    -- Versioning
    ontology_version TEXT NOT NULL DEFAULT '1.0.0',

    -- Immutability timestamp
    created_at TEXT NOT NULL DEFAULT (datetime('now')),

    -- Turn outcome (MIS-127). NULL on every turn logged before these columns existed.
    -- Kept after the original columns so a fresh database and one migrated by
    -- EventStore.initialize(), whose ALTER TABLE ADD COLUMN appends, have the same column order.
    turn_outcome TEXT,                       -- 'completed', 'interrupted', 'superseded', 'error'
    generated_response TEXT,                 -- full generated text; longer than system_response
                                             -- when an interrupted turn logs only what was heard
    turn_modality TEXT,                      -- 'voice', 'text'

    -- Who answered the turn: 'model' or 'capability' (a capability's template
    -- was the whole reply). NULL: recorded before the column existed, read as
    -- 'model'. Last, after the turn outcome columns, so `EventStore.initialize`'s
    -- ALTER TABLE on an older database gives the same column order as this CREATE.
    answered_by TEXT
);

-- Re-extraction job tracking (Phase 5)
CREATE TABLE IF NOT EXISTS re_extraction_jobs (
    job_id TEXT PRIMARY KEY,
    target_ontology_version TEXT NOT NULL,
    source_ontology_version TEXT,
    status TEXT NOT NULL DEFAULT 'pending',   -- 'pending', 'running', 'paused', 'completed', 'failed'
    total_events INTEGER DEFAULT 0,
    processed INTEGER DEFAULT 0,
    failed INTEGER DEFAULT 0,
    last_event_id TEXT,
    started_at TEXT,
    updated_at TEXT,
    errors TEXT                               -- JSON array of error strings
);

-- Graph health history (Phase 4)
CREATE TABLE IF NOT EXISTS graph_health_events (
    event_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    health_score REAL NOT NULL,
    metrics TEXT NOT NULL,                    -- JSON: component scores
    entity_count INTEGER,
    relationship_count INTEGER,
    archived_count INTEGER,
    community_count INTEGER
);

-- Curation job run ledger (D3): one row per curation job EXECUTION.
--
-- Distinct from `graph_health_events` above, which is a metric TIME SERIES for
-- one job. This is the audit fact for all of them: it answers "did the job run,
-- what did it look at, and what did it change" for every registered job,
-- including the ones that mutate nothing and the ones that raised.
--
-- The three facts are deliberately separate columns rather than one summary,
-- because the failure this table exists to expose is a job that returns zeros
-- WITHOUT LOOKING -- indistinguishable in the logs from a job that looked and
-- correctly found nothing. `examined` and `produced` separate those:
--   examined > 0, produced = 0  -> ran, looked at N, changed nothing (idle)
--   examined = 0, produced = 0  -> ran, looked at nothing (empty input OR inert)
--   examined IS NULL            -> the result type declares no examined counter
--   produced IS NULL            -> read-only job (measures, never mutates), or
--                                  outcome='failed' so no result exists
CREATE TABLE IF NOT EXISTS curation_job_runs (
    run_id TEXT PRIMARY KEY,
    job_name TEXT NOT NULL,
    trigger_source TEXT NOT NULL,             -- 'scheduled', 'manual'
    started_at TEXT NOT NULL,                 -- ISO-8601, scheduler-measured
    duration_ms REAL NOT NULL,                -- scheduler-measured wall clock
    outcome TEXT NOT NULL,                    -- 'completed', 'failed'
    result_type TEXT,                         -- class name run() returned
    examined INTEGER,                         -- see note above
    produced INTEGER,                         -- see note above
    metrics TEXT,                             -- JSON: every field of the result
    error TEXT                                -- NULL unless outcome='failed'
);

-- Materialized graph registry (Phase 5)
CREATE TABLE IF NOT EXISTS materialized_graph_registry (
    graph_id TEXT PRIMARY KEY,
    ontology_version TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    is_active INTEGER DEFAULT 0,
    generation_stats TEXT,                    -- JSON
    source_event_count INTEGER,
    neo4j_database TEXT DEFAULT 'neo4j'
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_turns_session ON conversation_turn_events(session_id);
CREATE INDEX IF NOT EXISTS idx_turns_timestamp ON conversation_turn_events(timestamp);
CREATE INDEX IF NOT EXISTS idx_turns_ontology ON conversation_turn_events(ontology_version);
CREATE INDEX IF NOT EXISTS idx_curation_runs_job ON curation_job_runs(job_name, started_at);
CREATE INDEX IF NOT EXISTS idx_health_events_time ON graph_health_events(timestamp);

-- Append-only epoch ledger (F3): records each (ontology, extraction, model)
-- epoch so the graph is a projection of (log, epoch). Never mutated.
CREATE TABLE IF NOT EXISTS epoch_ledger (
    epoch_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ontology_version TEXT NOT NULL,
    extraction_version TEXT NOT NULL,
    model_hash TEXT NOT NULL,
    activated_at TEXT NOT NULL,
    prev_epoch_id INTEGER,
    provisional INTEGER NOT NULL DEFAULT 0  -- R1.4 Task 7 (spec O2): 1 = bootstrap
                                             -- placeholder, may be superseded by R1.6
);

-- ---------------------------------------------------------------------------
-- Extraction backlog (T2a). The backlog itself is NOT a table: a turn is
-- inference-pending when the extraction cache has no row for it under the
-- active epoch, and apply-pending when it has a row but no `applied` marker
-- below. These tables hold only what the log and the cache cannot say.
-- All four are new tables, so `CREATE TABLE IF NOT EXISTS` is the whole
-- migration: `EventStore.initialize()` runs this script on every open, and a
-- database created before T2a gains them on its next open with every existing
-- row untouched.
-- ---------------------------------------------------------------------------

-- Per-(turn, epoch) apply progress. stage='curated' means Stages 3-8 finished
-- for this turn and only the Stage 9 operations remain; stage='applied' means
-- the turn is done. source='activation' marks turns the pre-T2a live path had
-- already applied when the backlog first activated for this epoch;
-- source='cutover' marks turns a promoted epoch cutover's swapped-in graph
-- already contains (`EventStore.promote_epoch_cutover`).
CREATE TABLE IF NOT EXISTS extraction_applied (
    event_id TEXT NOT NULL,
    epoch_id INTEGER NOT NULL,
    stage TEXT NOT NULL,                      -- 'curated', 'applied'
    source TEXT NOT NULL,                     -- 'dispatcher', 'activation', 'cutover'
    updated_at TEXT NOT NULL,                 -- ISO-8601, wall clock (audit only)
    PRIMARY KEY (event_id, epoch_id)
);

-- One row per extraction-service call the dispatcher made for a turn.
-- `counted` = 1 only for job-attributable failures (retryable upstream_llm,
-- timeout, a reply that failed validation): those, and only those, count
-- toward the dead-letter limit. `retired` = 1 once `retry-dead-letters` has put
-- the turn back into the backlog, so the count restarts without deleting audit
-- history.
CREATE TABLE IF NOT EXISTS extraction_attempts (
    attempt_row INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    epoch_id INTEGER NOT NULL,
    attempt INTEGER NOT NULL,                 -- 1-based, per (event_id, epoch_id)
    job_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,                    -- "{session_id}:{turn_index}"
    started_at TEXT NOT NULL,                 -- ISO-8601
    finished_at TEXT NOT NULL,                -- ISO-8601
    duration_ms REAL NOT NULL,
    error_code TEXT,                          -- ErrorCode value, 'unreachable', 'invalid_response'
    outcome TEXT NOT NULL,                    -- 'extracted', 'failed', 'dead_lettered', 'deferred'
    counted INTEGER NOT NULL DEFAULT 0,
    retired INTEGER NOT NULL DEFAULT 0
);

-- The first-activation floor, one row per epoch, written once. Turns logged
-- before it that had a cache row were applied by the pre-T2a live path; turns
-- logged before it that had none are listed in extraction_legacy_turns and are
-- never dispatched (applying them now would violate log order).
CREATE TABLE IF NOT EXISTS extraction_activation (
    epoch_id INTEGER PRIMARY KEY,
    activated_at TEXT NOT NULL,               -- ISO-8601
    turns_at_activation INTEGER NOT NULL,
    marked_applied INTEGER NOT NULL,
    legacy_unextracted INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS extraction_legacy_turns (
    event_id TEXT NOT NULL,
    epoch_id INTEGER NOT NULL,
    PRIMARY KEY (event_id, epoch_id)
);

CREATE INDEX IF NOT EXISTS idx_extraction_attempts_turn
    ON extraction_attempts(event_id, epoch_id);

-- ---------------------------------------------------------------------------
-- Epoch cutover (T2b). A CANDIDATE epoch, not a ledger row: `epoch_ledger`'s
-- latest row IS the active epoch (`EventStore.get_current_epoch`), so writing
-- the candidate there would make it live at once. The candidate is appended to
-- the ledger only by `EventStore.promote_epoch_cutover`, in the same
-- transaction that writes the new epoch's backlog activation.
--
-- state: 'filling' (the dispatcher is re-extracting the whole log under the
-- candidate stamps), 'ready' (every logged turn has a candidate cache row),
-- 'checked' (a staging rebuild under the candidate passed its gates),
-- 'promoted', 'abandoned'. At most one row is open (filling/ready/checked);
-- `begin_epoch_cutover` enforces it inside BEGIN IMMEDIATE.
--
-- model_hash is the COMPOSED stamp (`compose_model_hash`), the value the
-- extraction cache is keyed under; bare_model_hash is the service's own
-- identity, the value `/v1/info` reports. Service attempts made while filling
-- are recorded in `extraction_attempts` under epoch_id = -cutover_id, a
-- namespace no ledger row can occupy (ledger ids are AUTOINCREMENT, >= 1).
--
-- A new table, so `CREATE TABLE IF NOT EXISTS` is the whole migration. The
-- binding columns below `updated_at` came later; `EventStore.initialize()`
-- adds them to an older table with a guarded ALTER, so a row written before
-- them reads as an unbound candidate (all NULL).
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS epoch_cutover (
    cutover_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ontology_version TEXT NOT NULL,
    extraction_version TEXT NOT NULL,
    model_hash TEXT NOT NULL,                 -- composed, via compose_model_hash
    bare_model_hash TEXT NOT NULL,            -- what the service's /v1/info reports
    requested_at TEXT NOT NULL,               -- ISO-8601
    state TEXT NOT NULL,                      -- filling, ready, checked, promoted, abandoned
    source_epoch_id INTEGER,                  -- the active epoch when the cutover began
    rebuild_job_id TEXT,                      -- LogRegenerator job id of the passing check
    rebuilt_through_event_id TEXT,            -- last turn the passing check replayed
    check_report TEXT,                        -- JSON, the latest check (pass or fail)
    promoted_epoch_id INTEGER,                -- the ledger row promotion appended
    updated_at TEXT NOT NULL,                 -- ISO-8601
    -- The candidate's identity binding, written once by `bind_cutover_identity`
    -- and copied to `epoch_identity` by promotion. NULL serving_identity:
    -- unbound. Same meaning as the `epoch_identity` columns of the same names.
    serving_identity TEXT,
    serving_components TEXT,                  -- JSON
    dispatch_identity TEXT,
    dispatch_components TEXT,                 -- JSON
    identity_namespace TEXT,                  -- NULL: the 3-part cache key
    binding_source TEXT,                      -- adopted, first-contact, operator
    binding_evidence TEXT,                    -- JSON
    bound_at TEXT                             -- ISO-8601
);

-- ---------------------------------------------------------------------------
-- Epoch identity (mist-extraction-epoch-identity). The ledger triple does not
-- cover the serving settings (the extraction service's `si1-` serving
-- identity) or the backend's dispatch settings (`di1-` dispatch identity), so
-- an epoch is bound to both once, here, and its ledger row and epoch_id never
-- change. identity_namespace is the extraction cache namespace the epoch reads
-- and writes: NULL is the 3-part key every row written before this table used;
-- otherwise `serving_identity+dispatch_identity`.
--
-- source: 'promoted' (copied from the cutover's binding in the promotion
-- transaction), 'adopted' (existing rows agree with the service),
-- 'first-contact' (no rows yet), 'operator' (`admin epoch accept`).
-- Written once, never updated: `EventStore.bind_epoch_identity`.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS epoch_identity (
    epoch_id INTEGER PRIMARY KEY,             -- epoch_ledger.epoch_id
    serving_identity TEXT NOT NULL,
    serving_components TEXT NOT NULL,         -- JSON, the service's components
    dispatch_identity TEXT NOT NULL,
    dispatch_components TEXT NOT NULL,        -- JSON
    identity_namespace TEXT,                  -- NULL: the 3-part cache key
    source TEXT NOT NULL,                     -- promoted, adopted, first-contact, operator
    evidence TEXT NOT NULL,                   -- JSON, what the binding verified
    bound_at TEXT NOT NULL                    -- ISO-8601
);

-- An operator's acceptance of a live identity for one target, which the
-- dispatcher binds with source 'operator' while the live identities equal
-- these. target_id is an epoch_id, or -cutover_id for a candidate (the
-- convention `extraction_attempts` uses, above).
CREATE TABLE IF NOT EXISTS epoch_identity_acceptance (
    target_id INTEGER PRIMARY KEY,
    serving_identity TEXT NOT NULL,
    dispatch_identity TEXT NOT NULL,
    note TEXT NOT NULL,
    accepted_at TEXT NOT NULL                 -- ISO-8601
);

-- ---------------------------------------------------------------------------
-- Uptime ledger (T15). One row per run of ticks with the same /health status:
-- the server's tick loop extends the newest row's last_seen_at while the
-- status holds, and starts a new row on a change, after a gap longer than
-- 2.5 tick periods, on the first tick after a start, or when the clock steps
-- back. Written only by `record_status_tick` in
-- `backend/event_store/status_intervals.py`, over its own connection.
--
-- degraded_beneath: for a yielded row, whether a check other than the
-- yielded one was not up, so a yield over a sound system can be told from
-- one that hid a fault. Always 0 for the other statuses.
--
-- started_at and last_seen_at are ISO-8601 UTC. Time after a row's
-- last_seen_at is unrecorded, never up. A new table, so
-- `CREATE TABLE IF NOT EXISTS` is the whole migration.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS instance_status_intervals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    status TEXT NOT NULL
        CHECK (status IN ('healthy', 'degraded', 'yielded', 'unhealthy')),
    degraded_beneath INTEGER NOT NULL DEFAULT 0 CHECK (degraded_beneath IN (0, 1)),
    started_at TEXT NOT NULL,                 -- ISO-8601 UTC
    last_seen_at TEXT NOT NULL                -- ISO-8601 UTC
);

-- ---------------------------------------------------------------------------
-- Memory corrections (mist-read-path T21, Design point 12). A forget or a
-- correct of one fact, recorded by `backend/memory/corrections.py`'s
-- CorrectionService and suppressed by the read path from the moment it is
-- logged. `memory_corrections` is the log: append-only, which the two
-- triggers below enforce, so a rebuild replays exactly what the user asked.
-- `memory_corrections_applied` is the graph's progress through it, keyed by
-- (correction_id, epoch_id) like `extraction_applied`, so the log rows never
-- change and a new epoch sees every correction as unapplied. Both are new
-- tables, so `CREATE TABLE IF NOT EXISTS` is the whole migration.
--
-- recorded_at is ISO-8601 UTC with microseconds, one fixed width, so the
-- text order is the time order: the log lists by (recorded_at,
-- correction_id). source_event_id is the turn that issued the correction,
-- NULL for one with no turn (ws, cli) or whose turn could not be appended.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS memory_corrections (
    correction_id TEXT PRIMARY KEY,           -- 'corr-' + uuid4 hex
    recorded_at TEXT NOT NULL,                -- ISO-8601 UTC, microseconds
    action TEXT NOT NULL CHECK (action IN ('forget', 'correct')),
    fact_key TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    subject_name TEXT NOT NULL,
    relation TEXT NOT NULL,
    object_id TEXT NOT NULL,
    object_name TEXT NOT NULL,
    replacement_object_name TEXT,             -- set exactly for 'correct'
    surface TEXT NOT NULL CHECK (surface IN ('ws', 'tool', 'cli')),
    session_id TEXT,
    conversation_id TEXT,
    turn_index INTEGER,
    source_event_id TEXT,
    origin TEXT NOT NULL,
    CHECK ((action = 'correct') = (replacement_object_name IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS idx_memory_corrections_order
    ON memory_corrections(recorded_at, correction_id);

CREATE TRIGGER IF NOT EXISTS memory_corrections_no_update
BEFORE UPDATE ON memory_corrections
BEGIN
    SELECT RAISE(ABORT, 'memory_corrections is append-only');
END;

CREATE TRIGGER IF NOT EXISTS memory_corrections_no_delete
BEFORE DELETE ON memory_corrections
BEGIN
    SELECT RAISE(ABORT, 'memory_corrections is append-only');
END;

CREATE TABLE IF NOT EXISTS memory_corrections_applied (
    correction_id TEXT NOT NULL,
    epoch_id INTEGER NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('applied', 'noop', 'unresolved')),
    applied_at TEXT NOT NULL,                 -- ISO-8601
    PRIMARY KEY (correction_id, epoch_id)
);

-- Scorecard telemetry (mist-daily-scorecard T1). What the daily scorecard
-- measures her use by: one row per finished turn, its tool calls, wakes,
-- barge-ins, dropped utterances, flags, sittings, attestations, review
-- samples and ratings, host events, component status and graph size, and the
-- kept reply clips. `backend/telemetry/writer.py`'s TelemetryWriter writes
-- every row except `component_status_intervals` and `turn_marks`, over its own
-- connection, never `EventStore`'s.
--
-- The tables are append-only by trigger, as `memory_corrections` is, with
-- three exceptions: `session_endpoints.disconnected_at` and
-- `reply_audio_clips.deleted_at` are each set once, from NULL, and every other
-- column of those rows is frozen; `component_status_intervals` is a ledger
-- like `instance_status_intervals`, whose open row's `last_seen_at` moves
-- forward each tick while every other column is frozen. DELETE is refused on
-- all of them. None holds a foreign key into an older table, so a previous
-- release ignores them. All new tables, so `CREATE TABLE IF NOT EXISTS` is
-- the whole migration.
--
-- Times are ISO-8601 UTC text. Booleans are INTEGER 0 or 1. Columns named
-- `*_json` hold JSON text the producer encoded. No table holds audio.
-- ---------------------------------------------------------------------------

-- One row per WebSocket session, so every turn is attributable to a device.
CREATE TABLE IF NOT EXISTS session_endpoints (
    session_id TEXT PRIMARY KEY NOT NULL,
    endpoint TEXT NOT NULL,                   -- 'desktop', or the room device's name
    endpoint_kind TEXT NOT NULL,
    origin TEXT NOT NULL,                     -- 'real', 'test', 'seed'
    connected_at TEXT NOT NULL,
    disconnected_at TEXT                      -- set once, when the session ends
);

CREATE TRIGGER IF NOT EXISTS session_endpoints_set_once
BEFORE UPDATE ON session_endpoints
WHEN OLD.disconnected_at IS NOT NULL
    OR julianday(NEW.disconnected_at) IS NULL
    OR NEW.rowid IS NOT OLD.rowid
    OR NEW.session_id IS NOT OLD.session_id
    OR NEW.endpoint IS NOT OLD.endpoint
    OR NEW.endpoint_kind IS NOT OLD.endpoint_kind
    OR NEW.origin IS NOT OLD.origin
    OR NEW.connected_at IS NOT OLD.connected_at
BEGIN
    SELECT RAISE(ABORT, 'session_endpoints: only disconnected_at changes, once, from NULL');
END;

CREATE TRIGGER IF NOT EXISTS session_endpoints_no_delete
BEFORE DELETE ON session_endpoints
BEGIN
    SELECT RAISE(ABORT, 'session_endpoints is append-only');
END;

-- One row per resolved turn. request_text is set only when the turn has no
-- event_id (it never reached `conversation_turn_events`). stamps_json holds
-- milliseconds from the end of speech; segments_json is a list of
-- {i, text, samples, sent_ms, play_ms, played}.
CREATE TABLE IF NOT EXISTS turn_telemetry (
    turn_id TEXT PRIMARY KEY NOT NULL,        -- the wire turn id
    event_id TEXT,
    session_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    endpoint_kind TEXT NOT NULL,
    modality TEXT NOT NULL,                   -- 'voice', 'text'
    origin TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN (
        'completed', 'interrupted', 'superseded', 'error',
        'refused_yielded', 'refused_no_model', 'merged', 'held_cancelled'
    )),
    merged_into TEXT,                         -- the turn whose request carried this one's words
    request_text TEXT,
    gpu_state TEXT NOT NULL,
    power_level TEXT NOT NULL,
    tts_engine TEXT,                          -- NULL when no speech was synthesized
    stamps_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,               -- the TurnMetricsMessage fields
    segments_json TEXT NOT NULL,
    played_samples INTEGER NOT NULL,
    played_words INTEGER NOT NULL,
    cut_reason TEXT,                          -- NULL unless the reply was cut
    capture_version INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_turn_telemetry_started ON turn_telemetry(started_at);
CREATE INDEX IF NOT EXISTS idx_turn_telemetry_session ON turn_telemetry(session_id);

CREATE TRIGGER IF NOT EXISTS turn_telemetry_no_update
BEFORE UPDATE ON turn_telemetry
BEGIN
    SELECT RAISE(ABORT, 'turn_telemetry is append-only');
END;

CREATE TRIGGER IF NOT EXISTS turn_telemetry_no_delete
BEFORE DELETE ON turn_telemetry
BEGIN
    SELECT RAISE(ABORT, 'turn_telemetry is append-only');
END;

-- An utterance ingress dropped, or the open one at a power-off. No text.
CREATE TABLE IF NOT EXISTS utterance_drops (
    drop_id TEXT PRIMARY KEY NOT NULL,
    at TEXT NOT NULL,
    session_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    utterance_id TEXT,
    reason TEXT NOT NULL,                     -- the ingress DropReason, or 'power_off'
    gpu_state TEXT NOT NULL,
    duration_ms INTEGER
);

CREATE INDEX IF NOT EXISTS idx_utterance_drops_at ON utterance_drops(at);

CREATE TRIGGER IF NOT EXISTS utterance_drops_no_update
BEFORE UPDATE ON utterance_drops
BEGIN
    SELECT RAISE(ABORT, 'utterance_drops is append-only');
END;

CREATE TRIGGER IF NOT EXISTS utterance_drops_no_delete
BEFORE DELETE ON utterance_drops
BEGIN
    SELECT RAISE(ABORT, 'utterance_drops is append-only');
END;

-- One row per tool call in a turn. data_json is the redacted WebSocket
-- payload, at most 2 KB.
CREATE TABLE IF NOT EXISTS tool_outcomes (
    turn_id TEXT NOT NULL,
    call_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    capability TEXT,
    status TEXT NOT NULL,
    started_ms INTEGER,
    ended_ms INTEGER,
    effect_unknown INTEGER NOT NULL CHECK (effect_unknown IN (0, 1)),
    args_summary TEXT,
    data_json TEXT,
    PRIMARY KEY (turn_id, call_id)
);

CREATE TRIGGER IF NOT EXISTS tool_outcomes_no_update
BEFORE UPDATE ON tool_outcomes
BEGIN
    SELECT RAISE(ABORT, 'tool_outcomes is append-only');
END;

CREATE TRIGGER IF NOT EXISTS tool_outcomes_no_delete
BEFORE DELETE ON tool_outcomes
BEGIN
    SELECT RAISE(ABORT, 'tool_outcomes is append-only');
END;

-- Named instants in a turn, in milliseconds from the end of speech; the
-- extension point for clip-clock marks.
CREATE TABLE IF NOT EXISTS turn_marks (
    turn_id TEXT NOT NULL,
    name TEXT NOT NULL,
    ms INTEGER NOT NULL,
    source TEXT NOT NULL,
    PRIMARY KEY (turn_id, name)
);

CREATE TRIGGER IF NOT EXISTS turn_marks_no_update
BEFORE UPDATE ON turn_marks
BEGIN
    SELECT RAISE(ABORT, 'turn_marks is append-only');
END;

CREATE TRIGGER IF NOT EXISTS turn_marks_no_delete
BEFORE DELETE ON turn_marks
BEGIN
    SELECT RAISE(ABORT, 'turn_marks is append-only');
END;

-- One row per wake decision. outcome is the controller's own decision name.
CREATE TABLE IF NOT EXISTS wake_events (
    wake_id TEXT PRIMARY KEY NOT NULL,
    at TEXT NOT NULL,
    session_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    spotter TEXT NOT NULL CHECK (spotter IN ('server', 'endpoint', 'followup')),
    keyword TEXT,
    score REAL,
    reference_score REAL,
    verifier_score REAL,
    outcome TEXT NOT NULL,
    during_own_speech INTEGER NOT NULL CHECK (during_own_speech IN (0, 1)),
    wake_screen_ms INTEGER,
    turn_id TEXT
);

CREATE INDEX IF NOT EXISTS idx_wake_events_at ON wake_events(at);

CREATE TRIGGER IF NOT EXISTS wake_events_no_update
BEFORE UPDATE ON wake_events
BEGIN
    SELECT RAISE(ABORT, 'wake_events is append-only');
END;

CREATE TRIGGER IF NOT EXISTS wake_events_no_delete
BEFORE DELETE ON wake_events
BEGIN
    SELECT RAISE(ABORT, 'wake_events is append-only');
END;

CREATE TABLE IF NOT EXISTS barge_in_events (
    barge_id TEXT PRIMARY KEY NOT NULL,
    at TEXT NOT NULL,
    session_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    source TEXT NOT NULL,
    verdict TEXT NOT NULL,
    reaction_ms INTEGER,
    self_interruption INTEGER NOT NULL CHECK (self_interruption IN (0, 1)),
    overlap_words INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_barge_in_events_at ON barge_in_events(at);

CREATE TRIGGER IF NOT EXISTS barge_in_events_no_update
BEFORE UPDATE ON barge_in_events
BEGIN
    SELECT RAISE(ABORT, 'barge_in_events is append-only');
END;

CREATE TRIGGER IF NOT EXISTS barge_in_events_no_delete
BEFORE DELETE ON barge_in_events
BEGIN
    SELECT RAISE(ABORT, 'barge_in_events is append-only');
END;

-- A flag on a turn. A retraction is a new row whose `retracts` names the
-- flag it withdraws; the flagged row itself never changes.
CREATE TABLE IF NOT EXISTS turn_flags (
    flag_id TEXT PRIMARY KEY NOT NULL,
    at TEXT NOT NULL,
    turn_id TEXT,                             -- NULL when no turn could be resolved
    event_id TEXT,
    source TEXT NOT NULL CHECK (source IN ('desktop', 'device', 'cli')),
    endpoint TEXT NOT NULL,
    reason TEXT NOT NULL CHECK (reason IN (
        'wrong_action', 'wrong_words', 'unasked', 'voice', 'timing', 'other', 'unspecified'
    )),
    note TEXT,
    retracts TEXT
);

CREATE INDEX IF NOT EXISTS idx_turn_flags_turn ON turn_flags(turn_id);
CREATE INDEX IF NOT EXISTS idx_turn_flags_at ON turn_flags(at);

CREATE TRIGGER IF NOT EXISTS turn_flags_no_update
BEFORE UPDATE ON turn_flags
BEGIN
    SELECT RAISE(ABORT, 'turn_flags is append-only');
END;

CREATE TRIGGER IF NOT EXISTS turn_flags_no_delete
BEFORE DELETE ON turn_flags
BEGIN
    SELECT RAISE(ABORT, 'turn_flags is append-only');
END;

-- The start and stop of a tagged sitting. max_minutes is set on 'start'.
CREATE TABLE IF NOT EXISTS sitting_events (
    id TEXT PRIMARY KEY NOT NULL,
    at TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('start', 'stop')),
    sitting_id TEXT NOT NULL,
    label TEXT,
    endpoint TEXT,
    max_minutes INTEGER,
    source TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sitting_events_sitting ON sitting_events(sitting_id);

CREATE TRIGGER IF NOT EXISTS sitting_events_no_update
BEFORE UPDATE ON sitting_events
BEGIN
    SELECT RAISE(ABORT, 'sitting_events is append-only');
END;

CREATE TRIGGER IF NOT EXISTS sitting_events_no_delete
BEFORE DELETE ON sitting_events
BEGIN
    SELECT RAISE(ABORT, 'sitting_events is append-only');
END;

-- A hand attestation of one row of one bar line. value is set when result
-- is 'value'.
CREATE TABLE IF NOT EXISTS bar_attestations (
    id TEXT PRIMARY KEY NOT NULL,
    at TEXT NOT NULL,
    line TEXT NOT NULL,
    "row" TEXT NOT NULL,
    result TEXT NOT NULL CHECK (result IN ('pass', 'fail', 'value')),
    value REAL,
    note TEXT,
    source TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS bar_attestations_no_update
BEFORE UPDATE ON bar_attestations
BEGIN
    SELECT RAISE(ABORT, 'bar_attestations is append-only');
END;

CREATE TRIGGER IF NOT EXISTS bar_attestations_no_delete
BEFORE DELETE ON bar_attestations
BEGIN
    SELECT RAISE(ABORT, 'bar_attestations is append-only');
END;

-- The weekly review's drawn turns, one per (iso_week, position).
CREATE TABLE IF NOT EXISTS review_samples (
    sample_id TEXT PRIMARY KEY NOT NULL,
    iso_week TEXT NOT NULL,
    drawn_at TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    "class" TEXT NOT NULL,
    position INTEGER NOT NULL,
    seed TEXT NOT NULL,
    rules_version TEXT NOT NULL,
    UNIQUE (iso_week, position)
);

CREATE TRIGGER IF NOT EXISTS review_samples_no_update
BEFORE UPDATE ON review_samples
BEGIN
    SELECT RAISE(ABORT, 'review_samples is append-only');
END;

CREATE TRIGGER IF NOT EXISTS review_samples_no_delete
BEFORE DELETE ON review_samples
BEGIN
    SELECT RAISE(ABORT, 'review_samples is append-only');
END;

-- Ratings of a review sample; the latest row per sample wins.
CREATE TABLE IF NOT EXISTS review_ratings (
    id TEXT PRIMARY KEY NOT NULL,
    at TEXT NOT NULL,
    sample_id TEXT NOT NULL,
    words TEXT NOT NULL CHECK (words IN ('natural', 'off')),
    voice TEXT NOT NULL CHECK (voice IN ('natural', 'off')),
    timing TEXT NOT NULL CHECK (timing IN ('natural', 'off')),
    note TEXT
);

CREATE INDEX IF NOT EXISTS idx_review_ratings_sample ON review_ratings(sample_id, at);

CREATE TRIGGER IF NOT EXISTS review_ratings_no_update
BEFORE UPDATE ON review_ratings
BEGIN
    SELECT RAISE(ABORT, 'review_ratings is append-only');
END;

CREATE TRIGGER IF NOT EXISTS review_ratings_no_delete
BEFORE DELETE ON review_ratings
BEGIN
    SELECT RAISE(ABORT, 'review_ratings is append-only');
END;

-- Lines ingested from the host health watch's JSON log; id comes from the line.
CREATE TABLE IF NOT EXISTS host_events (
    id TEXT PRIMARY KEY NOT NULL,
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    service TEXT,
    cause TEXT,
    detail_json TEXT,
    ingested_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_host_events_at ON host_events(at);

CREATE TRIGGER IF NOT EXISTS host_events_no_update
BEFORE UPDATE ON host_events
BEGIN
    SELECT RAISE(ABORT, 'host_events is append-only');
END;

CREATE TRIGGER IF NOT EXISTS host_events_no_delete
BEFORE DELETE ON host_events
BEGIN
    SELECT RAISE(ABORT, 'host_events is append-only');
END;

-- Per-component status over time, ticked with the uptime ledger: component is
-- 'voice', 'device_listener' or 'endpoint:<name>'. Same row rules as
-- `instance_status_intervals`, enforced here by trigger.
CREATE TABLE IF NOT EXISTS component_status_intervals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    component TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    CHECK (julianday(started_at) IS NOT NULL),
    CHECK (julianday(last_seen_at) >= julianday(started_at))
);

CREATE INDEX IF NOT EXISTS idx_component_status_intervals_component
    ON component_status_intervals(component, id);

CREATE TRIGGER IF NOT EXISTS component_status_intervals_forward_only
BEFORE UPDATE ON component_status_intervals
WHEN NEW.id IS NOT OLD.id
    OR NEW.component IS NOT OLD.component
    OR NEW.status IS NOT OLD.status
    OR NEW.started_at IS NOT OLD.started_at
    OR julianday(NEW.last_seen_at) IS NULL
    OR julianday(NEW.last_seen_at) < julianday(OLD.last_seen_at)
BEGIN
    SELECT RAISE(ABORT, 'component_status_intervals: only last_seen_at changes, forward only');
END;

CREATE TRIGGER IF NOT EXISTS component_status_intervals_no_delete
BEFORE DELETE ON component_status_intervals
BEGIN
    SELECT RAISE(ABORT, 'component_status_intervals is append-only');
END;

-- Size of what she knows, sampled. A count is NULL when its source could not
-- be read at the sample.
CREATE TABLE IF NOT EXISTS graph_size_samples (
    at TEXT PRIMARY KEY NOT NULL,
    graph_nodes INTEGER,
    vault_corpus_files INTEGER,
    label TEXT
);

CREATE TRIGGER IF NOT EXISTS graph_size_samples_no_update
BEFORE UPDATE ON graph_size_samples
BEGIN
    SELECT RAISE(ABORT, 'graph_size_samples is append-only');
END;

CREATE TRIGGER IF NOT EXISTS graph_size_samples_no_delete
BEFORE DELETE ON graph_size_samples
BEGIN
    SELECT RAISE(ABORT, 'graph_size_samples is append-only');
END;

-- A kept reply clip. path is relative to the reply audio directory; the
-- sweeper sets deleted_at once when it removes the file.
CREATE TABLE IF NOT EXISTS reply_audio_clips (
    turn_id TEXT PRIMARY KEY NOT NULL,
    path TEXT NOT NULL,
    sample_rate INTEGER NOT NULL,
    samples INTEGER NOT NULL,
    bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    deleted_at TEXT                           -- set once, from NULL
);

CREATE TRIGGER IF NOT EXISTS reply_audio_clips_set_once
BEFORE UPDATE ON reply_audio_clips
WHEN OLD.deleted_at IS NOT NULL
    OR julianday(NEW.deleted_at) IS NULL
    OR NEW.rowid IS NOT OLD.rowid
    OR NEW.turn_id IS NOT OLD.turn_id
    OR NEW.path IS NOT OLD.path
    OR NEW.sample_rate IS NOT OLD.sample_rate
    OR NEW.samples IS NOT OLD.samples
    OR NEW.bytes IS NOT OLD.bytes
    OR NEW.created_at IS NOT OLD.created_at
BEGIN
    SELECT RAISE(ABORT, 'reply_audio_clips: only deleted_at changes, once, from NULL');
END;

CREATE TRIGGER IF NOT EXISTS reply_audio_clips_no_delete
BEFORE DELETE ON reply_audio_clips
BEGIN
    SELECT RAISE(ABORT, 'reply_audio_clips is append-only');
END;
