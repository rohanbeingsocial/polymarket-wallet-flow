-- Stage A wallet table. Database: pmwi (Polymarket wallet intelligence).
--
-- Layout follows the rules in CLAUDE.md:
--   * raw tape is append-only and pulled by MARKET, so every wallet that ever traded appears;
--   * wallet state and Jev labels are append-only and keyed by as_of, so a backtest can ask
--     "what did we believe about this wallet at time T" and look-ahead is structurally hard;
--   * Jev only sees wallet_snapshots rows; code computes every number in them.
--
-- Idempotent: safe to re-run.

CREATE TABLE IF NOT EXISTS markets (
    condition_id    text PRIMARY KEY,
    question        text NOT NULL,
    description     text,                         -- resolution rules; input to the market-level Jev questions
    slug            text,
    event_slug      text,
    domain          text NOT NULL,
    tags            text[] NOT NULL DEFAULT '{}',
    outcomes        jsonb,                        -- outcome labels in payout order
    token_ids       text[],                       -- CLOB token ids, same order as outcomes
    payouts         jsonb,                        -- final payout vector; NULL until resolved
    closed          boolean NOT NULL,
    start_at        timestamptz,
    end_at          timestamptz,
    resolved_at     timestamptz,
    volume_usd      double precision,
    fee_rate        double precision NOT NULL DEFAULT 0,  -- taker fee: rate * p * (1 - p) per share
    neg_risk        boolean,
    thesis          jsonb,                        -- Jev market-level answers (thesis, what YES means), asked once
    fills_pulled_at timestamptz,                  -- NULL = tape not pulled yet
    fills_count     integer,
    taker_count     integer,
    updated_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS markets_domain_closed ON markets (domain, closed);
-- Small surrogate key so the tens of millions of fill rows do not each repeat a 66-char condition id.
ALTER TABLE markets ADD COLUMN IF NOT EXISTS id integer GENERATED ALWAYS AS IDENTITY;
CREATE UNIQUE INDEX IF NOT EXISTS markets_id ON markets (id);

CREATE TABLE IF NOT EXISTS wallets (
    id          integer GENERATED ALWAYS AS IDENTITY UNIQUE,
    wallet      text PRIMARY KEY,                 -- proxy wallet address, lower-case
    name        text,
    pseudonym   text,
    first_seen  timestamptz,                      -- filled from fills after a pull
    last_seen   timestamptz
);

-- Every fill on every market, maker and taker, stored compactly (~100 bytes a row); read it
-- through fills_readable. outcome_idx is the token's position in markets.token_ids, which is
-- exact; the Data API's own outcome_index is wrong for ~0.1% of tokens and is not stored.
CREATE TABLE IF NOT EXISTS fills (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    market_id   integer NOT NULL REFERENCES markets (id),
    outcome_idx smallint NOT NULL,
    wallet_id   integer NOT NULL REFERENCES wallets (id),
    is_buy      boolean NOT NULL,
    price       double precision NOT NULL,
    size        double precision NOT NULL,
    ts          timestamptz NOT NULL,
    is_taker    boolean NOT NULL,                 -- only taker fills are decisions someone could act on
    tx_hash     bytea NOT NULL
);
CREATE INDEX IF NOT EXISTS fills_market_ts ON fills (market_id, ts);
CREATE INDEX IF NOT EXISTS fills_wallet_ts ON fills (wallet_id, ts);

CREATE OR REPLACE VIEW fills_readable AS
SELECT f.id, m.condition_id, m.question, m.outcomes ->> f.outcome_idx AS outcome,
       w.wallet, coalesce(w.name, w.pseudonym) AS wallet_name,
       CASE WHEN f.is_buy THEN 'BUY' ELSE 'SELL' END AS side,
       f.price, f.size, f.price * f.size AS usd, f.ts, f.is_taker,
       '0x' || encode(f.tx_hash, 'hex') AS tx_hash
FROM fills f
JOIN markets m ON m.id = f.market_id
JOIN wallets w ON w.id = f.wallet_id;

-- What Jev is shown, exactly. One row per wallet per refresh; never updated in place.
CREATE TABLE IF NOT EXISTS wallet_snapshots (
    wallet       text NOT NULL,
    as_of        timestamptz NOT NULL,            -- data cutoff: only fills and resolutions before this
    domain       text NOT NULL,
    stats        jsonb NOT NULL,                  -- resolved markets, win rate, edge, maker share, hold time, ...
    prior        jsonb,                           -- directional habit: usually long, fades favourites, longshots
    size_profile jsonb,
    sample_bets  jsonb,                           -- recent bets with market text, outcome, price, result
    state_hash   text NOT NULL,                   -- hash of the JSON sent to Jev; same hash = skip the call
    created_at   timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (wallet, as_of)
);

-- Jev's verdicts. A wallet's history of labels is the record of how its behaviour changes.
CREATE TABLE IF NOT EXISTS wallet_labels (
    wallet       text NOT NULL,
    as_of        timestamptz NOT NULL,
    state_hash   text NOT NULL,
    model        text NOT NULL,                   -- pinned, e.g. jev-1.13.0, never jev-latest
    template_ver text NOT NULL,
    persona      text NOT NULL,
    probs        jsonb NOT NULL,                  -- probability per persona
    answers      jsonb,                           -- the other fan-out answers (partisan lean, automated, ...)
    tokens       integer,
    created_at   timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (wallet, as_of, model, template_ver),
    FOREIGN KEY (wallet, as_of) REFERENCES wallet_snapshots (wallet, as_of)
);

-- "Turned from noise to informed on Oct 3": every persona change, in order.
CREATE OR REPLACE VIEW persona_changes AS
SELECT wallet, as_of, model, template_ver, prev_persona, persona
FROM (
    SELECT wallet, as_of, model, template_ver, persona,
           lag(persona) OVER (PARTITION BY wallet, model, template_ver ORDER BY as_of) AS prev_persona
    FROM wallet_labels
) x
WHERE prev_persona IS DISTINCT FROM persona AND prev_persona IS NOT NULL;

-- Latest label per wallet, for the live board. Stage B loads this into memory at start-up.
DROP MATERIALIZED VIEW IF EXISTS wallet_current;
CREATE MATERIALIZED VIEW wallet_current AS
SELECT DISTINCT ON (l.wallet)
       l.wallet, l.as_of, l.persona, l.probs, s.prior, s.size_profile, l.model, l.template_ver
FROM wallet_labels l
JOIN wallet_snapshots s USING (wallet, as_of)
ORDER BY l.wallet, l.as_of DESC, l.created_at DESC;
CREATE UNIQUE INDEX IF NOT EXISTS wallet_current_wallet ON wallet_current (wallet);
