import { createChart, CrosshairMode, AreaSeries, LineSeries, BarSeries, CandlestickSeries, HistogramSeries, LineStyle, createSeriesMarkers } from 'lightweight-charts';
export { LineStyle } from 'lightweight-charts';

// src/core/data.ts
var isPosFinite = (n) => typeof n === "number" && Number.isFinite(n) && n > 0;
function toBars(rows) {
  const out = [];
  for (const r of rows) {
    if (!Number.isFinite(r.ts)) continue;
    if (!isPosFinite(r.open) || !isPosFinite(r.high) || !isPosFinite(r.low) || !isPosFinite(r.close)) {
      continue;
    }
    out.push({
      ts: r.ts,
      open: r.open,
      high: r.high,
      low: r.low,
      close: r.close,
      volume: Number.isFinite(r.volume) ? r.volume : 0
    });
  }
  out.sort((a, b) => a.ts - b.ts);
  for (let i = out.length - 1; i > 0; i--) {
    if (out[i].ts === out[i - 1].ts) out.splice(i, 1);
  }
  return out;
}
function floorToBucket(ts, intervalMinutes, opts = {}) {
  if (intervalMinutes <= 1) return ts;
  const sessionOpen = opts.sessionOpenMinutes ?? 0;
  const d = new Date(ts);
  if (intervalMinutes >= 1440) {
    return Date.UTC(
      d.getUTCFullYear(),
      d.getUTCMonth(),
      d.getUTCDate(),
      Math.floor(sessionOpen / 60),
      sessionOpen % 60,
      0
    );
  }
  const minOfDay = d.getUTCHours() * 60 + d.getUTCMinutes();
  const fromOpen = minOfDay - sessionOpen;
  const bucketStart2 = sessionOpen + Math.floor(fromOpen / intervalMinutes) * intervalMinutes;
  return Date.UTC(
    d.getUTCFullYear(),
    d.getUTCMonth(),
    d.getUTCDate(),
    Math.floor(bucketStart2 / 60),
    bucketStart2 % 60,
    0
  );
}
var MINUTE_MS = 6e4;
function liveBucketMs(tickMs, intervalMinutes, opts = {}) {
  if (intervalMinutes <= 1) return Math.floor(tickMs / MINUTE_MS) * MINUTE_MS;
  return floorToBucket(tickMs, intervalMinutes, opts);
}
function resample(rows, intervalMinutes, opts = {}) {
  if (intervalMinutes <= 1) return toBars(rows);
  const clean = toBars(rows);
  const buckets = /* @__PURE__ */ new Map();
  for (const r of clean) {
    const bucketTs = floorToBucket(r.ts, intervalMinutes, opts);
    const b = buckets.get(bucketTs);
    if (!b) {
      buckets.set(bucketTs, {
        ts: bucketTs,
        open: r.open,
        high: r.high,
        low: r.low,
        close: r.close,
        volume: r.volume ?? 0
      });
    } else {
      b.high = Math.max(b.high, r.high);
      b.low = Math.min(b.low, r.low);
      b.close = r.close;
      b.volume = (b.volume ?? 0) + (r.volume ?? 0);
    }
  }
  return Array.from(buckets.values()).sort((a, b) => a.ts - b.ts);
}
function resampleInterval(rows, interval, opts) {
  return resample(rows, interval.minutes, opts);
}
function generateBars(count = 500, startPrice = 100, startTs = Date.UTC(2024, 0, 2, 9, 30)) {
  const bars = [];
  let price = startPrice;
  let ts = startTs;
  for (let i = 0; i < count; i++) {
    const drift = (Math.random() - 0.5) * 1.5;
    const open = price;
    const close = Math.max(1, open + drift);
    const high = Math.max(open, close) + Math.random() * 0.8;
    const low = Math.min(open, close) - Math.random() * 0.8;
    const volume = Math.round(500 + Math.random() * 2e3);
    bars.push({ ts, open, high, low, close, volume });
    price = close;
    ts += 6e4;
  }
  return bars;
}

// src/core/time.ts
var MS_PER_MINUTE = 6e4;
function applyFixedOffset(tsUtcMs, offsetMinutes) {
  return tsUtcMs + offsetMinutes * MS_PER_MINUTE;
}
function stripFixedOffset(tsLocalMs, offsetMinutes) {
  return tsLocalMs - offsetMinutes * MS_PER_MINUTE;
}
function dateOf(ts) {
  const d = new Date(ts);
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, "0");
  const day = String(d.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}
function timeOf(ts) {
  const d = new Date(ts);
  return `${String(d.getUTCHours()).padStart(2, "0")}:${String(d.getUTCMinutes()).padStart(2, "0")}`;
}

// src/core/theme.ts
var FONT = "ui-monospace, SFMono-Regular, Menlo, monospace";
var lightTheme = {
  mode: "light",
  background: "transparent",
  text: "#1f2937",
  grid: "#e5e7eb",
  axis: "rgba(31,41,55,0.18)",
  crosshair: "#374151",
  crosshairLabelBg: "#1f2937",
  up: "#26a69a",
  down: "#ef5350",
  line: "#2962ff",
  volumeUp: "rgba(38,166,154,0.35)",
  volumeDown: "rgba(239,83,80,0.35)",
  fontFamily: FONT,
  fontSize: 11
};
var darkTheme = {
  mode: "dark",
  background: "transparent",
  text: "#e5e7eb",
  grid: "rgba(148,163,184,0.12)",
  axis: "rgba(148,163,184,0.25)",
  crosshair: "#9ca3af",
  crosshairLabelBg: "#363a45",
  up: "#26a69a",
  down: "#ef5350",
  line: "#4f8cff",
  volumeUp: "rgba(38,166,154,0.35)",
  volumeDown: "rgba(239,83,80,0.35)",
  fontFamily: FONT,
  fontSize: 11
};
function resolveTheme(input = "dark") {
  if (input === "light") return lightTheme;
  if (input === "dark") return darkTheme;
  const base = input.mode === "light" ? lightTheme : darkTheme;
  return { ...base, ...input };
}
function buildThemeOptions(theme) {
  return {
    layout: {
      background: { type: "solid", color: theme.background },
      textColor: theme.text,
      fontFamily: theme.fontFamily,
      fontSize: theme.fontSize
    },
    grid: {
      vertLines: { color: theme.grid },
      horzLines: { color: theme.grid }
    },
    crosshair: {
      vertLine: { color: theme.crosshair, labelBackgroundColor: theme.crosshairLabelBg },
      horzLine: { color: theme.crosshair, labelBackgroundColor: theme.crosshairLabelBg }
    },
    rightPriceScale: { borderColor: theme.axis },
    timeScale: { borderColor: theme.axis }
  };
}

// src/events/eventBus.ts
var EventBus = class {
  constructor() {
    this.listeners = /* @__PURE__ */ new Map();
  }
  /** Subscribe. Returns an unsubscribe function. */
  on(event, fn) {
    let set = this.listeners.get(event);
    if (!set) {
      set = /* @__PURE__ */ new Set();
      this.listeners.set(event, set);
    }
    set.add(fn);
    return () => {
      set.delete(fn);
    };
  }
  /** Subscribe for a single emission. */
  once(event, fn) {
    const off = this.on(event, (payload) => {
      off();
      fn(payload);
    });
    return off;
  }
  /** Emit synchronously to all current listeners. */
  emit(event, payload) {
    const set = this.listeners.get(event);
    if (!set) return;
    for (const fn of [...set]) {
      try {
        fn(payload);
      } catch {
      }
    }
  }
  /** Remove all listeners for an event, or all events when omitted. */
  clear(event) {
    if (event === void 0) this.listeners.clear();
    else this.listeners.delete(event);
  }
};

// src/dom/ownerWindow.ts
function ownerWindowOf(el) {
  const view = el?.ownerDocument?.defaultView;
  return view ?? globalThis.window;
}
function ownerDocumentOf(el) {
  return el?.ownerDocument ?? globalThis.document;
}
var ChartController = class {
  constructor(container, opts = {}) {
    this.bus = new EventBus();
    this.volume = null;
    this.bars = [];
    this.hadData = false;
    this.plugins = /* @__PURE__ */ new Map();
    this.destroyed = false;
    this.theme = resolveTheme(opts.theme ?? "dark");
    this.seriesType = opts.seriesType ?? "candlestick";
    this.showVolume = opts.showVolume ?? true;
    this.autoFit = opts.autoFit ?? true;
    this.chart = createChart(container, this.baseOptions(opts.chartOptions));
    this.series = this.createMainSeries(this.seriesType);
    if (this.showVolume) this.createVolumeSeries();
    this.chart.timeScale().subscribeVisibleTimeRangeChange((r) => {
      if (!r) {
        this.bus.emit("rangeChange", null);
        return;
      }
      this.bus.emit("rangeChange", {
        from: r.from * 1e3,
        to: r.to * 1e3
      });
    });
    this.chart.subscribeCrosshairMove((p) => {
      if (p.time === void 0 || p.point === void 0) {
        this.bus.emit("crosshairMove", null);
        return;
      }
      const price = this.series.coordinateToPrice(p.point.y);
      this.bus.emit("crosshairMove", {
        ts: p.time * 1e3,
        price: price == null ? NaN : price
      });
    });
  }
  // ── Public surface ─────────────────────────────────────────────────────────
  getChart() {
    return this.chart;
  }
  getSeries() {
    return this.series;
  }
  getBars() {
    return this.bars;
  }
  /** Replace the full data set. */
  setData(bars) {
    if (this.destroyed) return;
    this.bars = bars.slice();
    this.applySeriesData();
    this.applyVolumeData();
    if (this.autoFit && !this.hadData && bars.length > 0) {
      this.chart.timeScale().fitContent();
    }
    this.hadData = bars.length > 0;
    this.bus.emit("data", { bars: this.bars });
    for (const p of this.plugins.values()) p.onData?.(this.bars);
  }
  /** Append or update the most recent bar (live tick). */
  updateBar(bar) {
    if (this.destroyed) return;
    const last = this.bars[this.bars.length - 1];
    if (last && last.ts === bar.ts) this.bars[this.bars.length - 1] = bar;
    else if (!last || bar.ts > last.ts) this.bars.push(bar);
    else return;
    const t = bar.ts / 1e3;
    if (this.seriesType === "candlestick" || this.seriesType === "ohlc") {
      this.series.update({
        time: t,
        open: bar.open,
        high: bar.high,
        low: bar.low,
        close: bar.close
      });
    } else {
      this.series.update({ time: t, value: bar.close });
    }
    if (this.volume) {
      this.volume.update({
        time: t,
        value: bar.volume ?? 0,
        color: bar.close >= bar.open ? this.theme.volumeUp : this.theme.volumeDown
      });
    }
    for (const p of this.plugins.values()) p.onBar?.(bar, this.bars);
  }
  setSeriesType(type) {
    if (this.destroyed || type === this.seriesType) return;
    this.chart.removeSeries(this.series);
    this.seriesType = type;
    this.series = this.createMainSeries(type);
    this.applySeriesData();
    for (const p of this.plugins.values()) {
      p.destroy();
      p.init(this.pluginContext());
    }
  }
  setTheme(input) {
    if (this.destroyed) return;
    this.theme = resolveTheme(input);
    this.chart.applyOptions(buildThemeOptions(this.theme));
    this.styleSeries();
    this.applyVolumeData();
    this.bus.emit("theme", { theme: this.theme });
    for (const p of this.plugins.values()) p.onThemeChange?.(this.theme);
  }
  getTheme() {
    return this.theme;
  }
  /** Register a plugin (drawing, indicators, measurement, custom). Idempotent by id. */
  use(plugin) {
    if (this.destroyed || this.plugins.has(plugin.id)) return this;
    this.plugins.set(plugin.id, plugin);
    plugin.init(this.pluginContext());
    return this;
  }
  remove(pluginId) {
    const p = this.plugins.get(pluginId);
    if (!p) return;
    p.destroy();
    this.plugins.delete(pluginId);
  }
  fitContent() {
    this.chart.timeScale().fitContent();
  }
  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const p of this.plugins.values()) p.destroy();
    this.plugins.clear();
    this.bus.clear();
    this.chart.remove();
  }
  // ── Internals ────────────────────────────────────────────────────────────────
  pluginContext() {
    return {
      chart: this.chart,
      series: this.series,
      bus: this.bus,
      theme: this.theme,
      getBars: () => this.bars
    };
  }
  baseOptions(override) {
    const themed = buildThemeOptions(this.theme);
    const base = {
      autoSize: true,
      crosshair: { mode: CrosshairMode.Normal },
      rightPriceScale: {
        autoScale: true,
        scaleMargins: { top: 0.1, bottom: this.showVolume ? 0.22 : 0.1 },
        // Fixed gutter so stacked synced charts align their plot regions.
        minimumWidth: 64
      },
      timeScale: {
        timeVisible: true,
        secondsVisible: false,
        // New bars must not auto-scroll the viewport during replay.
        shiftVisibleRangeOnNewBar: false,
        // Resize must not refit — preserves user pan/zoom across layout changes.
        lockVisibleTimeRangeOnResize: true,
        // Keep the newest bar clear of the right-edge price axis so a forming
        // candle is never flush against it. Does not change zoom.
        rightOffset: 10
      },
      handleScale: {
        axisPressedMouseMove: { time: false, price: true },
        axisDoubleClickReset: { time: true, price: true }
      }
    };
    return deepMerge(deepMerge(base, themed), override ?? {});
  }
  createMainSeries(type) {
    const { up, down, line: line2 } = this.theme;
    switch (type) {
      case "candlestick":
        return this.chart.addSeries(CandlestickSeries, {
          upColor: up,
          downColor: down,
          borderUpColor: up,
          borderDownColor: down,
          wickUpColor: up,
          wickDownColor: down
        });
      case "ohlc":
        return this.chart.addSeries(BarSeries, { upColor: up, downColor: down });
      case "line":
        return this.chart.addSeries(LineSeries, { color: line2, lineWidth: 2 });
      case "area":
        return this.chart.addSeries(AreaSeries, {
          lineColor: line2,
          topColor: hexToRgba(line2, 0.25),
          bottomColor: hexToRgba(line2, 0.02),
          lineWidth: 2
        });
    }
  }
  createVolumeSeries() {
    this.volume = this.chart.addSeries(HistogramSeries, {
      color: this.theme.volumeUp,
      priceFormat: { type: "volume" },
      priceScaleId: "volume"
    });
    this.chart.priceScale("volume").applyOptions({
      scaleMargins: { top: 0.8, bottom: 0 }
    });
  }
  styleSeries() {
    const { up, down, line: line2 } = this.theme;
    if (this.seriesType === "candlestick") {
      this.series.applyOptions({
        upColor: up,
        downColor: down,
        borderUpColor: up,
        borderDownColor: down,
        wickUpColor: up,
        wickDownColor: down
      });
    } else if (this.seriesType === "ohlc") {
      this.series.applyOptions({ upColor: up, downColor: down });
    } else if (this.seriesType === "line") {
      this.series.applyOptions({ color: line2 });
    } else {
      this.series.applyOptions({
        lineColor: line2,
        topColor: hexToRgba(line2, 0.25),
        bottomColor: hexToRgba(line2, 0.02)
      });
    }
  }
  applySeriesData() {
    if (this.seriesType === "candlestick" || this.seriesType === "ohlc") {
      this.series.setData(
        this.bars.map((b) => ({
          time: b.ts / 1e3,
          open: b.open,
          high: b.high,
          low: b.low,
          close: b.close
        }))
      );
    } else {
      this.series.setData(
        this.bars.map((b) => ({ time: b.ts / 1e3, value: b.close }))
      );
    }
  }
  applyVolumeData() {
    if (!this.volume) return;
    this.volume.setData(
      this.bars.map((b) => ({
        time: b.ts / 1e3,
        value: b.volume ?? 0,
        color: b.close >= b.open ? this.theme.volumeUp : this.theme.volumeDown
      }))
    );
  }
};
function isObject(v) {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}
function deepMerge(a, b) {
  const out = { ...a };
  for (const [k, v] of Object.entries(b)) {
    if (isObject(v) && isObject(out[k])) {
      out[k] = deepMerge(out[k], v);
    } else {
      out[k] = v;
    }
  }
  return out;
}
function hexToRgba(color, alpha) {
  const m = /^#?([0-9a-f]{6})$/i.exec(color.trim());
  if (!m) return color;
  const n = parseInt(m[1], 16);
  return `rgba(${n >> 16 & 255}, ${n >> 8 & 255}, ${n & 255}, ${alpha})`;
}

// src/chart/liveEdgeFollower.ts
var LIVE_GUTTER_FRAC = 0.12;
var liveGutterBars = (visibleBars, minBars) => Math.max(minBars, Math.round(Math.max(0, visibleBars) * LIVE_GUTTER_FRAC));
function liveEdgeFollowRange(vis, barCount, minGutterBars, tolerance = 3) {
  if (!vis || barCount <= 0) return null;
  const lastIdx = barCount - 1;
  if (vis.to < lastIdx - tolerance) return null;
  const width = vis.to - vis.from;
  if (width < 2) return null;
  const gutter = liveGutterBars(width, minGutterBars);
  if (vis.to - lastIdx >= gutter) return null;
  const to = lastIdx + gutter;
  return { from: to - width, to };
}
function attachLiveEdgeFollower(chart, series, opts = {}) {
  const tolerance = opts.tolerance ?? 3;
  const maxAppend = opts.maxAppendSlots ?? 50;
  const lastBarTime = () => {
    const d = series.data();
    if (!d.length) return null;
    const t = Number(d[d.length - 1].time);
    return Number.isFinite(t) ? t : null;
  };
  let prevTime = lastBarTime();
  const onDataChanged = () => {
    const t = lastBarTime();
    if (t == null) {
      prevTime = null;
      return;
    }
    const prev = prevTime;
    prevTime = t;
    if (prev == null || t <= prev) return;
    if (opts.isPaused?.()) return;
    const d = series.data();
    let delta = 0;
    for (let i = d.length - 1; i >= 0; i--) {
      if (Number(d[i].time) <= prev) break;
      delta++;
      if (delta > maxAppend) return;
    }
    if (delta === 0) return;
    const scale = chart.timeScale();
    const pos = scale.scrollPosition();
    if (pos == null || pos < -tolerance) return;
    const lr = scale.getVisibleLogicalRange();
    if (!lr) return;
    const shifted = { from: lr.from + delta, to: lr.to + delta };
    const next = opts.minGutterBars != null ? liveEdgeFollowRange(shifted, series.data().length, opts.minGutterBars, tolerance) ?? shifted : shifted;
    try {
      scale.setVisibleLogicalRange(next);
    } catch {
    }
  };
  series.subscribeDataChanged(onDataChanged);
  return () => {
    try {
      series.unsubscribeDataChanged(onDataChanged);
    } catch {
    }
  };
}

// src/feed/aggregator.ts
function bucketStart(ts, bucketMs, anchorMs) {
  return ts - mod(ts - anchorMs, bucketMs);
}
function mod(a, n) {
  return (a % n + n) % n;
}
var TickAggregator = class {
  constructor(opts) {
    this.opts = opts;
    this.current = null;
    this.bucketMs = Math.max(1, Math.floor(opts.minutes)) * 6e4;
    this.anchorMs = (opts.sessionOpenMinutes ?? 0) * 6e4;
  }
  /** Seed the open bar from history so the first live tick extends it. */
  seed(lastBar) {
    this.current = lastBar ? { ...lastBar } : null;
  }
  /** Apply a price+optional-size point. Returns the current + any closed bar. */
  apply(ts, price, size = 0) {
    if (!Number.isFinite(price) || price <= 0) {
      return { bar: this.current ?? emptyBar(ts, price), closed: null };
    }
    const start = bucketStart(ts, this.bucketMs, this.anchorMs);
    const cur = this.current;
    if (!cur || start > cur.ts) {
      const closed = cur ?? null;
      this.current = { ts: start, open: price, high: price, low: price, close: price, volume: size };
      return { bar: this.current, closed };
    }
    if (start < cur.ts) {
      return { bar: cur, closed: null };
    }
    cur.high = Math.max(cur.high, price);
    cur.low = Math.min(cur.low, price);
    cur.close = price;
    cur.volume = (cur.volume ?? 0) + size;
    return { bar: cur, closed: null };
  }
  /** Convenience: feed a {@link Tick}. */
  pushTick(t) {
    return this.apply(t.ts, t.ltp, 0);
  }
  /** Convenience: feed a {@link Trade}. */
  pushTrade(t) {
    return this.apply(t.ts, t.price, t.size ?? 0);
  }
  /** Emit the current bar as an {@link OHLCUpdate} (closed=false). */
  asUpdate(closed = false) {
    if (!this.current) return null;
    return { symbol: this.opts.symbol, interval: this.opts.interval, bar: { ...this.current }, closed };
  }
  getCurrent() {
    return this.current ? { ...this.current } : null;
  }
};
function emptyBar(ts, price) {
  return { ts, open: price, high: price, low: price, close: price, volume: 0 };
}

// src/feed/reconnect.ts
function messageTs(m) {
  return m.kind === "ohlc" ? m.bar.ts : m.ts;
}
function withReconnect(factory, options = {}) {
  const baseDelay = options.baseDelayMs ?? 500;
  const maxDelay = options.maxDelayMs ?? 3e4;
  const factor = options.factor ?? 2;
  const jitter = options.jitter ?? 0.3;
  const maxAttempts = options.maxAttempts ?? Infinity;
  let feed = null;
  let detachStatus = null;
  let status = { state: "idle", attempt: 0 };
  let timer = null;
  let wantConnected = false;
  let attempt = 0;
  const subs = /* @__PURE__ */ new Set();
  const statusSubs = /* @__PURE__ */ new Set();
  const setStatus = (next) => {
    status = { ...status, ...next };
    for (const cb of statusSubs) {
      try {
        cb(status);
      } catch {
      }
    }
  };
  const wireSubs = (f) => {
    for (const s of subs) {
      s.off = f.subscribe(
        s.symbol,
        (m) => {
          setStatus({ lastMessageAt: messageTs(m) });
          s.onMessage(m);
        },
        s.opts
      );
    }
  };
  const backoff = () => {
    const raw = Math.min(maxDelay, baseDelay * Math.pow(factor, attempt));
    const j = raw * jitter * (Math.random() * 2 - 1);
    return Math.max(0, Math.round(raw + j));
  };
  const scheduleReconnect = (err) => {
    if (!wantConnected) return;
    if (attempt >= maxAttempts) {
      setStatus({ state: "error", error: err ?? "max reconnect attempts reached" });
      return;
    }
    setStatus({ state: "reconnecting", attempt, error: err });
    const delay = backoff();
    timer = setTimeout(() => {
      timer = null;
      void open();
    }, delay);
  };
  const teardownFeed = () => {
    detachStatus?.();
    detachStatus = null;
    for (const s of subs) s.off = null;
    if (feed) {
      try {
        feed.disconnect();
      } catch {
      }
    }
    feed = null;
  };
  const open = async () => {
    if (!wantConnected) return;
    teardownFeed();
    setStatus({ state: attempt === 0 ? "connecting" : "reconnecting", attempt });
    const f = factory();
    feed = f;
    detachStatus = f.onStatus((s) => {
      if (s.state === "error" || s.state === "closed") {
        if (wantConnected) scheduleReconnect(s.error);
      }
    });
    try {
      await f.connect();
      attempt = 0;
      setStatus({ state: "connected", attempt: 0, error: void 0 });
      wireSubs(f);
    } catch (e) {
      attempt += 1;
      scheduleReconnect(e instanceof Error ? e.message : String(e));
    }
  };
  return {
    async connect() {
      wantConnected = true;
      attempt = 0;
      await open();
    },
    disconnect() {
      wantConnected = false;
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
      teardownFeed();
      setStatus({ state: "closed", attempt: 0 });
    },
    getStatus() {
      return status;
    },
    onStatus(cb) {
      statusSubs.add(cb);
      return () => statusSubs.delete(cb);
    },
    subscribe(symbol, onMessage, opts) {
      const sub = { symbol, onMessage, opts, off: null };
      subs.add(sub);
      if (feed && status.state === "connected") {
        sub.off = feed.subscribe(
          symbol,
          (m) => {
            setStatus({ lastMessageAt: messageTs(m) });
            onMessage(m);
          },
          opts
        );
      }
      return () => {
        sub.off?.();
        subs.delete(sub);
      };
    }
  };
}

// src/feed/MockFeed.ts
var MockFeed = class {
  constructor(opts = {}) {
    this.opts = opts;
    this.id = "mock";
    this.capabilities = {
      history: true,
      replayHistory: true,
      realtime: true,
      trades: true,
      quotes: false,
      serverOhlc: false,
      intervals: ["1m", "5m", "15m", "1h"]
    };
    this.history = this;
    this.realtime = this;
    this.status = { state: "idle", attempt: 0 };
    this.statusSubs = /* @__PURE__ */ new Set();
    this.timers = /* @__PURE__ */ new Set();
    this.last = /* @__PURE__ */ new Map();
  }
  // ── HistoricalFeed ─────────────────────────────────────────────────────────
  async getBars(req) {
    const span = req.from && req.to ? Math.max(1, Math.round((req.to - req.from) / 6e4)) : 375;
    const count = Math.min(req.limit ?? span, 5e3);
    const start = req.from ?? Date.now() - count * 6e4;
    return toBars(generateBars(count, this.opts.startPrice ?? 100, start));
  }
  async getDay(_symbol, _interval, date) {
    const start = (/* @__PURE__ */ new Date(`${date}T09:15:00Z`)).getTime();
    return toBars(generateBars(375, this.opts.startPrice ?? 100, start));
  }
  async listDatesBefore(_s, _i, date, n) {
    return walkDays(date, -1, n);
  }
  async listDatesAfter(_s, _i, date, n) {
    return walkDays(date, 1, n);
  }
  // ── RealtimeFeed ───────────────────────────────────────────────────────────
  async connect() {
    this.setStatus({ state: "connected", attempt: 0 });
  }
  disconnect() {
    for (const t of this.timers.values()) clearInterval(t);
    this.timers.clear();
    this.setStatus({ state: "closed", attempt: 0 });
  }
  getStatus() {
    return this.status;
  }
  onStatus(cb) {
    this.statusSubs.add(cb);
    return () => this.statusSubs.delete(cb);
  }
  subscribe(symbol, onMessage, _opts) {
    const vol = this.opts.volatility ?? 0.4;
    const timer = setInterval(() => {
      const prev = this.last.get(symbol) ?? this.opts.startPrice ?? 100;
      const next = Math.max(1, prev + (Math.random() - 0.5) * 2 * vol);
      this.last.set(symbol, next);
      const ts = Date.now();
      this.setStatus({ lastMessageAt: ts });
      onMessage({ kind: "tick", symbol, ts, ltp: next });
    }, this.opts.tickMs ?? 1e3);
    this.timers.add(timer);
    return () => {
      clearInterval(timer);
      this.timers.delete(timer);
    };
  }
  // ── internals ──────────────────────────────────────────────────────────────
  setStatus(next) {
    this.status = { ...this.status, ...next };
    for (const cb of this.statusSubs) {
      try {
        cb(this.status);
      } catch {
      }
    }
  }
};
function walkDays(date, dir, n) {
  const out = [];
  const d = /* @__PURE__ */ new Date(`${date}T00:00:00Z`);
  while (out.length < n) {
    d.setUTCDate(d.getUTCDate() + dir);
    const dow = d.getUTCDay();
    if (dow === 0 || dow === 6) continue;
    out.push(d.toISOString().slice(0, 10));
  }
  return out;
}

// src/lab/similarity.ts
function zNormalize(values) {
  const n = values.length;
  const out = new Array(n);
  if (n === 0) return out;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += values[i];
  const mean = sum / n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = values[i] - mean;
    varSum += d * d;
  }
  const std = Math.sqrt(varSum / n);
  if (!(std > 0) || !Number.isFinite(std) || !Number.isFinite(mean)) {
    for (let i = 0; i < n; i++) out[i] = 0;
    return out;
  }
  const inv = 1 / std;
  for (let i = 0; i < n; i++) out[i] = (values[i] - mean) * inv;
  return out;
}
function findSimilar(haystackCloses, query, opts) {
  const m = query.length;
  const n = haystackCloses.length;
  const k = Math.floor(opts.k);
  const minGap = Math.max(1, Math.floor(opts.minGap ?? m));
  const excludeTail = Math.max(0, Math.floor(opts.excludeTail ?? 0));
  if (k < 1 || m < 2) return [];
  const lastStart = n - excludeTail - m;
  if (lastStart < 0) return [];
  const windowCount = lastStart + 1;
  for (let j = 0; j < m; j++) {
    if (!Number.isFinite(query[j])) return [];
  }
  const zq = zNormalize(query);
  const clean = new Float64Array(n);
  const badPrefix = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    const v = haystackCloses[i];
    if (Number.isFinite(v)) {
      clean[i] = v;
      badPrefix[i + 1] = badPrefix[i];
    } else {
      clean[i] = 0;
      badPrefix[i + 1] = badPrefix[i] + 1;
    }
  }
  const distances = new Float64Array(windowCount);
  const REBUILD = 1024;
  let sum = 0;
  let sumSq = 0;
  for (let i = 0; i < m; i++) {
    const v = clean[i];
    sum += v;
    sumSq += v * v;
  }
  for (let s = 0; s < windowCount; s++) {
    if (s > 0) {
      if (s % REBUILD === 0) {
        sum = 0;
        sumSq = 0;
        for (let i = 0; i < m; i++) {
          const v = clean[s + i];
          sum += v;
          sumSq += v * v;
        }
      } else {
        const out = clean[s - 1];
        const inc = clean[s + m - 1];
        sum += inc - out;
        sumSq += inc * inc - out * out;
      }
    }
    if (badPrefix[s + m] - badPrefix[s] > 0) {
      distances[s] = Infinity;
      continue;
    }
    const mean = sum / m;
    let variance = sumSq / m - mean * mean;
    if (variance < 0) variance = 0;
    const std = Math.sqrt(variance);
    let d2 = 0;
    if (std > 0) {
      const inv = 1 / std;
      for (let j = 0; j < m; j++) {
        const diff = (clean[s + j] - mean) * inv - zq[j];
        d2 += diff * diff;
      }
    } else {
      for (let j = 0; j < m; j++) d2 += zq[j] * zq[j];
    }
    distances[s] = Number.isFinite(d2) ? Math.sqrt(d2) : Infinity;
  }
  const order = new Array(windowCount);
  for (let i = 0; i < windowCount; i++) order[i] = i;
  order.sort((a, b) => {
    const da = distances[a];
    const db = distances[b];
    if (da === db) return 0;
    return da < db ? -1 : 1;
  });
  const maxDistance = opts.minScore === void 0 ? Infinity : Math.sqrt(Math.max(0, 2 * m * (1 - opts.minScore)));
  const picked = [];
  const takenStarts = [];
  for (let i = 0; i < windowCount && picked.length < k; i++) {
    const s = order[i];
    const d = distances[s];
    if (!Number.isFinite(d)) break;
    if (d > maxDistance) break;
    let ok = true;
    for (let t = 0; t < takenStarts.length; t++) {
      if (Math.abs(s - takenStarts[t]) < minGap) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;
    takenStarts.push(s);
    picked.push({ startIndex: s, endIndex: s + m - 1, distance: d });
  }
  return picked;
}
function buildEchoScan(bars, windowLen, horizon, k) {
  if (windowLen < 2 || horizon < 1 || k < 1) return null;
  const n = bars.length;
  if (n < windowLen * 3) return null;
  const closes = new Array(n);
  for (let i = 0; i < n; i++) closes[i] = bars[i].close;
  const query = closes.slice(n - windowLen);
  const matches = findSimilar(closes, query, {
    k,
    minGap: windowLen,
    excludeTail: windowLen + horizon
  });
  const results = [];
  for (let i = 0; i < matches.length; i++) {
    const match = matches[i];
    const end = match.endIndex;
    const base = closes[end];
    let aftermathPct = null;
    if (end + horizon < n && Number.isFinite(base) && base !== 0) {
      const arr = new Array(horizon);
      let valid = true;
      for (let off = 1; off <= horizon; off++) {
        const pct = (closes[end + off] / base - 1) * 100;
        if (!Number.isFinite(pct)) {
          valid = false;
          break;
        }
        arr[off - 1] = pct;
      }
      if (valid) aftermathPct = arr;
    }
    results.push({ match, matchTime: bars[end].ts, aftermathPct });
  }
  const endPcts = [];
  let upCount = 0;
  for (let i = 0; i < results.length; i++) {
    const aftermath = results[i].aftermathPct;
    if (aftermath === null) continue;
    const endPct = aftermath[horizon - 1];
    endPcts.push(endPct);
    if (endPct > 0) upCount++;
  }
  endPcts.sort((a, b) => a - b);
  const count = endPcts.length;
  let medianEndPct = 0;
  if (count > 0) {
    const mid = count >> 1;
    medianEndPct = count % 2 === 1 ? endPcts[mid] : (endPcts[mid - 1] + endPcts[mid]) / 2;
  }
  const stats = {
    count,
    upCount,
    medianEndPct,
    bestEndPct: count > 0 ? endPcts[count - 1] : 0,
    worstEndPct: count > 0 ? endPcts[0] : 0,
    horizon
  };
  const medianPathPct = [];
  if (count > 0) {
    for (let off = 0; off < horizon; off++) {
      const col = [];
      for (let i = 0; i < results.length; i++) {
        const aftermath = results[i].aftermathPct;
        if (aftermath !== null) col.push(aftermath[off]);
      }
      col.sort((a, b) => a - b);
      const mid = col.length >> 1;
      medianPathPct.push(
        col.length % 2 === 1 ? col[mid] : (col[mid - 1] + col[mid]) / 2
      );
    }
  }
  const first = query[0];
  const queryClosePct = new Array(windowLen);
  const firstOk = Number.isFinite(first) && first !== 0;
  for (let i = 0; i < windowLen; i++) {
    if (firstOk) {
      const pct = (query[i] / first - 1) * 100;
      queryClosePct[i] = Number.isFinite(pct) ? pct : 0;
    } else {
      queryClosePct[i] = 0;
    }
  }
  return { windowLen, horizon, results, stats, queryClosePct, medianPathPct };
}
function resampleStroke(points, n) {
  if (!Number.isInteger(n) || n < 2) {
    throw new Error(`resampleStroke: n must be an integer >= 2 (got ${n})`);
  }
  const latestYByX = /* @__PURE__ */ new Map();
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (Number.isFinite(p.x) && Number.isFinite(p.y)) latestYByX.set(p.x, p.y);
  }
  if (latestYByX.size < 2) {
    throw new Error("resampleStroke: need at least 2 points with distinct x");
  }
  const m = latestYByX.size;
  const xs = new Float64Array(m);
  let w = 0;
  for (const x of latestYByX.keys()) xs[w++] = x;
  xs.sort();
  const ys = new Float64Array(m);
  for (let i = 0; i < m; i++) ys[i] = latestYByX.get(xs[i]);
  const minX = xs[0];
  const maxX = xs[m - 1];
  const span = maxX - minX;
  const out = new Array(n);
  let seg = 0;
  for (let i = 0; i < n; i++) {
    const x = minX + span * i / (n - 1);
    while (seg < m - 2 && xs[seg + 1] < x) seg++;
    const x0 = xs[seg];
    const x1 = xs[seg + 1];
    let t = (x - x0) / (x1 - x0);
    if (t < 0) t = 0;
    if (t > 1) t = 1;
    const y = ys[seg] + t * (ys[seg + 1] - ys[seg]);
    const v = -y;
    out[i] = v === 0 ? 0 : v;
  }
  return out;
}

// src/lab/MatchHighlightPrimitive.ts
var DEFAULT_COLORS = {
  fill: "rgba(91, 156, 246, 1)",
  border: "rgba(91, 156, 246, 0.9)",
  label: "rgba(173, 201, 247, 0.95)"
};
function fillAlphaForRank(rank) {
  return Math.max(0.05, 0.28 - rank * 0.035);
}
var HighlightRenderer = class {
  constructor(bands, colors, showLabels) {
    this.bands = bands;
    this.colors = colors;
    this.showLabels = showLabels;
  }
  draw(target) {
    if (this.bands.length === 0) return;
    target.useBitmapCoordinateSpace((scope) => {
      const { context: ctx, horizontalPixelRatio: hpr, verticalPixelRatio: vpr, bitmapSize } = scope;
      const height = bitmapSize.height;
      ctx.save();
      for (const band of this.bands) {
        const bx1 = Math.min(band.x1, band.x2) * hpr;
        const bx2 = Math.max(band.x1, band.x2) * hpr;
        const w = Math.max(1, bx2 - bx1);
        ctx.fillStyle = withAlpha(this.colors.fill, fillAlphaForRank(band.rank));
        ctx.fillRect(bx1, 0, w, height);
        ctx.strokeStyle = this.colors.border;
        ctx.lineWidth = 1 * hpr;
        ctx.beginPath();
        ctx.moveTo(bx1, 0);
        ctx.lineTo(bx1, height);
        ctx.moveTo(bx2, 0);
        ctx.lineTo(bx2, height);
        ctx.stroke();
        if (this.showLabels) {
          ctx.fillStyle = this.colors.label;
          ctx.font = `${11 * vpr}px sans-serif`;
          ctx.textBaseline = "top";
          ctx.fillText(`#${band.rank + 1}`, bx1 + 3 * hpr, 3 * vpr);
        }
      }
      ctx.restore();
    });
  }
};
var HighlightPaneView = class {
  constructor(primitive) {
    this.primitive = primitive;
  }
  zOrder() {
    return "bottom";
  }
  renderer() {
    return new HighlightRenderer(this.primitive.pixels, this.primitive.colors, this.primitive.showLabels);
  }
};
var MatchHighlightPrimitive = class {
  constructor(colors = {}) {
    this.showLabels = true;
    this.pixels = [];
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    this.chart = null;
    this.requestUpdate = null;
    this.bands = [];
    this.colors = { ...DEFAULT_COLORS, ...colors };
    this.view = new HighlightPaneView(this);
  }
  attached(param) {
    this.chart = param.chart;
    this.requestUpdate = param.requestUpdate;
  }
  detached() {
    this.chart = null;
    this.requestUpdate = null;
    this.pixels = [];
    this.bands = [];
  }
  paneViews() {
    return [this.view];
  }
  updateAllViews() {
    if (!this.chart || this.bands.length === 0) {
      this.pixels = [];
      return;
    }
    const ts = this.chart.timeScale();
    const out = [];
    for (const band of this.bands) {
      const x1 = ts.timeToCoordinate(band.startTime);
      const x2 = ts.timeToCoordinate(band.endTime);
      if (x1 === null || x2 === null) continue;
      out.push({ x1, x2, rank: band.rank });
    }
    this.pixels = out;
  }
  setBands(bands) {
    this.bands = bands;
    this.requestUpdate?.();
  }
  clear() {
    this.bands = [];
    this.pixels = [];
    this.requestUpdate?.();
  }
};
function withAlpha(color, alpha) {
  const c = color.trim();
  const hex = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(c);
  if (hex) {
    let h = hex[1];
    if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    const n = parseInt(h, 16);
    return `rgba(${n >> 16 & 255}, ${n >> 8 & 255}, ${n & 255}, ${alpha})`;
  }
  const rgb = /^rgba?\(([^)]+)\)$/i.exec(c);
  if (rgb) {
    const parts = rgb[1].split(",").map((p) => p.trim());
    const [r, g, b] = parts;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }
  return c;
}

// src/lab/SketchStrokePrimitive.ts
var StrokeRenderer = class {
  constructor(points, color) {
    this.points = points;
    this.color = color;
  }
  draw(target) {
    if (this.points.length < 2) return;
    target.useBitmapCoordinateSpace(({ context: ctx, horizontalPixelRatio: hpr, verticalPixelRatio: vpr }) => {
      ctx.save();
      ctx.strokeStyle = this.color;
      ctx.lineWidth = 2 * hpr;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(this.points[0].x * hpr, this.points[0].y * vpr);
      for (let i = 1; i < this.points.length; i++) {
        ctx.lineTo(this.points[i].x * hpr, this.points[i].y * vpr);
      }
      ctx.stroke();
      ctx.restore();
    });
  }
};
var StrokePaneView = class {
  constructor(primitive) {
    this.primitive = primitive;
  }
  zOrder() {
    return "top";
  }
  renderer() {
    return new StrokeRenderer(this.primitive.points, this.primitive.color);
  }
};
var SketchStrokePrimitive = class {
  constructor(color = "rgba(245, 200, 90, 0.95)") {
    this.points = [];
    this.requestUpdate = null;
    this.color = color;
    this.view = new StrokePaneView(this);
  }
  attached(param) {
    this.requestUpdate = param.requestUpdate;
  }
  detached() {
    this.requestUpdate = null;
    this.points = [];
  }
  paneViews() {
    return [this.view];
  }
  updateAllViews() {
  }
  setPoints(points) {
    this.points = points;
    this.requestUpdate?.();
  }
  clear() {
    this.points = [];
    this.requestUpdate?.();
  }
};

// src/lab/SketchSearchController.ts
var SketchSearchController = class {
  constructor(opts = {}) {
    this.opts = opts;
    this.id = "sketch-search";
    this.chart = null;
    this.series = null;
    this.el = null;
    this.ctx = null;
    this.active = false;
    this.drawing = false;
    this.points = [];
    this.rect = null;
    this.cleanup = [];
    this.listeners = /* @__PURE__ */ new Set();
    this.last = null;
    this.highlight = new MatchHighlightPrimitive(opts.highlightColors);
    this.stroke = new SketchStrokePrimitive(opts.strokeColor);
  }
  init(ctx) {
    this.ctx = ctx;
    this.chart = ctx.chart;
    this.series = ctx.series;
    this.el = ctx.chart.chartElement();
    this.series.attachPrimitive(this.highlight);
    this.series.attachPrimitive(this.stroke);
    const el = this.el;
    const onDown = (e) => this.onDown(e);
    const onMove = (e) => this.onMove(e);
    const onUp = () => this.onUp();
    const onKey = (e) => {
      if (e.key === "Escape") this.clear();
    };
    const win = ownerWindowOf(el);
    el.addEventListener("mousedown", onDown);
    win.addEventListener("mousemove", onMove);
    win.addEventListener("mouseup", onUp);
    win.addEventListener("keydown", onKey);
    this.cleanup.push(() => el.removeEventListener("mousedown", onDown));
    this.cleanup.push(() => win.removeEventListener("mousemove", onMove));
    this.cleanup.push(() => win.removeEventListener("mouseup", onUp));
    this.cleanup.push(() => win.removeEventListener("keydown", onKey));
  }
  destroy() {
    for (const fn of this.cleanup) fn();
    this.cleanup = [];
    try {
      this.series?.detachPrimitive(this.highlight);
      this.series?.detachPrimitive(this.stroke);
    } catch {
    }
    this.chart = null;
    this.series = null;
    this.el = null;
  }
  /** Arm / disarm sketch capture. Disarming clears any drawn stroke + matches. */
  setActive(active) {
    this.active = active;
    if (this.el) this.el.style.cursor = active ? "crosshair" : "";
    if (!active) this.clear();
  }
  isActive() {
    return this.active;
  }
  /** Subscribe to results (fires immediately with the current value). */
  subscribe(cb) {
    this.listeners.add(cb);
    cb(this.last);
    return () => this.listeners.delete(cb);
  }
  getResult() {
    return this.last;
  }
  clear() {
    this.drawing = false;
    this.points = [];
    this.stroke.clear();
    this.highlight.clear();
    this.restoreScroll();
    this.emit(null);
  }
  // ── Pointer capture ──────────────────────────────────────────────────────────
  onDown(e) {
    if (!this.active || !this.el || e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    this.rect = this.el.getBoundingClientRect();
    this.drawing = true;
    this.points = [{ x: e.clientX - this.rect.left, y: e.clientY - this.rect.top }];
    this.highlight.clear();
    this.stroke.setPoints(this.points);
    this.chart?.applyOptions({ handleScroll: { pressedMouseMove: false } });
  }
  onMove(e) {
    if (!this.drawing || !this.rect) return;
    this.points.push({ x: e.clientX - this.rect.left, y: e.clientY - this.rect.top });
    this.stroke.setPoints(this.points.slice());
  }
  onUp() {
    if (!this.drawing) return;
    this.drawing = false;
    this.restoreScroll();
    this.runSearch();
  }
  restoreScroll() {
    this.chart?.applyOptions({ handleScroll: { pressedMouseMove: true } });
  }
  // ── Search ─────────────────────────────────────────────────────────────────────
  runSearch() {
    const bars = this.ctx?.getBars() ?? [];
    if (this.points.length < 2 || bars.length < 3) {
      this.stroke.clear();
      this.emit(null);
      return;
    }
    const minProgress = this.opts.minHorizontalProgress ?? 0.7;
    let travelX = 0;
    let minX = Infinity;
    let maxX = -Infinity;
    for (let i = 0; i < this.points.length; i++) {
      const x = this.points[i].x;
      if (i > 0) travelX += Math.abs(x - this.points[i - 1].x);
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
    }
    const progress = travelX > 0 ? (maxX - minX) / travelX : 0;
    if (progress < minProgress) {
      this.stroke.clear();
      this.emit(null);
      return;
    }
    const requested = Math.max(2, Math.floor(this.opts.queryLength ?? 48));
    const n = Math.min(requested, bars.length - 1);
    if (n < 2) {
      this.stroke.clear();
      this.emit(null);
      return;
    }
    let query;
    try {
      query = resampleStroke(this.points, n);
    } catch {
      this.stroke.clear();
      this.emit(null);
      return;
    }
    const closes = new Array(bars.length);
    for (let i = 0; i < bars.length; i++) closes[i] = bars[i].close;
    const k = Math.max(1, Math.floor(this.opts.k ?? 10));
    const minScore = this.opts.minScore ?? 0.7;
    const raw = findSimilar(closes, query, { k, minGap: n, minScore });
    const matches = raw.map((m) => ({
      startIndex: m.startIndex,
      endIndex: m.endIndex,
      distance: m.distance,
      startTime: bars[m.startIndex].ts,
      endTime: bars[m.endIndex].ts
    }));
    this.highlight.setBands(
      matches.map((m, i) => ({
        startTime: m.startTime / 1e3,
        endTime: m.endTime / 1e3,
        rank: i,
        distance: m.distance
      }))
    );
    this.stroke.clear();
    this.emit({ query, matches });
  }
  emit(result) {
    this.last = result;
    this.opts.onResult?.(result);
    for (const cb of this.listeners) cb(result);
    this.ctx?.bus.emit("sketchSearch", result);
  }
};
var EchoesController = class {
  constructor(opts = {}) {
    this.opts = opts;
    this.id = "echoes";
    this.chart = null;
    this.series = null;
    this.ctx = null;
    this.projection = null;
    this.hasRun = false;
    this.listeners = /* @__PURE__ */ new Set();
    this.last = null;
    this.windowLen = Math.max(2, Math.floor(opts.windowLen ?? 30));
    this.horizon = Math.max(1, Math.floor(opts.horizon ?? 30));
    this.k = Math.max(1, Math.floor(opts.k ?? 8));
    this.highlight = new MatchHighlightPrimitive(opts.highlightColors);
  }
  init(ctx) {
    this.ctx = ctx;
    this.chart = ctx.chart;
    this.series = ctx.series;
    this.series.attachPrimitive(this.highlight);
  }
  destroy() {
    this.removeProjection();
    try {
      this.series?.detachPrimitive(this.highlight);
    } catch {
    }
    this.chart = null;
    this.series = null;
    this.ctx = null;
  }
  onData() {
    if (this.opts.autoRerun && this.hasRun) this.run();
  }
  /** Adjust the scan parameters; re-runs if a scan has already been shown. */
  setConfig(cfg) {
    if (cfg.windowLen !== void 0) this.windowLen = Math.max(2, Math.floor(cfg.windowLen));
    if (cfg.horizon !== void 0) this.horizon = Math.max(1, Math.floor(cfg.horizon));
    if (cfg.k !== void 0) this.k = Math.max(1, Math.floor(cfg.k));
    if (this.hasRun) this.run();
  }
  /** Run a scan against the current data and render it. Returns the scan. */
  run() {
    const bars = this.ctx?.getBars() ?? [];
    const scan = buildEchoScan(bars, this.windowLen, this.horizon, this.k);
    this.hasRun = true;
    if (!scan) {
      this.highlight.clear();
      this.removeProjection();
      this.emit(null);
      return null;
    }
    this.highlight.setBands(
      scan.results.map((r, i) => ({
        startTime: bars[r.match.startIndex].ts / 1e3,
        endTime: bars[r.match.endIndex].ts / 1e3,
        rank: i,
        distance: r.match.distance
      }))
    );
    this.drawProjection(bars, scan);
    this.emit(scan);
    return scan;
  }
  clear() {
    this.hasRun = false;
    this.highlight.clear();
    this.removeProjection();
    this.emit(null);
  }
  subscribe(cb) {
    this.listeners.add(cb);
    cb(this.last);
    return () => this.listeners.delete(cb);
  }
  getScan() {
    return this.last;
  }
  // ── Forward projection ─────────────────────────────────────────────────────────
  drawProjection(bars, scan) {
    const last = bars[bars.length - 1];
    const spacing = medianBarSpacingMs(bars);
    if (!last || spacing <= 0 || scan.medianPathPct.length === 0) {
      this.removeProjection();
      return;
    }
    const base = last.close;
    const points = [
      { time: last.ts / 1e3, value: base }
    ];
    for (let off = 1; off <= scan.medianPathPct.length; off++) {
      const ts = last.ts + off * spacing;
      points.push({ time: ts / 1e3, value: base * (1 + scan.medianPathPct[off - 1] / 100) });
    }
    if (!this.projection && this.chart) {
      this.projection = this.chart.addSeries(LineSeries, {
        color: this.opts.projectionColor ?? "#f5c85a",
        lineWidth: 2,
        lineStyle: LineStyle.Dashed,
        lastValueVisible: false,
        priceLineVisible: false,
        crosshairMarkerVisible: false
      });
    }
    this.projection?.setData(points);
  }
  removeProjection() {
    if (this.projection && this.chart) {
      try {
        this.chart.removeSeries(this.projection);
      } catch {
      }
    }
    this.projection = null;
  }
  emit(scan) {
    this.last = scan;
    this.opts.onScan?.(scan);
    for (const cb of this.listeners) cb(scan);
    this.ctx?.bus.emit("echoScan", scan);
  }
};
function medianBarSpacingMs(bars) {
  const n = bars.length;
  if (n < 2) return 0;
  const start = Math.max(1, n - 30);
  const diffs = [];
  for (let i = start; i < n; i++) {
    const d = bars[i].ts - bars[i - 1].ts;
    if (d > 0) diffs.push(d);
  }
  if (diffs.length === 0) return 0;
  diffs.sort((a, b) => a - b);
  const mid = diffs.length >> 1;
  return diffs.length % 2 === 1 ? diffs[mid] : (diffs[mid - 1] + diffs[mid]) / 2;
}

// src/drawing/types.ts
var TOOL_POINTS = {
  TrendLine: 2,
  Ray: 2,
  ExtendedLine: 2,
  HorizontalLine: 1,
  HorizontalRay: 1,
  VerticalLine: 1,
  CrossLine: 1,
  Rectangle: 2,
  Circle: 2,
  Triangle: 3,
  ParallelChannel: 3,
  Arrow: 2,
  PriceRange: 2,
  DateRange: 2,
  FibRetracement: 2,
  FibExtension: 3
};
var DEFAULT_STYLE = {
  color: "#2962ff",
  width: 2,
  dashed: false,
  fill: "rgba(41,98,255,0.08)"
};
var FIB_LEVELS = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1];
var FIB_EXT_LEVELS = [0, 0.618, 1, 1.272, 1.618, 2, 2.618];

// src/drawing/geometry.ts
function distToSegment(p, a, b) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  if (len2 === 0) return Math.hypot(p.x - a.x, p.y - a.y);
  let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}
function distToLine(p, a, b) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy);
  if (len === 0) return Math.hypot(p.x - a.x, p.y - a.y);
  return Math.abs((p.x - a.x) * dy - (p.y - a.y) * dx) / len;
}
function distToRay(p, a, b) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  if (len2 === 0) return Math.hypot(p.x - a.x, p.y - a.y);
  const t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2;
  if (t < 0) return Math.hypot(p.x - a.x, p.y - a.y);
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}
function distToRectEdges(p, a, b) {
  const x1 = Math.min(a.x, b.x);
  const x2 = Math.max(a.x, b.x);
  const y1 = Math.min(a.y, b.y);
  const y2 = Math.max(a.y, b.y);
  const tl = { x: x1, y: y1 };
  const tr = { x: x2, y: y1 };
  const bl = { x: x1, y: y2 };
  const br = { x: x2, y: y2 };
  return Math.min(
    distToSegment(p, tl, tr),
    distToSegment(p, tr, br),
    distToSegment(p, br, bl),
    distToSegment(p, bl, tl)
  );
}
function distToEllipse(p, a, b) {
  const cx = (a.x + b.x) / 2;
  const cy = (a.y + b.y) / 2;
  const rx = Math.abs(b.x - a.x) / 2;
  const ry = Math.abs(b.y - a.y) / 2;
  if (rx === 0 || ry === 0) return Math.hypot(p.x - cx, p.y - cy);
  const nx = (p.x - cx) / rx;
  const ny = (p.y - cy) / ry;
  const r = Math.hypot(nx, ny);
  const avgR = (rx + ry) / 2;
  return Math.abs(r - 1) * avgR;
}
function pointInRect(p, a, b) {
  return p.x >= Math.min(a.x, b.x) && p.x <= Math.max(a.x, b.x) && p.y >= Math.min(a.y, b.y) && p.y <= Math.max(a.y, b.y);
}

// src/drawing/DrawingEngine.ts
var counter = 0;
var newId = () => `dw_${Date.now().toString(36)}_${(counter++).toString(36)}`;
var DrawingEngine = class {
  constructor() {
    this.drawings = [];
    this.draft = null;
    this.selectedId = null;
    this.activeTool = null;
    this.locked = false;
    this.style = { ...DEFAULT_STYLE };
    this.listeners = /* @__PURE__ */ new Set();
    this.destroyed = false;
    this.newDrawingId = newId;
  }
  // ── Tool selection ───────────────────────────────────────────────────────────
  startTool(tool) {
    if (this.destroyed) return;
    this.activeTool = tool;
    this.draft = null;
    this.selectedId = null;
    this.emit();
  }
  stopTool() {
    this.activeTool = null;
    this.draft = null;
    this.emit();
  }
  getActiveTool() {
    return this.activeTool;
  }
  pointsNeeded(tool) {
    return TOOL_POINTS[tool] ?? 2;
  }
  // ── Draft (in-progress placement) ──────────────────────────────────────────────
  beginDraft(tool, p) {
    this.draft = { id: newId(), tool, points: [p, p], style: { ...this.style } };
    this.emit();
  }
  updateDraftEnd(p) {
    if (!this.draft) return;
    this.draft.points[this.draft.points.length - 1] = p;
    this.emit();
  }
  /**
   * Fix the current preview point to `p` and add a fresh trailing preview.
   * Used by tools that need 3+ anchors: each click locks the live point and
   * starts previewing the next one.
   */
  appendDraftPoint(p) {
    if (!this.draft) return;
    const pts = this.draft.points.slice(0, -1);
    pts.push(p, p);
    this.draft.points = pts;
    this.emit();
  }
  getDraft() {
    return this.draft;
  }
  /** Commit the draft (or a complete one-point drawing) as a real drawing. */
  commit(drawing) {
    this.drawings.push(drawing);
    this.draft = null;
    this.activeTool = null;
    this.selectedId = drawing.id;
    this.emit();
  }
  cancelDraft() {
    if (!this.draft && !this.activeTool) return;
    this.draft = null;
    this.activeTool = null;
    this.emit();
  }
  // ── Mutation ─────────────────────────────────────────────────────────────────
  getDrawings() {
    return this.drawings;
  }
  getById(id) {
    return this.drawings.find((d) => d.id === id);
  }
  setPoints(id, points) {
    const d = this.getById(id);
    if (!d) return;
    d.points = points;
    this.emit();
  }
  setStyle(id, patch) {
    const d = this.getById(id);
    if (!d) return;
    d.style = { ...d.style, ...patch };
    this.emit();
  }
  /** Default style applied to new drawings. */
  setDefaultStyle(patch) {
    this.style = { ...this.style, ...patch };
  }
  getDefaultStyle() {
    return { ...this.style };
  }
  // ── Selection ──────────────────────────────────────────────────────────────────
  select(id) {
    this.selectedId = id;
    this.emit();
  }
  getSelectedId() {
    return this.selectedId;
  }
  removeSelected() {
    if (!this.selectedId) return;
    this.drawings = this.drawings.filter((d) => d.id !== this.selectedId);
    this.selectedId = null;
    this.emit();
  }
  remove(id) {
    this.drawings = this.drawings.filter((d) => d.id !== id);
    if (this.selectedId === id) this.selectedId = null;
    this.emit();
  }
  removeAll() {
    this.drawings = [];
    this.draft = null;
    this.selectedId = null;
    this.emit();
  }
  // ── Lock ───────────────────────────────────────────────────────────────────────
  setLocked(locked) {
    this.locked = locked;
    if (locked) this.selectedId = null;
    this.emit();
  }
  isLocked() {
    return this.locked;
  }
  // ── Persistence ──────────────────────────────────────────────────────────────
  export() {
    return JSON.stringify(this.drawings);
  }
  import(json) {
    try {
      const parsed = JSON.parse(json);
      if (Array.isArray(parsed)) {
        this.drawings = parsed.filter(
          (d) => d && typeof d.id === "string" && Array.isArray(d.points)
        );
        this.emit();
      }
    } catch {
    }
  }
  // ── Events ───────────────────────────────────────────────────────────────────
  /** Fires after every change (create/move/style/delete/select). */
  onChange(cb) {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }
  emit() {
    for (const cb of this.listeners) {
      try {
        cb();
      } catch {
      }
    }
  }
  destroy() {
    this.destroyed = true;
    this.listeners.clear();
  }
};

// src/drawing/DrawingPrimitive.ts
var Renderer = class {
  constructor(shapes) {
    this.shapes = shapes;
  }
  draw(target) {
    target.useBitmapCoordinateSpace((scope) => {
      const { context: ctx, bitmapSize, horizontalPixelRatio: hpr, verticalPixelRatio: vpr } = scope;
      const W = bitmapSize.width;
      const H = bitmapSize.height;
      const BIG = (W + H) * 4;
      for (const s of this.shapes) {
        const { style, tool } = s.drawing;
        const a = s.anchors[0];
        const b = s.anchors[1];
        const c = s.anchors[2];
        const ax = a?.x == null ? null : a.x * hpr;
        const ay = a?.y == null ? null : a.y * vpr;
        const bx = b?.x == null ? null : b.x * hpr;
        const by = b?.y == null ? null : b.y * vpr;
        const cx = c?.x == null ? null : c.x * hpr;
        const cy = c?.y == null ? null : c.y * vpr;
        const pts = s.drawing.points;
        ctx.save();
        ctx.strokeStyle = style.color;
        ctx.fillStyle = style.fill ?? "transparent";
        ctx.lineWidth = Math.max(1, style.width) * hpr;
        ctx.setLineDash(style.dashed ? [6 * hpr, 4 * hpr] : []);
        switch (tool) {
          case "HorizontalLine":
            if (ay != null) line(ctx, 0, ay, W, ay);
            break;
          case "HorizontalRay":
            if (ax != null && ay != null) line(ctx, ax, ay, W, ay);
            break;
          case "VerticalLine":
            if (ax != null) line(ctx, ax, 0, ax, H);
            break;
          case "CrossLine":
            if (ax != null && ay != null) {
              line(ctx, 0, ay, W, ay);
              line(ctx, ax, 0, ax, H);
            }
            break;
          case "TrendLine":
            if (ax != null && ay != null && bx != null && by != null) line(ctx, ax, ay, bx, by);
            break;
          case "Arrow":
            if (ax != null && ay != null && bx != null && by != null) {
              line(ctx, ax, ay, bx, by);
              arrowHead(ctx, ax, ay, bx, by, 12 * hpr);
            }
            break;
          case "Ray":
            if (ax != null && ay != null && bx != null && by != null) {
              const d = norm(bx - ax, by - ay);
              line(ctx, ax, ay, ax + d.x * BIG, ay + d.y * BIG);
            }
            break;
          case "ExtendedLine":
            if (ax != null && ay != null && bx != null && by != null) {
              const d = norm(bx - ax, by - ay);
              line(ctx, ax - d.x * BIG, ay - d.y * BIG, ax + d.x * BIG, ay + d.y * BIG);
            }
            break;
          case "Rectangle":
            if (ax != null && ay != null && bx != null && by != null) {
              const x = Math.min(ax, bx);
              const y = Math.min(ay, by);
              const w = Math.abs(bx - ax);
              const h = Math.abs(by - ay);
              if (style.fill) {
                ctx.fillRect(x, y, w, h);
              }
              ctx.strokeRect(x, y, w, h);
            }
            break;
          case "Circle":
            if (ax != null && ay != null && bx != null && by != null) {
              const ecx = (ax + bx) / 2;
              const ecy = (ay + by) / 2;
              const rx = Math.abs(bx - ax) / 2;
              const ry = Math.abs(by - ay) / 2;
              ctx.beginPath();
              ctx.ellipse(ecx, ecy, rx, ry, 0, 0, Math.PI * 2);
              if (style.fill) ctx.fill();
              ctx.stroke();
            }
            break;
          case "Triangle":
            if (ax != null && ay != null && bx != null && by != null && cx != null && cy != null) {
              ctx.beginPath();
              ctx.moveTo(ax, ay);
              ctx.lineTo(bx, by);
              ctx.lineTo(cx, cy);
              ctx.closePath();
              if (style.fill) ctx.fill();
              ctx.stroke();
            }
            break;
          case "ParallelChannel":
            if (ax != null && ay != null && bx != null && by != null && cx != null && cy != null) {
              const c2x = cx + (bx - ax);
              const c2y = cy + (by - ay);
              if (style.fill) {
                ctx.beginPath();
                ctx.moveTo(ax, ay);
                ctx.lineTo(bx, by);
                ctx.lineTo(c2x, c2y);
                ctx.lineTo(cx, cy);
                ctx.closePath();
                ctx.fill();
              }
              line(ctx, ax, ay, bx, by);
              line(ctx, cx, cy, c2x, c2y);
            }
            break;
          case "PriceRange":
            if (ax != null && ay != null && bx != null && by != null) {
              const x = Math.min(ax, bx);
              const y = Math.min(ay, by);
              const w = Math.abs(bx - ax);
              const h = Math.abs(by - ay);
              if (style.fill) ctx.fillRect(x, y, w, h);
              ctx.strokeRect(x, y, w, h);
              const p0 = pts[0]?.price;
              const p1 = pts[1]?.price;
              if (p0 != null && p1 != null) {
                const dPrice = p1 - p0;
                const pct = p0 !== 0 ? dPrice / p0 * 100 : 0;
                ctx.font = `${11 * hpr}px ui-monospace, monospace`;
                ctx.fillStyle = style.color;
                ctx.fillText(
                  `${dPrice >= 0 ? "+" : ""}${dPrice.toFixed(2)} (${pct >= 0 ? "+" : ""}${pct.toFixed(2)}%)`,
                  x + 4 * hpr,
                  y + 13 * hpr
                );
              }
            }
            break;
          case "DateRange":
            if (ax != null && bx != null) {
              const x1 = Math.min(ax, bx);
              const x2 = Math.max(ax, bx);
              if (style.fill) ctx.fillRect(x1, 0, x2 - x1, H);
              line(ctx, ax, 0, ax, H);
              line(ctx, bx, 0, bx, H);
              const t0 = pts[0]?.time;
              const t1 = pts[1]?.time;
              if (t0 != null && t1 != null) {
                const mins = Math.abs(t1 - t0) / 60;
                ctx.font = `${11 * hpr}px ui-monospace, monospace`;
                ctx.fillStyle = style.color;
                ctx.fillText(`${mins.toFixed(0)}m`, (x1 + x2) / 2 - 8 * hpr, 14 * hpr);
              }
            }
            break;
          case "FibRetracement":
            if (ax != null && ay != null && by != null) {
              ctx.font = `${10 * hpr}px ui-monospace, monospace`;
              ctx.fillStyle = style.color;
              for (const lvl of FIB_LEVELS) {
                const y = ay + (by - ay) * lvl;
                line(ctx, 0, y, W, y);
                ctx.fillText(`${(lvl * 100).toFixed(1)}%`, 4 * hpr, y - 2 * hpr);
              }
            }
            break;
          case "FibExtension":
            if (ax != null && ay != null && by != null && cy != null) {
              if (bx != null) line(ctx, ax, ay, bx, by);
              ctx.font = `${10 * hpr}px ui-monospace, monospace`;
              ctx.fillStyle = style.color;
              const legY = by - ay;
              for (const lvl of FIB_EXT_LEVELS) {
                const y = cy + legY * lvl;
                line(ctx, 0, y, W, y);
                ctx.fillText(`${(lvl * 100).toFixed(1)}%`, 4 * hpr, y - 2 * hpr);
              }
            }
            break;
          default:
            if (ax != null && ay != null && bx != null && by != null) line(ctx, ax, ay, bx, by);
        }
        ctx.restore();
        if (s.selected) {
          ctx.save();
          ctx.fillStyle = "#ffffff";
          ctx.strokeStyle = style.color;
          ctx.lineWidth = 1.5 * hpr;
          const r = 4 * hpr;
          for (const an of s.anchors) {
            if (an?.x == null || an?.y == null) continue;
            ctx.beginPath();
            ctx.rect(an.x * hpr - r, an.y * vpr - r, r * 2, r * 2);
            ctx.fill();
            ctx.stroke();
          }
          ctx.restore();
        }
      }
    });
  }
};
function line(ctx, x1, y1, x2, y2) {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}
function norm(dx, dy) {
  const len = Math.hypot(dx, dy) || 1;
  return { x: dx / len, y: dy / len };
}
function arrowHead(ctx, x1, y1, x2, y2, size) {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const a1 = ang + Math.PI - Math.PI / 7;
  const a2 = ang + Math.PI + Math.PI / 7;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 + Math.cos(a1) * size, y2 + Math.sin(a1) * size);
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 + Math.cos(a2) * size, y2 + Math.sin(a2) * size);
  ctx.stroke();
}
var PaneView = class {
  constructor(primitive) {
    this.primitive = primitive;
  }
  zOrder() {
    return "top";
  }
  renderer() {
    return new Renderer(this.primitive.shapes);
  }
};
var DrawingPrimitive = class {
  constructor(engine) {
    this.engine = engine;
    this.shapes = [];
    this.chart = null;
    this.series = null;
    this.requestUpdate = null;
    this.view = new PaneView(this);
  }
  attached(param) {
    this.chart = param.chart;
    this.series = param.series;
    this.requestUpdate = param.requestUpdate;
  }
  detached() {
    this.chart = null;
    this.series = null;
    this.requestUpdate = null;
  }
  paneViews() {
    return [this.view];
  }
  /** Ask the chart to repaint (call after engine mutations). */
  redraw() {
    this.requestUpdate?.();
  }
  updateAllViews() {
    if (!this.chart || !this.series) {
      this.shapes = [];
      return;
    }
    const selectedId = this.engine.getSelectedId();
    const list = [...this.engine.getDrawings()];
    const draft = this.engine.getDraft();
    if (draft) list.push(draft);
    this.shapes = list.map((d) => ({
      drawing: d,
      anchors: d.points.map((p) => this.project(p)),
      selected: d.id === selectedId,
      draft: draft?.id === d.id
    }));
  }
  project(p) {
    if (!this.chart || !this.series) return { x: null, y: null };
    const x = this.chart.timeScale().timeToCoordinate(p.time);
    const y = this.series.priceToCoordinate(p.price);
    return { x: x == null ? null : x, y: y == null ? null : y };
  }
};

// src/dom/kv.ts
var localStorageKV = {
  get(key) {
    try {
      return typeof localStorage !== "undefined" ? localStorage.getItem(key) : null;
    } catch {
      return null;
    }
  },
  set(key, value) {
    try {
      if (typeof localStorage !== "undefined") localStorage.setItem(key, value);
    } catch {
    }
  }
};

// src/drawing/persistence.ts
function saveDrawings(engine, key, kv = localStorageKV) {
  kv.set(key, engine.export());
}
function loadDrawings(engine, key, kv = localStorageKV) {
  const raw = kv.get(key);
  if (raw) engine.import(raw);
}

// src/drawing/DrawingController.ts
var DrawingController = class {
  constructor(opts = {}) {
    this.id = "drawing";
    this.chart = null;
    this.series = null;
    this.el = null;
    this.primitive = null;
    this.drag = null;
    this.cleanup = [];
    this.engine = opts.engine ?? new DrawingEngine();
    this.tol = opts.hitTolerance ?? 6;
    this.storageKey = opts.storageKey ?? null;
    this.kv = opts.kv ?? localStorageKV;
  }
  init(ctx) {
    this.chart = ctx.chart;
    this.series = ctx.series;
    this.el = ctx.chart.chartElement();
    this.primitive = new DrawingPrimitive(this.engine);
    this.series.attachPrimitive(this.primitive);
    if (this.storageKey) loadDrawings(this.engine, this.storageKey, this.kv);
    const offChange = this.engine.onChange(() => {
      this.primitive?.redraw();
      if (this.storageKey) saveDrawings(this.engine, this.storageKey, this.kv);
      ctx.bus.emit("drawingChange", { count: this.engine.getDrawings().length });
    });
    this.cleanup.push(offChange);
    const el = this.el;
    const down = (e) => this.onDown(e);
    const move = (e) => this.onMove(e);
    const up = () => this.onUp();
    const key = (e) => this.onKey(e);
    const win = ownerWindowOf(el);
    el.addEventListener("mousedown", down, true);
    el.addEventListener("mousemove", move);
    win.addEventListener("mouseup", up);
    win.addEventListener("keydown", key);
    this.cleanup.push(() => el.removeEventListener("mousedown", down, true));
    this.cleanup.push(() => el.removeEventListener("mousemove", move));
    this.cleanup.push(() => win.removeEventListener("mouseup", up));
    this.cleanup.push(() => win.removeEventListener("keydown", key));
  }
  destroy() {
    for (const fn of this.cleanup) fn();
    this.cleanup = [];
    if (this.series && this.primitive) {
      try {
        this.series.detachPrimitive(this.primitive);
      } catch {
      }
    }
    this.engine.destroy();
    this.chart = null;
    this.series = null;
    this.el = null;
    this.primitive = null;
  }
  // ── pointer / keyboard ───────────────────────────────────────────────────────
  onDown(e) {
    if (this.engine.isLocked()) return;
    const dp = this.unproject(e.offsetX, e.offsetY);
    const tool = this.engine.getActiveTool();
    if (tool) {
      if (!dp) return;
      e.preventDefault();
      e.stopPropagation();
      this.suppressPan(true);
      const need = this.engine.pointsNeeded(tool);
      if (need === 1) {
        this.engine.commit({
          id: this.engine.newDrawingId(),
          tool,
          points: [dp],
          style: this.engine.getDefaultStyle()
        });
        this.suppressPan(false);
      } else if (!this.engine.getDraft()) {
        this.engine.beginDraft(tool, dp);
      } else {
        const draft = this.engine.getDraft();
        const fixed = draft.points.slice(0, -1).concat(dp);
        if (fixed.length >= need) {
          this.engine.commit({ ...draft, points: fixed });
          this.suppressPan(false);
        } else {
          this.engine.appendDraftPoint(dp);
        }
      }
      return;
    }
    const hit = this.hitTest(e.offsetX, e.offsetY);
    if (hit && dp) {
      e.preventDefault();
      e.stopPropagation();
      this.engine.select(hit.id);
      this.drag = { id: hit.id, kind: hit.kind, anchorIndex: hit.anchorIndex, last: dp };
      this.suppressPan(true);
    } else {
      this.engine.select(null);
    }
  }
  onMove(e) {
    const dp = this.unproject(e.offsetX, e.offsetY);
    if (!dp) return;
    if (this.engine.getActiveTool() && this.engine.getDraft()) {
      this.engine.updateDraftEnd(dp);
      return;
    }
    if (!this.drag) return;
    const d = this.engine.getById(this.drag.id);
    if (!d) return;
    if (this.drag.kind === "anchor") {
      const points = d.points.slice();
      points[this.drag.anchorIndex] = dp;
      this.engine.setPoints(this.drag.id, points);
    } else {
      const dt = dp.time - this.drag.last.time;
      const dpr = dp.price - this.drag.last.price;
      const points = d.points.map((p) => ({ time: p.time + dt, price: p.price + dpr }));
      this.engine.setPoints(this.drag.id, points);
    }
    this.drag.last = dp;
  }
  onUp() {
    if (this.drag) {
      this.drag = null;
      this.suppressPan(false);
    }
  }
  onKey(e) {
    if (e.key === "Delete" || e.key === "Backspace") {
      if (this.engine.getSelectedId()) {
        e.preventDefault();
        this.engine.removeSelected();
      }
    } else if (e.key === "Escape") {
      if (this.engine.getActiveTool() || this.engine.getDraft()) this.engine.cancelDraft();
      else this.engine.select(null);
      this.suppressPan(false);
    }
  }
  // ── geometry / projection ──────────────────────────────────────────────────────
  suppressPan(on) {
    this.chart?.applyOptions({ handleScroll: { pressedMouseMove: !on } });
  }
  unproject(x, y) {
    if (!this.chart || !this.series) return null;
    const time = this.chart.timeScale().coordinateToTime(x);
    const price = this.series.coordinateToPrice(y);
    if (time == null || price == null) return null;
    return { time, price };
  }
  project(p) {
    if (!this.chart || !this.series) return null;
    const x = this.chart.timeScale().timeToCoordinate(p.time);
    const y = this.series.priceToCoordinate(p.price);
    if (x == null || y == null) return null;
    return { x, y };
  }
  hitTest(px, py) {
    const p = { x: px, y: py };
    const list = this.engine.getDrawings();
    const selId = this.engine.getSelectedId();
    if (selId) {
      const sel = this.engine.getById(selId);
      if (sel) {
        for (let i = 0; i < sel.points.length; i++) {
          const pt = this.project(sel.points[i]);
          if (pt && Math.hypot(pt.x - px, pt.y - py) <= this.tol + 3) {
            return { id: selId, kind: "anchor", anchorIndex: i };
          }
        }
      }
    }
    for (let i = list.length - 1; i >= 0; i--) {
      if (this.bodyHit(list[i], p)) return { id: list[i].id, kind: "move", anchorIndex: 0 };
    }
    return null;
  }
  bodyHit(d, p) {
    const a = this.project(d.points[0]);
    if (!a) return false;
    const b = d.points[1] ? this.project(d.points[1]) : null;
    const c = d.points[2] ? this.project(d.points[2]) : null;
    const t = this.tol;
    switch (d.tool) {
      case "HorizontalLine":
        return Math.abs(p.y - a.y) <= t;
      case "HorizontalRay":
        return Math.abs(p.y - a.y) <= t && p.x >= a.x - t;
      case "VerticalLine":
        return Math.abs(p.x - a.x) <= t;
      case "CrossLine":
        return Math.abs(p.y - a.y) <= t || Math.abs(p.x - a.x) <= t;
      case "TrendLine":
      case "Arrow":
        return !!b && distToSegment(p, a, b) <= t;
      case "Ray":
        return !!b && distToRay(p, a, b) <= t;
      case "ExtendedLine":
        return !!b && distToLine(p, a, b) <= t;
      case "Rectangle":
      case "PriceRange":
        return !!b && (distToRectEdges(p, a, b) <= t || pointInRect(p, a, b));
      case "DateRange":
        return !!b && (Math.abs(p.x - a.x) <= t || Math.abs(p.x - b.x) <= t);
      case "Circle":
        return !!b && distToEllipse(p, a, b) <= t;
      case "Triangle":
        return !!b && !!c && (distToSegment(p, a, b) <= t || distToSegment(p, b, c) <= t || distToSegment(p, c, a) <= t);
      case "ParallelChannel": {
        if (!b || !c) return false;
        const c2 = { x: c.x + (b.x - a.x), y: c.y + (b.y - a.y) };
        return distToSegment(p, a, b) <= t || distToSegment(p, c, c2) <= t;
      }
      case "FibRetracement":
        return !!b && FIB_LEVELS.some((lvl) => Math.abs(p.y - (a.y + (b.y - a.y) * lvl)) <= t);
      case "FibExtension":
        return !!b && !!c && FIB_EXT_LEVELS.some((lvl) => Math.abs(p.y - (c.y + (b.y - a.y) * lvl)) <= t);
      default:
        return !!b && distToSegment(p, a, b) <= t;
    }
  }
};

// src/measurement/RulerPrimitive.ts
var DEFAULT_COLORS2 = {
  up: "#26a69a",
  down: "#ef5350",
  flat: "#6b7280",
  fillUp: "rgba(38,166,154,0.07)",
  fillDown: "rgba(239,83,80,0.07)",
  fillFlat: "rgba(107,114,128,0.05)"
};
var RulerRenderer = class {
  constructor(pixels, colors) {
    this.pixels = pixels;
    this.colors = colors;
  }
  draw(target) {
    if (!this.pixels) return;
    const { x1, y1, x2, y2, direction } = this.pixels;
    target.useBitmapCoordinateSpace(({ context: ctx, horizontalPixelRatio: hpr, verticalPixelRatio: vpr }) => {
      const bx1 = x1 * hpr;
      const by1 = y1 * vpr;
      const bx2 = x2 * hpr;
      const by2 = y2 * vpr;
      const color = direction === "up" ? this.colors.up : direction === "down" ? this.colors.down : this.colors.flat;
      const fill = direction === "up" ? this.colors.fillUp : direction === "down" ? this.colors.fillDown : this.colors.fillFlat;
      const minX = Math.min(bx1, bx2);
      const maxX = Math.max(bx1, bx2);
      const minY = Math.min(by1, by2);
      const maxY = Math.max(by1, by2);
      ctx.save();
      ctx.fillStyle = fill;
      ctx.fillRect(minX, minY, maxX - minX, maxY - minY);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1 * hpr;
      ctx.setLineDash([4 * hpr, 3 * hpr]);
      ctx.beginPath();
      ctx.moveTo(minX, by1);
      ctx.lineTo(maxX, by1);
      ctx.moveTo(minX, by2);
      ctx.lineTo(maxX, by2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.lineWidth = 1.5 * hpr;
      ctx.beginPath();
      ctx.moveTo(bx1, by1);
      ctx.lineTo(bx2, by2);
      ctx.stroke();
      const tickH = 6 * vpr;
      ctx.beginPath();
      ctx.moveTo(bx1, by1 - tickH / 2);
      ctx.lineTo(bx1, by1 + tickH / 2);
      ctx.moveTo(bx2, by2 - tickH / 2);
      ctx.lineTo(bx2, by2 + tickH / 2);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(bx2, by2, 3.5 * hpr, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.arc(bx1, by1, 2.5 * hpr, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });
  }
};
var RulerPaneView = class {
  constructor(primitive) {
    this.primitive = primitive;
  }
  zOrder() {
    return "top";
  }
  renderer() {
    return new RulerRenderer(this.primitive.pixels, this.primitive.colors);
  }
};
var RulerPrimitive = class {
  constructor(colors = {}) {
    /** Pixel coords recomputed each render. */
    this.pixels = null;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    this.chart = null;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    this.series = null;
    this.requestUpdate = null;
    this.startPoint = null;
    this.endPoint = null;
    this.colors = { ...DEFAULT_COLORS2, ...colors };
    this.view = new RulerPaneView(this);
  }
  attached(param) {
    this.chart = param.chart;
    this.series = param.series;
    this.requestUpdate = param.requestUpdate;
  }
  detached() {
    this.chart = null;
    this.series = null;
    this.requestUpdate = null;
    this.pixels = null;
    this.startPoint = null;
    this.endPoint = null;
  }
  paneViews() {
    return [this.view];
  }
  updateAllViews() {
    if (!this.chart || !this.series || !this.startPoint || !this.endPoint) {
      this.pixels = null;
      return;
    }
    const x1 = this.chart.timeScale().timeToCoordinate(this.startPoint.time);
    const y1 = this.series.priceToCoordinate(this.startPoint.price);
    const x2 = this.chart.timeScale().timeToCoordinate(this.endPoint.time);
    const y2 = this.series.priceToCoordinate(this.endPoint.price);
    if (x1 === null || y1 === null || x2 === null || y2 === null) {
      this.pixels = null;
      return;
    }
    const diff = this.endPoint.price - this.startPoint.price;
    const direction = diff > 1e-4 ? "up" : diff < -1e-4 ? "down" : "flat";
    this.pixels = { x1, y1, x2, y2, direction };
  }
  update(start, end) {
    this.startPoint = start;
    this.endPoint = end;
    this.requestUpdate?.();
  }
  clear() {
    this.startPoint = null;
    this.endPoint = null;
    this.pixels = null;
    this.requestUpdate?.();
  }
};

// src/measurement/ChartCoordinateUtils.ts
function resolvePoint(chart, series, x, y) {
  const price = series.coordinateToPrice(y);
  const time = chart.timeScale().coordinateToTime(x);
  const logical = chart.timeScale().coordinateToLogical(x);
  if (price === null || time === null || logical === null) return null;
  return { x, y, price, time, logical };
}
function computeMeasurement(start, end) {
  const priceDiff = end.price - start.price;
  const pricePct = start.price !== 0 ? priceDiff / start.price * 100 : 0;
  const barCount = Math.abs(end.logical - start.logical);
  const timeDiffSeconds = Math.abs(Number(end.time) - Number(start.time));
  const direction = priceDiff > 1e-4 ? "up" : priceDiff < -1e-4 ? "down" : "flat";
  return { start, end, priceDiff, pricePct, barCount, timeDiffSeconds, direction };
}
function computeRiskReward(entry, stop, target) {
  const risk = Math.abs(entry - stop);
  const reward = Math.abs(target - entry);
  const ratio = risk > 0 ? reward / risk : 0;
  return { risk, reward, ratio };
}

// src/measurement/MeasurementController.ts
var CLICK_SLOP = 4;
var MeasurementController = class {
  constructor(opts = {}) {
    this.opts = opts;
    this.id = "measurement";
    this.chart = null;
    this.series = null;
    this.container = null;
    this.ruler = new RulerPrimitive();
    this.state = "idle";
    this.start = null;
    this.ctx = null;
    this.cleanup = [];
    this.listeners = /* @__PURE__ */ new Set();
    this.last = null;
    /** Pointer position at mousedown, for the click-vs-drag test. */
    this.downPos = null;
    this.armed = false;
    this.ruler = new RulerPrimitive(opts.colors);
  }
  init(ctx) {
    this.ctx = ctx;
    this.chart = ctx.chart;
    this.series = ctx.series;
    this.container = ctx.chart.chartElement();
    this.series.attachPrimitive(this.ruler);
    const onCrosshair = (p) => this.onCrosshairMove(p);
    this.chart.subscribeCrosshairMove(onCrosshair);
    this.cleanup.push(() => this.chart?.unsubscribeCrosshairMove(onCrosshair));
    const el = this.container;
    const onDown = (e) => this.onMouseDown(e);
    const onUp = (e) => this.onMouseUp(e);
    const onKey = (e) => {
      if (e.key === "Escape") this.clear();
    };
    const win = ownerWindowOf(el);
    el.addEventListener("mousedown", onDown);
    win.addEventListener("mouseup", onUp);
    win.addEventListener("keydown", onKey);
    this.cleanup.push(() => el.removeEventListener("mousedown", onDown));
    this.cleanup.push(() => win.removeEventListener("mouseup", onUp));
    this.cleanup.push(() => win.removeEventListener("keydown", onKey));
  }
  destroy() {
    for (const fn of this.cleanup) fn();
    this.cleanup = [];
    this.setArmed(false);
    try {
      this.series?.detachPrimitive(this.ruler);
    } catch {
    }
    this.chart = null;
    this.series = null;
    this.container = null;
  }
  modifierHeld(e) {
    switch (this.opts.modifier ?? "shift") {
      case "alt":
        return e.altKey;
      case "ctrl":
        return e.ctrlKey;
      case "meta":
        return e.metaKey;
      default:
        return e.shiftKey;
    }
  }
  /**
   * Subscribe to measurement updates (null = cleared). Fires immediately with
   * the current value. Returns an unsubscribe fn. Lets UI (e.g. a React overlay)
   * render the live %/pts/bars readout without the consumer wiring `onMeasure`.
   */
  subscribe(cb) {
    this.listeners.add(cb);
    cb(this.last);
    return () => this.listeners.delete(cb);
  }
  /** Latest measurement result, or null when idle. */
  getResult() {
    return this.last;
  }
  emit(result) {
    this.last = result;
    this.opts.onMeasure?.(result);
    for (const cb of this.listeners) cb(result);
    this.ctx?.bus.emit("measure", result);
  }
  onMouseDown(e) {
    if (!this.chart || !this.series) return;
    if (this.state === "measuring" && this.sticky()) {
      e.preventDefault();
      e.stopPropagation();
      this.finish();
      return;
    }
    if (!this.modifierHeld(e)) {
      if (this.state === "complete") this.clear();
      return;
    }
    e.preventDefault();
    e.stopPropagation();
    const start = resolvePoint(this.chart, this.series, e.offsetX, e.offsetY);
    if (!start) return;
    this.chart.applyOptions({ handleScroll: { pressedMouseMove: false } });
    this.downPos = { x: e.clientX, y: e.clientY };
    this.start = start;
    this.state = "measuring";
    this.setArmed(true);
    this.ruler.clear();
    this.emit(null);
  }
  onMouseUp(e) {
    if (this.state !== "measuring") return;
    if (!this.sticky()) {
      this.finish();
      return;
    }
    const down = this.downPos;
    const dragged = !down || !e || Math.abs(e.clientX - down.x) > CLICK_SLOP || Math.abs(e.clientY - down.y) > CLICK_SLOP;
    if (dragged) this.finish();
  }
  sticky() {
    return this.opts.sticky ?? true;
  }
  /** Freeze the current ruler; it stays on screen until the next plain click. */
  finish() {
    this.state = "complete";
    this.downPos = null;
    this.chart?.applyOptions({ handleScroll: { pressedMouseMove: true } });
    this.setArmed(false);
  }
  setArmed(armed) {
    if (this.armed === armed) return;
    this.armed = armed;
    this.opts.onArmedChange?.(armed);
    this.ctx?.bus.emit("measureArmed", armed);
  }
  /** True while a ruler is armed and tracking the pointer. */
  isArmed() {
    return this.armed;
  }
  onCrosshairMove(param) {
    if (this.state !== "measuring" || !param.point || !this.chart || !this.series || !this.start) return;
    const end = resolvePoint(this.chart, this.series, param.point.x, param.point.y);
    if (!end) return;
    this.ruler.update(this.start, end);
    this.emit(computeMeasurement(this.start, end));
  }
  clear() {
    this.state = "idle";
    this.start = null;
    this.downPos = null;
    this.ruler.clear();
    this.chart?.applyOptions({ handleScroll: { pressedMouseMove: true } });
    this.setArmed(false);
    this.emit(null);
  }
};

// src/measurement/PointMarkerPrimitive.ts
var DEFAULT_COLORS3 = {
  line: "rgba(148,163,184,0.55)",
  dot: "rgba(148,163,184,0.85)"
};
var PointMarkerRenderer = class {
  constructor(x, colors) {
    this.x = x;
    this.colors = colors;
  }
  draw(target) {
    const x = this.x;
    if (x == null) return;
    target.useBitmapCoordinateSpace(({ context: ctx, bitmapSize, horizontalPixelRatio: hpr, verticalPixelRatio: vpr }) => {
      const bx = Math.round(x * hpr) + 0.5;
      ctx.save();
      ctx.strokeStyle = this.colors.line;
      ctx.lineWidth = 1 * hpr;
      ctx.setLineDash([5 * vpr, 4 * vpr]);
      ctx.beginPath();
      ctx.moveTo(bx, 0);
      ctx.lineTo(bx, bitmapSize.height);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = this.colors.dot;
      ctx.beginPath();
      ctx.arc(bx, 4 * vpr, 2.5 * hpr, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });
  }
};
var PointMarkerPaneView = class {
  constructor(primitive) {
    this.primitive = primitive;
  }
  zOrder() {
    return "top";
  }
  renderer() {
    return new PointMarkerRenderer(this.primitive.x, this.primitive.colors);
  }
};
var PointMarkerPrimitive = class {
  constructor(colors = {}) {
    /** Pixel x recomputed each render pass. */
    this.x = null;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    this.chart = null;
    this.requestUpdate = null;
    /** Marker time in the pane domain (epoch seconds). null = hidden. */
    this.timeSec = null;
    this.colors = { ...DEFAULT_COLORS3, ...colors };
    this.view = new PointMarkerPaneView(this);
  }
  attached(param) {
    this.chart = param.chart;
    this.requestUpdate = param.requestUpdate;
  }
  detached() {
    this.chart = null;
    this.requestUpdate = null;
    this.timeSec = null;
    this.x = null;
  }
  paneViews() {
    return [this.view];
  }
  updateAllViews() {
    if (!this.chart || this.timeSec == null) {
      this.x = null;
      return;
    }
    const x = this.chart.timeScale().timeToCoordinate(this.timeSec);
    this.x = x == null ? null : x;
  }
  /** Place (or move) the marker. `timeSec` = pane-domain epoch seconds. */
  set(timeSec) {
    this.timeSec = timeSec;
    this.requestUpdate?.();
  }
  /** Whether a marker is currently set. */
  isSet() {
    return this.timeSec != null;
  }
  /** Current marker time (epoch seconds) or null. */
  getTimeSec() {
    return this.timeSec;
  }
  clear() {
    this.timeSec = null;
    this.x = null;
    this.requestUpdate?.();
  }
};

// src/measurement/PointMarkerController.ts
var MS = 1e3;
var PointMarkerController = class {
  constructor(opts = {}) {
    this.opts = opts;
    this.id = "point-marker";
    this.chart = null;
    this.series = null;
    this.container = null;
    this.ctx = null;
    this.cleanup = [];
    this.listeners = /* @__PURE__ */ new Set();
    this.last = null;
    this.lastFrac = null;
    this.marker = new PointMarkerPrimitive(opts.colors);
  }
  init(ctx) {
    this.ctx = ctx;
    this.chart = ctx.chart;
    this.series = ctx.series;
    this.container = ctx.chart.chartElement();
    this.series.attachPrimitive(this.marker);
    const el = this.container;
    const onClick = (e) => this.onClick(e);
    const onKey = (e) => {
      if (e.key === "Escape") this.clear();
    };
    const win = ownerWindowOf(el);
    el.addEventListener("click", onClick, { capture: true });
    win.addEventListener("keydown", onKey);
    this.cleanup.push(() => el.removeEventListener("click", onClick, { capture: true }));
    this.cleanup.push(() => win.removeEventListener("keydown", onKey));
  }
  destroy() {
    for (const fn of this.cleanup) fn();
    this.cleanup = [];
    try {
      this.series?.detachPrimitive(this.marker);
    } catch {
    }
    this.chart = null;
    this.series = null;
    this.container = null;
  }
  modifierHeld(e) {
    switch (this.opts.modifier ?? "ctrl") {
      case "alt":
        return e.altKey;
      case "shift":
        return e.shiftKey;
      case "meta":
        return e.metaKey;
      default:
        return e.ctrlKey;
    }
  }
  /**
   * Subscribe to marker changes (epoch ms, `null` when cleared). Fires
   * immediately with the current value. Returns an unsubscribe fn.
   */
  subscribe(cb) {
    this.listeners.add(cb);
    cb(this.last);
    return () => this.listeners.delete(cb);
  }
  /** Current marker timestamp (epoch ms) or `null`. */
  getPoint() {
    return this.last;
  }
  /**
   * Fractional plot-x (0..1) the current marker was caught at on this chart, or
   * `null` when it was placed programmatically without one.
   */
  getFraction() {
    return this.lastFrac;
  }
  /**
   * Place (or move) the marker at `ts` (epoch ms). Pass `null` to clear. This is
   * the programmatic entry a host uses to mirror a sibling chart's caught point;
   * it does NOT re-emit `onCatch`/bus (no broadcast loop) but does notify local
   * `subscribe` listeners so UI stays in sync.
   */
  setPoint(ts, options = {}) {
    if (ts == null) {
      this.marker.clear();
      this.last = null;
      this.lastFrac = null;
      for (const cb of this.listeners) cb(null);
      return;
    }
    this.marker.set(ts / MS);
    if (options.center ?? this.opts.centerOnCatch ?? true) {
      this.placeAtFraction(ts / MS, options.frac ?? 0.5);
    }
    this.last = ts;
    this.lastFrac = options.frac ?? null;
    for (const cb of this.listeners) cb(ts);
  }
  /** Clear the marker locally and emit the cleared state. */
  clear() {
    if (this.last == null) return;
    this.marker.clear();
    this.emit(null);
  }
  emit(ts, frac) {
    this.last = ts;
    this.lastFrac = frac ?? null;
    this.opts.onCatch?.(ts, frac);
    for (const cb of this.listeners) cb(ts);
    this.ctx?.bus.emit("pointMarker", ts);
  }
  /**
   * Shift the viewport so `tsSec` lands at `frac` of the plot width (0 = left
   * edge, 1 = right edge), keeping the logical width — i.e. the zoom — exactly.
   * `0.5` is "centre on it".
   */
  placeAtFraction(tsSec, frac) {
    const chart = this.chart;
    if (!chart) return;
    const scale = chart.timeScale();
    const lr = scale.getVisibleLogicalRange();
    const x = scale.timeToCoordinate(tsSec);
    if (lr && x != null) {
      const tl = scale.coordinateToLogical(x);
      if (tl != null) {
        const width = lr.to - lr.from;
        const from = tl - frac * width;
        scale.setVisibleLogicalRange({ from, to: from + width });
        return;
      }
    }
    const vr = scale.getVisibleRange();
    if (vr) {
      const span = Number(vr.to) - Number(vr.from);
      try {
        scale.setVisibleRange({
          from: tsSec - frac * span,
          to: tsSec + (1 - frac) * span
        });
      } catch {
      }
    }
  }
  onClick(e) {
    if (!this.chart || e.button !== 0 || !this.modifierHeld(e)) return;
    e.preventDefault();
    e.stopPropagation();
    const scale = this.chart.timeScale();
    const rect = this.container.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const t = scale.coordinateToTime(x);
    if (t == null) return;
    const tsSec = Number(t);
    const cur = this.marker.getTimeSec();
    if (cur != null) {
      const curX = scale.timeToCoordinate(cur);
      if (curX != null && Math.abs(curX - x) <= 6) {
        this.marker.clear();
        this.emit(null);
        return;
      }
    }
    const plotW = scale.width();
    const catchX = scale.timeToCoordinate(t);
    const frac = catchX != null && plotW > 0 ? Math.min(1, Math.max(0, catchX / plotW)) : 0.5;
    this.marker.set(tsSec);
    if (this.opts.centerOnCatch ?? true) this.placeAtFraction(tsSec, frac);
    this.emit(tsSec * MS, frac);
  }
};

// src/measurement/CrosshairMarkerPrimitive.ts
var DEFAULT_COLORS4 = { line: "#9ca3af" };
var STEP_SAMPLE = 32;
var FALLBACK_STEP_SEC = 60;
var CrosshairMarkerRenderer = class {
  constructor(x, colors) {
    this.x = x;
    this.colors = colors;
  }
  draw(target) {
    const x = this.x;
    if (x == null) return;
    target.useBitmapCoordinateSpace(({ context: ctx, bitmapSize, horizontalPixelRatio: hpr }) => {
      const bx = Math.round(x * hpr) + 0.5;
      ctx.save();
      ctx.strokeStyle = this.colors.line;
      ctx.lineWidth = 1 * hpr;
      ctx.setLineDash([4 * hpr, 4 * hpr]);
      ctx.beginPath();
      ctx.moveTo(bx, 0);
      ctx.lineTo(bx, bitmapSize.height);
      ctx.stroke();
      ctx.restore();
    });
  }
};
var CrosshairMarkerPaneView = class {
  constructor(primitive) {
    this.primitive = primitive;
  }
  zOrder() {
    return "top";
  }
  renderer() {
    return new CrosshairMarkerRenderer(this.primitive.x, this.primitive.colors);
  }
};
function interpolateCoordinate(scale, times, t) {
  if (times.length === 0) return null;
  let lo = 0;
  let hi = times.length - 1;
  let i = -1;
  while (lo <= hi) {
    const mid = lo + hi >> 1;
    if (times[mid] <= t) {
      i = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  const deltas = [];
  for (let k = Math.max(1, times.length - STEP_SAMPLE); k < times.length; k++) {
    const d = times[k] - times[k - 1];
    if (d > 0) deltas.push(d);
  }
  deltas.sort((a, b) => a - b);
  const step = deltas.length ? deltas[Math.floor(deltas.length / 2)] : FALLBACK_STEP_SEC;
  const barSpacing = scale.options().barSpacing ?? 6;
  if (i < 0) {
    const x0 = scale.timeToCoordinate(times[0]);
    return x0 == null ? null : x0 + (t - times[0]) / step * barSpacing;
  }
  if (i >= times.length - 1) {
    const last = times[times.length - 1];
    const xN = scale.timeToCoordinate(last);
    return xN == null ? null : xN + (t - last) / step * barSpacing;
  }
  const ta = times[i];
  const tb = times[i + 1];
  const xa = scale.timeToCoordinate(ta);
  const xb = scale.timeToCoordinate(tb);
  if (xa == null || xb == null || tb === ta) return null;
  return xa + (t - ta) * (xb - xa) / (tb - ta);
}
var CrosshairMarkerPrimitive = class {
  constructor(colors = {}) {
    /** Pixel x recomputed each render pass. */
    this.x = null;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    this.chart = null;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    this.series = null;
    this.requestUpdate = null;
    /** Marker time in the pane domain (epoch seconds). null = hidden. */
    this.timeSec = null;
    this.colors = { ...DEFAULT_COLORS4, ...colors };
    this.view = new CrosshairMarkerPaneView(this);
  }
  attached(param) {
    this.chart = param.chart;
    this.series = param.series;
    this.requestUpdate = param.requestUpdate;
  }
  detached() {
    this.chart = null;
    this.series = null;
    this.requestUpdate = null;
    this.timeSec = null;
    this.x = null;
  }
  paneViews() {
    return [this.view];
  }
  updateAllViews() {
    if (!this.chart || this.timeSec == null) {
      this.x = null;
      return;
    }
    const t = this.timeSec;
    const scale = this.chart.timeScale();
    const exact = scale.timeToCoordinate(t);
    this.x = exact ?? interpolateCoordinate(scale, this.seriesTimes(), t);
  }
  /** Place (or move) the marker. `timeSec` = pane-domain epoch seconds. */
  set(timeSec) {
    this.timeSec = timeSec;
    this.requestUpdate?.();
  }
  /** Whether a marker is currently set. */
  isSet() {
    return this.timeSec != null;
  }
  /** Current marker time (epoch seconds) or null. */
  getTimeSec() {
    return this.timeSec;
  }
  clear() {
    this.timeSec = null;
    this.x = null;
    this.requestUpdate?.();
  }
  seriesTimes() {
    const data = this.series?.data?.();
    if (!data || data.length === 0) return [];
    const out = new Array(data.length);
    for (let i = 0; i < data.length; i++) out[i] = Number(data[i].time);
    return out;
  }
};

// src/indicators/paneKeyRegistry.ts
var PRIMARY_PANE_KEY = "__primary__";
var indicatorPaneKeys = /* @__PURE__ */ new WeakMap();
function paneKeyOf(series) {
  if (!series) return PRIMARY_PANE_KEY;
  return indicatorPaneKeys.get(series) ?? PRIMARY_PANE_KEY;
}

// src/indicators/IndicatorController.ts
var HISTOGRAM_STYLES = /* @__PURE__ */ new Set(["histogram", "columns"]);
function lineToIndicatorBars(points) {
  const out = [];
  for (const p of points) {
    const v = p.value;
    if (v == null || !Number.isFinite(v)) continue;
    out.push({ time: p.time, open: v, high: v, low: v, close: v, volume: 0 });
  }
  return out;
}
var IndicatorController = class {
  constructor(registry, opts = {}) {
    this.registry = registry;
    this.id = "indicators";
    this.chart = null;
    this.candleSeries = null;
    this.getBars = () => [];
    this.active = /* @__PURE__ */ new Map();
    this.managed = /* @__PURE__ */ new Map();
    this.markers = /* @__PURE__ */ new Map();
    this.markersPlugin = null;
    this.changeListeners = /* @__PURE__ */ new Set();
    /**
     * Full per-plot value series (time-ascending), keyed {@link IndicatorPlotKey}.
     * Kept because lightweight-charts only exposes plot values inside a NATIVE
     * crosshair-move event; a programmatic `setCrosshairPosition` (what a synced
     * chart receives) fires nothing, so a legend driven off the event alone stays
     * frozen on every receiving chart. {@link valuesAt} reads these instead.
     */
    this.plotData = /* @__PURE__ */ new Map();
    this.onChange = opts.onChange;
    this.storageKey = opts.storageKey ?? null;
    this.kv = opts.kv ?? localStorageKV;
  }
  init(ctx) {
    this.chart = ctx.chart;
    this.candleSeries = ctx.series;
    this.getBars = ctx.getBars;
    if (this.storageKey && this.active.size === 0) this.restore();
  }
  onData() {
    this.refresh();
  }
  /**
   * Live/replay tick: refresh only the newest point of each active indicator.
   * Recompute is O(bars) but we `update()` just the last LWC point instead of
   * re-`setData`-ing the whole series, so streaming stays cheap. Newly-toggled
   * indicators are materialized by `add()` → `refresh()`, not here.
   */
  onBar() {
    const chart = this.chart;
    const candle = this.candleSeries;
    if (!chart || !candle || this.managed.size === 0) return;
    const bars = this.bars();
    if (bars.length === 0) return;
    for (const [name, m] of this.managed) {
      const def = this.registry.get(name);
      const act = this.active.get(name);
      if (!def || !act) continue;
      let res;
      try {
        res = def.calculate(bars, act.params);
      } catch {
        continue;
      }
      if (m.isPattern) {
        this.markers.set(name, buildMarkers(res));
        this.flushMarkers();
        continue;
      }
      for (const [plotId, raw] of Object.entries(res.plots)) {
        const s = m.plotSeries.get(plotId);
        if (!s) continue;
        const filtered = filterValid(raw);
        const last = filtered[filtered.length - 1];
        if (!last) continue;
        const pc = def.plotConfig.find((c) => c.id === plotId);
        const color = resolveColor(act.colors, plotId, pc?.color);
        if (HISTOGRAM_STYLES.has(pc?.style ?? "")) {
          s.update({ time: last.time, value: last.value, color: last.color ?? color });
        } else {
          s.update({ time: last.time, value: last.value });
        }
        this.plotData.set(plotKey(name, plotId), filtered);
      }
    }
  }
  destroy() {
    if (this.chart) {
      for (const m of this.managed.values()) {
        for (const s of m.plotSeries.values()) {
          try {
            this.chart.removeSeries(s);
          } catch {
          }
        }
      }
    }
    this.managed.clear();
    this.markers.clear();
    this.plotData.clear();
    this.markersPlugin = null;
    this.chart = null;
    this.candleSeries = null;
  }
  // ── Public API ─────────────────────────────────────────────────────────────
  /** List indicators available in the registry, grouped by category. */
  available() {
    return this.registry.byCategory();
  }
  /** Currently active indicator names. */
  activeNames() {
    return [...this.active.keys()];
  }
  /**
   * Subscribe to changes in the active set. Fires immediately with the current
   * names. Returns an unsubscribe fn. (The constructor's `onChange` is the
   * one-listener form; this is the one UI uses.)
   */
  subscribe(cb) {
    this.changeListeners.add(cb);
    cb(this.activeNames());
    return () => this.changeListeners.delete(cb);
  }
  /** The active indicator (name + resolved params), or undefined if off. */
  getActive(name) {
    return this.active.get(name);
  }
  /**
   * Rows for a legend readout: one per active non-pattern indicator, each with
   * its short title, its numeric inputs, and the resolved colour of every line
   * it plots. Pair with {@link valuesAt} to fill in the numbers.
   */
  legendEntries() {
    const out = [];
    for (const [name, act] of this.active) {
      const def = this.registry.get(name);
      if (!def || def.category === "pattern") continue;
      out.push({
        name,
        shortTitle: def.shortTitle,
        params: paramLabel(act.params),
        plots: def.plotConfig.map((pc) => ({
          key: plotKey(name, pc.id),
          plotId: pc.id,
          title: pc.title || pc.id,
          color: resolveColor(act.colors, pc.id, pc.color)
        }))
      });
    }
    return out;
  }
  /**
   * Value of every plotted line at `tsMs` (epoch ms), or — with `null` — the
   * latest computed value of each. Keys match
   * {@link IndicatorLegendEntry.plots}`[].key`.
   *
   * Resolved from the controller's own stored plot series rather than from a
   * crosshair event, so it works for a programmatically-positioned crosshair (a
   * chart mirroring a linked one) exactly as it does for a local hover —
   * lightweight-charts reports series values only for NATIVE crosshair moves.
   */
  valuesAt(tsMs) {
    const out = /* @__PURE__ */ new Map();
    for (const [key, data] of this.plotData) {
      if (data.length === 0) {
        out.set(key, null);
        continue;
      }
      if (tsMs == null) {
        const v = data[data.length - 1].value;
        out.set(key, Number.isFinite(v) ? v : null);
        continue;
      }
      out.set(key, valueAtTimeSec(data, tsMs / 1e3));
    }
    return out;
  }
  /** Turn every active indicator off. */
  clear() {
    if (this.active.size === 0) return;
    this.active.clear();
    this.refresh();
    this.changed();
  }
  /** Turn an indicator on (or update its params). Preserves color overrides. */
  add(name, params = {}) {
    const def = this.registry.get(name);
    if (!def) return;
    const prev = this.active.get(name);
    this.active.set(name, {
      name,
      params: { ...def.defaultInputs, ...params },
      colors: prev?.colors ?? {}
    });
    this.refresh();
    this.changed();
  }
  /**
   * Override the per-plot colors of an active indicator. Colors do not affect
   * computed values, so this re-applies series options in place rather than
   * re-running `refresh()` — line series take `applyOptions({ color })`,
   * histogram series are re-`setData`'d (per-point colors win where present).
   * No-op if the indicator is not active.
   */
  setColors(name, colors) {
    const act = this.active.get(name);
    if (!act) return;
    this.active.set(name, { ...act, colors });
    this.applyColors(name);
    this.changed();
  }
  /** Turn an indicator off. */
  remove(name) {
    this.active.delete(name);
    this.refresh();
    this.changed();
  }
  toggle(name) {
    if (this.active.has(name)) this.remove(name);
    else this.add(name);
  }
  // ── State snapshot ───────────────────────────────────────────────────────────
  /**
   * Snapshot the active indicators as plain, serializable data. The returned
   * array fully describes the indicator set — `{ name, params, colors }` per
   * entry — and is deep-copied so mutating it cannot reach back into live state.
   * Feed it through `JSON.stringify` for persistence; restore with
   * {@link loadState}. Output is purely a function of this snapshot (indicators
   * compute via a pure `calculate`), so a round-trip never changes what renders.
   */
  toState() {
    return [...this.active.values()].map((a) => ({
      name: a.name,
      params: { ...a.params },
      colors: { ...a.colors }
    }));
  }
  /**
   * Replace the active set with a snapshot from {@link toState}. Unknown
   * indicator names (not in the registry) are skipped; params are re-resolved
   * against the def's defaults so a stale snapshot still yields valid inputs.
   * Triggers a single refresh.
   */
  loadState(state) {
    this.active.clear();
    for (const a of state) {
      const def = this.registry.get(a.name);
      if (!def) continue;
      this.active.set(a.name, {
        name: a.name,
        params: { ...def.defaultInputs, ...a.params },
        colors: { ...a.colors ?? {} }
      });
    }
    this.refresh();
    this.changed();
  }
  // ── Persistence ──────────────────────────────────────────────────────────────
  /** Notify + persist. Every mutation funnels through here. */
  changed() {
    if (this.storageKey) {
      try {
        this.kv.set(this.storageKey, JSON.stringify(this.toState()));
      } catch {
      }
    }
    const names = this.activeNames();
    this.onChange?.(names);
    for (const cb of this.changeListeners) {
      try {
        cb(names);
      } catch {
      }
    }
  }
  /**
   * Rehydrate the persisted set. Unknown names (registry drift) are dropped and
   * a corrupt payload yields an empty set — a saved indicator list must never
   * be able to stop a chart from mounting.
   */
  restore() {
    if (!this.storageKey) return;
    let parsed;
    try {
      const raw = this.kv.get(this.storageKey);
      if (!raw) return;
      parsed = JSON.parse(raw);
    } catch {
      return;
    }
    if (!Array.isArray(parsed)) return;
    this.loadState(parsed);
  }
  // ── Lifecycle reconciliation ─────────────────────────────────────────────────
  bars() {
    return this.getBars().map((b) => ({
      time: Math.floor(b.ts / 1e3),
      open: b.open,
      high: b.high,
      low: b.low,
      close: b.close,
      volume: b.volume ?? 0
    }));
  }
  refresh() {
    const chart = this.chart;
    const candle = this.candleSeries;
    if (!chart || !candle) return;
    if (!this.markersPlugin) this.markersPlugin = createSeriesMarkers(candle);
    const bars = this.bars();
    for (const [name, m] of this.managed) {
      if (this.active.has(name)) continue;
      for (const s of m.plotSeries.values()) {
        try {
          chart.removeSeries(s);
        } catch {
        }
      }
      if (m.pane) {
        const idx = chart.panes().indexOf(m.pane);
        if (idx > 0) {
          try {
            chart.removePane(idx);
          } catch {
          }
        }
      }
      if (m.isPattern) {
        this.markers.delete(name);
        this.flushMarkers();
      }
      for (const plotId of m.plotSeries.keys()) this.plotData.delete(plotKey(name, plotId));
      this.managed.delete(name);
    }
    for (const [name, m] of this.managed) {
      const def = this.registry.get(name);
      const act = this.active.get(name);
      if (!def || !act) continue;
      let res;
      try {
        res = def.calculate(bars, act.params);
      } catch {
        continue;
      }
      if (m.isPattern) {
        this.markers.set(name, buildMarkers(res));
        this.flushMarkers();
        continue;
      }
      for (const [plotId, raw] of Object.entries(res.plots)) {
        const s = m.plotSeries.get(plotId);
        if (!s) continue;
        const pc = def.plotConfig.find((c) => c.id === plotId);
        const color = resolveColor(act.colors, plotId, pc?.color);
        const isHist = HISTOGRAM_STYLES.has(pc?.style ?? "");
        const filtered = filterValid(raw);
        if (isHist) {
          s.setData(
            filtered.map((d) => ({ time: d.time, value: d.value, color: d.color ?? color }))
          );
        } else {
          s.applyOptions({ color });
          s.setData(filtered.map((d) => ({ time: d.time, value: d.value })));
        }
        this.plotData.set(plotKey(name, plotId), filtered);
      }
    }
    for (const [name, act] of this.active) {
      if (this.managed.has(name)) continue;
      const def = this.registry.get(name);
      if (!def) continue;
      let res;
      try {
        res = def.calculate(bars, act.params);
      } catch {
        continue;
      }
      if (def.category === "pattern") {
        this.markers.set(name, buildMarkers(res));
        this.flushMarkers();
        this.managed.set(name, { plotSeries: /* @__PURE__ */ new Map(), pane: null, isPattern: true });
        continue;
      }
      const isOverlay = def.category === "overlay";
      let pane = null;
      let paneIndex = 0;
      if (!isOverlay) {
        pane = chart.addPane();
        pane.setHeight(140);
        paneIndex = chart.panes().length - 1;
      }
      const plotSeries = /* @__PURE__ */ new Map();
      for (const [plotId, raw] of Object.entries(res.plots)) {
        const pc = def.plotConfig.find((c) => c.id === plotId);
        const color = resolveColor(act.colors, plotId, pc?.color);
        const lineWidth = clampWidth(pc?.lineWidth ?? 1);
        const isHist = HISTOGRAM_STYLES.has(pc?.style ?? "");
        const filtered = filterValid(raw);
        if (isHist) {
          const s = chart.addSeries(HistogramSeries, { color, priceLineVisible: false, lastValueVisible: false }, paneIndex);
          s.setData(filtered.map((d) => ({ time: d.time, value: d.value, color: d.color ?? color })));
          plotSeries.set(plotId, s);
        } else {
          const s = chart.addSeries(LineSeries, { color, lineWidth, priceLineVisible: false, lastValueVisible: false }, paneIndex);
          s.setData(filtered.map((d) => ({ time: d.time, value: d.value })));
          plotSeries.set(plotId, s);
        }
        this.plotData.set(plotKey(name, plotId), filtered);
      }
      if (!isOverlay) {
        for (const s of plotSeries.values()) indicatorPaneKeys.set(s, name);
      }
      const first = [...plotSeries.values()][0];
      if (first && def.hlineConfig.length > 0) {
        for (const hl of def.hlineConfig) {
          try {
            first.createPriceLine({
              price: hl.price,
              color: hl.color ?? "#888",
              lineWidth: clampWidth(hl.linewidth ?? 1),
              lineStyle: hl.linestyle === "dashed" ? LineStyle.Dashed : hl.linestyle === "dotted" ? LineStyle.Dotted : LineStyle.Solid,
              axisLabelVisible: false,
              title: hl.title ?? ""
            });
          } catch {
          }
        }
      }
      this.managed.set(name, { plotSeries, pane, isPattern: false });
    }
  }
  flushMarkers() {
    if (!this.markersPlugin) return;
    const all = [...this.markers.values()].flat();
    all.sort((a, b) => a.time - b.time);
    this.markersPlugin.setMarkers(all);
  }
  /**
   * Re-style an active indicator's existing series from its current color
   * overrides, without recomputing values. Patterns have no plot series.
   */
  applyColors(name) {
    const m = this.managed.get(name);
    const def = this.registry.get(name);
    const act = this.active.get(name);
    if (!m || !def || !act || m.isPattern) return;
    let res;
    try {
      res = def.calculate(this.bars(), act.params);
    } catch {
      return;
    }
    for (const [plotId, s] of m.plotSeries) {
      const pc = def.plotConfig.find((c) => c.id === plotId);
      const color = resolveColor(act.colors, plotId, pc?.color);
      if (HISTOGRAM_STYLES.has(pc?.style ?? "")) {
        const raw = res.plots[plotId];
        if (!raw) continue;
        s.setData(
          filterValid(raw).map((d) => ({ time: d.time, value: d.value, color: d.color ?? color }))
        );
      } else {
        s.applyOptions({ color });
      }
    }
  }
};
function plotKey(name, plotId) {
  return `${name}:${plotId}`;
}
function filterValid(data) {
  return data.filter((d) => d.value != null && !Number.isNaN(d.value));
}
function paramLabel(params) {
  const nums = Object.values(params).filter((v) => typeof v === "number");
  return nums.length ? nums.join(",") : "";
}
function valueAtTimeSec(data, tSec) {
  if (data.length === 0) return null;
  let lo = 0;
  let hi = data.length - 1;
  let idx = 0;
  while (lo <= hi) {
    const mid = lo + hi >> 1;
    if (data[mid].time <= tSec) {
      idx = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  if (idx + 1 < data.length && Math.abs(data[idx + 1].time - tSec) < Math.abs(data[idx].time - tSec)) {
    idx += 1;
  }
  const v = data[idx].value;
  return Number.isFinite(v) ? v : null;
}
function resolveColor(colors, plotId, fallback) {
  return colors?.[plotId] ?? fallback ?? "#888";
}
function clampWidth(w) {
  return Math.max(1, Math.min(4, Math.round(w)));
}
function mapShape(shape) {
  if (shape === "arrowUp" || shape === "arrowDown" || shape === "circle" || shape === "square") return shape;
  const l = shape.toLowerCase();
  if (l.includes("up") || l.includes("bull")) return "arrowUp";
  if (l.includes("down") || l.includes("bear")) return "arrowDown";
  return "circle";
}
function buildMarkers(res) {
  const out = (res.markers ?? []).map((m) => ({
    time: m.time,
    position: m.position ?? "aboveBar",
    shape: mapShape(m.shape ?? "circle"),
    color: m.color ?? "#2196F3",
    text: m.text ?? ""
  }));
  return out;
}

// src/replay/ReplayController.ts
var NATIVE_SCHEDULER = {
  setTimeout: (cb, ms) => setTimeout(cb, ms),
  clearTimeout: (h) => clearTimeout(h)
};
var DEFAULT_OPTIONS = {
  cacheDays: 8,
  prefetchBackwardDays: 2,
  prefetchForwardOnTailPct: 0.15
};
var DEFAULT_DRIVER_INTERVAL = "1m";
var BASE_TICK_MS = 1e3;
var MAX_SPEED = 100;
function seriesKey(k) {
  return `${k.symbol}|${k.interval}`;
}
function tsToDate(ts) {
  return new Date(ts).toISOString().slice(0, 10);
}
function lowerBoundIndex(arr, ts) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = lo + hi >>> 1;
    if (arr[mid].ts < ts) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
function intradayMinutes(code) {
  const m = /^(\d+)(m|h)$/.exec(code);
  return m ? Number(m[1]) * (m[2] === "h" ? 60 : 1) : null;
}
function firstBarOfLatestDay(cache) {
  const dates = Array.from(cache.days.keys()).sort();
  for (let i = dates.length - 1; i >= 0; i--) {
    const bars = cache.days.get(dates[i]).bars;
    if (bars.length > 0) return bars[0];
  }
  return null;
}
function foldPartial(driver, from, to) {
  const start = lowerBoundIndex(driver, from);
  const first = driver[start];
  if (!first || first.ts !== from) return null;
  let high = first.high;
  let low = first.low;
  let close = first.close;
  let volume = 0;
  for (let i = start; i < driver.length && driver[i].ts <= to; i++) {
    const b = driver[i];
    if (b.high > high) high = b.high;
    if (b.low < low) low = b.low;
    close = b.close;
    volume += b.volume ?? 0;
  }
  return { ts: from, open: first.open, high, low, close, volume };
}
var ReplayControllerImpl = class {
  constructor(options = DEFAULT_OPTIONS) {
    this.options = options;
    this.state = { status: "idle" };
    this.subs = /* @__PURE__ */ new Set();
    this.barSubs = /* @__PURE__ */ new Set();
    this.caches = /* @__PURE__ */ new Map();
    this.lruCounter = 0;
    this.nextSeq = 1;
    this.tickHandle = null;
    /**
     * In-flight day fetches keyed `symbol|interval|date`. Holding the promise
     * (rather than a bare marker) lets a second caller JOIN the outstanding fetch
     * instead of dropping its call — callers that await, such as the tail-stall
     * retry in `scheduleTick`, must observe the bars once they land. It also caps
     * outstanding work at one request per (series, day) at any playback speed.
     */
    this.prefetchInflight = /* @__PURE__ */ new Map();
    this.activeSeries = [];
    this.dataVersion = 0;
    this.scheduler = options.scheduler ?? NATIVE_SCHEDULER;
    this.driverInterval = options.driverInterval ?? DEFAULT_DRIVER_INTERVAL;
    this.useDrivers = options.minuteDrivers ?? true;
  }
  /** True for an intraday series coarser than the driver interval. */
  needsDriver(interval) {
    if (!this.useDrivers) return false;
    const mins = intradayMinutes(interval);
    const driverMins = intradayMinutes(this.driverInterval);
    return mins != null && driverMins != null && mins > driverMins;
  }
  /**
   * Every coarse intraday series also materializes its symbol's driver series.
   *
   * Two jobs: the cursor advances over the union of ALL cached bars, so the
   * driver gives a 5m/15m/1h chart driver-bar cursor motion instead of jumping
   * a whole bucket per tick; and `getBarsUpToCursor` folds those driver bars
   * into the bucket that is still forming.
   */
  withDrivers(specs) {
    const out = specs.map((s) => ({ symbol: s.symbol, interval: s.interval }));
    for (const s of specs) {
      if (!this.needsDriver(s.interval)) continue;
      const driver = { symbol: s.symbol, interval: this.driverInterval };
      if (!out.some((o) => seriesKey(o) === seriesKey(driver))) out.push(driver);
    }
    return out;
  }
  getState() {
    return this.state;
  }
  subscribe(cb) {
    this.subs.add(cb);
    return () => this.subs.delete(cb);
  }
  onBar(cb) {
    this.barSubs.add(cb);
    return () => this.barSubs.delete(cb);
  }
  async load(manifest) {
    this.cancelTick();
    this.caches.clear();
    this.nextSeq = 1;
    this.dataVersion = 0;
    this.activeSeries = this.withDrivers(manifest.series);
    const startedAt = Date.now();
    const total = this.activeSeries.length;
    let done = 0;
    const stage = (step) => this.transition({
      status: "loading",
      manifest,
      progress: { startedAt, done, total, step }
    });
    stage("starting");
    try {
      const startDate = tsToDate(manifest.start);
      await Promise.all(
        this.activeSeries.map(async (spec) => {
          stage(`${spec.symbol} ${spec.interval} ${startDate}`);
          await this.fetchAndCacheDay(manifest, spec, startDate);
          const before = await manifest.source.listDatesBefore(
            spec.symbol,
            spec.interval,
            startDate,
            this.options.prefetchBackwardDays
          );
          await Promise.all(before.map((d) => this.fetchAndCacheDay(manifest, spec, d)));
          done += 1;
          stage(`${spec.symbol} ${spec.interval} done`);
        })
      );
      const cursorTs = this.findInitialCursor(manifest);
      if (cursorTs == null) {
        const cachedBars = Array.from(this.caches.values()).reduce((n, c) => n + c.flat.length, 0);
        this.transition({
          status: "error",
          manifest,
          error: cachedBars === 0 ? `No data returned for ${startDate} \u2014 every series fetch came back empty (check the data source, and that the date is a session day).` : `No bars available in the manifest range (${startDate}). The days loaded but hold no bars at or after the start.`
        });
        return;
      }
      const cursor = { ts: cursorTs, seq: this.nextSeq++ };
      this.transition({
        status: "ready",
        manifest,
        cursor,
        speed: 1,
        playing: false,
        window: this.computeWindow(),
        activeSeries: this.activeSeries.slice(),
        dataVersion: this.dataVersion
      });
    } catch (err) {
      this.transition({
        status: "error",
        manifest,
        error: err instanceof Error ? err.message : String(err)
      });
    }
  }
  async ensureSeries(symbol, interval) {
    if (this.state.status !== "ready") return;
    const manifest = this.state.manifest;
    const cursorDate = tsToDate(this.state.cursor.ts);
    const specs = this.withDrivers([{ symbol, interval }]);
    for (const spec of specs) {
      if (!this.activeSeries.some((s) => seriesKey(s) === seriesKey(spec))) {
        this.activeSeries.push(spec);
      }
    }
    await Promise.all(
      specs.map(async (spec) => {
        await this.fetchAndCacheDay(manifest, spec, cursorDate);
        const before = await manifest.source.listDatesBefore(
          spec.symbol,
          spec.interval,
          cursorDate,
          this.options.prefetchBackwardDays
        );
        await Promise.all(before.map((d) => this.fetchAndCacheDay(manifest, spec, d)));
      })
    );
    if (this.state.status !== "ready") return;
    this.dataVersion++;
    this.state = {
      ...this.state,
      activeSeries: this.activeSeries.slice(),
      window: this.computeWindow(),
      dataVersion: this.dataVersion
    };
    this.notify();
  }
  unload() {
    this.cancelTick();
    this.caches.clear();
    this.activeSeries = [];
    this.dataVersion = 0;
    this.transition({ status: "idle" });
  }
  play() {
    if (this.state.status !== "ready" || this.state.playing) return;
    if (!this.hasBarAfter(this.state.cursor.ts)) {
      const startTs = this.findInitialCursor(this.state.manifest);
      if (startTs != null && startTs < this.state.cursor.ts) {
        this.state = {
          ...this.state,
          cursor: { ts: startTs, seq: this.nextSeq++ },
          window: this.computeWindow()
        };
      }
    }
    this.state = { ...this.state, playing: true };
    this.notify();
    this.scheduleTick();
  }
  pause() {
    if (this.state.status !== "ready" || !this.state.playing) return;
    this.cancelTick();
    this.state = { ...this.state, playing: false };
    this.notify();
  }
  step(direction) {
    if (this.state.status !== "ready") return;
    if (this.state.playing) this.pause();
    this.advanceCursor(direction);
  }
  seek(ts) {
    if (this.state.status !== "ready") return;
    const wasPlaying = this.state.playing;
    if (wasPlaying) this.pause();
    void this.ensureDayCached(ts).then(() => {
      if (this.state.status !== "ready") return;
      const cursor = { ts, seq: this.nextSeq++ };
      this.state = { ...this.state, cursor, window: this.computeWindow() };
      this.notify();
      if (wasPlaying) this.play();
    });
  }
  setSpeed(multiplier) {
    if (this.state.status !== "ready") return;
    const speed = Math.max(0.1, Math.min(MAX_SPEED, multiplier));
    this.state = { ...this.state, speed };
    this.notify();
    if (this.state.playing) {
      this.cancelTick();
      this.scheduleTick();
    }
  }
  /**
   * Bars at or before the cursor for one series.
   *
   * The last coarse bar at/below the cursor is still FORMING. Its stored values
   * are the FINISHED bucket, so returning it verbatim prints a complete 5m
   * candle the instant its bucket opens — the cursor sits on the bucket's first
   * minute but the bar already carries its last minute's close. When a driver
   * series is cached, that bar is rebuilt from the driver bars up to the cursor
   * so it grows one driver bar at a time like a live bar, and only becomes the
   * stored bar once the cursor leaves the bucket. No driver cached → the stored
   * bar, unchanged.
   */
  getBarsUpToCursor(symbol, interval) {
    if (this.state.status !== "ready") return [];
    const cache = this.caches.get(seriesKey({ symbol, interval }));
    if (!cache) return [];
    const cursorTs = this.state.cursor.ts;
    const idx = lowerBoundIndex(cache.flat, cursorTs);
    let endExclusive = idx;
    if (endExclusive < cache.flat.length && cache.flat[endExclusive].ts === cursorTs) endExclusive += 1;
    const bars = cache.flat.slice(0, endExclusive);
    if (!this.needsDriver(interval) || bars.length === 0) return bars;
    const driver = this.caches.get(seriesKey({ symbol, interval: this.driverInterval }))?.flat;
    if (!driver || driver.length === 0) return bars;
    const forming = foldPartial(driver, bars[bars.length - 1].ts, cursorTs);
    if (!forming) return bars;
    bars[bars.length - 1] = forming;
    return bars;
  }
  // ── Internals ──────────────────────────────────────────────────────────────
  async fetchAndCacheDay(manifest, spec, date) {
    const key = seriesKey(spec);
    const inflightKey = `${key}|${date}`;
    const inflight = this.prefetchInflight.get(inflightKey);
    if (inflight) return inflight;
    const cache = this.caches.get(key);
    if (cache?.days.has(date)) {
      cache.days.get(date).lru = ++this.lruCounter;
      return;
    }
    const run = (async () => {
      try {
        const bars = await manifest.source.fetchDay(spec.symbol, spec.interval, date);
        let c = this.caches.get(key);
        if (!c) {
          c = { days: /* @__PURE__ */ new Map(), flat: [] };
          this.caches.set(key, c);
        }
        c.days.set(date, {
          date,
          bars: bars.slice().sort((a, b) => a.ts - b.ts),
          lru: ++this.lruCounter
        });
        this.evictLRU(c);
        this.rebuildFlat(c);
      } finally {
        this.prefetchInflight.delete(inflightKey);
      }
    })();
    this.prefetchInflight.set(inflightKey, run);
    return run;
  }
  evictLRU(cache) {
    const max = this.options.cacheDays;
    if (cache.days.size <= max) return;
    const entries = Array.from(cache.days.values()).sort((a, b) => a.lru - b.lru);
    const removeCount = cache.days.size - max;
    for (let i = 0; i < removeCount; i++) cache.days.delete(entries[i].date);
  }
  rebuildFlat(cache) {
    const all = [];
    const dates = Array.from(cache.days.keys()).sort();
    for (const d of dates) all.push(...cache.days.get(d).bars);
    cache.flat = all;
  }
  /** True when any cached series has a bar strictly after `ts`. */
  hasBarAfter(ts) {
    for (const cache of this.caches.values()) {
      if (lowerBoundIndex(cache.flat, ts + 1) < cache.flat.length) return true;
    }
    return false;
  }
  findInitialCursor(manifest) {
    let best = null;
    for (const spec of this.activeSeries) {
      const cache = this.caches.get(seriesKey(spec));
      if (!cache) continue;
      const idx = lowerBoundIndex(cache.flat, manifest.start);
      const bar = cache.flat[idx] ?? firstBarOfLatestDay(cache);
      if (!bar) continue;
      if (best == null || bar.ts < best) best = bar.ts;
    }
    return best;
  }
  computeWindow() {
    let from = Number.POSITIVE_INFINITY;
    let to = Number.NEGATIVE_INFINITY;
    for (const cache of this.caches.values()) {
      if (cache.flat.length === 0) continue;
      from = Math.min(from, cache.flat[0].ts);
      to = Math.max(to, cache.flat[cache.flat.length - 1].ts);
    }
    if (!isFinite(from) || !isFinite(to)) return { from: 0, to: 0 };
    return { from, to };
  }
  scheduleTick() {
    if (this.state.status !== "ready" || !this.state.playing) return;
    const interval = Math.max(16, BASE_TICK_MS / this.state.speed);
    this.tickHandle = this.scheduler.setTimeout(() => {
      this.tickHandle = null;
      if (this.advanceCursor(1)) {
        this.scheduleTick();
        return;
      }
      void this.maybePrefetchForward().then(() => {
        if (this.state.status !== "ready" || !this.state.playing) return;
        if (this.advanceCursor(1)) this.scheduleTick();
        else {
          this.state = { ...this.state, playing: false };
          this.notify();
        }
      });
    }, interval);
  }
  cancelTick() {
    if (this.tickHandle != null) {
      this.scheduler.clearTimeout(this.tickHandle);
      this.tickHandle = null;
    }
  }
  /** Returns true if the cursor moved. */
  advanceCursor(direction) {
    if (this.state.status !== "ready") return false;
    const cursorTs = this.state.cursor.ts;
    let nextTs = null;
    for (const cache of this.caches.values()) {
      const flat = cache.flat;
      if (flat.length === 0) continue;
      if (direction === 1) {
        const idx = lowerBoundIndex(flat, cursorTs + 1);
        if (idx < flat.length) {
          const t = flat[idx].ts;
          if (nextTs == null || t < nextTs) nextTs = t;
        }
      } else {
        const idx = lowerBoundIndex(flat, cursorTs);
        const prev = flat[idx - 1];
        if (prev && (nextTs == null || prev.ts > nextTs)) nextTs = prev.ts;
      }
    }
    if (nextTs == null) {
      if (direction === 1) void this.maybePrefetchForward();
      return false;
    }
    const cursor = { ts: nextTs, seq: this.nextSeq++ };
    this.state = { ...this.state, cursor, window: this.computeWindow() };
    this.notify();
    this.emitBarsAt(nextTs);
    if (direction === 1) void this.maybePrefetchForward();
    return true;
  }
  emitBarsAt(ts) {
    if (this.state.status !== "ready") return;
    const seq = this.state.cursor.seq;
    for (const spec of this.activeSeries) {
      const cache = this.caches.get(seriesKey(spec));
      if (!cache) continue;
      const idx = lowerBoundIndex(cache.flat, ts);
      const bar = cache.flat[idx];
      if (bar && bar.ts === ts) {
        const event = { ts, seq, symbol: spec.symbol, interval: spec.interval, bar };
        for (const cb of this.barSubs) {
          try {
            cb(event);
          } catch {
          }
        }
      }
    }
  }
  async maybePrefetchForward() {
    if (this.state.status !== "ready") return;
    const cursorTs = this.state.cursor.ts;
    const cursorDate = tsToDate(cursorTs);
    const tailPct = this.options.prefetchForwardOnTailPct;
    const manifest = this.state.manifest;
    for (const spec of this.activeSeries) {
      const cache = this.caches.get(seriesKey(spec));
      if (!cache) continue;
      const day = cache.days.get(cursorDate);
      if (!day || day.bars.length === 0) continue;
      const dayStart = day.bars[0].ts;
      const dayEnd = day.bars[day.bars.length - 1].ts;
      const span = dayEnd - dayStart;
      if (span <= 0) continue;
      const into = (cursorTs - dayStart) / span;
      if (into < 1 - tailPct) continue;
      const after = await manifest.source.listDatesAfter(spec.symbol, spec.interval, cursorDate, 1);
      const nextDate = after[0];
      if (!nextDate || cache.days.has(nextDate)) continue;
      await this.fetchAndCacheDay(manifest, spec, nextDate);
    }
  }
  async ensureDayCached(ts) {
    if (this.state.status !== "ready") return;
    const date = tsToDate(ts);
    const manifest = this.state.manifest;
    await Promise.all(
      this.activeSeries.map(async (spec) => {
        const cache = this.caches.get(seriesKey(spec));
        if (cache?.days.has(date)) return;
        await this.fetchAndCacheDay(manifest, spec, date);
      })
    );
    if (this.state.status === "ready") {
      this.dataVersion++;
      this.state = { ...this.state, dataVersion: this.dataVersion };
    }
  }
  transition(next) {
    this.state = next;
    this.notify();
  }
  notify() {
    for (const cb of this.subs) {
      try {
        cb(this.state);
      } catch {
      }
    }
  }
};
function createReplayController(options) {
  return new ReplayControllerImpl(options);
}

// src/sync/SyncEngine.ts
var SyncEngineImpl = class {
  constructor() {
    this.groups = /* @__PURE__ */ new Map();
    this.broadcasting = /* @__PURE__ */ new Set();
    this.membershipSubs = /* @__PURE__ */ new Set();
    this.nextId = 1;
  }
  createGroup(spec) {
    const id = spec.id ?? `g${this.nextId++}`;
    if (this.groups.has(id)) throw new Error(`SyncEngine: group "${id}" already exists`);
    this.groups.set(id, {
      group: { id, name: spec.name, color: spec.color, flags: new Set(spec.flags) },
      members: /* @__PURE__ */ new Map()
    });
    return id;
  }
  deleteGroup(id) {
    this.groups.delete(id);
  }
  setFlags(id, flags) {
    const g = this.groups.get(id);
    if (!g) return;
    g.group = { ...g.group, flags: new Set(flags) };
  }
  listGroups() {
    return Array.from(this.groups.values()).map((g) => g.group);
  }
  getGroup(id) {
    return this.groups.get(id)?.group;
  }
  attach(groupId, member) {
    const g = this.groups.get(groupId);
    if (!g) throw new Error(`SyncEngine: group "${groupId}" not found`);
    g.members.set(member.panelId, member);
    this.notifyMembership(groupId);
    return () => {
      g.members.delete(member.panelId);
      this.notifyMembership(groupId);
    };
  }
  broadcast(groupId, event) {
    if (this.broadcasting.has(groupId)) return;
    const g = this.groups.get(groupId);
    if (!g) return;
    if (!g.group.flags.has(this.flagFor(event))) return;
    this.broadcasting.add(groupId);
    try {
      const sourceId = "sourcePanelId" in event ? event.sourcePanelId : null;
      for (const [pid, m] of g.members) {
        if (pid === sourceId) continue;
        try {
          m.apply(event);
        } catch {
        }
      }
    } finally {
      this.broadcasting.delete(groupId);
    }
  }
  subscribeMembership(cb) {
    this.membershipSubs.add(cb);
    return () => this.membershipSubs.delete(cb);
  }
  notifyMembership(id) {
    const g = this.groups.get(id);
    const ids = g ? Array.from(g.members.keys()) : [];
    for (const cb of this.membershipSubs) {
      try {
        cb(id, ids);
      } catch {
      }
    }
  }
  flagFor(event) {
    return event.kind;
  }
};
function createSyncEngine() {
  return new SyncEngineImpl();
}

export { ChartController, CrosshairMarkerPrimitive, DEFAULT_STYLE, DrawingController, DrawingEngine, DrawingPrimitive, EchoesController, EventBus, FIB_EXT_LEVELS, FIB_LEVELS, IndicatorController, LIVE_GUTTER_FRAC, MatchHighlightPrimitive, MeasurementController, MockFeed, PRIMARY_PANE_KEY, PointMarkerController, PointMarkerPrimitive, ReplayControllerImpl, RulerPrimitive, SketchSearchController, SketchStrokePrimitive, SyncEngineImpl, TOOL_POINTS, TickAggregator, applyFixedOffset, attachLiveEdgeFollower, buildEchoScan, buildThemeOptions, computeMeasurement, computeRiskReward, createReplayController, createSyncEngine, darkTheme, dateOf, distToEllipse, distToLine, distToRay, distToRectEdges, distToSegment, findSimilar, floorToBucket, generateBars, indicatorPaneKeys, interpolateCoordinate, lightTheme, lineToIndicatorBars, liveBucketMs, liveEdgeFollowRange, liveGutterBars, loadDrawings, localStorageKV, ownerDocumentOf, ownerWindowOf, paneKeyOf, pointInRect, resample, resampleInterval, resampleStroke, resolvePoint, resolveTheme, saveDrawings, stripFixedOffset, timeOf, toBars, withReconnect, zNormalize };
//# sourceMappingURL=chunk-XKGRSRG6.js.map
//# sourceMappingURL=chunk-XKGRSRG6.js.map