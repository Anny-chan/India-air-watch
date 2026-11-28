// India Air Watch: the page's behaviour.
// Everything on the page is drawn from the JSON block in index.html; this script makes no
// network requests. Text from the data is always inserted as text, never as HTML.
(() => {
  'use strict';

  const D = JSON.parse(document.getElementById('data').textContent);
  const M = D.meta;
  const DAY = 86400000;
  const EDGES = [0, ...M.bands.slice(0, -1).map((b) => b.hi), 500]; // 0, 30, 60, 90, 120, 250, 500
  const NAMES = M.bands.map((b) => b.name);
  const WEEKDAY = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
  const MONTH = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const WHEN = ['Today', 'Tomorrow', 'Day after tomorrow'];
  const WHEN_SHORT = ['Today', 'Tomorrow', 'Day after'];
  const AHEAD = ['Same day', 'Next day', 'Day after'];
  const LANGUAGE_NAME = { en: 'English', bn: 'বাংলা', hi: 'हिन्दी' };
  const NOMINAL = Math.round(M.interval * 100);

  const state = { lang: 'en', lead: M.leads.includes(1) ? 1 : M.leads[0], view: 'chart' };
  let watchers = [];

  // -- small helpers ------------------------------------------------------------------------

  const $ = (selector, root = document) => root.querySelector(selector);
  const SVG = 'http://www.w3.org/2000/svg';

  function make(namespace, tag, attrs, kids) {
    const el = namespace ? document.createElementNS(namespace, tag) : document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value == null || value === false) continue;
      if (key.startsWith('on')) el.addEventListener(key.slice(2), value);
      else el.setAttribute(key, value === true ? '' : String(value));
    }
    for (const kid of kids.flat(Infinity)) {
      if (kid == null || kid === false) continue;
      el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }
  const h = (tag, attrs, ...kids) => make(null, tag, attrs, kids);
  const s = (tag, attrs, ...kids) => make(SVG, tag, attrs, kids);

  const storage = {
    get(key) {
      try {
        return window.localStorage.getItem(key);
      } catch (error) {
        return null;
      }
    },
    set(key, value) {
      try {
        window.localStorage.setItem(key, value);
      } catch (error) {
        /* private window or blocked storage: the page works without it */
      }
    },
  };

  const num = (v, digits = 0) => {
    if (v == null) return '–';
    const text = v.toFixed(digits);
    return /^-0(\.0+)?$/.test(text) ? text.slice(1) : text.replace('-', '−');
  };
  const pct = (v) => (v == null ? '–' : `${Math.round(v * 100)}%`);
  const whole = (v) => String(Math.round(v * 100)).replace('-', '−');
  const signed = (v) => (v == null ? '–' : `${v < 0 ? '−' : '+'}${Math.abs(Math.round(v * 100))}%`);

  const parseDay = (iso) => {
    const [y, m, d] = iso.split('-').map(Number);
    return Date.UTC(y, m - 1, d);
  };
  const dayLabelMs = (ms) => {
    const t = new Date(ms);
    return `${WEEKDAY[t.getUTCDay()]} ${t.getUTCDate()} ${MONTH[t.getUTCMonth()]}`;
  };
  const dayLabel = (iso) => dayLabelMs(parseDay(iso));
  const shortDay = (ms) => {
    const t = new Date(ms);
    return `${t.getUTCDate()} ${MONTH[t.getUTCMonth()]}`;
  };
  const longDay = (iso) => `${shortDay(parseDay(iso))} ${iso.slice(0, 4)}`;
  // "2026-11-27 09:12" is Indian Standard Time.
  const stamp = (text) => `${dayLabel(text.slice(0, 10))}, ${text.slice(11, 16)} IST`;
  const stampAgeHours = (text) => (Date.now() - new Date(`${text.replace(' ', 'T')}:00+05:30`).getTime()) / 3600000;

  const bandOf = (v) => EDGES.slice(1, -1).filter((edge) => edge < v).length;
  const swatch = (band) => h('i', { class: `sw c${band}`, 'aria-hidden': 'true' });

  // Position on the ruler, 0 to 1: every band gets the same width and values are spread evenly
  // inside it, so that Good (0-30) is as easy to read as Very Poor (120-250).
  function pos(v) {
    const clamped = Math.min(Math.max(v, 0), EDGES[EDGES.length - 1]);
    for (let i = 0; i < EDGES.length - 1; i += 1) {
      if (clamped <= EDGES[i + 1]) return (i + (clamped - EDGES[i]) / (EDGES[i + 1] - EDGES[i])) / (EDGES.length - 1);
    }
    return 1;
  }

  function niceTicks(max) {
    const raw = max / 4;
    const magnitude = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((k) => k * magnitude).find((k) => k >= raw);
    const top = Math.ceil(max / step) * step;
    const ticks = [];
    for (let v = 0; v <= top + 1e-9; v += step) ticks.push(Math.round(v * 100) / 100);
    return { top, ticks };
  }

  // -- the tooltip --------------------------------------------------------------------------

  const tip = h('div', { id: 'tip', role: 'tooltip' });
  document.body.append(tip);

  function showTip(lines, x, y) {
    tip.replaceChildren(...lines.map((line, i) => h('div', { class: i === 0 ? 'tip-h' : '' }, line)));
    tip.dataset.show = '1';
    const box = tip.getBoundingClientRect();
    const left = Math.min(Math.max(8, x + 14), window.innerWidth - box.width - 8);
    const above = y - box.height - 12;
    tip.style.left = `${left}px`;
    tip.style.top = `${above >= 8 ? above : y + 18}px`;
  }
  function hideTip() {
    delete tip.dataset.show;
  }
  document.addEventListener('pointerdown', (event) => {
    if (!event.target.closest('.row, .skillrow, .plot')) hideTip();
  });

  // Attach a tooltip to an element: `lines(event)` returns the text, or null to show nothing.
  function tipOn(el, lines) {
    const show = (event) => {
      const content = lines(event);
      if (content) showTip(content, event.clientX, event.clientY);
    };
    el.addEventListener('pointermove', show);
    el.addEventListener('pointerdown', show);
    el.addEventListener('pointerleave', (event) => {
      if (event.pointerType !== 'touch') hideTip();
    });
    el.addEventListener('focus', () => {
      const box = el.getBoundingClientRect();
      const content = lines(null);
      if (content) showTip(content, box.left + Math.min(box.width / 2, 140), box.top + 6);
    });
    el.addEventListener('blur', hideTip);
  }

  // -- controls -----------------------------------------------------------------------------

  function segmented(host, options, current, onPick) {
    host.replaceChildren(
      ...options.map(([value, label, lang]) =>
        h('button', { type: 'button', lang, 'aria-pressed': String(value === current), onclick: () => onPick(value) }, label),
      ),
    );
  }

  function renderControls() {
    const languages = M.languages.map((code) => [code, LANGUAGE_NAME[code] || code, code]);
    segmented($('#langs'), languages, state.lang, (value) => {
      state.lang = value;
      storage.set('airwatch.lang', value);
      renderControls();
      renderToday();
    });
    segmented(
      $('#leads'),
      M.leads.map((lead) => [lead, AHEAD[lead] || `${lead} days`]),
      state.lead,
      (value) => {
        state.lead = value;
        renderControls();
        renderPast();
      },
    );
    segmented(
      $('#views'),
      [['chart', 'Chart'], ['table', 'Table']],
      state.view,
      (value) => {
        state.view = value;
        renderControls();
        renderPast();
      },
    );
  }

  function initialLanguage() {
    const saved = storage.get('airwatch.lang');
    if (saved && M.languages.includes(saved)) return saved;
    const wanted = (navigator.languages || [navigator.language || 'en']).map((l) => String(l).slice(0, 2).toLowerCase());
    return wanted.find((l) => M.languages.includes(l)) || 'en';
  }

  // -- banners and the "issued" line ----------------------------------------------------------

  function banner(kind, label, text) {
    return h('p', { class: `banner ${kind}`, role: kind === 'bad' ? 'alert' : null }, h('b', {}, label), text);
  }

  // When the forecasts on the page were saved. Running a day again later does not change it.
  // A report written before this field existed only has the time of the run.
  const issuedAt = () => ('issued_at' in M ? M.issued_at : M.generated_at);

  function renderTop() {
    const host = $('#banners');
    host.replaceChildren();
    if (M.demo) {
      host.append(
        banner('demo', 'Demo data.', 'Everything on this page comes from a made-up city, to show the layout. None of it is a measurement or a real forecast.'),
      );
    } else if (issuedAt() && stampAgeHours(issuedAt()) > 36) {
      host.append(
        banner('warn', 'Out of date.', `The newest forecasts were issued on ${stamp(issuedAt())}. The daily run may have failed; see Data health below.`),
      );
    }
    if (D.status.overall === 'fail') {
      host.append(banner('bad', 'Problem in the latest run.', 'Something failed during the latest daily run. The details are under Data health.'));
    }
    const dates = D.cities.flatMap((c) => c.days.map((d) => d.date)).sort();
    $('#issued').textContent = issuedAt()
      ? `Forecasts issued ${stamp(issuedAt())}, for ${dayLabel(dates[0])}${dates.length > 1 && dates[dates.length - 1] !== dates[0] ? ` to ${dayLabel(dates[dates.length - 1])}` : ''}.`
      : 'No forecasts have been issued yet.';
  }

  const emptyState = (title, text) => h('div', { class: 'empty' }, h('b', {}, title), h('p', {}, text));

  // -- the next three days --------------------------------------------------------------------

  function tipLines(d) {
    const lines = [
      `${WHEN_SHORT[d.lead] || `In ${d.lead} days`}, ${dayLabel(d.date)}`,
      `Expected ${num(d.p50)} µg/m³ (${d.band_name})`,
      `${NOMINAL}% range ${num(d.p10)}–${num(d.p90)}${d.calibrated ? '' : ', not calibrated yet'}`,
    ];
    if (d.persistence != null) lines.push(`Yesterday's value repeated: ${num(d.persistence)}`);
    if (d.climatology != null) lines.push(`Usual for this time of year: ${num(d.climatology)}`);
    if (d.cams != null) lines.push(`CAMS atmosphere model, rescaled: ${num(d.cams)}`);
    lines.push(d.weather_used ? 'Uses the weather forecast' : 'Made without a weather forecast');
    return lines;
  }

  function rulerRow(d) {
    const name = WHEN_SHORT[d.lead] || `In ${d.lead} days`;
    const low = pos(d.p10);
    const high = pos(d.p90);
    const row = h(
      'div',
      {
        class: 'row',
        tabindex: '0',
        role: 'group',
        'aria-label': `${name}, ${dayLabel(d.date)}: about ${num(d.p50)} micrograms per cubic metre, ${d.band_name}. Likely range ${num(d.p10)} to ${num(d.p90)}.`,
      },
      h('div', { class: 'day' }, h('b', {}, name), h('span', {}, dayLabel(d.date))),
      h(
        'div',
        { class: 'track' },
        h('div', { class: 'zones' }, M.bands.map((_, i) => h('i', { class: `z${i}` }))),
        h('i', { class: 'range', style: `left:${(low * 100).toFixed(2)}%;width:${Math.max((high - low) * 100, 0.5).toFixed(2)}%` }),
        h('i', { class: 'dot', style: `left:${(pos(d.p50) * 100).toFixed(2)}%;background:var(--b${d.band})` }),
      ),
      h('div', { class: 'val' }, h('b', {}, num(d.p50)), h('span', {}, swatch(d.band), d.band_name)),
    );
    tipOn(row, () => tipLines(d));
    return row;
  }

  function tickRow() {
    const ticks = EDGES.slice(1, -1).map((edge, i) => h('span', { style: `left:${((i + 1) / (EDGES.length - 1)) * 100}%` }, String(edge)));
    return h('div', { class: 'ticks', 'aria-hidden': 'true' }, h('span'), h('div', { class: 'scale' }, ticks), h('span'));
  }

  function verdict(city) {
    const d = city.days.find((x) => x.lead === 1) || city.days[city.days.length - 1];
    if (!d) {
      const why = (D.status.checks || []).find((c) => c.scope === city.id && c.name === 'forecast' && c.level !== 'ok');
      return h('p', { class: 'verdict' }, why ? `No forecast today. ${why.message}` : 'No forecast has been issued for this city yet.');
    }
    return h(
      'p',
      { class: 'verdict' },
      `${WHEN[d.lead] || 'Soon'}: `,
      swatch(d.band),
      h('b', {}, d.band_name),
      `, about `,
      h('b', {}, num(d.p50)),
      ` µg/m³ (likely ${num(d.p10)}–${num(d.p90)})`,
    );
  }

  function advisory(city) {
    const wanted = city.advisories[state.lang];
    const shown = wanted ? state.lang : 'en';
    const entry = wanted || city.advisories.en;
    if (!entry) return null;
    const how = entry.source === 'template'
      ? 'Wording from a fixed template.'
      : `Wording by an AI model (${entry.source.replace(/^llm:/, '')}); a program checks it against the forecast numbers first.`;
    return h(
      'div',
      { class: 'notice' },
      h('p', { lang: shown }, entry.text),
      h('p', { class: 'src' }, wanted ? how : `${how} Not available in this language today.`),
    );
  }

  function cityBlock(city) {
    const native = state.lang === 'bn' ? city.name_bn : state.lang === 'hi' ? city.name_hi : '';
    const block = h('article', { class: 'city', 'aria-labelledby': `city-${city.id}` });
    block.append(h('h3', { id: `city-${city.id}` }, city.name, native && native !== city.name ? h('span', { class: 'native', lang: state.lang }, native) : null));
    block.append(verdict(city));
    if (city.days.length) {
      block.append(tickRow());
      city.days.forEach((d) => block.append(rulerRow(d)));
    }
    block.append(advisory(city));
    city.notes.forEach((text) => block.append(h('p', { class: 'note' }, text)));
    return block;
  }

  function zoneLegend() {
    return h(
      'ul',
      { class: 'zlegend', 'aria-label': 'Air quality bands in µg/m³' },
      M.bands.map((band, i) =>
        h(
          'li',
          {},
          swatch(i),
          `${band.name} `,
          h('span', {}, band.hi == null ? `above ${band.lo}` : i === 0 ? `up to ${band.hi}` : `${band.lo}–${band.hi}`),
        ),
      ),
    );
  }

  function renderToday() {
    const host = $('#today');
    host.replaceChildren();
    if (!D.cities.some((c) => c.days.length)) {
      host.append(emptyState('No forecasts yet', 'They appear after the first daily run has downloaded some history. Until then this page stays empty on purpose.'));
      return;
    }
    host.append(zoneLegend());
    D.cities.forEach((city) => host.append(cityBlock(city)));
  }

  // -- forecasts against what happened ---------------------------------------------------------

  function heldText(rows) {
    const scored = rows.filter((r) => r[1] != null && r[2] != null && r[4] != null);
    const held = (list) => list.filter((r) => r[1] >= r[2] && r[1] <= r[4]).length;
    const replay = scored.filter((r) => !r[5]);
    const live = scored.filter((r) => r[5]);
    const parts = [];
    if (replay.length) parts.push(`Replay: the ${NOMINAL}% range held on ${held(replay)} of ${replay.length} days.`);
    parts.push(live.length ? `Live forecasts: ${held(live)} of ${live.length}.` : 'Live forecasts: none scored yet.');
    return parts.join(' ');
  }

  function chartLines(r) {
    return [
      dayLabel(r[0]),
      r[1] == null ? 'Measured: not known yet' : `Measured: ${num(r[1])} µg/m³ (${NAMES[bandOf(r[1])]})`,
      r[3] == null ? 'No forecast' : `Forecast: ${num(r[3])} µg/m³, ${NOMINAL}% range ${num(r[2])}–${num(r[4])}`,
      r[5] ? 'Live forecast' : 'Replay of the past',
    ];
  }

  function drawChart(city, rows, W) {
    const H = W < 480 ? 190 : 230;
    const m = { l: 38, r: 10, t: 12, b: 22 };
    const iw = W - m.l - m.r;
    const ih = H - m.t - m.b;
    const byT = new Map(rows.map((r) => [parseDay(r[0]), r]));
    const ts = [...byT.keys()].sort((a, b) => a - b);
    const t0 = ts[0];
    const span = Math.max(ts[ts.length - 1] - t0, DAY);
    const peak = Math.max(10, ...rows.flatMap((r) => [r[1], r[3], r[4]]).filter((v) => v != null));
    const { top, ticks } = niceTicks(peak * 1.03);
    const X = (t) => m.l + ((t - t0) / span) * iw;
    const Y = (v) => m.t + ih - (Math.min(Math.max(v, 0), top) / top) * ih;
    const last = rows[rows.length - 1];

    const svg = s('svg', {
      class: 'plot',
      width: W,
      height: H,
      viewBox: `0 0 ${W} ${H}`,
      role: 'img',
      tabindex: '0',
      'aria-label': `${city.name}: measured and forecast daily PM2.5 from ${dayLabel(rows[0][0])} to ${dayLabel(last[0])}. Use the left and right arrow keys to move between days, or switch to the table.`,
    });

    const zoneLabels = []; // drawn last, on top of the series, so that the range area does not tint them
    M.bands.forEach((band, i) => {
      const low = EDGES[i];
      const high = i === M.bands.length - 1 ? top : Math.min(EDGES[i + 1], top);
      if (low >= top) return;
      svg.append(s('rect', { class: `zone z${i}`, x: m.l, y: Y(high), width: iw, height: Y(low) - Y(high) }));
      if (Y(low) - Y(high) >= 16) zoneLabels.push(s('text', { class: 'zname', x: m.l + 5, y: Y(high) + 12 }, band.name));
    });
    ticks.forEach((v) => {
      svg.append(s('line', { class: 'grid', x1: m.l, x2: m.l + iw, y1: Y(v), y2: Y(v) }));
      svg.append(s('text', { x: m.l - 6, y: Y(v) + 4, 'text-anchor': 'end' }, String(v)));
    });
    const labelCount = W < 480 ? 3 : 5;
    for (let k = 0; k < labelCount; k += 1) {
      const t = t0 + (span * k) / (labelCount - 1);
      svg.append(
        s('text', { x: X(t), y: H - 5, 'text-anchor': k === 0 ? 'start' : k === labelCount - 1 ? 'end' : 'middle' }, shortDay(Math.round(t / DAY) * DAY)),
      );
    }

    // Bands of consecutive days; a missing day breaks the line instead of being bridged.
    const runs = (pick) => {
      const result = [];
      let current = [];
      for (let t = t0; t <= ts[ts.length - 1]; t += DAY) {
        const r = byT.get(t);
        const point = r ? pick(r, X(t)) : null;
        if (point) current.push(point);
        else if (current.length) {
          result.push(current);
          current = [];
        }
      }
      if (current.length) result.push(current);
      return result;
    };
    const line = (points) => points.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join('');

    runs((r, x) => (r[2] != null && r[4] != null ? { x, low: Y(r[2]), high: Y(r[4]) } : null)).forEach((run) => {
      if (run.length === 1) {
        svg.append(s('rect', { class: 'rng', x: run[0].x - 2.5, y: run[0].high, width: 5, height: Math.max(run[0].low - run[0].high, 1) }));
      } else {
        const upper = run.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)} ${p.high.toFixed(1)}`).join('');
        const lower = run.slice().reverse().map((p) => `L${p.x.toFixed(1)} ${p.low.toFixed(1)}`).join('');
        svg.append(s('path', { class: 'rng', d: `${upper}${lower}Z` }));
      }
    });
    runs((r, x) => (r[3] != null ? { x, y: Y(r[3]) } : null)).forEach((run) => {
      if (run.length === 1) svg.append(s('circle', { class: 'lone-med', cx: run[0].x, cy: run[0].y, r: 2.5 }));
      else svg.append(s('path', { class: 'med', d: line(run) }));
    });
    runs((r, x) => (r[1] != null ? { x, y: Y(r[1]) } : null)).forEach((run) => {
      if (run.length === 1) svg.append(s('circle', { class: 'lone-meas', cx: run[0].x, cy: run[0].y, r: 2.5 }));
      else svg.append(s('path', { class: 'meas', d: line(run) }));
    });

    svg.append(...zoneLabels);

    const firstLive = ts.find((t) => byT.get(t)[5] === 1);
    if (firstLive != null && firstLive > t0) {
      const x = X(firstLive) - (0.5 * iw) / (span / DAY);
      const roomRight = m.l + iw - x;
      svg.append(s('line', { class: 'since', x1: x, x2: x, y1: m.t, y2: m.t + ih }));
      svg.append(
        s('text', { x: roomRight > 130 ? x + 5 : x - 5, y: m.t + 11, 'text-anchor': roomRight > 130 ? 'start' : 'end' }, 'live forecasts'),
      );
    }

    // Hover, touch and keyboard: a crosshair that snaps to a day.
    const cross = s('g', { visibility: 'hidden' }, s('line', { class: 'cursor', y1: m.t, y2: m.t + ih }), s('circle', { class: 'pt-med', r: 4.5 }), s('circle', { class: 'pt-meas', r: 4.5 }));
    const [vline, dotMed, dotMeas] = cross.children;
    const hit = s('rect', { class: 'hit', x: m.l, y: m.t, width: iw, height: ih });
    svg.append(cross, hit);

    let at = ts.length - 1;
    const place = (dot, x, v) => {
      if (v == null) dot.setAttribute('visibility', 'hidden');
      else {
        dot.setAttribute('visibility', 'visible');
        dot.setAttribute('cx', x);
        dot.setAttribute('cy', Y(v));
      }
    };
    const pick = (index, clientX, clientY) => {
      at = Math.max(0, Math.min(ts.length - 1, index));
      const t = ts[at];
      const r = byT.get(t);
      const x = X(t);
      vline.setAttribute('x1', x);
      vline.setAttribute('x2', x);
      place(dotMed, x, r[3]);
      place(dotMeas, x, r[1]);
      cross.setAttribute('visibility', 'visible');
      const box = svg.getBoundingClientRect();
      showTip(chartLines(r), clientX ?? box.left + x * (box.width / W), clientY ?? box.top + m.t + 8);
    };
    const leave = () => {
      cross.setAttribute('visibility', 'hidden');
      hideTip();
    };
    const indexAt = (clientX) => {
      const box = svg.getBoundingClientRect();
      const t = t0 + ((((clientX - box.left) * W) / box.width - m.l) / iw) * span;
      let best = 0;
      ts.forEach((value, i) => {
        if (Math.abs(value - t) < Math.abs(ts[best] - t)) best = i;
      });
      return best;
    };
    hit.addEventListener('pointermove', (e) => pick(indexAt(e.clientX), e.clientX, e.clientY));
    hit.addEventListener('pointerdown', (e) => pick(indexAt(e.clientX), e.clientX, e.clientY));
    hit.addEventListener('pointerleave', (e) => {
      if (e.pointerType !== 'touch') leave();
    });
    svg.addEventListener('focus', () => pick(at));
    svg.addEventListener('blur', leave);
    svg.addEventListener('keydown', (e) => {
      const moves = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: ts.length - 1 };
      if (!(e.key in moves)) return;
      e.preventDefault();
      pick(moves[e.key]);
    });
    return svg;
  }

  function tableView(city, rows) {
    const heads = [['Day', true], ['Measured'], ['Forecast'], [`${NOMINAL}% range`], ['Kind', true]];
    return h(
      'div',
      { class: 'twrap tall' },
      h(
        'table',
        { class: 'tbl' },
        h('caption', {}, `${city.name}: daily average PM2.5 in µg/m³, newest first`),
        h('thead', {}, h('tr', {}, heads.map(([text, left]) => h('th', { scope: 'col', class: left ? 'l' : null }, text)))),
        h(
          'tbody',
          {},
          rows
            .slice()
            .reverse()
            .map((r) =>
              h(
                'tr',
                {},
                h('th', { scope: 'row', class: 'l' }, dayLabel(r[0])),
                h('td', {}, num(r[1])),
                h('td', {}, num(r[3])),
                h('td', {}, r[2] == null ? '–' : `${num(r[2])}–${num(r[4])}`),
                h('td', { class: 'l' }, r[3] == null ? 'No forecast' : r[5] ? 'Live forecast' : 'Replay'),
              ),
            ),
        ),
      ),
    );
  }

  function chartBlock(city) {
    const rows = city.series[String(state.lead)] || [];
    const figure = h('figure', { class: 'chart' }, h('figcaption', {}, h('b', {}, city.name), rows.length ? heldText(rows) : ''));
    if (!rows.length) {
      figure.append(h('p', { class: 'note' }, 'Nothing to show for this forecast horizon yet.'));
    } else if (state.view === 'table') {
      figure.append(tableView(city, rows));
    } else {
      const box = h('div', { class: 'plotbox' });
      let drawnAt = 0;
      const observer = new ResizeObserver(() => {
        const width = Math.floor(box.clientWidth);
        if (width < 200 || width === drawnAt) return;
        drawnAt = width;
        box.replaceChildren(drawChart(city, rows, width));
      });
      observer.observe(box);
      watchers.push(observer);
      figure.append(box);
    }
    return figure;
  }

  function renderPast() {
    watchers.forEach((observer) => observer.disconnect());
    watchers = [];
    hideTip();
    const host = $('#past');
    host.replaceChildren();
    const any = D.cities.some((c) => Object.values(c.series).some((rows) => rows.length));
    $('#past-controls').hidden = !any;
    if (!any) {
      host.append(emptyState('Nothing to compare yet', 'The comparison starts once the first backtest has run and the first forecasts have been scored.'));
      return;
    }
    if (state.view === 'chart') {
      host.append(
        h(
          'ul',
          { class: 'key', 'aria-label': 'Key' },
          h('li', {}, h('i', { class: 'l-meas' }), 'Measured daily average'),
          h('li', {}, h('i', { class: 'l-med' }), 'Forecast'),
          h('li', {}, h('i', { class: 'l-rng' }), `${NOMINAL}% range`),
        ),
      );
    }
    D.cities.forEach((city) => host.append(chartBlock(city)));
  }

  // -- how accurate -----------------------------------------------------------------------------

  function renderSkill() {
    const host = $('#skill');
    host.replaceChildren();
    const found = [];
    D.cities.forEach((city) =>
      M.leads.forEach((lead) => {
        const entry = ((D.backtest.cities || {})[city.id] || {})[String(lead)];
        const k = entry && entry.skill_vs_persistence && entry.skill_vs_persistence.gbm;
        if (k && k.value != null) found.push({ city, lead, entry, v: k.value, lo: k.ci_low ?? k.value, hi: k.ci_high ?? k.value });
      }),
    );
    if (!found.length) {
      host.append(emptyState('No accuracy numbers yet', 'They come from a backtest that replays the past, which needs about a year of data and then runs every week. Until it has run, no accuracy figures are shown, and none are made up.'));
      return;
    }
    const lo = Math.floor(Math.min(-0.1, ...found.map((r) => r.lo)) * 10) / 10;
    const hi = Math.ceil(Math.max(0.3, ...found.map((r) => r.hi)) * 10) / 10;
    const x = (v) => ((v - lo) / (hi - lo)) * 100;
    const narrow = window.matchMedia('(max-width: 36rem)').matches;
    const step = (hi - lo <= 0.7 ? 0.1 : hi - lo <= 1.4 ? 0.2 : 0.5) * (narrow ? 2 : 1);
    const ticks = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) ticks.push(Math.round(v * 100) / 100);

    const wrap = h('div', { class: 'skill' });
    wrap.append(h('div', { class: 'sk-ticks', 'aria-hidden': 'true' }, h('span'), h('div', { class: 'scale' }, ticks.map((v) => h('span', { style: `left:${x(v)}%` }, `${whole(v)}%`))), h('span')));
    D.cities.forEach((city) => {
      const mine = found.filter((r) => r.city === city);
      if (!mine.length) return;
      wrap.append(h('h4', {}, city.name));
      mine.forEach((r) => {
        const unclear = r.lo <= 0 && r.hi >= 0;
        const label = `${city.name}, ${AHEAD[r.lead]}: the typical error is ${signed(r.v)} compared with repeating yesterday's value (95% range ${signed(r.lo)} to ${signed(r.hi)})${unclear ? '; that range includes no improvement at all' : ''}.`;
        const row = h(
          'div',
          { class: 'skillrow', tabindex: '0', role: 'group', 'aria-label': label },
          h('div', { class: 'sk-label' }, AHEAD[r.lead]),
          h(
            'div',
            { class: 'sk-track' },
            ticks.map((v) => h('i', { class: 'sk-grid', style: `left:${x(v)}%` })),
            h('i', { class: 'sk-zero', style: `left:${x(0)}%` }),
            h('i', { class: 'sk-whisker', style: `left:${x(r.lo)}%;width:${x(r.hi) - x(r.lo)}%` }),
            h('i', { class: 'sk-cap', style: `left:${x(r.lo)}%` }),
            h('i', { class: 'sk-cap', style: `left:${x(r.hi)}%` }),
            h('i', { class: unclear ? 'sk-dot hollow' : 'sk-dot', style: `left:${x(r.v)}%` }),
          ),
          h('div', { class: 'sk-val' }, h('b', {}, signed(r.v)), h('span', {}, ` (${whole(r.lo)} to ${whole(r.hi)})`)),
        );
        tipOn(row, () => {
          const models = r.entry.models || {};
          return [
            `${city.name}, ${AHEAD[r.lead].toLowerCase()}`,
            `Typical error ${num(models.gbm && models.gbm.mae, 1)} µg/m³ against ${num(models.persistence && models.persistence.mae, 1)} for yesterday's value repeated`,
            `Tested on ${r.entry.n} days, ${r.entry.first_target} to ${r.entry.last_target}`,
          ];
        });
        wrap.append(row);
      });
    });
    host.append(wrap);
  }

  function table(caption, heads, rows) {
    return h(
      'div',
      { class: 'twrap' },
      h(
        'table',
        { class: 'tbl' },
        h('caption', { class: 'sr' }, caption),
        h('thead', {}, h('tr', {}, heads.map(([text, left]) => h('th', { scope: 'col', class: left ? 'l' : null }, text)))),
        h(
          'tbody',
          {},
          rows.map((cells) =>
            h(
              'tr',
              {},
              cells.map((cell, i) => {
                const text = typeof cell === 'object' && cell !== null ? cell.text : cell;
                const early = typeof cell === 'object' && cell !== null && cell.early;
                return i < 2 ? h('th', { scope: 'row', class: 'l' }, text) : h('td', { class: early ? 'early' : null }, text);
              }),
            ),
          ),
        ),
      ),
    );
  }

  const LABELS = [['City', true], ['Forecast for', true]];
  const range = (k) => `${signed(k.value)} (${k.ci_low == null ? '–' : whole(k.ci_low)} to ${k.ci_high == null ? '–' : whole(k.ci_high)})`;

  function renderTables() {
    const host = $('#tables');
    host.replaceChildren();
    const missBack = [];
    const skillBack = [];
    const missLive = [];
    const skillLive = [];
    const alerts = [];
    D.cities.forEach((city) =>
      M.leads.forEach((lead) => {
        const key = String(lead);
        const b = ((D.backtest.cities || {})[city.id] || {})[key];
        if (b && b.models) {
          const w = b.weather_gain || {};
          missBack.push([city.name, AHEAD[lead], String(b.n), num(b.models.gbm.mae, 1), num(b.models.persistence.mae, 1), num(b.models.climatology.mae, 1), num(b.models.ridge.mae, 1)]);
          skillBack.push([
            city.name,
            AHEAD[lead],
            range(b.skill_vs_persistence.gbm),
            pct(b.interval && b.interval.coverage_calibrated),
            pct(b.bands && b.bands.gbm.within_one),
            w.mae_reduction == null ? '–' : `${num(w.mae_reduction, 1)} (${num(w.ci_low, 1)} to ${num(w.ci_high, 1)})`,
          ]);
          Object.entries(b.alerts || {}).forEach(([threshold, a]) => {
            alerts.push([city.name, AHEAD[lead], threshold, String(a.n_positive), pct(a.gbm.recall), pct(a.gbm.precision), pct(a.persistence.recall), pct(a.persistence.precision)]);
          });
        }
        const l = (D.live || {})[city.id] && D.live[city.id][key];
        if (l) {
          const mae = (name) => (l.models[name] ? num(l.models[name].mae, 1) : '–');
          const early = l.n < 30;
          missLive.push([city.name, AHEAD[lead], { text: early ? `${l.n} (early)` : String(l.n), early }, mae('model'), mae('persistence'), mae('climatology'), mae('cams_corrected')]);
          skillLive.push([
            city.name,
            AHEAD[lead],
            l.skill_vs_persistence == null ? '–' : signed(l.skill_vs_persistence),
            pct(l.interval_coverage),
            pct(l.band && l.band.within_one),
          ]);
        }
      }),
    );

    const section = (title, open, ...content) => h('details', { open: open || null }, h('summary', {}, title), content);
    const note = (text) => h('p', { class: 'tnote' }, text);
    const err = (...names) => names.map((text) => [text]);

    if (missBack.length) {
      host.append(
        section(
          'Replay of the past, in numbers',
          true,
          note('The typical miss is the average gap between forecast and measured value, in µg/m³; lower is better.'),
          D.backtest.season_note
            ? note(`Tested from ${longDay(D.backtest.first_day)} to ${longDay(D.backtest.last_day)}. ${D.backtest.season_note}`)
            : null,
          table('Typical miss of each method in the replay of the past', [...LABELS, ['Days tested'], ...err('Model', 'Yesterday repeated', 'Usual for the season', 'Linear model')], missBack),
          note('Better than yesterday is how much smaller the model\'s typical miss is than that of repeating yesterday\'s value. Band right or one off is how often the air quality band was right or one band away. The last column is how much the weather forecast reduces the typical miss.'),
          table(
            'Skill, range and band accuracy in the replay of the past',
            [...LABELS, ['Better than yesterday (95% range)'], [`${NOMINAL}% range held`], ['Band right or one off'], ['Weather helps by, µg/m³']],
            skillBack,
          ),
        ),
      );
    }
    host.append(
      section(
        'Live forecasts, in numbers',
        !missBack.length,
        missLive.length
          ? [
              note('Only live forecasts, saved before their day was measured. Rows with fewer than 30 days are early and say little.'),
              table('Typical miss of each method on live forecasts', [...LABELS, ['Days scored'], ...err('Model', 'Yesterday repeated', 'Usual for the season', 'CAMS, rescaled')], missLive),
              table('Skill, range and band accuracy on live forecasts', [...LABELS, ['Better than yesterday'], [`${NOMINAL}% range held`], ['Band right or one off']], skillLive),
            ]
          : emptyState('Nothing scored yet', 'A forecast is scored two days after its day, when the late readings are in. The first rows appear then.'),
      ),
    );
    if (alerts.length) {
      host.append(
        section(
          'Warnings, in numbers',
          false,
          note('Replay of the past. A warning means the forecast said the daily average would go above the threshold. Caught is the share of such days that were warned about; right is the share of warnings that turned out correct.'),
          table(
            'Warnings in the replay of the past',
            [...LABELS, ['Threshold, µg/m³'], ['Days above it'], ['Model: caught'], ['Model: right'], ['Yesterday: caught'], ['Yesterday: right']],
            alerts,
          ),
        ),
      );
    }
  }

  // -- health and links --------------------------------------------------------------------------

  function renderHealth() {
    const host = $('#health');
    host.replaceChildren();
    const checks = D.status.checks || [];
    if (!checks.length) {
      host.append(h('p', {}, 'No health report yet. It is written after every daily run.'));
      return;
    }
    const scope = (id) => (id === 'all' ? 'All cities' : (D.cities.find((c) => c.id === id) || { name: id }).name);
    const bad = checks.filter((c) => c.level !== 'ok');
    const good = checks.filter((c) => c.level === 'ok');
    const word = { warn: 'Warning', fail: 'Problem' };
    host.append(
      h('p', {}, bad.length ? `${bad.length} of ${checks.length} checks need attention.` : `All ${checks.length} checks passed.`, D.status.generated_at ? ` Checked ${stamp(D.status.generated_at)}.` : ''),
    );
    if (bad.length) {
      host.append(h('ul', { class: 'checks' }, bad.map((c) => h('li', {}, h('b', {}, word[c.level] || c.level), ` ${scope(c.scope)}: ${c.message}`))));
    }
    if (good.length) {
      host.append(h('details', {}, h('summary', {}, `${good.length} checks passed`), h('ul', { class: 'checks' }, good.map((c) => h('li', {}, `${scope(c.scope)}: ${c.message}`)))));
    }
  }

  function setLinks() {
    const ok = /^https:\/\/github\.com\/[\w.-]+\/[\w.-]+$/.test(M.repo || '');
    document.querySelectorAll('a[data-repo]').forEach((a) => {
      if (ok) a.setAttribute('href', M.repo + a.getAttribute('data-repo'));
    });
  }

  // -- go ----------------------------------------------------------------------------------------

  const narrowScreen = window.matchMedia('(max-width: 36rem)');
  if (narrowScreen.addEventListener) narrowScreen.addEventListener('change', renderSkill);

  state.lang = initialLanguage();
  renderTop();
  renderControls();
  renderToday();
  renderPast();
  renderSkill();
  renderTables();
  renderHealth();
  setLinks();
})();
