// legend_wrap.js — the legend wraps by entry. A section that does not fit in a row goes on in the next one, under its title again unless
// both rows have only that section.

const EPS = 0.5;

/**
 * The rows of a legend `width` wide: [[{ section, from, to }]], the entries `from` up to `to` of a section. `sections`: [{ title, items }], the widths;
 * `gaps`: { section, item }, between sections and between entries. An entry or title wider than the legend has a row to itself.
 */
export function packRows(sections, width, gaps) {
  const rows = [[]];
  let used = 0;   // of the last row, without its last part
  sections.forEach(({ title, items }, section) => {
    let part = null, length = 0;
    items.forEach((item, i) => {
      if (part) {
        const grown = length + gaps.item + item;
        if (used + Math.max(title, grown) <= width + EPS) { part.to = i + 1; length = grown; return; }
        rows.push([]);
        used = 0;
      } else if (rows.at(-1).length) {
        used += gaps.section;
        if (used + Math.max(title, item) > width + EPS) { rows.push([]); used = 0; }
      }
      part = { section, from: i, to: i + 1 };
      length = item;
      rows.at(-1).push(part);
    });
    if (part) used += Math.max(title, length);
  });
  return rows;
}

/** Whether a row only goes on with the one before it: both have the same section and no other. */
export const isContinuation = (rows, i) => i > 0 && rows[i].length === 1 && rows[i - 1].length === 1 && rows[i][0].section === rows[i - 1][0].section;

const originals = new WeakMap();   // legend -> its sections as rendered, while it is in rows: [{ element, list, items }]

/** The sections as they were rendered, put back if the legend is in rows. */
function unwrap(legend) {
  const kept = originals.get(legend);
  if (kept && legend.querySelector(':scope > .legend-row')) {
    for (const s of kept) s.list?.append(...s.items);
    legend.replaceChildren(...kept.map(s => s.element));
  }
  originals.delete(legend);
  return [...legend.querySelectorAll(':scope > .legend-section')].map(element => {
    const list = element.querySelector(':scope > .legend-items');
    return { element, list, items: list ? [...list.children] : [] };
  });
}

/** Lays the legend out in its width: after a render, and when the width changes. */
export function wrapLegend(legend) {
  if (!legend) return;
  const sections = unwrap(legend);
  const style = getComputedStyle(legend);
  const padding = s => parseFloat(s.paddingLeft) + parseFloat(s.paddingRight);
  // from the styles: a vertical legend is turned, and offsetWidth is rounded
  const size = element => { const s = getComputedStyle(element); return parseFloat(s.width) + (s.boxSizing === 'border-box' ? 0 : padding(s)); };
  const width = size(legend) - padding(style);
  if (!(width > 0) || !sections.length) return;   // closed
  const list = sections.find(s => s.list)?.list;
  const gaps = { section: parseFloat(style.columnGap) || 0, item: list ? parseFloat(getComputedStyle(list).columnGap) || 0 : 0 };
  // a section without entries, the colour scale, is one piece
  const rows = packRows(sections.map(s => s.list
    ? { title: size(s.element.querySelector(':scope > .legend-section-title')), items: s.items.length ? s.items.map(size) : [0] }
    : { title: 0, items: [size(s.element)] }), width, gaps);
  if (rows.length < 2) return;
  originals.set(legend, sections);
  legend.replaceChildren(...rows.map((parts, i) => {
    const continued = isContinuation(rows, i);
    const row = Object.assign(document.createElement('div'), { className: continued ? 'legend-row continued' : 'legend-row' });
    row.append(...parts.map(({ section, from, to }) => {
      const s = sections[section];
      if (!s.list) return s.element;
      const copy = s.element.cloneNode(false), entries = s.list.cloneNode(false);
      entries.append(...s.items.slice(from, to));
      if (!continued) copy.append(s.element.querySelector(':scope > .legend-section-title').cloneNode(true));
      copy.append(entries);
      return copy;
    }));
    return row;
  }));
}

export function observeLegend(legend) {
  let width = null;
  const wrap = () => { wrapLegend(legend); width = legend.offsetWidth; };
  if (typeof ResizeObserver !== 'undefined') new ResizeObserver(() => { if (legend.offsetWidth !== width) wrap(); }).observe(legend);
  globalThis.document?.fonts?.ready.then(wrap);
}
