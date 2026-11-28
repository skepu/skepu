// note_window.js — what the notes of index-beta.html and of the designer look like: the entries of their lists and the floating editor of a note, which
// opens by what it is on, clear of the info panel. What a note is and where it is kept are the caller's.
import { NOTE_TINTS, noteFirstLine } from './graph_style.js';
import { enableMenuItem } from './menu.js';
import { windowSpot } from './note_place.js';

const SLIDE_MS = 250;   // the info panel has slid in

const title = name => name[0].toUpperCase() + name.slice(1);

/** Gives `el` the look of a tint: the style sheet picks the colors of the theme. */
function tinted(el, name) {
  const { fill, stroke } = NOTE_TINTS[name] ?? NOTE_TINTS.neutral;
  el.classList.add('note-tint');
  el.title = title(name);
  [fill[0], stroke[0], fill[1], stroke[1]].forEach((color, i) => el.style.setProperty(['--fill', '--stroke', '--fill-dark', '--stroke-dark'][i], color));
  return el;
}

/** Disables a menu item that would do nothing, and says why. */
export function offer(item, on, why) {
  enableMenuItem(item, on);
  item.title = on ? '' : why;
}

/** The entry of a note ({ text, tint }) in a list: its tint and first line. */
export function noteEntry({ text, tint }, onClick) {
  const item = Object.assign(document.createElement('button'), { className: 'note-entry' });
  const line = noteFirstLine(text);
  item.append(tinted(document.createElement('span'), tint),
    Object.assign(document.createElement('span'), { className: line ? 'note-entry-text' : 'note-entry-text empty', textContent: line || 'Empty note' }));
  item.addEventListener('click', onClick);
  return item;
}

/** The item of a menu's list, which also names the node (`note.of`). */
export function noteListItem(note, onClick) {
  const item = noteEntry(note, onClick);
  item.classList.add('menu-action');
  item.append(Object.assign(document.createElement('span'), { className: 'note-entry-of', textContent: note.of }));
  return item;
}

/** What a menu's list of notes shows when there are none. */
export const noNotes = () => Object.assign(document.createElement('button'), { className: 'menu-action', textContent: 'No notes', disabled: true });

/**
 * The editor in the page's #note-box. `onChange(id, changes)`: { text } or { tint }; `onDelete(id)`. Returns { open(note, by, keep), close(),
 * refresh(note), shown }, or null without the window. `by()` is the box in the page of what the note is opened by; `keep`: ids of views that the window
 * does not cover either.
 */
export function createNoteWindow({ onChange, onDelete }) {
  const box = document.getElementById('note-box'), head = document.getElementById('note-head');
  const heading = document.getElementById('note-heading'), text = document.getElementById('note-text');
  const tints = document.getElementById('note-tints');
  if (!box || !head || !heading || !text || !tints) return null;
  let shown = null;    // the id of the note in the window
  let target = null;   // `by` of the note in the window, until it is dragged

  const swatches = Object.keys(NOTE_TINTS).map(name => {
    const swatch = tinted(document.createElement('button'), name);
    swatch.setAttribute('aria-label', title(name));
    swatch.dataset.tint = name;
    swatch.addEventListener('click', () => { onChange(shown, { tint: name }); mark(name); });
    return swatch;
  });
  tints.replaceChildren(...swatches);
  tints.addEventListener('pointerdown', e => e.preventDefault());   // the text keeps the focus

  const mark = tint => swatches.forEach(s => s.setAttribute('aria-pressed', String(s.dataset.tint === tint)));

  /** Moves the window to (x, y), inside the page. */
  function moveTo(x, y) {
    box.style.left = Math.max(0, Math.min(x, window.innerWidth - box.offsetWidth)) + 'px';
    box.style.top = Math.max(0, Math.min(y, window.innerHeight - box.offsetHeight)) + 'px';
  }

  function close() {
    shown = target = null;
    box.hidden = true;
  }

  const info = document.getElementById('info_window');
  let clearOf = [];
  const covered = () => [...(info?.classList.contains('info-open') ? [info.firstElementChild] : []), ...clearOf.map(id => document.getElementById(id))].map(e => e.getBoundingClientRect());

  /** Moves the window beside what `by()` is the box of, clear of the info panel. */
  function placeBy(by) {
    const { x, y } = windowSpot(by(), { w: box.offsetWidth, h: box.offsetHeight }, { width: window.innerWidth, height: window.innerHeight }, covered());
    moveTo(x, y);
  }

  // the panel opens after the window, which then gets out of its way, unless it has been dragged
  if (info) {
    let wasOpen = false;
    new MutationObserver(() => {
      const isOpen = info.classList.contains('info-open');
      if (isOpen && !wasOpen) setTimeout(() => { if (target) placeBy(target); }, SLIDE_MS);
      wasOpen = isOpen;
    }).observe(info, { attributes: true, attributeFilter: ['class'] });
  }

  /** Opens the window of a note: { id, of, text, tint }. */
  function open(note, by, keep = []) {
    clearOf = keep;
    shown = note.id;
    heading.textContent = note.of ? 'Note: ' + note.of : 'Note';
    text.value = note.text;
    mark(note.tint);
    box.hidden = false;
    target = by;
    placeBy(by);
    text.focus();
  }

  /** The shown note has changed elsewhere. */
  function refresh({ of, text: noteText, tint }) {
    heading.textContent = of ? 'Note: ' + of : 'Note';
    if (text.value !== noteText) text.value = noteText;
    mark(tint);
  }

  text.addEventListener('input', () => onChange(shown, { text: text.value }));
  document.getElementById('note-close')?.addEventListener('click', close);
  document.getElementById('note-delete')?.addEventListener('click', () => onDelete(shown));
  box.addEventListener('keydown', e => { if (e.key === 'Escape') { e.stopPropagation(); close(); } });
  // a press outside closes it, except in the info panel; captured, as views stop the event
  document.addEventListener('pointerdown', e => { if (!box.hidden && !box.contains(e.target) && !info?.contains(e.target)) close(); }, true);
  window.addEventListener('blur', () => { if (document.activeElement?.tagName === 'IFRAME') close(); });   // a press in a frame (the user guide)

  // dragged by the heading
  let grab = null;
  head.addEventListener('pointerdown', e => {
    if (e.button !== 0 || e.target.closest('button')) return;
    e.preventDefault();
    target = null;
    const b = box.getBoundingClientRect();
    grab = { x: e.clientX - b.left, y: e.clientY - b.top };
    head.setPointerCapture(e.pointerId);
  });
  head.addEventListener('pointermove', e => { if (grab) moveTo(e.clientX - grab.x, e.clientY - grab.y); });
  const release = () => { grab = null; };
  head.addEventListener('pointerup', release);
  head.addEventListener('pointercancel', release);
  window.addEventListener('resize', () => { if (!box.hidden) moveTo(box.offsetLeft, box.offsetTop); });

  return { open, close, refresh, get shown() { return shown; } };
}
