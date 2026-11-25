// guide_view.js — View › User Guide of index-beta.html: the simple edition of the user guide (`make guide`, in guide/) in a floating window. Without it
// there is no menu item and no link to it.
import { State } from './state.js';
import { saveSettings } from './settings.js';
import { initFloatingWindow } from './float_window.js';
import { menuClose } from './menu.js';
import { guidePage, setGuideOpener } from './guide_links.js';

const GUIDE = 'guide/';
const FULL = '../user-guide/';   // the full edition, beside the viewer where it is deployed
const HOME = guidePage('skevu', 'sec-skevu');

const exists = url => fetch(url, { method: 'HEAD' }).then(r => r.ok, () => false);

/** The sizes of the guide's text in px that the buttons of the window step through. */
export const TEXT_SIZES = [11, 12, 13, 14, 15, 16, 18, 20];
const BODY_REM = 0.9375;   // the guide's text, of its root size

/** The size one step from `size` toward `by` (-1 or 1), within the sizes. */
export function nextTextSize(size, by) {
  const larger = TEXT_SIZES.filter(s => by > 0 ? s > size : s < size);
  return larger.length ? larger[by > 0 ? 0 : larger.length - 1] : size;
}

// The guide has a light theme only: for a dark one the frame is inverted (beta.css), and the pictures back again, on a ground of their own
const PICTURES_BACK = `
img { filter: invert(1) hue-rotate(180deg); background-color: #fff; }`;

/**
 * The style that the window gives the guide's pages: text of `size` px, tight lines and, where the page is narrow, narrow margins; `inverted`: the
 * pictures as they are in the inverted frame.
 */
export const guideStyle = (size, inverted = false) => `
html { font-size: ${+(size / BODY_REM).toFixed(2)}px !important; }
body, p, li { line-height: 1.45 !important; }
@media (max-width: 991px) {
  main { grid-column: 1 / -1 !important; padding-left: 16px !important; padding-right: 16px !important; }
}${inverted ? PICTURES_BACK : ''}`;

export function initGuideView() {
  const frame = document.getElementById('guide-frame'), full = document.getElementById('guide-full'), item = document.getElementById('menu-check-guide');
  if (document.documentElement.dataset.profile !== 'beta' || !frame || !item) return;
  const urlOf = page => new URL(GUIDE + page, document.baseURI).href;
  let available = false;
  const view = initFloatingWindow('guide', {
    size: { w: 480, h: 640 },
    home: () => ({ corner: 'tr' }),
    shows: () => available,
    // loaded when it is first shown, and then kept, with its place in it
    onShow: open => { if (open && !frame.getAttribute('src')) frame.src = urlOf(HOME); },
  });

  function show(page) {
    const url = urlOf(page), loaded = !!frame.getAttribute('src');
    if (!loaded) frame.src = url;
    State.settings.set('guide-open', true);
    saveSettings();
    if (!loaded) return;
    const inside = frame.contentWindow;
    if (inside.location.href === url) inside.document.getElementById(url.split('#')[1])?.scrollIntoView();
    else inside.location.href = url;
  }

  exists(GUIDE + HOME.split('#')[0]).then(found => {
    if (!found) return;
    available = true;
    item.hidden = false;
    setGuideOpener(show);
    view?.refresh();
    exists(FULL + HOME.split('#')[0]).then(there => { if (full) full.hidden = !there; });
  });

  /** Gives the page in the frame the window's style; not a page of another site, which a link can lead to. */
  function restyle() {
    const doc = frame.contentDocument;
    if (!doc?.head) return false;
    let style = doc.getElementById('skevu-style');
    if (!style) doc.head.appendChild(style = Object.assign(doc.createElement('style'), { id: 'skevu-style' }));
    style.textContent = guideStyle(State.settings.get('guide-text'), isInverted());
    return true;
  }
  frame.addEventListener('load', () => {
    // the text has moved: the section that the page was opened at is gone to again
    const at = restyle() && frame.contentWindow.location;
    if (at && at.hash) at.replace(at.href);
  });

  // as the dark mode is, unless the button says otherwise
  function isInverted() { return State.settings.get('guide-invert') ?? !!State.settings.get('dark-mode'); }
  const invert = document.getElementById('guide-invert');
  function syncInvert() {
    document.getElementById('guide-box').classList.toggle('inverted', isInverted());
    invert?.setAttribute('aria-pressed', String(isInverted()));
    restyle();
  }
  invert?.addEventListener('click', () => {
    const wanted = !isInverted();
    State.settings.set('guide-invert', wanted === !!State.settings.get('dark-mode') ? null : wanted);
    saveSettings();
  });
  State.settings.onChange(keys => {
    if (keys.includes('dark-mode') && State.settings.get('guide-invert') !== null) {   // a new theme is followed
      State.settings.set('guide-invert', null);
      saveSettings();
    } else if (keys.includes('dark-mode') || keys.includes('guide-invert')) syncInvert();
  });
  syncInvert();

  /** Restyles, keeping the text at the top of the window where it is. */
  function resize() {
    const inside = frame.contentWindow, mark = frame.contentDocument?.elementFromPoint(inside.innerWidth / 2, inside.innerHeight / 4);
    const before = mark?.getBoundingClientRect().top;
    if (restyle() && mark) inside.scrollBy({ top: mark.getBoundingClientRect().top - before, behavior: 'instant' });
  }
  const buttons = [['guide-smaller', -1], ['guide-larger', 1]].map(([id, by]) => {
    const button = document.getElementById(id);
    button?.addEventListener('click', () => { State.settings.set('guide-text', nextTextSize(State.settings.get('guide-text'), by)); saveSettings(); });
    return [button, by];
  });
  const syncButtons = () => {
    const size = State.settings.get('guide-text');
    for (const [button, by] of buttons) if (button) button.disabled = nextTextSize(size, by) === size;
  };
  State.settings.onChange(keys => { if (keys.includes('guide-text')) { syncButtons(); resize(); } });
  syncButtons();

  // the link to the full edition is to the page that is shown
  const base = new URL(GUIDE, document.baseURI).pathname;
  const linkFull = () => {
    const at = frame.contentWindow?.location;
    if (at?.pathname.startsWith(base)) full.href = FULL + at.pathname.slice(base.length) + at.hash;
  };
  if (full) { full.href = FULL + HOME; full.addEventListener('pointerenter', linkFull); full.addEventListener('focus', linkFull); }

  // a frame takes the pointer: during a press elsewhere it lets it through, so that a view can be dragged across it
  const busy = on => document.documentElement.classList.toggle('pointer-busy', on);
  document.addEventListener('pointerdown', () => busy(true), true);
  document.addEventListener('pointerup', () => busy(false), true);
  document.addEventListener('pointercancel', () => busy(false), true);
  document.addEventListener('pointermove', e => { if (!e.buttons) busy(false); }, true);   // a release that the page was not told of
  // a click into the frame does not reach the page: the menus close when the focus goes there
  window.addEventListener('blur', () => { if (document.activeElement === frame) menuClose(); });
}
