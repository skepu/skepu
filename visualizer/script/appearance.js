// appearance.js — the choices that SkeVU and the designer share: the dark mode, the theme of the code, the colour spectrum and the scroll behaviour,
// as the browser remembers them (one entry of localStorage for both pages), and the menus of the first three.

import { COLOR_SPECTRUMS } from './TraceDataProvider.js';
import { showContextMenu } from './context_menu.js';
import { SETTING_DEFS } from './settings_model.js';

/** `-beta` where `data-profile="beta"`: separate stored settings and tour state. */
export const PROFILE_SUFFIX = (typeof document !== 'undefined' && document.documentElement && document.documentElement.dataset && document.documentElement.dataset.profile)
  ? '-' + document.documentElement.dataset.profile : '';

export const SETTINGS_KEY = 'skepu-visualizer-settings-v1' + PROFILE_SUFFIX;

// ── The themes of the code ───────────────────────────────────────────────────

/** The themes of the code that there are (static/highlight/styles/<id>.css); `dark`: for a dark background. */
export const HLJS_THEMES = [
  { id: 'default',          label: 'Default (light)',        dark: false },
  { id: 'github',           label: 'GitHub (light)',         dark: false },
  { id: 'intellij-light',   label: 'IntelliJ (light)',       dark: false },
  { id: 'vs',               label: 'Visual Studio (light)',  dark: false },
  { id: 'atom-one-dark',    label: 'Atom One Dark',          dark: true },
  { id: 'github-dark',      label: 'GitHub Dark',            dark: true },
  { id: 'monokai',          label: 'Monokai',                dark: true },
  { id: 'nord',             label: 'Nord',                   dark: true },
  { id: 'tokyo-night-dark', label: 'Tokyo Night',            dark: true },
  { id: 'vs2015',           label: 'VS 2015 (dark)',         dark: true },
];
export const HLJS_THEME_DEFAULT_LIGHT = 'default';
export const HLJS_THEME_DEFAULT_DARK  = 'tokyo-night-dark';

export function isDarkTheme(id) { return HLJS_THEMES.some(function(t) { return t.id === id && t.dark; }); }
/** The theme if there is one of that name, the default otherwise (a theme that is remembered may be one that was taken away). */
export function knownTheme(id) { return HLJS_THEMES.some(function(t) { return t.id === id; }) ? id : HLJS_THEME_DEFAULT_LIGHT; }

// ── The spectra of the colours ───────────────────────────────────────────────

const SPECTRUM_LABELS = {
  'default': 'Green–Red', 'viridis': 'Viridis', 'plasma': 'Plasma', 'inferno': 'Inferno',
  'cividis': 'Cividis', 'cool-warm': 'Cool–Warm', 'grayscale': 'Grayscale', 'rainbow': 'Rainbow',
};

function spectrumGradient(stops) {
  return 'linear-gradient(to right,' + stops.map(function(c) { return 'rgb(' + c.join(',') + ')'; }).join(',') + ')';
}

// ── What is remembered ───────────────────────────────────────────────────────

function readStored() {
  try { return JSON.parse(localStorage.getItem(SETTINGS_KEY)) || {}; } catch (e) { return {}; }
}

/** The dark mode, the theme of the code and the spectrum of the colours that are remembered ({ darkMode, hljsTheme, colorSpectrum }). */
export function readAppearance() {
  var layout = readStored().layout || {};
  return {
    darkMode:      !!layout['dark-mode'],
    hljsTheme:     knownTheme(layout['hljs-theme']),
    colorSpectrum: COLOR_SPECTRUMS[layout['color-spectrum']] ? layout['color-spectrum'] : 'default',
  };
}

function writeLayout(patch) {
  var s = readStored();
  s.layout = Object.assign(s.layout || {}, patch);
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(s)); } catch (e) { /* private window: it is not remembered */ }
}

/** Remember some of them (the others, and the rest of what SkeVU remembers, stay as they are). */
export function writeAppearance(patch) {
  var layout = {};
  if ('darkMode'      in patch) layout['dark-mode']      = !!patch.darkMode;
  if ('hljsTheme'     in patch) layout['hljs-theme']     = patch.hljsTheme;
  if ('colorSpectrum' in patch) layout['color-spectrum'] = patch.colorSpectrum;
  writeLayout(layout);
}

/** Whether a plain wheel zooms, as remembered. */
export function readWheelZoom() {
  var on = (readStored().layout || {})['wheel-zoom'];
  return typeof on === 'boolean' ? on : SETTING_DEFS['wheel-zoom'].default;
}

export function writeWheelZoom(on) { writeLayout({ 'wheel-zoom': !!on }); }

/** Turn the dark mode on or off in the page. */
export function showDarkMode(on) { document.documentElement.classList.toggle('dark-mode', !!on); }

// ── The menus ────────────────────────────────────────────────────────────────

function item(className, text, data) {
  var b = document.createElement('button');
  b.className = className;
  Object.keys(data).forEach(function(k) { b.dataset[k] = data[k]; });
  var icon = document.createElement('span');
  icon.className = 'menu-icon';
  b.append(icon, text);
  return b;
}

/**
 * Fill `container` with the items of the Source Code Theme menu (`.hljs-theme-radio`, which SourceCodeView marks): the light themes, a line, the
 * dark ones. `onPick(id)` is called when one is chosen.
 */
export function buildThemeMenu(container, onPick) {
  container.replaceChildren();
  HLJS_THEMES.forEach(function(theme, i) {
    if (i > 0 && theme.dark !== HLJS_THEMES[i - 1].dark) {
      var sep = document.createElement('div');
      sep.className = 'menu-sep';
      container.append(sep);
    }
    var b = item('hljs-theme-radio', theme.label, { theme: theme.id });
    b.onclick = function() { onPick(theme.id); };
    container.append(b);
  });
}

/** Fill `container` with the items of the Colors menu (`.spectrum-radio`, with a swatch each). `onPick(name)` is called when one is chosen. */
export function buildSpectrumMenu(container, onPick) {
  container.replaceChildren();
  Object.keys(COLOR_SPECTRUMS).forEach(function(name) {
    var b = item('spectrum-radio', (SPECTRUM_LABELS[name] || name) + ' ', { spectrum: name });
    var swatch = document.createElement('span');
    swatch.className = 'spectrum-swatch';
    swatch.style.backgroundImage = spectrumGradient(COLOR_SPECTRUMS[name].stops);
    b.append(swatch);
    b.onclick = function() { onPick(name); };
    container.append(b);
  });
}

/** The spectrum menu at a position: the menu bar's items, the current one checked. */
export function showSpectrumMenu(x, y, current, onPick) {
  var holder = document.createElement('div');
  buildSpectrumMenu(holder, onPick);
  showContextMenu(x, y, Array.prototype.slice.call(holder.children));
  markChoice('.spectrum-radio', 'spectrum', current);
}

/**
 * A menu at a position, with one item per button of a menu-bar menu: the button's text and action, checked if `isCurrent(button)`. A button without a
 * data-value is a toggle; a line separates the toggles from the choices after them.
 */
export function showChoiceMenu(x, y, buttons, isCurrent) {
  var items = [], toggleBefore = false;
  shownChoices(buttons).forEach(function(source) {
    var toggle = source.dataset.value === undefined;
    if (toggleBefore && !toggle) {
      var line = document.createElement('div');
      line.className = 'menu-sep';
      items.push(line);
    }
    toggleBefore = toggle;
    var b = item(toggle ? 'menu-check' : 'menu-radio', Array.prototype.filter.call(source.childNodes, function(n) { return n.nodeType === Node.TEXT_NODE; }).map(function(n) { return n.textContent; }).join(''), {});
    b.querySelector('.menu-icon').textContent = isCurrent(source) ? '✓' : '';
    if (source.disabled) { b.disabled = true; b.title = source.title; }
    b.onclick = function() { source.click(); };
    items.push(b);
  });
  showContextMenu(x, y, items);
}

/** The menu's shown choices; hidden items (MPI-only ones for other traces) are not offered. */
export function shownChoices(buttons) {
  return Array.prototype.slice.call(buttons).filter(function(source) { return !source.hidden; });
}

/** Mark the item of a menu whose `data-<key>` is `value` (a check by it, none by the others). */
export function markChoice(selector, key, value) {
  document.querySelectorAll(selector).forEach(function(b) {
    var icon = b.querySelector('.menu-icon');
    if (icon) icon.textContent = b.dataset[key] === value ? '✓' : '';
  });
}
