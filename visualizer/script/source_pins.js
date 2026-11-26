// source_pins.js — index-beta.html: views docked as source browser tabs (float_window.js), before the file tabs. The shown one lies over the code,
// whose selected line's tab is marked. Setting 'source-pin' names the shown view. The views close and reopen with the browser.

let settings = null, save = () => {}, openBrowser = () => {};   // keepPin: this module is also loaded where there are no settings
const docked = new Set();
const listeners = new Set(), calls = new Set();
const chosen = () => settings?.get('source-pin') || null;

/** The view that covers the code, or null. */
export const pinnedView = () => docked.has(chosen()) ? chosen() : null;

function sync() {
  const strip = globalThis.document?.getElementById('cpp_tab_strip');
  if (!strip) return;
  const shown = pinnedView();
  for (const button of strip.querySelectorAll('.cpp-pin')) {
    button.hidden = !docked.has(button.dataset.pin);
    button.setAttribute('aria-selected', String(button.dataset.pin === shown));
  }
  strip.classList.toggle('pinned-active', !!shown);
  if (!shown) strip.classList.remove('pointed');
  for (const listener of listeners) listener();
}

/** `store` ({ get, set }) holds the shown view, which `saveSettings` keeps; `open()` opens the source browser. */
export function keepPin(store, saveSettings, open) {
  settings = store;
  save = saveSettings;
  openBrowser = open;
}

/** Whether the view `name` is a tab of the browser while that is closed. */
export const isAway = name => settings?.get(name + '-float') === 'tab' && !settings.get('source-open');

/** Calls `listener(name)` when a view is called up. */
export function onCall(listener) { calls.add(listener); }

/** The user asked for the view `name`: if it is a tab, it is shown in front, and the browser is opened for it. */
export function callUp(name) {
  if (settings?.get(name + '-float') !== 'tab') return;
  if (isAway(name)) openBrowser();
  choose(name);
  for (const listener of calls) listener(name);
  sync();
}

function choose(name) {
  if (name === chosen()) return;
  settings.set('source-pin', name || '');
  save();
}

/** Calls `listener` when the shown view or the docked ones change. */
export function onPinChange(listener) { listeners.add(listener); }

/** Adds the tab of the view `name`, or removes it. */
export function dockPin(name, on) {
  if (docked.has(name) === on) return;
  if (on) docked.add(name); else docked.delete(name);
  sync();
}

/** Shows the docked view `name` over the code; null: the code. A view that has no tab is not shown. */
export function showPin(name) {
  if (name ? !docked.has(name) : !pinnedView()) return;
  choose(name);
  sync();
}

/**
 * Goes `by` tabs from the shown one, in the order of the strip: the docked views, then the files. `switchTab(tab, index)` shows a file. Returns false
 * where there is no other tab.
 */
export function cycleTab(by, switchTab) {
  const tabs = Array.from(globalThis.document.querySelectorAll('.cpp-pin:not([hidden]), .cpp-tab'));
  if (tabs.length < 2) return false;
  const shown = pinnedView();
  const at = Math.max(0, tabs.findIndex(t => shown ? t.dataset.pin === shown : !t.dataset.pin && t.classList.contains('active')));
  const next = tabs[(at + by + tabs.length) % tabs.length];
  if (next.dataset.pin) showPin(next.dataset.pin);
  else switchTab(next, tabs.filter(t => !t.dataset.pin).indexOf(next));
  return true;
}

/** A line of the code is selected, or with `on` false no longer: its file tab is marked while a view covers it. */
export function pointAtCode(on = true) {
  globalThis.document?.getElementById('cpp_tab_strip')?.classList.toggle('pointed', on && !!pinnedView());
}
