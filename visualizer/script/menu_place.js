// menu_place.js — keeps menus inside the window. Taller menus scroll (main.css); submenus are popovers placed here, still DOM children as menu.js
// expects.

const MARGIN = 4;   // to the window's edges
const GAP = 2;      // between a submenu and its title

/**
 * Top left corner of a submenu of `size` by `anchor` (x of both sides, y of its top). Opens right, or left if only that fits or its menu opens
 * left; moves up to fit the bottom edge.
 */
export function submenuPlace(size, anchor, leftward, win) {
  const fitsRight = anchor.right + size.width <= win.width - MARGIN;
  const fitsLeft = anchor.left - size.width >= MARGIN;
  const toLeft = fitsLeft && (leftward || !fitsRight);
  const within = (v, length, room) => Math.max(MARGIN, Math.min(v, room - length - MARGIN));
  return {
    left: toLeft ? anchor.left - size.width : within(anchor.right, size.width, win.width),
    top: within(anchor.top, size.height, win.height),
    leftward: toLeft,
  };
}

/** How far a menu moves sideways to be inside a window `width` wide. */
export const shiftInto = (rect, width) => Math.max(MARGIN - rect.left, Math.min(0, width - MARGIN - rect.right));

export const scrolls = el => el.scrollHeight > el.clientHeight;

const windowSize = () => ({ width: document.documentElement.clientWidth, height: window.innerHeight });

let sizes = null;   // places a menu again when its items change, as the list of notes does after it opens

/** Into the top layer: WebKit cuts even a fixed element at the box of a parent that scrolls. */
function lift(menu) {
  if (!menu.showPopover) return;
  menu.popover = 'manual';
  if (!menu.matches(':popover-open')) menu.showPopover();
}

/** Places the dropdown of a submenu that is shown. */
function placeSubmenu(menu) {
  if (!menu.offsetWidth) return;
  lift(menu);
  sizes?.observe(menu);
  const submenu = menu.parentElement, row = submenu.getBoundingClientRect();
  const parent = submenu.parentElement.closest('.dropdown');
  const box = parent?.getBoundingClientRect();
  // beside the parent's scrollbar, not over it
  const covers = parent && scrolls(parent);
  const style = getComputedStyle(menu);
  const anchor = {
    left: covers ? box.left : row.left - GAP,
    right: covers ? box.right : row.right + GAP,
    top: row.top - parseFloat(style.paddingTop) - parseFloat(style.borderTopWidth),
  };
  const leftward = !!submenu.closest('.opens-left, .menu-overflow.flip');
  const place = submenuPlace({ width: menu.offsetWidth, height: menu.offsetHeight }, anchor, leftward, windowSize());
  menu.classList.toggle('opens-left', place.leftward);
  Object.assign(menu.style, { left: place.left + 'px', top: place.top + 'px', right: 'auto' });
}

/** Places the submenus that the element is in, the outer ones first: those that CSS shows. */
export function placeSubmenusAt(element) {
  const chain = [];
  for (let s = element?.closest?.('.submenu'); s; s = s.parentElement?.closest('.submenu')) chain.unshift(s);
  for (const submenu of chain) {
    const menu = submenu.querySelector(':scope > .dropdown');
    if (menu) placeSubmenu(menu);
  }
}

/** Fits the dropdown of a menu of the bar to the window below and beside it. */
function placeMenu(list) {
  if (!list.offsetWidth) return;
  sizes?.observe(list);
  Object.assign(list.style, { left: '', right: '' });
  const win = windowSize();
  list.style.maxHeight = win.height - list.getBoundingClientRect().top - MARGIN + 'px';
  const shift = shiftInto(list.getBoundingClientRect(), win.width);
  // left, not a margin: some are anchored at the right
  if (shift) Object.assign(list.style, { left: list.offsetLeft + shift + 'px', right: 'auto' });
}

function placeAgain(list) {
  if (list.matches('.submenu > .dropdown')) placeSubmenu(list);
  else if (list.matches('#menubar > .menu.open > .dropdown')) placeMenu(list);
}

/** Undoes the placing of a dropdown and those in it, for one that moves elsewhere. */
export function clearPlaces(list) {
  for (const menu of [list, ...list.querySelectorAll('.dropdown')]) {
    menu.classList.remove('opens-left');
    menu.removeAttribute('popover');
    Object.assign(menu.style, { left: '', top: '', right: '', maxHeight: '' });
  }
}

export function installMenuPlacement() {
  if (typeof ResizeObserver !== 'undefined') sizes = new ResizeObserver(entries => entries.forEach(e => placeAgain(e.target)));
  document.addEventListener('menuopen', e => {
    const list = e.target.matches('#menubar > .menu') && e.target.querySelector(':scope > .dropdown');
    if (!list) return;
    list.scrollTop = 0;
    placeMenu(list);
  });
  document.addEventListener('mouseover', e => placeSubmenusAt(e.target));
  // a submenu goes with its title
  document.addEventListener('scroll', e => {
    if (!e.target.matches?.('.dropdown')) return;
    for (const menu of e.target.querySelectorAll('.submenu > .dropdown')) placeSubmenu(menu);
  }, { capture: true, passive: true });
}
