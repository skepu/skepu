// test_dock_layout.js — dock_layout.js: docked views keep clear of each other; legend_place.js: docking on a side.
import { describe, it, expect } from 'vitest';
import { preferredRect, collides, resolveDocks, largestFit } from '../../script/dock_layout.js';
import { decideSide, dockPlace, parsePlace, formatPlace, parseDockSetting, formatDockSetting } from '../../script/legend_place.js';

const free = { x1: 10, y1: 50, x2: 810, y2: 650 };   // 800 x 600
const view = (id, dock, w = 200, h = 150, extra = {}) => ({ id, dock, w, h, minW: 100, minH: 80, shrink: true, ...extra });
const layout = (...items) => resolveDocks(items, free, 10);
const noneCollide = placed => {
  const rects = [...placed.values()];
  rects.forEach((a, i) => rects.slice(i + 1).forEach(b => expect(collides(a, b, 10)).toBe(false)));
  rects.forEach(r => expect(r.overlap).toBe(false));
};

describe('where a docked view wants to be', () => {
  it('is in its corner', () => {
    expect(preferredRect(view('a', { corner: 'br' }), free)).toEqual({ x: 610, y: 500, w: 200, h: 150 });
  });
  it('is that far along its side', () => {
    expect(preferredRect(view('a', { side: 'right', at: 0.5 }), free)).toEqual({ x: 610, y: 275, w: 200, h: 150 });
    expect(preferredRect(view('a', { side: 'top', at: 1 }), free)).toEqual({ x: 610, y: 50, w: 200, h: 150 });
  });
  it('is in the free area, however large the view', () => {
    expect(preferredRect(view('a', { corner: 'br' }, 900, 700), free)).toEqual({ x: 10, y: 50, w: 800, h: 600 });
  });
  it('is as long as the edge that it is stretched along', () => {
    expect(preferredRect(view('a', { edge: 'bottom' }), free)).toEqual({ x: 10, y: 500, w: 800, h: 150 });
    expect(preferredRect(view('a', { edge: 'left' }), free)).toEqual({ x: 10, y: 50, w: 200, h: 600 });
  });
});

describe('resolveDocks', () => {
  it('leaves views that do not meet where they want to be', () => {
    const placed = layout(view('a', { corner: 'tl' }), view('b', { corner: 'br' }));
    expect(placed.get('b')).toEqual({ x: 610, y: 500, w: 200, h: 150, overlap: false });
  });
  it('moves the later one along its edge', () => {
    const placed = layout(view('a', { corner: 'tr' }), view('b', { corner: 'tr' }));
    expect(placed.get('a')).toMatchObject({ x: 610, y: 50 });
    expect(placed.get('b')).toMatchObject({ x: 610, y: 210 });
    noneCollide(placed);
  });
  it('moves a view on a side along that side only, past either end of what is there', () => {
    const placed = layout(view('a', { side: 'bottom', at: 0.5 }), view('b', { side: 'bottom', at: 0.4 }));
    expect(placed.get('b')).toMatchObject({ x: 100, y: 500 });
    noneCollide(placed);
  });
  it('stacks the views of a corner, and puts one beside only when there is no room above or below', () => {
    expect(layout(view('a', { corner: 'tr' }, 200, 320), view('b', { corner: 'tr' })).get('b')).toMatchObject({ x: 610, y: 380 });
    expect(layout(view('a', { corner: 'tr' }, 200, 600), view('b', { corner: 'tr' })).get('b')).toMatchObject({ x: 400, y: 50 });
  });
  it('keeps clear of a view that cannot move', () => {
    const placed = layout(view('a', { corner: 'bl' }), { id: 'legend', fixed: { x: 10, y: 560, w: 300, h: 90 } });
    expect(placed.get('legend')).toMatchObject({ x: 10, y: 560 });
    expect(placed.get('a')).toMatchObject({ x: 10, y: 400 });
    noneCollide(placed);
  });
  it('shortens a stretched view to the room between the others, whatever its priority', () => {
    const placed = layout(view('bar', { edge: 'top' }, 360, 34), view('a', { corner: 'tr' }));
    expect(placed.get('a')).toMatchObject({ x: 610, y: 50, w: 200 });
    expect(placed.get('bar')).toMatchObject({ x: 10, y: 50, w: 590, h: 34 });
    noneCollide(placed);
  });
  it('puts a stretched view further in when its edge has no room', () => {
    const placed = layout(view('a', { edge: 'top' }, 360, 34), view('b', { edge: 'top' }, 360, 34));
    expect(placed.get('b')).toMatchObject({ x: 10, y: 94, w: 800 });
    noneCollide(placed);
  });
  it('shortens a view that has no room along its sides, down to its least size', () => {
    const wide = view('a', { side: 'top', at: 0 }, 550, 600), next = view('b', { side: 'top', at: 1 }, 300, 600);
    const placed = layout(wide, next);
    expect(placed.get('b')).toMatchObject({ x: 570, w: 240 });
    noneCollide(placed);
  });
  it('lets a view that cannot be shortened lie over the others when there is no room', () => {
    const placed = layout(view('a', { corner: 'tl' }, 800, 600), view('b', { corner: 'br' }, 200, 150, { shrink: false }));
    expect(placed.get('b')).toMatchObject({ x: 610, y: 500, overlap: true });
  });
});

describe('largestFit', () => {
  it('is the size asked for if it fits', () => {
    expect(largestFit({ w: 100, h: 100 }, { w: 200, h: 90 }, () => true)).toEqual({ w: 200, h: 90 });
  });
  it('stops each dimension at the last that fits', () => {
    expect(largestFit({ w: 100, h: 100 }, { w: 500, h: 500 }, s => s.w <= 321 && s.h <= 240)).toEqual({ w: 321, h: 240 });
  });
});

describe('docking on a side', () => {
  it('is within reach of the side, as far along it as the box is', () => {
    expect(decideSide(590, 275, 200, 150, free, 24, ['top', 'bottom', 'left', 'right'])).toEqual({ side: 'right', at: 0.5 });
    expect(decideSide(310, 60, 200, 150, free, 24, ['top', 'bottom'])).toEqual({ side: 'top', at: 0.5 });
    expect(decideSide(560, 275, 200, 150, free, 24, ['left', 'right'])).toBeNull();   // 50 px away
  });
  it('is only at the sides that the view takes', () => {
    expect(decideSide(12, 275, 200, 150, free, 24, ['top', 'bottom'])).toBeNull();
  });
  it('counts a box past the side as at it', () => {
    expect(decideSide(900, 800, 200, 150, free, 24, ['right'])).toEqual({ side: 'right', at: 1 });
  });
  it('places the box there, a vertical one as it lies on the page', () => {
    expect(dockPlace({ side: 'right', at: 0.5 }, free, 200, 150)).toEqual({ x: 610, y: 275 });
    expect(dockPlace({ side: 'left', at: 1, vertical: true }, free, 300, 60)).toEqual({ x: 10, y: 350 });
  });
  it('is stored and read back', () => {
    for (const text of ['side:right:0.400', 'side:top:0.000', 'side:bottom:1.000']) expect(formatDockSetting(parseDockSetting(text))).toBe(text);
    for (const text of ['side:top:0.250', 'side:left:0.500:v']) expect(formatPlace(parsePlace(text))).toBe(text);
    expect(parsePlace('side:right:0.5')).toBeNull();   // the legend does not take the right side
  });
});

describe('a stretched view with no room on its edge', () => {
  const free = { x1: 10, y1: 10, x2: 800, y2: 600 };
  const bar = { id: 'menubar', fixed: { x: 10, y: 10, w: 430, h: 31 } };
  const top = { id: 'playback', dock: { edge: 'top' }, w: 790, h: 34, minW: 200, minH: 34, shrink: true };
  it('lies beside the menu bar while there is room', () => {
    expect(resolveDocks([bar, top], free, 10).get('playback')).toEqual({ x: 450, y: 10, w: 350, h: 34, overlap: false });
  });
  it('goes below it, shortened between what is there', () => {
    const beside = { id: 'info', dock: { side: 'top', at: 0 }, w: 340, h: 260, minW: 220, minH: 120, shrink: false };
    expect(resolveDocks([bar, beside, top], free, 10).get('playback')).toEqual({ x: 10, y: 51, w: 430, h: 34, overlap: false });
  });
});
