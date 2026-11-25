import { readFileSync } from 'node:fs';
import { describe, it, expect } from 'vitest';

globalThis.window = globalThis;
const { VIEWS, submenuPlace, inRects } = await import('../../script/view_menu.js');

const page = readFileSync(new URL('../../index-beta.html', import.meta.url), 'utf8');
const win = { width: 1000, height: 800 };

describe('the menu of a view', () => {
  it('names elements and View menu items of the page', () => {
    for (const view of VIEWS) {
      for (const id of view.entry) expect(page).toContain(`id="${id}"`);
      for (const selector of view.within.split(', ')) expect(page).toContain(`id="${selector.slice(1)}"`);
    }
  });

  it('opens a submenu to the right where it fits', () => {
    expect(submenuPlace({ right: 600, top: 100, bottom: 300, width: 200 }, { left: 220 }, false, win)).toEqual({ left: false, up: 0 });
  });

  it('opens it to the left at the right edge, and so those under it', () => {
    expect(submenuPlace({ right: 1100, top: 100, bottom: 300, width: 200 }, { left: 700 }, false, win).left).toBe(true);
    expect(submenuPlace({ right: 600, top: 100, bottom: 300, width: 200 }, { left: 400 }, true, win).left).toBe(true);
    expect(submenuPlace({ right: 1100, top: 100, bottom: 300, width: 200 }, { left: 100 }, false, win).left).toBe(false);
  });

  it('moves it up at the bottom edge, not past the top', () => {
    expect(submenuPlace({ right: 600, top: 700, bottom: 850, width: 200 }, { left: 220 }, false, win).up).toBe(50);
    expect(submenuPlace({ right: 600, top: 20, bottom: 900, width: 200 }, { left: 220 }, false, win).up).toBe(20);
  });

  it('knows a point on a rectangle', () => {
    const rects = [{ left: 10, right: 20, top: 10, bottom: 20 }];
    expect(inRects(15, 15, rects)).toBe(true);
    expect(inRects(25, 15, rects)).toBe(false);
  });
});
