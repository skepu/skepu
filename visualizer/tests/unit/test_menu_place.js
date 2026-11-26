// test_menu_place.js — menus stay inside the window.
import { describe, it, expect } from 'vitest';
import { submenuPlace, shiftInto } from '../../script/menu_place.js';

const win = { width: 1000, height: 800 };
const size = { width: 200, height: 300 };
const at = (left, right, top, leftward = false, s = size) => submenuPlace(s, { left, right, top }, leftward, win);

describe('placing a submenu', () => {
    it('is beside its title where it fits', () => expect(at(220, 400, 100)).toEqual({ left: 400, top: 100, leftward: false }));
    it('opens to the left at the right edge, and so do those under it', () => {
        expect(at(700, 900, 100)).toEqual({ left: 500, top: 100, leftward: true });
        expect(at(400, 600, 100, true).left).toBe(200);
    });
    it('opens to the right when there is no room to the left', () => expect(at(100, 300, 100, true)).toEqual({ left: 300, top: 100, leftward: false }));
    it('stays in the window when neither side has room', () => expect(at(100, 900, 100).left).toBe(796));
    it('moves up at the bottom edge, as far as needed', () => expect(at(220, 400, 700).top).toBe(496));
    it('starts at the top edge when it is as high as the window', () => expect(at(220, 400, 300, false, { width: 200, height: 792 }).top).toBe(4));
});

describe('moving a menu of the bar into the window', () => {
    it('leaves one that fits', () => expect(shiftInto({ left: 100, right: 300 }, 1000)).toBe(0));
    it('moves one back from either edge', () => {
        expect(shiftInto({ left: 900, right: 1100 }, 1000)).toBe(-104);
        expect(shiftInto({ left: -20, right: 180 }, 1000)).toBe(24);
    });
});
