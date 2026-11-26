// test_timeline_room.js — the most that the timeline of the beta page can be.
import { describe, it, expect, afterEach, vi } from 'vitest';
import { timelineRoom } from '../../script/timeline_room.js';

function page(legendHeight, floating = false, profile = 'beta') {
    vi.stubGlobal('window', { innerHeight: 700 });
    vi.stubGlobal('document', {
        documentElement: { dataset: { profile } },
        getElementById: id => id === 'menu-row' ? { getBoundingClientRect: () => ({ bottom: 41 }) }
            : { offsetHeight: legendHeight, classList: { contains: () => floating } },
    });
}
afterEach(() => vi.unstubAllGlobals());

describe('the room for the timeline', () => {
    it('ends under the legend in its own place', () => { page(180); expect(timelineRoom()).toBe(700 - 41 - 190 - 20); });
    it('ends under the menu bar with the legend closed or floating', () => {
        page(0);
        expect(timelineRoom()).toBe(639);
        page(180, true);
        expect(timelineRoom()).toBe(639);
    });
    it('is not limited on the other pages', () => { page(180, false, ''); expect(timelineRoom()).toBe(Infinity); });
});
