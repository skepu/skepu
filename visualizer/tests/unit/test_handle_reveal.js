// test_handle_reveal.js — a handle shows while the pointer is within reach of it.
import { describe, it, expect } from 'vitest';
import { isNear } from '../../script/handle_reveal.js';

describe('isNear', () => {
    const rect = { left: 100, right: 160, top: 200, bottom: 220 };
    it('is true inside the rectangle and within the reach of it', () => {
        expect(isNear(130, 210, rect, 40)).toBe(true);
        expect(isNear(61, 161, rect, 40)).toBe(true);
        expect(isNear(200, 260, rect, 40)).toBe(true);
    });
    it('is false beyond the reach', () => {
        expect(isNear(59, 210, rect, 40)).toBe(false);
        expect(isNear(130, 261, rect, 40)).toBe(false);
    });
});
