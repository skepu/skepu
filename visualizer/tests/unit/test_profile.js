// test_profile.js — a page with data-profile="beta" (index-beta.html) keeps its settings and tour state apart from the page's.
import { describe, it, expect, beforeEach, vi } from 'vitest';

const load = async dataset => {
    vi.resetModules();
    globalThis.document = { documentElement: { dataset, classList: { toggle() {}, contains: () => false } } };
    return import('../../script/appearance.js');
};

beforeEach(() => { delete globalThis.document; });

describe('the stored settings of a page', () => {
    it('have the key of the viewer, and one of their own with a profile', async () => {
        expect((await load({})).SETTINGS_KEY).toBe('skepu-visualizer-settings-v1');
        const beta = await load({ profile: 'beta' });
        expect([beta.SETTINGS_KEY, beta.PROFILE_SUFFIX]).toEqual(['skepu-visualizer-settings-v1-beta', '-beta']);
    });
});
