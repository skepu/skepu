// timeline/lanes.js — sub-rows for the bars of a row that overlap in time. Pure.
'use strict';

/** The most of `bars`, sorted by t0, that are under way at one time; at least 1. Bars that only touch do not overlap. */
export function overlapDepth(bars) {
    const ends = bars.map(b => b.t1).sort((a, b) => a - b);
    let ended = 0, depth = 1;
    bars.forEach((bar, i) => {
        while (ended < i && ends[ended] <= bar.t0) ended++;
        depth = Math.max(depth, i + 1 - ended);
    });
    return depth;
}

/**
 * A lane (0 to count - 1) for each of `bars`, sorted by t0. No two bars overlap in a lane if `count` is at least overlapDepth(bars). The bars of a
 * group (`keyOf(bar)`) keep to the lane of its first bar where that is free; else a bar takes the free lane that the fewest groups started in,
 * and with none free the lane that is free first.
 */
export function assignLanes(bars, count, keyOf) {
    const end = new Array(count).fill(-Infinity), groups = new Array(count).fill(0), home = new Map();
    return bars.map(bar => {
        const key = keyOf(bar), own = home.get(key);
        let lane = own !== undefined && end[own] <= bar.t0 ? own : -1;
        if (lane < 0)
            for (let l = 0; l < count; l++)
                if (end[l] <= bar.t0 && (lane < 0 || groups[l] < groups[lane])) lane = l;
        if (lane < 0) lane = end.indexOf(Math.min(...end));
        if (own === undefined) { home.set(key, lane); groups[lane]++; }
        end[lane] = Math.max(end[lane], bar.t1);
        return lane;
    });
}
