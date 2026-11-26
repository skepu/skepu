// timeline/style.js — sizes and colours. Pure.
'use strict';

/** Sizes in px. The label column is sticky; the end padding follows the end of the trace. */
export const METRICS = {
    labelW:     72,
    endPad:     16,
    rowH:       22,   // least height; rows stretch with the pane, the more the more they have to show (model.js, growth)
    stripH:     7,    // a row of the threads group (the thread or the CPU, thin: there are many)
    laneH:      9,    // a row of the coherency group (a container in one memory)
    maxRowH:    120,   // of a row, or what its lanes need if that is more
    maxSubRowH: 80,
    maxRegionSubRowH: 24,
    maxRegionsH: 80,
    maxRegionsWeight: 6,   // the row of the regions grows no faster than this many rows of one lane
    maxEventsH: 60,
    memoryWeight: 3,   // how fast the memory plot grows, in rows of calls without overlap
    memoryH:    80,    // least height of the memory plot alone; it fills the pane up to maxMemoryH
    memorySquishH: 56, // its height below the Gantt chart
    memorySharedH: 80, // that of a plot with devices below the chart
    memoryShortH: 70,  // a plot shorter than this has fewer steps and a short name
    memoryLabelGap: 12, // least distance between two labels of its axis
    maxMemoryH: 1200,
    headerH:    14,   
    axisH:      18,   // ticks and cursor times
    barPad:     2,    
    barRadius:  2,
    subRowH:    13,   // least height of a sub-row: a row has as many as fit, and as it has bars at one time
    subRowGap:  1,
    minBarW:    2,    
    minLabelW:  24,   // no label on thinner bars
    labelPadX:  4,
    textDy:     4,    
    tickPx:     90,   
    tickLen:    3,
    tickTextY:  13,   
    markerR:    7,    
    chipH:      14,   
    chipY:      2,
    chipPadX:   4,
    deltaY:     9,    
    arrowHead:  5,
    lockHitPx:  4,    // click distance that counts as on the locked line
};

/** The colours of the runs of the threads: the kind of core that it ran on (a hybrid CPU: P, E; else other), and the main thread by core (it is the one that is looked for). */
export const CORE_COLORS = { P: '#4c8bd9', E: '#e8963a', other: '#5aa58a', main: '#4b4a63' };

/** The colours of the states of a container in the coherency rows: of the host, then of a device. */
export const COHERENCY_COLORS = { valid: '#4f9d69', modified: '#e8963a', invalid: '#b9b6c6' };

/** Opacity of the light part of a bar (waiting, communication). */
export const LIGHT_OPACITY = 0.38;

/** Colours of the chart that are not those of the data. `dark`: the palette of the dark mode. */
export function palette(dark) {
    const p = dark ? {
        rowA: '#1e1c2e', rowEven: '#1a1824', rowOdd: '#201e2c', rowRank: '#26233a', rowTransfer: '#221e2e', rowSnapshot: '#2a2820', rowBuild: '#2e2a1e',
        rowComm: '#182529', rowEvent: '#1e1c28', forwardFill: '#8a63c4', beyond: 'rgba(0,0,0,0.28)',
        label: '#a09ab8', tickText: '#706880', grid: '#2a2838', separator: '#3a3848', axis: '#3a3848', tickMark: '#504860', end: '#504860',
        barText: 'rgba(255,255,255,0.9)', barTextDark: 'rgba(0,0,0,0.8)', lightBarText: 'rgba(255,255,255,0.9)', regionText: 'rgba(240,200,130,0.90)', buildText: 'rgba(0,0,0,0.8)',
        regionStroke: 'rgba(200,160,80,0.45)', buildFill: '#f0b44c', buildFailed: '#d9534f', comm: '#17a2b8',
        memoryLine: '#7aa2f7', memoryFill: 'rgba(122,162,247,0.28)', memoryHigh: '#ff4d4d', memoryMark: '#ffb454', memoryMarkFill: 'rgba(255,180,84,0.55)', memoryAlloc: '#ffffff', memoryFree: '#000000',
        memorySeries: ['#7aa2f7', '#51cf66', '#c792ea', '#f783ac', '#4dd4d4'],
        hoverStroke: '#504860', hoverChip: '#2a2838', hoverText: '#888090',
        lockStroke: '#8878a8', lockChip: '#22202a', lockChipStroke: '#604878', lockText: '#c0b8d8',
        delta: '#8878a8', deltaChip: '#22202a', deltaChipStroke: '#3a3848', deltaText: '#c0b8d8',
        tick: '#f4f4f8',
    } : {
        rowA: '#f0f7ff', rowEven: '#fff', rowOdd: '#f8f8f8', rowRank: '#e4eefb', rowTransfer: '#f8f4ff', rowSnapshot: '#fffbe6', rowBuild: '#fff9ef',
        rowComm: '#f0fafb', rowEvent: '#fff8f5', forwardFill: '#a77bd6', beyond: 'rgba(0,0,0,0.05)',
        label: '#555', tickText: '#777', grid: '#efefef', separator: '#ccc', axis: '#bbb', tickMark: '#aaa', end: '#bbb',
        barText: 'rgba(255,255,255,0.9)', barTextDark: 'rgba(0,0,0,0.8)', lightBarText: 'rgba(0,0,0,0.75)', regionText: 'rgba(0,70,160,0.80)', buildText: 'rgba(0,0,0,0.8)',
        regionStroke: 'rgba(70,155,220,0.5)', buildFill: '#f0b44c', buildFailed: '#d9534f', comm: '#17a2b8',
        memoryLine: '#2b6cb0', memoryFill: 'rgba(43,108,176,0.22)', memoryHigh: '#8f0000', memoryMark: '#ff8c1a', memoryMarkFill: 'rgba(255,140,26,0.5)', memoryAlloc: '#ffffff', memoryFree: '#000000',
        memorySeries: ['#2b6cb0', '#2f855a', '#8b3fb0', '#c0267d', '#0f8b8d'],
        hoverStroke: '#ccc', hoverChip: 'white', hoverText: '#aaa',
        lockStroke: '#888', lockChip: 'white', lockChipStroke: '#999', lockText: '#555',
        delta: '#888', deltaChip: 'white', deltaChipStroke: '#bbb', deltaText: '#555',
        tick: '#1d1d2a',
    };
    p.regionFill = depth => dark
        ? `rgba(${Math.min(185, 80 + depth * 25)},${Math.min(140, 60 + depth * 18)},${Math.min(70, 28 + depth * 10)},0.60)`
        : `rgba(${Math.max(20, 225 - depth * 34)},${Math.max(185, 240 - depth * 9)},255,0.55)`;
    return p;
}

/** Fill and stroke of the markers of the event row (allocation, deallocation, snapshot, other). */
export const MARKERS = {
    allocation:   { shape: 'star',    fill: 'white',   stroke: '#333',              strokeW: 1 },
    deallocation: { shape: 'star',    fill: 'black',   stroke: '#ddd',              strokeW: 1 },
    sync:         { shape: 'star',    fill: '#8c8c94', stroke: '#55555c',           strokeW: 1 },
    snapshot:     { shape: 'star',    fill: '#ffd43b', stroke: '#a67c00',           strokeW: 1 },
    other:        { shape: 'diamond', fill: 'purple',  stroke: 'rgba(0,0,0,0.25)',  strokeW: 0.5 },
};
