// guide_sections.js — where the user guide has the skeletons, for the viewer (guide_links.js) and the VS Code extension (src/guideLinks.ts). It imports
// nothing: the package of the extension has it by name (.vscodeignore).
'use strict';

/** The skeletons that the guide has sections for, as it names them. */
export const SKELETONS = ['Map', 'Reduce', 'MapReduce', 'Scan', 'MapOverlap', 'MapPairs', 'MapPairsReduce', 'MapPool'];

/** A section of the guide, from the guide's root. */
export const guidePage = (page, anchor) => `src/${page}.html#${anchor}`;

/** The section that explains a skeleton. */
export const skeletonConcept = name => guidePage('architecture', 'sec-' + name.toLowerCase());

/** The dimensions that have an API reference of their own. MapPool has no general one. */
const BY_DIMS = { MapOverlap: [1, 2, 3, 4], MapPool: [1, 2, 3, 4] };

/** The API reference of a skeleton, of `dims` dimensions if that has one: { page, title }; null if there is none. */
export function skeletonReference(name, dims = null) {
  const own = BY_DIMS[name]?.includes(dims);
  if (!own && name === 'MapPool') return null;
  const anchor = `sec-${name.toLowerCase()}${own ? dims + 'd' : ''}-documentation`;
  return { page: guidePage('documentation', anchor), title: own ? `${name} ${dims}D` : name };
}
