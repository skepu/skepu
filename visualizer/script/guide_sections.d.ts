export const SKELETONS: string[];
export function guidePage(page: string, anchor: string): string;
export function skeletonConcept(name: string): string;
export function skeletonReference(name: string, dims?: number | null): { page: string; title: string } | null;
