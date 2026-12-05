// load_tiles.js — the file tiles of the Trace menu: each wraps a file input, takes a drop, and shows a check once it has files.
'use strict';

const NAME_LIMIT = 3;

function mark(tile, input) {
    const names = [...input.files].map(f => f.name);
    tile.classList.toggle('done', names.length > 0);
    const hint = tile.dataset.hint;
    tile.title = names.length ? `${names.slice(0, NAME_LIMIT).join(', ')}${names.length > NAME_LIMIT ? `, +${names.length - NAME_LIMIT}` : ''}` : hint;
}

export function initLoadTiles() {
    for (const tile of document.querySelectorAll('.load-kind')) {
        const input = tile.querySelector('input[type=file]');
        input.addEventListener('change', () => mark(tile, input));
        tile.addEventListener('dragover', e => { e.preventDefault(); tile.classList.add('wanted'); });
        tile.addEventListener('dragleave', () => tile.classList.remove('wanted'));
        tile.addEventListener('drop', e => {
            e.preventDefault();
            tile.classList.remove('wanted');
            const files = [...e.dataTransfer.files];
            if (!files.length) return;
            const data = new DataTransfer();
            for (const f of input.multiple ? files : files.slice(0, 1)) data.items.add(f);
            input.files = data.files;
            mark(tile, input);
        });
    }
}
