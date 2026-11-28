// graph_cover.js — a cover over a graph while it is built and laid out: opaque (the style sheets give its background), with a picture of the graph
// as it was, so that the positions before the layout and fit are never seen.
export class GraphCover {
  constructor(container) {
    this._el = document.createElement('div');
    this._el.className = 'gv-overlay';
    this._el.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:10;opacity:0;';
    container.appendChild(this._el);
  }

  /** Covers, with a picture of the canvases in `graphEl` if there are any (null: none). */
  show(graphEl) {
    const first = graphEl?.querySelector('canvas');
    if (first && first.width > 0 && first.height > 0) {
      this._removePicture();
      const picture = document.createElement('canvas');
      picture.className = 'gv-snap';
      picture.width  = first.width;
      picture.height = first.height;
      picture.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;';
      const context = picture.getContext('2d');
      graphEl.querySelectorAll('canvas').forEach(c => { try { context.drawImage(c, 0, 0); } catch (e) { /* a canvas without a size */ } });
      this._el.appendChild(picture);
    }
    this._el.style.opacity       = '1';
    this._el.style.pointerEvents = 'all';
  }

  /** Takes the picture away and uncovers in one step: the graph underneath must be drawn. */
  hide() {
    this._removePicture();
    this._el.style.opacity       = '0';
    this._el.style.pointerEvents = 'none';
  }

  _removePicture() { this._el.querySelector('.gv-snap')?.remove(); }
}
