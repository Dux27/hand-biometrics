# Biometric Hand Recognition

Identifies people by the shape of their hand. Two MediaPipe models do the work:
the hand landmarker finds 21 points on the hand and the interactive segmenter
cuts out its outline. From these the program measures finger lengths and widths,
palm width and the largest circle that fits in the palm, and compares them with
saved templates. Only these measurements are stored (in `hands.db`), no photos.

## Run

Needs [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org/).

```
cd frontend && npm install && npm run build && cd ..
uv run hand_web
```

Then open http://127.0.0.1:5000.

For frontend work run `npm run dev` in `frontend/` next to `uv run hand_web`.

There is also a terminal version: `uv run hand_biometric`.

`uv run geometry_preview [photos...]` draws what the models found into
`results/geometry_preview/` (photos in `img/` by default).
