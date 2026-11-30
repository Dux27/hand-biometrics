# Biometric Hand Recognition

Identifies people by the shape of their hand. MediaPipe finds 21 points on the
hand and the program compares finger and palm proportions against saved
templates. Only the proportions are stored (in `hands.db`), no photos.

## Run

Needs [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org/).

```
cd frontend && npm install && npm run build && cd ..
uv run hand_web
```

Then open http://127.0.0.1:5000.

For frontend work run `npm run dev` in `frontend/` next to `uv run hand_web`.

There is also a terminal version: `uv run hand_biometric`.
