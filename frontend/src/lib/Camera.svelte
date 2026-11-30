<script>
  import { onMount } from 'svelte'
  import { analyzeFrame, config } from './api.js'

  let { count, ondone, onerror, preview = true } = $props()

  const CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
  ]

  const CAMERA_ERRORS = {
    NotAllowedError: 'Brak dostępu do kamery. Zezwól przeglądarce na użycie kamery i spróbuj ponownie.',
    NotFoundError: 'Nie znaleziono kamery. Podłącz kamerę i spróbuj ponownie.',
    NotReadableError: 'Kamera jest używana przez inny program. Zamknij go i spróbuj ponownie.',
  }

  let video
  let overlay
  let captured = $state(0)
  let started = $state(false)
  let hints = $state(['Nie widać dłoni.'])
  let running = true

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

  onMount(() => {
    let stream

    async function run() {
      try {
        stream = await openCamera()
        if (!running) return stopCamera()
        video.srcObject = stream
        await video.play()
        ondone(await collect())
      } catch (error) {
        if (running) onerror(error.message)
      } finally {
        stopCamera()
      }
    }

    function stopCamera() {
      stream?.getTracks().forEach((track) => track.stop())
    }

    run()
    return () => {
      running = false
      stopCamera()
    }
  })

  async function openCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Przeglądarka nie daje dostępu do kamery. Otwórz stronę przez localhost lub https.')
    }
    try {
      return await navigator.mediaDevices.getUserMedia({ video: true })
    } catch (error) {
      throw new Error(CAMERA_ERRORS[error.name] ?? `Nie można uruchomić kamery: ${error.message}`)
    }
  }

  async function collect() {
    const samples = []
    while (samples.length < count) {
      const frame = await analyzeFrame(await snapshot())
      const { landmarks, contour, palm, features } = frame
      if (!running) throw new Error('Skanowanie anulowane.')
      draw(landmarks, contour, palm)
      hints = frame.hints

      if (started && features) {
        samples.push(features)
        captured = samples.length
        if (captured < count) await sleep(config.pauseMs)
      }
    }
    return samples
  }

  function snapshot() {
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    canvas.getContext('2d').drawImage(video, 0, 0)
    return new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', config.jpegQuality))
  }

  function draw(landmarks, contour, palm) {
    overlay.width = video.videoWidth
    overlay.height = video.videoHeight
    const context = overlay.getContext('2d')
    context.clearRect(0, 0, overlay.width, overlay.height)
    if (!landmarks) return
    const toPixels = ([x, y]) => [x * overlay.width, y * overlay.height]

    if (contour) {
      context.strokeStyle = '#4ea7c9'
      context.lineWidth = 2
      context.beginPath()
      contour.map(toPixels).forEach(([x, y], index) => (index ? context.lineTo(x, y) : context.moveTo(x, y)))
      context.closePath()
      context.stroke()
    }
    if (palm) {
      context.strokeStyle = '#3cc8e6'
      context.beginPath()
      context.arc(palm.x * overlay.width, palm.y * overlay.height, palm.r * overlay.width, 0, 2 * Math.PI)
      context.stroke()
    }

    const points = landmarks.map(toPixels)
    context.strokeStyle = '#c9a74e'
    context.lineWidth = 3
    for (const [a, b] of CONNECTIONS) {
      context.beginPath()
      context.moveTo(...points[a])
      context.lineTo(...points[b])
      context.stroke()
    }
    context.fillStyle = '#7c3aed'
    for (const [x, y] of points) {
      context.beginPath()
      context.arc(x, y, 5, 0, 2 * Math.PI)
      context.fill()
    }
  }
</script>

<div class="wrapper">
  <div class="camera" class:hidden={!preview}>
    <!-- svelte-ignore a11y_media_has_caption -->
    <video bind:this={video} muted playsinline></video>
    <canvas bind:this={overlay}></canvas>
  </div>
  {#if !preview}
    <p>Podgląd wyłączony.</p>
  {/if}

  {#if started}
    <div class="progress">
      <div class="bar" style:width="{(captured / count) * 100}%"></div>
    </div>
    <p>Ujęcia: {captured}/{count}</p>
    {#if hints.length}
      <p class="hint"><span>{hints.join(' ')}</span></p>
    {/if}
  {:else}
    <p class="hint">
      Ułóż dłoń tak, żeby była cała widoczna na podglądzie, i kliknij „Zacznij”.
      <br />
      <span class:found={!hints.length}>{hints.length ? hints.join(' ') : 'Dłoń ułożona dobrze.'}</span>
    </p>
    <button class="primary" onclick={() => (started = true)}>Zacznij</button>
  {/if}
</div>

<style>
  .wrapper {
    width: 100%;
    max-width: 900px;
    text-align: center;
  }

  .camera {
    position: relative;
    transform: scaleX(-1);
  }

  /* Not display: none, so the video keeps delivering frames. */
  .hidden {
    position: absolute;
    width: 1px;
    height: 1px;
    opacity: 0;
    overflow: hidden;
  }

  video,
  canvas {
    display: block;
    width: 100%;
    max-height: calc(100vh - 220px);
    object-fit: contain;
    border-radius: 8px;
  }

  canvas {
    position: absolute;
    inset: 0;
    height: 100%;
  }

  .progress {
    height: 6px;
    margin-top: 1rem;
    border-radius: 3px;
    background: var(--border);
    overflow: hidden;
  }

  .bar {
    height: 100%;
    background: var(--accent);
    transition: width 0.3s;
  }

  p {
    color: var(--muted);
  }

  .hint {
    color: var(--text);
  }

  .hint span {
    color: var(--accent);
  }

  .hint span.found {
    color: var(--success);
  }
</style>
