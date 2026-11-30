<script>
  import Camera from './Camera.svelte'
  import Placeholder from './Placeholder.svelte'
  import Result from './Result.svelte'
  import Workspace from './Workspace.svelte'
  import { getUsers, register, REGISTRATION_SAMPLES } from './api.js'
  import { settings } from './settings.svelte.js'

  let name = $state('')
  let phase = $state('form')
  let result = $state(null)

  async function start() {
    const login = name.trim()
    if (!login) return showError('Login nie może być pusty.')
    try {
      if ((await getUsers()).some((user) => user.name === login)) return showError('Taki login już istnieje w bazie.')
    } catch (error) {
      return showError(error.message)
    }
    phase = 'scanning'
  }

  async function scanned(samples) {
    try {
      const { message } = await register(name.trim(), samples)
      result = { tone: 'success', title: 'ZAREJESTROWANO', details: message }
      phase = 'done'
    } catch (error) {
      showError(error.message)
    }
  }

  function showError(message) {
    result = { tone: 'error', title: 'Błąd rejestracji', details: message }
    phase = 'done'
  }
</script>

<Workspace>
  {#snippet side()}
    <h2>Rejestracja</h2>
    <ul class="muted">
      <li>Pokaż całą dłoń od strony wewnętrznej.</li>
      <li>Rozsuń lekko palce i utrzymuj podobną pozycję.</li>
      <li>Kamera pobierze {REGISTRATION_SAMPLES} ujęć.</li>
    </ul>
    <div class="stack">
      <label for="login">Login / ID</label>
      <input id="login" bind:value={name} disabled={phase === 'scanning'} />
      <label class="checkbox"><input type="checkbox" bind:checked={settings.preview} /> Pokaż podgląd kamery</label>
      {#if phase === 'scanning'}
        <button onclick={() => (phase = 'form')}>Anuluj</button>
      {:else}
        <button class="primary" onclick={start}>Rozpocznij rejestrację</button>
      {/if}
    </div>
  {/snippet}

  {#snippet stage()}
    {#if phase === 'scanning'}
      <Camera count={REGISTRATION_SAMPLES} ondone={scanned} onerror={showError} preview={settings.preview} />
    {:else if phase === 'done'}
      <Result {...result} />
    {:else}
      <Placeholder />
    {/if}
  {/snippet}
</Workspace>
