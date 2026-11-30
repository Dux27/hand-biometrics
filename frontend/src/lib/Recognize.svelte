<script>
  import Camera from './Camera.svelte'
  import Placeholder from './Placeholder.svelte'
  import Result from './Result.svelte'
  import Workspace from './Workspace.svelte'
  import { config, getUsers, identify, verify } from './api.js'
  import { settings } from './settings.svelte.js'

  const MODES = {
    verify: { label: 'Weryfikacja', hint: 'Wybierz osobę, za którą się podajesz.' },
    identify: { label: 'Identyfikacja', hint: 'Program porówna Twoją dłoń ze wszystkimi zapisanymi osobami.' },
  }

  let mode = $state('verify')
  let users = $state(null)
  let name = $state('')
  let phase = $state('form')
  let result = $state(null)

  getUsers()
    .then((list) => {
      users = list
      name = list[0]?.name ?? ''
    })
    .catch((error) => showError(error.message))

  async function scanned(samples) {
    try {
      result = mode === 'verify' ? verifyResult(await verify(name, samples)) : identifyResult(await identify(samples))
      phase = 'done'
    } catch (error) {
      showError(error.message)
    }
  }

  function verifyResult({ name, score, threshold, matched }) {
    return {
      tone: matched ? 'success' : 'error',
      title: matched ? 'DOPASOWANO' : 'BRAK ZGODNOŚCI',
      details: `Weryfikacja: ${name}\nWynik: ${score.toFixed(2)} (próg ${threshold})`,
    }
  }

  function identifyResult({ status, name, ranking }) {
    const outcomes = {
      match: { tone: 'success', title: 'DOPASOWANO', details: `Najbliższa osoba: ${name}` },
      ambiguous: { tone: 'warning', title: 'NIEJEDNOZNACZNY WYNIK', details: 'Zeskanuj ponownie.' },
      no_match: { tone: 'error', title: 'BRAK ZGODNOŚCI', details: '' },
    }
    return { ...outcomes[status], ranking }
  }

  function showError(message) {
    result = { tone: 'error', title: 'Błąd', details: message }
    phase = 'done'
  }
</script>

<Workspace>
  {#snippet side()}
    <h2>Rozpoznawanie</h2>
    <div class="stack">
      <div class="modes">
        {#each Object.entries(MODES) as [key, { label }]}
          <button class:active={mode === key} disabled={phase === 'scanning'} onclick={() => (mode = key)}>
            {label}
          </button>
        {/each}
      </div>
      <p class="muted">{MODES[mode].hint}</p>

      {#if users === null}
        <p class="muted">Ładowanie…</p>
      {:else if users.length === 0}
        <p>Brak użytkowników. Najpierw wykonaj rejestrację.</p>
      {:else}
        {#if mode === 'verify'}
          <label for="user">Użytkownik</label>
          <select id="user" bind:value={name} disabled={phase === 'scanning'}>
            {#each users as user}
              <option value={user.name}>{user.name}{user.current ? '' : ' (stary wzorzec)'}</option>
            {/each}
          </select>
        {/if}

        <label class="checkbox"><input type="checkbox" bind:checked={settings.preview} /> Pokaż podgląd kamery</label>

        {#if phase === 'scanning'}
          <button onclick={() => (phase = 'form')}>Anuluj</button>
        {:else}
          <button class="primary" onclick={() => (phase = 'scanning')}>Rozpocznij skanowanie</button>
        {/if}
      {/if}
    </div>
  {/snippet}

  {#snippet stage()}
    {#if phase === 'scanning'}
      <Camera count={config.scanSamples} ondone={scanned} onerror={showError} preview={settings.preview} />
    {:else if phase === 'done'}
      <Result {...result} />
    {:else}
      <Placeholder />
    {/if}
  {/snippet}
</Workspace>

<style>
  .modes {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.5rem;
  }
</style>
