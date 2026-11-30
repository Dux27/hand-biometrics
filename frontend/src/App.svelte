<script>
  import Database from './lib/Database.svelte'
  import Recognize from './lib/Recognize.svelte'
  import Register from './lib/Register.svelte'
  import { loadConfig } from './lib/api.js'

  const TABS = [
    { label: 'Rejestracja', component: Register },
    { label: 'Rozpoznawanie', component: Recognize },
    { label: 'Baza danych', component: Database },
  ]

  let current = $state.raw(TABS[0]) // raw: keeps === working
</script>

<header>
  <h1>Biometria dłoni</h1>
  <nav>
    {#each TABS as tab}
      <button class:active={tab === current} onclick={() => (current = tab)}>{tab.label}</button>
    {/each}
  </nav>
</header>

{#await loadConfig()}
  <p class="status">Łączenie z serwerem…</p>
{:then}
  {#key current}
    <current.component />
  {/key}
{:catch error}
  <p class="status">Nie można połączyć się z serwerem: {error.message}</p>
{/await}

<style>
  .status {
    padding: 1.25rem;
    color: var(--muted);
  }

  header {
    display: flex;
    align-items: center;
    gap: 2rem;
    height: 64px;
    padding: 0 1.25rem;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
  }

  h1 {
    margin: 0;
    font-size: 1.2rem;
    color: var(--accent);
  }

  nav {
    display: flex;
    gap: 0.5rem;
  }
</style>
