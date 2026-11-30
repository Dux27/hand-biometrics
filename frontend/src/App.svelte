<script>
  import Database from './lib/Database.svelte'
  import Recognize from './lib/Recognize.svelte'
  import Register from './lib/Register.svelte'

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

{#key current}
  <current.component />
{/key}

<style>
  header {
    display: flex;
    align-items: center;
    gap: 2rem;
    height: 64px;
    padding: 0 1.25rem;
    border-bottom: 1px solid var(--border);
    background: linear-gradient(90deg, #1a0e2b, var(--background));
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
