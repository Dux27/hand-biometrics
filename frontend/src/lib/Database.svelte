<script>
  import Placeholder from './Placeholder.svelte'
  import Workspace from './Workspace.svelte'
  import { deleteUser, getUsers } from './api.js'

  let users = $state(null)
  let message = $state('')

  async function load() {
    try {
      users = await getUsers()
    } catch (error) {
      message = `Błąd: ${error.message}`
    }
  }

  async function remove(name) {
    if (!confirm(`Usunąć użytkownika ${name}?`)) return
    try {
      message = (await deleteUser(name)).message
    } catch (error) {
      message = `Błąd: ${error.message}`
    }
    await load()
  }

  load()
</script>

<Workspace>
  {#snippet side()}
    <h2>Baza danych</h2>
    <p class="muted">
      Zapisane są tylko wzorce dłoni (proporcje), bez zdjęć.
      {#if users}<br />Zarejestrowane osoby: {users.length}{/if}
    </p>
    {#if message}
      <p>{message}</p>
    {/if}
  {/snippet}

  {#snippet stage()}
    {#if users === null}
      <Placeholder text="Ładowanie…" />
    {:else if users.length === 0}
      <Placeholder text="Baza jest pusta." />
    {:else}
      <ul class="users">
        {#each users as { name, current }}
          <li>
            <span>
              {name}
              {#if !current}<small>stary wzorzec, zarejestruj ponownie</small>{/if}
            </span>
            <button onclick={() => remove(name)}>Usuń</button>
          </li>
        {/each}
      </ul>
    {/if}
  {/snippet}
</Workspace>

<style>
  .users {
    width: min(480px, 100%);
    padding: 0;
    list-style: none;
  }

  .users li {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.6rem 0.6rem 0.6rem 1rem;
    margin-bottom: 0.5rem;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--surface);
  }

  small {
    margin-left: 0.5rem;
    color: var(--muted);
  }

  .users button:hover {
    border-color: var(--danger);
    color: var(--danger);
  }
</style>
