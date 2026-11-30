<script>
  let { tone, title, details = '', ranking = [] } = $props()
</script>

<div class="result {tone}">
  <h3>{title}</h3>
  {#if details}
    <p>{details}</p>
  {/if}
  {#if ranking.length}
    <table>
      <tbody>
        {#each ranking as candidate, index}
          <tr class:best={index === 0}>
            <td>{index + 1}.</td>
            <td>{candidate.name}</td>
            <td>{candidate.score.toFixed(2)}</td>
          </tr>
        {/each}
      </tbody>
    </table>
  {/if}
</div>

<style>
  .result {
    min-width: 320px;
    padding: 1.5rem;
    border: 1px solid color-mix(in srgb, var(--tone) 45%, transparent);
    border-radius: 8px;
    background: color-mix(in srgb, var(--tone) 8%, var(--surface));
  }

  .success { --tone: var(--success); }
  .error { --tone: var(--danger); }
  .warning { --tone: var(--accent); }

  h3 {
    margin: 0 0 0.5rem;
    color: var(--tone);
    font-size: 1.25rem;
  }

  p {
    margin: 0;
    white-space: pre-line;
  }

  table {
    width: 100%;
    margin-top: 1.25rem;
    border-collapse: collapse;
    text-align: left;
  }

  td {
    padding: 0.4rem 0.5rem;
    border-top: 1px solid color-mix(in srgb, var(--tone) 25%, transparent);
  }

  td:last-child {
    text-align: right;
    font-variant-numeric: tabular-nums;
  }

  tr.best {
    font-weight: 600;
  }
</style>
