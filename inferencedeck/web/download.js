// Download a GGUF from Hugging Face; the finished model appears under Profiles.
// Uses $, api, toast and loadDetails from app.js.
(() => {
  let repo = '';

  function row(variant) {
    const div = document.createElement('div');
    div.className = 'row';
    const info = document.createElement('div');
    const name = document.createElement('strong');
    name.textContent = variant.name;
    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = `${(variant.size_bytes / 1024 ** 3).toFixed(1)} GB${variant.split_total ? ` · ${variant.file_count} files` : ''}`;
    info.append(name, meta);
    const button = document.createElement('button');
    button.textContent = 'Download';
    button.addEventListener('click', () => download(variant, button));
    div.append(info, button);
    return div;
  }

  async function download(variant, button) {
    // One quant can hold several files, so name the exact one.
    const pattern = variant.files[0];
    button.disabled = true;
    button.textContent = 'Downloading…';
    try {
      const r = await api('/api/hf/download', {repo_id: repo, pattern});
      toast(r.message || 'Downloaded');
      button.textContent = 'Downloaded';
      await loadDetails();
    } catch (e) {
      // Without an answer from the API the browser gave up waiting, not the download.
      const failed = e.payload;
      toast(failed ? e.message : 'Still downloading on the InferenceDeck machine; the model appears under Profiles when done.');
      button.textContent = failed ? 'Retry' : 'Downloading…';
      button.disabled = !failed;
    }
  }

  $('download-form').addEventListener('submit', async ev => {
    ev.preventDefault();
    const list = $('download-files');
    repo = $('download-repo').value.trim();
    list.textContent = 'Loading…';
    try {
      const r = await api(`/api/hf/files?repo_id=${encodeURIComponent(repo)}`);
      if (r.success === false) throw new Error(r.error);
      list.replaceChildren(...(r.variants || []).map(row));
      if (!r.variants?.length) list.textContent = 'No GGUF files in this repo.';
    } catch (e) {
      list.textContent = e.message;
    }
  });
})();
