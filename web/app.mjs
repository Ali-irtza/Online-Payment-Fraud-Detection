import { predict, parseCSV, resultsCSV, MAX_BYTES } from './model.mjs';
const $ = id => document.getElementById(id);
const number = value => value.toLocaleString('en-US');
let model; let downloadURL;
function set(id, text) { $(id).textContent = text; }

function renderMetrics(meta) {
  const m = meta.test;
  set('precision', `${(m.precision * 100).toFixed(1)}%`);
  set('recall', `${(m.recall * 100).toFixed(1)}%`);
  set('f1', m.f1.toFixed(3)); set('ap', m.average_precision.toFixed(3));
  set('threshold', meta.threshold.toFixed(6));
  set('evaluation-note', `${number(m.rows)} held-out transactions · ${number(m.fraud_rows)} fraud cases. The model missed ${((1 - m.recall) * 100).toFixed(1)}% of fraud. Predicting every transaction as normal would already score ${(meta.test_all_normal_baseline.accuracy * 100).toFixed(2)}% accuracy, with zero fraud caught.`);
  const [[tn, fp], [fn, tp]] = m.confusion_matrix;
  for (const [id, value] of Object.entries({ tn, fp, fn, tp })) set(id, number(value));
  for (const [name, part] of Object.entries(meta.partitions)) {
    const row = document.createElement('tr');
    for (const text of [name, `${part.step_min}–${part.step_max}`, number(part.rows), number(part.fraud_rows)]) {
      const cell = document.createElement('td'); cell.textContent = text; row.append(cell);
    }
    $('partition-rows').append(row);
  }
  $('pr-line').setAttribute('points', [...meta.test_precision_recall_curve].sort((a, b) => a.recall - b.recall)
    .map(p => `${45 + p.recall * 450},${200 - p.precision * 180}`).join(' '));
  $('pr-point').setAttribute('cx', 45 + m.recall * 450);
  $('pr-point').setAttribute('cy', 200 - m.precision * 180);
}

async function initialize() {
  try {
    const responses = await Promise.all([fetch('model.json'), fetch('metrics.json')]);
    if (responses.some(r => !r.ok)) throw new Error('Could not load model files.');
    const [loaded, meta] = await Promise.all(responses.map(r => r.json()));
    if (loaded.format !== 'paysim-hgb-numeric-v1' || loaded.source_artifact_sha256 !== meta.artifact_sha256 || loaded.threshold !== meta.threshold) throw new Error('Model and evaluation artifacts do not match.');
    model = loaded; renderMetrics(meta);
    for (const id of ['check', 'csv-file', 'example-normal', 'example-review']) $(id).disabled = false;
    set('load-status', '● Model ready · local inference');
  } catch (error) { set('load-status', `Model unavailable: ${error.message}`); $('load-status').classList.add('error'); }
}

$('transaction-form').addEventListener('submit', event => {
  event.preventDefault();
  try {
    if (!model) throw new Error('The model is still loading.');
    const result = predict(model, $('type').value, $('amount').value);
    set('decision', result.review_suggested ? 'Review suggested' : 'Below the review threshold');
    set('decision-note', result.review_suggested ? 'The model would prioritize this simulated transaction for review. This does not prove fraud.' : 'This simulated transaction is below the fixed threshold. This does not mean it is safe.');
    set('score', result.model_score.toFixed(6));
    document.querySelector('.output').classList.toggle('review', result.review_suggested);
    $('range-warning').hidden = !result.outside_training_amount_range;
  } catch (error) { set('decision', 'Check your inputs'); set('decision-note', error.message); set('score', '—'); }
});
for (const [id, type, amount] of [['example-normal', 'PAYMENT', 250], ['example-review', 'CASH_OUT', 5000000]]) {
  $(id).addEventListener('click', () => { $('type').value = type; $('amount').value = amount; $('transaction-form').requestSubmit(); });
}

$('csv-file').addEventListener('change', async event => {
  $('batch-result').hidden = true; $('csv-error').hidden = true;
  if (downloadURL) { URL.revokeObjectURL(downloadURL); downloadURL = undefined; }
  const file = event.target.files[0]; if (!file) return;
  try {
    if (file.size > MAX_BYTES) throw new Error('File exceeds the 1 MB limit.');
    const text = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer());
    const rows = parseCSV(text); const results = rows.map(row => predict(model, row.type, row.amount));
    set('batch-status', `${number(results.length)} transactions · ${number(results.filter(r => r.review_suggested).length)} review suggestions · ${number(results.filter(r => r.outside_training_amount_range).length)} outside the training amount range`);
    const body = $('batch-table').querySelector('tbody'); body.replaceChildren();
    for (const r of results.slice(0, 100)) {
      const row = document.createElement('tr');
      for (const text of [r.type, number(r.amount), r.model_score.toFixed(6), r.review_suggested ? 'Suggested' : 'Below threshold']) {
        const cell = document.createElement('td'); cell.textContent = text; row.append(cell);
      }
      body.append(row);
    }
    downloadURL = URL.createObjectURL(new Blob([resultsCSV(results)], { type: 'text/csv;charset=utf-8' }));
    $('download-results').href = downloadURL; $('batch-result').hidden = false;
  } catch (error) { set('csv-error', error.message); $('csv-error').hidden = false; }
});

initialize();
