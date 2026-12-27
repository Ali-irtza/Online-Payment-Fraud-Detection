export const TYPES = ['CASH_IN', 'CASH_OUT', 'DEBIT', 'PAYMENT', 'TRANSFER'];
export const MAX_ROWS = 5000;
export const MAX_BYTES = 1000000;

export function validate(type, amount) {
  if (!TYPES.includes(type)) throw new Error('Use CASH_IN, CASH_OUT, DEBIT, PAYMENT or TRANSFER.');
  if (typeof amount !== 'number' && typeof amount !== 'string') throw new Error('Amount must be a number.');
  if (typeof amount === 'string' && !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(amount.trim())) {
    throw new Error('Amount must be a finite number.');
  }
  const value = Number(amount);
  if (!Number.isFinite(value) || value < 0 || value > 100000000) throw new Error('Amount must be from 0 to 100,000,000.');
  return { type, amount: value };
}

export function predict(model, type, amount) {
  const clean = validate(type, amount);
  const features = model.types.map(t => Number(t === type));
  features.push((Math.log1p(clean.amount) - model.amount_log_mean) / model.amount_log_scale);
  let raw = model.baseline;
  for (const tree of model.trees) {
    let index = 0;
    while (!tree[index][5]) {
      const node = tree[index];
      index = features[node[1]] <= node[2] ? node[3] : node[4];
    }
    raw += tree[index][0]; // sklearn's leaf values already contain the learning rate.
  }
  const score = 1 / (1 + Math.exp(-raw));
  return { ...clean, model_score: score, review_suggested: score >= model.threshold,
    outside_training_amount_range: clean.amount < model.training_amount_range[0] || clean.amount > model.training_amount_range[1] };
}

// Small strict CSV parser: UTF-8 text, quoted fields, CRLF and LF, no silent row skipping.
export function parseCSV(text) {
  if (!text || new TextEncoder().encode(text).length > MAX_BYTES) throw new Error('Use a nonempty UTF-8 CSV of at most 1 MB.');
  text = text.replace(/^\uFEFF/, '');
  const rows = []; let row = []; let field = ''; let quoted = false; let closed = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') { quoted = false; closed = true; }
      else field += c;
    } else if (c === '"') {
      if (field || closed) throw new Error('Invalid CSV quoting.');
      quoted = true;
    } else if (c === ',' || c === '\n' || c === '\r') {
      row.push(field); field = ''; closed = false;
      if (c !== ',') {
        rows.push(row); row = [];
        if (c === '\r' && text[i + 1] === '\n') i++;
      }
    } else {
      if (closed) throw new Error('Unexpected text after a quoted CSV field.');
      field += c;
    }
  }
  if (quoted) throw new Error('Unclosed CSV quote.');
  if (field || row.length || closed) { row.push(field); rows.push(row); }
  if (rows[0]?.length !== 2 || rows[0][0] !== 'type' || rows[0][1] !== 'amount') throw new Error('CSV columns must be exactly: type,amount (in that order).');
  const data = rows.slice(1);
  if (!data.length || data.length > MAX_ROWS) throw new Error('Provide between 1 and 5,000 transactions.');
  return data.map((r, index) => {
    try {
      if (r.length !== 2) throw new Error('Exactly two fields are required.');
      return validate(r[0], r[1]);
    } catch (error) { throw new Error(`Row ${index + 2}: ${error.message}`); }
  });
}

export function resultsCSV(results) {
  // Only validated enum types, numeric values and booleans are emitted (no spreadsheet formulas).
  return 'type,amount,model_score,review_suggested,outside_training_amount_range\n' + results.map(r =>
    [r.type, r.amount, r.model_score, r.review_suggested, r.outside_training_amount_range].join(',')).join('\n') + '\n';
}
