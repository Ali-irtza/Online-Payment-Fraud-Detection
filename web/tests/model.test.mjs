import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { predict, parseCSV, validate, resultsCSV } from '../model.mjs';
const model = JSON.parse(fs.readFileSync(new URL('../model.json', import.meta.url)));

test('known normal and review examples, inclusive threshold', () => {
  const result = predict(model, 'CASH_OUT', 5000000);
  assert.ok(Math.abs(result.model_score - 0.8459555783600058) < 0.001);
  assert.equal(result.review_suggested, true);
  assert.equal(predict(model, 'PAYMENT', 250).review_suggested, false);
  assert.equal(predict({ ...model, threshold: result.model_score }, 'CASH_OUT', 5000000).review_suggested, true);
  assert.equal(predict(model, 'TRANSFER', 100000000).outside_training_amount_range, true);
});
test('invalid model inputs are rejected', () => {
  for (const amount of [true, null, NaN, Infinity, -1, 100000001, '', '0x10', '=FORMULA()', 'no']) assert.throws(() => validate('TRANSFER', amount));
  assert.throws(() => validate('<script>', 10));
});
test('CSV supports BOM, quoted fields, CRLF, and a final newline', () => {
  const rows = parseCSV('\uFEFFtype,amount\r\n"PAYMENT","250"\r\nCASH_OUT,5e6\r\n');
  assert.deepEqual(rows, [{ type: 'PAYMENT', amount: 250 }, { type: 'CASH_OUT', amount: 5000000 }]);
});
test('CSV rejects wrong schema, extra fields, malformed quotes and empty rows', () => {
  for (const text of ['', 'type,amount\n', 'type,amount,name\nPAYMENT,1,A', 'type,amount\nPAYMENT,', 'type,amount\nPAYMENT,1,x', 'type,amount\n"PAYMENT,1', 'type,amount\n"PAYMENT"oops,1', 'type,amount\nPAYMENT,1\n\n', 'type,amount\n=FORMULA(),1']) assert.throws(() => parseCSV(text));
});
test('CSV enforces size and row bounds', () => {
  assert.throws(() => parseCSV('x'.repeat(1000001)));
  assert.throws(() => parseCSV('type,amount\n' + 'PAYMENT,1\n'.repeat(5001)));
  assert.equal(parseCSV('type,amount\n' + 'PAYMENT,1\n'.repeat(5000)).length, 5000);
});
test('CSV output preserves row count, fixed schema, scores and decisions', () => {
  const rows = parseCSV(fs.readFileSync(new URL('../../data/example_transactions.csv', import.meta.url), 'utf8'));
  const results = rows.map(r => predict(model, r.type, r.amount));
  const output = resultsCSV(results);
  assert.equal(output.trim().split('\n').length, rows.length + 1);
  assert.match(output, /CASH_OUT,5000000,.*true,false/);
});
