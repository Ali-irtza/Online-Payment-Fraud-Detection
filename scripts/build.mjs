import { mkdir, copyFile, rm } from 'node:fs/promises';
await rm('dist', { recursive: true, force: true });
await mkdir('dist');
for (const file of ['index.html', 'style.css', 'app.mjs', 'model.mjs', 'model.json']) {
  await copyFile(`web/${file}`, `dist/${file}`);
}
await copyFile('artifacts/metrics.json', 'dist/metrics.json');
await copyFile('data/example_transactions.csv', 'dist/example_transactions.csv');
console.log('Built static browser demo in dist/. No server or API credentials needed.');
