import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { closeSync, openSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

process.chdir(fileURLToPath(new URL('../', import.meta.url)));
const read = path => readFileSync(path, 'utf8').replace(/\r\n/g, '\n');
const title = 'Sharp Wasserstein Bounds under Kesten-McKay Moment Constraints with Applications to Regular Graphs and Hecke Spectra';
const author = 'omoriray';
const pages = 49;
const version = '5.0.0';
const date = '2026-12-29';
const editions = ['main', 'tlms-submission'];
const diagnostics = /(?:warning|error)(?:\s*\([^)]*\))?:|(?:LaTeX|Class \S+|Package \S+) Warning|Overfull|Underfull|Missing character|undefined (?:citations?|references?)|duplicate destination|^!/im;

function inspect(dir = '') {
  for (const entry of readdirSync(dir || '.', { withFileTypes: true })) {
    const path = dir + entry.name;
    if (entry.isDirectory()) {
      if (!['.git', 'fontconfig-cache', '__pycache__', 'draft', 'audit'].includes(entry.name)) {
        inspect(path + '/');
      }
    } else if (!/^scripts\/scratch_[^/]*\.py$/.test(path) &&
               /(?:\.(?:md|tex|py|mjs|json|cff|conf)|^LICENSE|^\.gitignore)$/i.test(entry.name)) {
      const offset = readFileSync(path).findIndex(b => b === 0 || b > 127);
      assert.equal(offset, -1, 'Invalid ASCII in ' + path + ' at byte ' + offset);
    }
  }
}
inspect();
const sources = editions.map(name => readFileSync('paper/' + name + '.tex'));
assert.ok(sources[0].equals(sources[1]), 'TeX editions differ');
const raw = read('paper/main.tex');
assert.ok(raw.includes('\\frac{1}{2Y}\\int_{\\mathbb R}\\widehat F(u)e(-Zu/Y)'), 'Poisson Jacobian');
assert.doesNotMatch(raw, /verify\\?_certificates|scripts\/|\.github\/|\.mjs\b|\.py\b/i);
const main = raw.replace(/(?<!\\)%.*$/gm, '').replace(/\s+/g, ' ');
const values = regex => [...main.matchAll(regex)].map(m => m[1].trim());
assert.deepEqual(values(/\\author\s*(?:\[[^\]]*\]\s*)?\{([^}]*)\}/g), [author]);
assert.deepEqual(values(/\bpdfauthor\s*=\s*(\{[^}]*\}|[^,}]+)/g), ['{' + author + '}']);
assert.deepEqual(values(/\\newcommand\s*\{\\papertitle\}\s*\{([^}]*)\}/g), [title]);
assert.deepEqual(values(/\\title\s*(?:\[[^\]]*\]\s*)?\{([^}]*)\}/g), ['\\papertitle']);
assert.deepEqual(values(/\bpdftitle\s*=\s*\{([^}]*)\}/g), ['\\papertitle']);
assert.deepEqual(values(/\\date\s*\{([^}]*)\}/g), ['December 29, 2026 (v' + version + ')']);
assert.deepEqual(values(/\bhypertexnames\s*=\s*(\w+)/g), ['false']);
assert.match(main, /\\subsection\s*\{Methodology and AI Assistance Disclosure\}/);

const labels = values(/\\label\s*\{([^}]+)\}/g);
const bib = values(/\\bibitem\s*(?:\[[^\]]*\]\s*)?\{([^}]+)\}/g);
for (const list of [labels, bib]) assert.equal(list.length, new Set(list).size);
for (const key of values(/\\(?:eqref|ref)\*?\s*\{([^}]+)\}/g)) assert.ok(labels.includes(key), key);
const cited = values(/\\cite\s*(?:\[[^\]]*\]\s*)?\{([^}]+)\}/g).flatMap(s => s.split(/\s*,\s*/));
assert.deepEqual(new Set(cited), new Set(bib));
for (const key of ['AL', 'IK', 'C', 'Deligne', 'GJ', 'GP15', 'GP', 'GLL', 'ILS', 'JS', 'Kesten', 'LPS', 'McKay', 'MS', 'MMRS', 'Nilli', 'R1', 'R2', 'Serre', 'SHJK', 'S', 'ST', 'STcorr']) {
  assert.ok(bib.includes(key), key);
}
assert.match(main, /\\renewcommand\s*\{\\thetheorem\}\s*\{\\Alph\{theorem\}\}/);
const theorems = values(/\\begin\s*\{theorem\}(.*?)\\end\s*\{theorem\}/g);
assert.deepEqual(theorems.map(body => body.match(/\\label\s*\{([^}]+)\}/)?.[1]),
                 [...'ABCDEFG'].map(letter => 'thm:' + letter));

const zen = JSON.parse(read('.zenodo.json'));
assert.ok(zen.description.includes('v' + version + ' (' + pages + ' pages)'));
assert.deepEqual(zen.creators, [{ name: author }]);
assert.deepEqual([zen.title, zen.version, zen.publication_date, zen.license, zen.publication_type],
                 [title, version, date, 'MIT', 'preprint']);
const cff = read('CITATION.cff').split('\npreferred-citation:\n');
assert.equal(cff.length, 2);
assert.match(cff[0], /^cff-version: 1\.2\.0$/m);
for (const [index, section] of cff.entries()) {
  const fields = section.split('\n').map(line => line.trim());
  const expected = ['title: "' + title + '"', 'authors:', '- family-names: ' + author,
    'version: "' + version + '"', 'date-released: ' + date, 'license: MIT'];
  if (index === 1) expected.push('type: unpublished', 'year: 2026', 'month: 12', 'notes: "Preprint, ' + pages + ' pages"');
  else expected.push('type: software');
  const actual = fields.filter(line => /^(?:title|authors|version|date-released|license|type|year|month|notes|given-names|family-names|name):|^- /.test(line));
  assert.deepEqual(actual.sort(), expected.sort());
}
assert.ok(read('LICENSE').startsWith('MIT License\n\nCopyright (c) 2026 ' + author + '\n'));
const readme = read('README.md').split('\n');
assert.equal(readme[0], '# ' + title);
assert.ok(readme.includes('Paper 21 by ' + author + '. Preprint v' + version + ', ' + date + '. [MIT license](LICENSE).'));
assert.ok(readme.includes('Each edition has ' + pages + ' pages.'));
console.log('PASS ASCII, source sync, citations and metadata');

function run(command, args, file) {
  const fd = openSync(file, 'w');
  let result;
  try {
    result = spawnSync(command, args, { stdio: ['ignore', fd, fd], windowsHide: true });
  } finally {
    closeSync(fd);
  }
  if (result.error) throw result.error;
  const output = read(file);
  assert.equal(result.status, 0, output);
  assert.doesNotMatch(output, diagnostics);
  return output;
}
const checks = run('python', ['-I', '-S', '-W', 'error', '-B', 'scripts/verify_certificates.py'], 'paper/certificates.log');
assert.doesNotMatch(checks, /\b(?:warnings?|errors?)\b/i);
const summary = checks.match(/^PASS \d+ checks including \d+ rejected mutations$/m);
assert.ok(summary && readme.includes(summary[0]), checks);
console.log(summary[0]);
if (process.platform === 'win32') process.env.FONTCONFIG_FILE = resolve('paper/fonts.conf');
process.env.SOURCE_DATE_EPOCH = String(Date.parse(date) / 1000);
const pdfs = [];
for (const edition of editions) {
  const base = 'paper/' + edition;
  run('tectonic', ['--only-cached', '--keep-logs', base + '.tex'], base + '.build.log');
  const log = read(base + '.log');
  assert.doesNotMatch(log, diagnostics);
  assert.ok(log.includes('Output written on ' + edition + '.xdv (' + pages + ' pages,'), base);
  const pdf = readFileSync(base + '.pdf');
  assert.equal(pdf.subarray(0, 5).toString(), '%PDF-');
  assert.ok(pdf.subarray(-64).toString().trimEnd().endsWith('%%EOF'));
  pdfs.push(pdf);
  console.log('PASS ' + base + '.pdf, ' + pages + ' pages, clean Tectonic build');
}
// xdvipdfmx incorporates the job name in the trailer ID. Keep the main
// edition's ID only after comparing every other byte of the two builds.
const submission = 'paper/tlms-submission.pdf';
if (!pdfs[0].equals(pdfs[1])) {
  const trailer = /\/ID\s*\[<[0-9a-f]{32}>\s*<[0-9a-f]{32}>\]/i;
  const bodies = pdfs.map(pdf => pdf.toString('latin1').replace(trailer, ''));
  assert.ok(bodies[0] === bodies[1], 'PDFs differ beyond the trailer ID');
  writeFileSync(submission, pdfs[0]);
}
assert.ok(pdfs[0].equals(readFileSync(submission)), 'PDF editions differ');
console.log('PASS byte-identical PDF editions');
console.log('PASS all checks');
