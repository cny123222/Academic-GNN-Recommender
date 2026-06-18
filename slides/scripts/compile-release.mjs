import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const slidesDir = dirname(dirname(fileURLToPath(import.meta.url)))
const packageJsonPath = join(slidesDir, 'package.json')
const packageJson = JSON.parse(readFileSync(packageJsonPath, 'utf8'))

const version = packageJson.version
const major = version.split('.')[0]
const releaseDir = join(slidesDir, 'releases', `v${major}`)
const outputBase = join(releaseDir, `academic-gnn-v${version}`)

function run(command, args) {
  console.log(`\n$ ${[command, ...args].join(' ')}`)
  execFileSync(command, args, {
    cwd: slidesDir,
    stdio: 'inherit',
  })
}

mkdirSync(releaseDir, { recursive: true })

run('pnpm', ['exec', 'slidev', 'build'])
run('pnpm', ['exec', 'slidev', 'export', '--format', 'pptx', '--output', outputBase, '--timeout', '180000'])
run('pnpm', ['exec', 'slidev', 'export', '--format', 'pdf', '--output', outputBase, '--timeout', '180000'])

writeFileSync(
  join(releaseDir, 'README.md'),
  `# Release v${version}

Slides aligned with \`FINAL_SUMMARY.md\` and submission **v51_gbdt_bw50** (Public LB 0.96452).

\`\`\`bash
pnpm run compile
\`\`\`

Generated files:

- \`academic-gnn-v${version}.pptx\`
- \`academic-gnn-v${version}.pdf\`
`,
)

console.log(`\nDone. Generated:`)
console.log(`- ${outputBase}.pptx`)
console.log(`- ${outputBase}.pdf`)
