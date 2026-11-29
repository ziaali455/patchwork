import ReactMarkdown from 'react-markdown'
import rehypeKatex from 'rehype-katex'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import 'katex/dist/katex.min.css'

// Models write math as $$…$$, \[…\], \(…\) or $…$. Word problems are also full of amounts
// like "$5 and $10", so a single-dollar span only counts as math when it contains LaTeX syntax.
// Everything is rewritten to $$ delimiters, and remark-math runs with single-dollar math off.
export function normalizeMath(text: string) {
  return text.split(/(```[\s\S]*?(?:```|$)|`[^`\n]*`)/g).map((part, index) => index % 2 ? part : part
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, math: string) => `\n$$\n${math.trim()}\n$$\n`)
    .replace(/\\\(([\s\S]+?)\\\)/g, (_, math: string) => `$$${math.trim()}$$`)
    .replace(/(?<![\\$])\$(?![\s$])([^$\n]*?[\\^_{}][^$\n]*?)(?<!\s)\$(?![$\d])/g, (_, math: string) => `$$${math}$$`)
    // remark-math only treats $$ as display math when the delimiters sit on their own lines.
    .replace(/^([ \t]*)\$\$([^\n$]*?\S[^\n$]*?)\$\$[ \t]*$/gm, (_, indent: string, math: string) => `${indent}$$\n${indent}${math.trim()}\n${indent}$$`),
  ).join('')
}

export function Markdown({ text }: { text: string }) {
  return <div className="markdown">
    <ReactMarkdown remarkPlugins={[remarkGfm, [remarkMath, { singleDollarTextMath: false }]]}
      rehypePlugins={[[rehypeKatex, { throwOnError: false, strict: 'ignore' }]]}>
      {normalizeMath(text)}
    </ReactMarkdown>
  </div>
}
