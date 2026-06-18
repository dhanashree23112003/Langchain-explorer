import ReactMarkdown from "react-markdown"
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter"
import { oneLight } from "react-syntax-highlighter/dist/esm/styles/prism"

const syntaxCustomStyle = {
  background: "#F8F9FC",
  border: "1px solid #E4E7EF",
  borderRadius: "8px",
  padding: "16px",
  margin: "12px 0",
  fontSize: "13px",
  fontFamily: "'JetBrains Mono', 'Fira Code', monospace",
}

// Detect inline vs block by className — reliable across react-markdown versions
function CodeBlock({ className, children, ...props }) {
  const lang = /language-(\w+)/.exec(className || "")?.[1]

  if (!lang) {
    // Inline code — no language class means it came from `backtick` span
    return (
      <code
        style={{
          fontFamily: "'JetBrains Mono', 'Fira Code', monospace",
          fontSize: "13px",
          background: "#EEF2FF",
          color: "#4F46E5",
          padding: "2px 6px",
          borderRadius: "4px",
        }}
      >
        {children}
      </code>
    )
  }

  return (
    <SyntaxHighlighter
      language={lang}
      style={oneLight}
      customStyle={syntaxCustomStyle}
      PreTag="div"
      {...props}
    >
      {String(children).replace(/\n$/, "")}
    </SyntaxHighlighter>
  )
}

// Render <pre> as a fragment — SyntaxHighlighter already provides its own wrapper,
// and stripping <pre> prevents the <div>-inside-<p> DOM nesting warning.
function Pre({ children }) {
  return <>{children}</>
}

export default function AnswerCard({ answer }) {
  if (!answer) return null
  return (
    <div className="answer-card">
      <div className="answer-label">Answer</div>
      <div className="answer-text">
        <ReactMarkdown components={{ code: CodeBlock, pre: Pre }}>
          {answer}
        </ReactMarkdown>
      </div>
    </div>
  )
}
