import { useState } from "react"

const EXAMPLE_QUESTIONS = [
  "Why was LCEL introduced?",
  "Where is the retry logic?",
  "How does streaming work?",
  "What does _call_with_config do?",
]

export default function SearchBar({ query, setQuery, onAsk, loading }) {
  const [focused, setFocused] = useState(false)

  const handleKey = (e) => {
    if (e.key === "Enter" && !loading && query.trim()) onAsk()
  }

  return (
    <div className="search-wrap">
      <div className="search-input-row">
        <input
          className="search-input"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={handleKey}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          placeholder="Why was LCEL introduced?"
          autoComplete="off"
          spellCheck={false}
        />
        <button
          className="search-submit"
          onClick={onAsk}
          disabled={loading || !query.trim()}
        >
          {loading ? (
            <>
              <span className="search-spinner" />
              Searching
            </>
          ) : (
            "Ask →"
          )}
        </button>
      </div>

      {loading && (
        <p className="loading-hint">Searching code, docs, and commits…</p>
      )}

      {!loading && (
        <div className="pills">
          {EXAMPLE_QUESTIONS.map((q) => (
            <button
              key={q}
              className="pill"
              onClick={() => setQuery(q)}
            >
              {q}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
