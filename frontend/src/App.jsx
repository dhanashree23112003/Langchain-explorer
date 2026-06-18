import { useState } from "react"
import "./App.css"
import Header from "./components/Header.jsx"
import SearchBar from "./components/SearchBar.jsx"
import AnswerCard from "./components/AnswerCard.jsx"
import CitationList from "./components/CitationList.jsx"
import Footer from "./components/Footer.jsx"

const API_URL = "http://localhost:8000"

export default function App() {
  const [query, setQuery] = useState("")
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const ask = async () => {
    if (!query.trim()) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const res = await fetch(`${API_URL}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      })
      if (!res.ok) throw new Error(`Server responded with ${res.status}. Make sure the backend is running.`)
      const data = await res.json()
      setResult(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app-shell">
      <Header />

      <div className="main-content">
        <section className="hero">
          <h1 className="hero-heading">Ask anything about LangChain</h1>
          <p className="hero-sub">Search across source code, commit history, and documentation</p>
          <SearchBar query={query} setQuery={setQuery} onAsk={ask} loading={loading} />
        </section>

        <section className="results">
          {error && (
            <div className="error-card">{error}</div>
          )}

          {!error && result && (
            <>
              <AnswerCard answer={result.answer} />
              <CitationList citations={result.citations} />
            </>
          )}
        </section>
      </div>

      <Footer />
    </div>
  )
}
