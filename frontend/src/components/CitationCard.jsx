function shortPath(filePath) {
  if (!filePath) return null
  return filePath.replace(/\\/g, "/").split("/").slice(-3).join("/")
}

export default function CitationCard({ citation, index }) {
  const type = citation.source_type || "code"
  const barClass = `citation-bar citation-bar-${type}`
  const badgeClass = `citation-badge citation-badge-${type}`

  return (
    <div
      className="citation-card"
      style={{ animationDelay: `${index * 50}ms` }}
    >
      <div className={barClass} />
      <div className="citation-body">
        <div className="citation-meta">
          <span className={badgeClass}>{type}</span>
          {citation.file_path && (
            <span className="citation-path">{shortPath(citation.file_path)}</span>
          )}
          {citation.function_name && (
            <span className="citation-fn">{citation.function_name}()</span>
          )}
        </div>
        {citation.preview && (
          <p className="citation-preview">{citation.preview}</p>
        )}
      </div>
    </div>
  )
}
