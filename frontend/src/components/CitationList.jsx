import CitationCard from "./CitationCard.jsx"

export default function CitationList({ citations }) {
  if (!citations || citations.length === 0) return null
  return (
    <div className="citations-section">
      <div className="citations-heading">Sources</div>
      {citations.map((c, i) => (
        <CitationCard key={i} citation={c} index={i} />
      ))}
    </div>
  )
}
