import React, { useState } from 'react';
import { Search, SlidersHorizontal, Layers, Database, Sparkles } from 'lucide-react';
import { searchVectors } from '../../api/client';
import type { SearchResultItem } from '../../types/api';
import { SearchResultCard } from './SearchResultCard';
import { Button } from '../common/Button';
import { LoadingState } from '../common/LoadingState';
import { EmptyState } from '../common/EmptyState';
import { ErrorBanner } from '../common/ErrorBanner';
import { useApp } from '../../context/AppContext';

export const VectorExplorer: React.FC = () => {
  const { documents, selectedDocId, setSelectedDocId } = useApp();
  const [query, setQuery] = useState('');
  const [topK, setTopK] = useState(5);
  const [results, setResults] = useState<SearchResultItem[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastExecutedQuery, setLastExecutedQuery] = useState('');

  const handleSearch = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const trimmed = query.trim();
    if (!trimmed || loading) return;

    setLoading(true);
    setError(null);
    try {
      const res = await searchVectors(trimmed, topK, selectedDocId || undefined);
      setResults(res.results || []);
      setLastExecutedQuery(trimmed);
    } catch (err: any) {
      setError(err.detail || err.message || 'Vector search query failed.');
      setResults(null);
    } finally {
      setLoading(false);
    }
  };

  const sampleSearchQueries = [
    'GraphMind system architecture',
    'PostgreSQL port and credentials',
    'Embedding vector dimensions and cosine similarity',
    'Document chunking overlap and token limits',
  ];

  return (
    <div className="workspace-padding" style={{ padding: '1.75rem 2rem', overflowY: 'auto', height: '100%', backgroundColor: 'var(--bg-app)' }}>
      {/* Search Header & Controls */}
      <form onSubmit={handleSearch} style={{ marginBottom: '1.5rem' }}>
        <div
          style={{
            backgroundColor: 'var(--bg-card)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-lg)',
            padding: '1.25rem',
            boxShadow: 'var(--shadow-sm)',
            display: 'flex',
            flexDirection: 'column',
            gap: '1rem',
          }}
        >
          {/* Main search bar */}
          <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
            <div style={{ position: 'relative', flex: '1 1 200px' }}>
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Enter semantic query to search Qdrant vector embeddings directly..."
                style={{
                  width: '100%',
                  paddingLeft: '2.5rem',
                  fontSize: '0.92rem',
                  height: '42px',
                }}
              />
              <Search
                size={17}
                style={{
                  position: 'absolute',
                  left: '0.85rem',
                  top: '50%',
                  transform: 'translateY(-50%)',
                  color: 'var(--text-muted)',
                }}
              />
            </div>

            <Button
              variant="primary"
              size="md"
              type="submit"
              loading={loading}
              disabled={!query.trim()}
              icon={<Search size={15} />}
              style={{ flexShrink: 0 }}
            >
              Search
            </Button>
          </div>

          {/* Filter options bar */}
          <div
            className="vector-filter-bar"
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: '1rem',
              fontSize: '11.5px',
              color: 'var(--text-secondary)',
              borderTop: '1px solid var(--border-subtle)',
              paddingTop: '0.75rem',
            }}
          >
            {/* Top K selector slider */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
              <SlidersHorizontal size={13} style={{ color: 'var(--primary)', flexShrink: 0 }} />
              <span style={{ flexShrink: 0 }}>Top K Chunks:</span>
              <input
                type="range"
                min="1"
                max="20"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                style={{ width: '100px', accentColor: 'var(--primary)', cursor: 'pointer' }}
              />
              <span style={{ fontWeight: 700, color: 'var(--text-primary)', minWidth: '20px', fontFamily: 'var(--font-mono)' }}>
                {topK}
              </span>
            </div>

            {/* Document Scope Filter */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap', flex: '1 1 auto', justifyContent: 'flex-end' }}>
              <Layers size={13} style={{ color: 'var(--accent-cyan)', flexShrink: 0 }} />
              <span style={{ flexShrink: 0 }}>Document Filter:</span>
              <select
                value={selectedDocId || ''}
                onChange={(e) => setSelectedDocId(e.target.value || null)}
                style={{
                  fontSize: '11.5px',
                  padding: '3px 8px',
                  backgroundColor: 'var(--bg-input)',
                  maxWidth: '220px',
                  minWidth: 0,
                  flex: '1 1 auto',
                }}
              >
                <option value="">All Documents ({documents.length})</option>
                {documents.map((d) => (
                  <option key={d.doc_id} value={d.doc_id}>
                    {d.filename}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>
      </form>

      {error && <ErrorBanner message={error} onRetry={() => handleSearch()} />}

      {loading && <LoadingState message="Computing query embeddings & searching Qdrant collection..." />}

      {/* Results Header */}
      {results !== null && !loading && (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            marginBottom: '1rem',
            fontSize: '0.88rem',
            color: 'var(--text-secondary)',
          }}
        >
          <span>
            Found <strong style={{ color: 'var(--text-primary)' }}>{results.length}</strong> matching chunk{results.length === 1 ? '' : 's'} for "
            <span style={{ color: 'var(--text-primary)' }}>{lastExecutedQuery}</span>"
          </span>
          {results.length > 0 && results[0].score !== undefined && (
            <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
              Top similarity: <strong style={{ color: 'var(--accent-emerald)' }}>{(results[0].score * 100).toFixed(1)}%</strong>
            </span>
          )}
        </div>
      )}

      {/* Results List */}
      {results !== null && !loading && results.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem', paddingBottom: '2.5rem' }}>
          {results.map((item, idx) => (
            <SearchResultCard key={`${item.doc_id || item.source}_${idx}`} result={item} rank={idx + 1} />
          ))}
        </div>
      )}

      {results !== null && !loading && results.length === 0 && (
        <EmptyState
          icon={<Database size={28} />}
          title="No matching chunks found"
          description="No vector points matched your query in Qdrant with sufficient similarity. Try rephrasing your search terms or selecting 'All Documents'."
        />
      )}

      {/* Initial Landing State */}
      {results === null && !loading && (
        <div style={{ maxWidth: '640px', margin: '2rem auto', textAlign: 'center' }}>
          <EmptyState
            icon={<Sparkles size={28} />}
            title="Semantic Vector Search Workbench"
            description="Inspect raw similarity matches, vector scores, and chunk boundaries directly from Qdrant without LLM answer generation."
          />
          <div style={{ marginTop: '1.25rem', textAlign: 'left' }}>
            <span style={{ fontSize: '11px', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Example Vector Queries
            </span>
            <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', marginTop: '0.5rem' }}>
              {sampleSearchQueries.map((sample, idx) => (
                <button
                  key={idx}
                  onClick={() => {
                    setQuery(sample);
                  }}
                  style={{
                    fontSize: '11.5px',
                    padding: '4px 10px',
                    borderRadius: 'var(--radius-full)',
                    backgroundColor: 'var(--bg-card)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--text-secondary)',
                    transition: 'all var(--transition-fast)',
                  }}
                  onMouseEnter={(e) => {
                    e.currentTarget.style.borderColor = 'var(--primary)';
                    e.currentTarget.style.color = 'var(--text-primary)';
                  }}
                  onMouseLeave={(e) => {
                    e.currentTarget.style.borderColor = 'var(--border-subtle)';
                    e.currentTarget.style.color = 'var(--text-secondary)';
                  }}
                >
                  "{sample}"
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default VectorExplorer;
