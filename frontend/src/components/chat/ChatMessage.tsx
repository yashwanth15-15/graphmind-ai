import React, { useState } from 'react';
import { User, Sparkles, Copy, Check, Layers, ChevronDown, ChevronUp } from 'lucide-react';
import type { ChatMessage as ChatMessageType, RAGSource } from '../../types/api';
import { RouteBadge } from './RouteBadge';
import { SourceCard } from './SourceCard';
import { Badge } from '../common/Badge';
import { useApp } from '../../context/AppContext';

export interface ChatMessageProps {
  message: ChatMessageType;
}

export const ChatMessage: React.FC<ChatMessageProps> = ({ message }) => {
  const [copied, setCopied] = useState(false);
  const [showInlineSources, setShowInlineSources] = useState(false);
  const { activeCitationIndex, setActiveCitationIndex } = useApp();
  const isUser = message.role === 'user';

  const handleCopy = () => {
    navigator.clipboard.writeText(message.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleCitationClick = (sourceIndex: number) => {
    setActiveCitationIndex(sourceIndex);
    const el = document.getElementById(`evidence-card-${sourceIndex}`);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  };

  // Interactive citation rendering for assistant responses
  const renderContent = (content: string, sources?: RAGSource[]) => {
    if (isUser || !sources || sources.length === 0) {
      return <div className="markdown-prose">{content}</div>;
    }

    const citationRegex = /(\[\d+\])/g;
    const parts = content.split(citationRegex);

    return (
      <div className="markdown-prose">
        {parts.map((part, idx) => {
          const match = part.match(/^\[(\d+)\]$/);
          if (match) {
            const citationNum = parseInt(match[1], 10);
            const sourceIndex = citationNum - 1;
            const isValidSource = sourceIndex >= 0 && sourceIndex < sources.length;

            if (isValidSource) {
              const isSelected = activeCitationIndex === sourceIndex;
              const targetSource = sources[sourceIndex];
              return (
                <button
                  key={idx}
                  type="button"
                  onClick={() => handleCitationClick(sourceIndex)}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    padding: '1px 6px',
                    margin: '0 2px',
                    fontSize: '11px',
                    fontWeight: 700,
                    borderRadius: 'var(--radius-xs)',
                    backgroundColor: isSelected ? 'var(--primary)' : 'var(--primary-light)',
                    color: isSelected ? '#ffffff' : '#a5b4fc',
                    border: isSelected ? '1px solid var(--primary)' : '1px solid rgba(99, 102, 241, 0.35)',
                    cursor: 'pointer',
                    verticalAlign: 'baseline',
                    lineHeight: 1.2,
                    transition: 'all var(--transition-fast)',
                    boxShadow: isSelected ? '0 0 10px rgba(99, 102, 241, 0.5)' : 'none',
                  }}
                  title={`Focus Grounding Evidence [${citationNum}]: ${targetSource?.source || 'Source chunk'}`}
                >
                  [{citationNum}]
                </button>
              );
            }
          }
          return <React.Fragment key={idx}>{part}</React.Fragment>;
        })}
      </div>
    );
  };

  return (
    <div
      className="chat-msg-container"
      style={{
        display: 'flex',
        gap: '1rem',
        padding: '1.25rem 1.75rem',
        backgroundColor: isUser ? 'rgba(255, 255, 255, 0.015)' : 'rgba(255, 255, 255, 0.035)',
        borderBottom: '1px solid var(--border-subtle)',
        animation: 'fadeIn 0.2s ease',
        minWidth: 0,
      }}
    >
      {/* Role Avatar */}
      <div
        style={{
          width: '34px',
          height: '34px',
          borderRadius: 'var(--radius-md)',
          backgroundColor: isUser ? 'rgba(255, 255, 255, 0.08)' : 'var(--primary)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          flexShrink: 0,
          color: '#fff',
          boxShadow: isUser ? 'none' : 'var(--shadow-glow)',
          marginTop: '2px',
        }}
      >
        {isUser ? <User size={16} /> : <Sparkles size={16} />}
      </div>

      {/* Message Body */}
      <div style={{ flex: 1, minWidth: 0 }}>
        {/* Header line: Role + Route + Scope + Timestamp + Actions */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            marginBottom: '0.5rem',
            gap: '0.5rem',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
            <span style={{ fontWeight: 700, fontSize: '0.9rem', color: 'var(--text-primary)' }}>
              {isUser ? 'Research Query' : 'GraphMind Intelligence'}
            </span>
            {!isUser && <RouteBadge decision={message.routeDecision} />}
            {message.docScope && (
              <Badge variant="neutral" size="sm" icon={<Layers size={10} />}>
                Scope: {message.docScope}
              </Badge>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
            <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
              {new Date(message.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
            </span>
            <button
              onClick={handleCopy}
              style={{
                color: 'var(--text-muted)',
                padding: '3px',
                borderRadius: 'var(--radius-sm)',
                background: 'none',
                border: 'none',
                cursor: 'pointer',
              }}
              title="Copy text"
            >
              {copied ? <Check size={14} style={{ color: 'var(--accent-emerald)' }} /> : <Copy size={14} />}
            </button>
          </div>
        </div>

        {/* Text Content */}
        <div
          style={{
            fontSize: '0.94rem',
            lineHeight: 1.65,
            color: message.isError ? 'var(--accent-rose)' : 'var(--text-primary)',
            wordBreak: 'break-word',
          }}
        >
          {renderContent(message.content, message.sources)}
        </div>

        {/* Inline Grounded Sources Accordion */}
        {!isUser && message.sources && message.sources.length > 0 && (
          <div style={{ marginTop: '1rem', paddingTop: '0.75rem', borderTop: '1px dashed var(--border-subtle)' }}>
            <button
              onClick={() => setShowInlineSources(!showInlineSources)}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '6px',
                fontSize: '11.5px',
                fontWeight: 600,
                color: 'var(--text-secondary)',
                marginBottom: showInlineSources ? '0.6rem' : '0',
                cursor: 'pointer',
              }}
            >
              <span>{message.sources.length} Grounded Source{message.sources.length === 1 ? '' : 's'} Cited</span>
              {showInlineSources ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
            </button>

            {showInlineSources && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem', marginTop: '0.5rem' }}>
                {message.sources.map((src, idx) => (
                  <SourceCard
                    key={`${src.doc_id || src.source}_${idx}`}
                    source={src}
                    index={idx}
                    isHighlighted={activeCitationIndex === idx}
                  />
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
