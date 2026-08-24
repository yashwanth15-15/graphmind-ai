import React, { useState } from 'react';
import { User, Sparkles, Copy, Check, Layers } from 'lucide-react';
import type { ChatMessage as ChatMessageType } from '../../types/api';
import { RouteBadge } from './RouteBadge';
import { SourceCard } from './SourceCard';
import { Badge } from '../common/Badge';

export interface ChatMessageProps {
  message: ChatMessageType;
}

export const ChatMessage: React.FC<ChatMessageProps> = ({ message }) => {
  const [copied, setCopied] = useState(false);
  const isUser = message.role === 'user';

  const handleCopy = () => {
    navigator.clipboard.writeText(message.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div
      style={{
        display: 'flex',
        gap: '1rem',
        padding: '1.25rem 1.5rem',
        backgroundColor: isUser ? 'rgba(255, 255, 255, 0.02)' : 'rgba(255, 255, 255, 0.04)',
        borderBottom: '1px solid var(--border-subtle)',
        animation: 'fadeIn 0.2s ease',
      }}
    >
      {/* Avatar */}
      <div
        style={{
          width: '32px',
          height: '32px',
          borderRadius: 'var(--radius-md)',
          backgroundColor: isUser ? 'rgba(255, 255, 255, 0.1)' : 'var(--primary)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          flexShrink: 0,
          color: '#fff',
          boxShadow: isUser ? 'none' : 'var(--shadow-glow)',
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
            marginBottom: '0.4rem',
            gap: '0.5rem',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
            <span style={{ fontWeight: 600, fontSize: '0.9rem', color: 'var(--text-primary)' }}>
              {isUser ? 'You' : 'GraphMind Assistant'}
            </span>
            {!isUser && <RouteBadge decision={message.routeDecision} />}
            {message.docScope && (
              <Badge variant="neutral" size="sm" icon={<Layers size={10} />}>
                {message.docScope}
              </Badge>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
              {new Date(message.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
            </span>
            <button
              onClick={handleCopy}
              style={{
                color: 'var(--text-muted)',
                padding: '3px',
                borderRadius: 'var(--radius-sm)',
              }}
              title="Copy message to clipboard"
            >
              {copied ? <Check size={14} style={{ color: 'var(--accent-emerald)' }} /> : <Copy size={14} />}
            </button>
          </div>
        </div>

        {/* Text Content */}
        <div
          style={{
            fontSize: '0.95rem',
            lineHeight: 1.6,
            color: message.isError ? 'var(--accent-rose)' : 'var(--text-primary)',
            whiteSpace: 'pre-wrap',
            wordBreak: 'break-word',
          }}
        >
          {message.content}
        </div>

        {/* Grounded Citation Sources Section */}
        {!isUser && message.sources && message.sources.length > 0 && (
          <div style={{ marginTop: '1rem', paddingTop: '0.75rem', borderTop: '1px dashed var(--border-subtle)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '0.5rem' }}>
              <span style={{ fontSize: '11px', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Cited Grounding Sources ({message.sources.length})
              </span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
              {message.sources.map((src, idx) => (
                <SourceCard key={`${src.doc_id || src.source}_${idx}`} source={src} index={idx} />
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
