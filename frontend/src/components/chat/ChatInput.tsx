import React, { useState, useRef, useEffect } from 'react';
import { ArrowUp, Layers } from 'lucide-react';
import { useApp } from '../../context/AppContext';

export interface ChatInputProps {
  onSendMessage: (query: string) => void;
  loading: boolean;
}

export const ChatInput: React.FC<ChatInputProps> = ({ onSendMessage, loading }) => {
  const [input, setInput] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const { selectedDocId, selectedDocName, setSelectedDocId } = useApp();

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleSend = () => {
    const trimmed = input.trim();
    if (!trimmed || loading) return;
    onSendMessage(trimmed);
    setInput('');
  };

  // Auto-resize textarea based on content
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 180)}px`;
    }
  }, [input]);

  return (
    <div
      className="chat-input-container"
      style={{
        padding: '0.85rem 1.5rem 1.15rem',
        backgroundColor: 'var(--bg-app)',
        borderTop: '1px solid var(--border-subtle)',
      }}
    >
      <div
        style={{
          position: 'relative',
          backgroundColor: 'var(--bg-surface)',
          border: '1px solid var(--border-medium)',
          borderRadius: 'var(--radius-lg)',
          padding: '0.75rem 1rem',
          boxShadow: 'var(--shadow-md)',
          display: 'flex',
          flexDirection: 'column',
          gap: '0.5rem',
          transition: 'border-color var(--transition-fast)',
        }}
      >
        <textarea
          ref={textareaRef}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask a question or enter a research query across indexed knowledge (Shift+Enter for newline)..."
          disabled={loading}
          rows={1}
          style={{
            width: '100%',
            backgroundColor: 'transparent',
            border: 'none',
            outline: 'none',
            color: 'var(--text-primary)',
            fontSize: '0.92rem',
            lineHeight: 1.5,
            resize: 'none',
            padding: 0,
            minHeight: '24px',
          }}
        />

        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', paddingTop: '0.35rem', borderTop: '1px solid rgba(255, 255, 255, 0.05)', gap: '0.5rem' }}>
          {/* Target Scope Pill */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px', color: 'var(--text-muted)', minWidth: 0, flex: 1 }}>
            <Layers size={12} style={{ color: selectedDocId ? 'var(--primary)' : 'var(--text-muted)', flexShrink: 0 }} />
            <span style={{ flexShrink: 0 }}>Scope:</span>
            <span
              style={{ fontWeight: 600, color: selectedDocId ? '#a5b4fc' : 'var(--text-secondary)', maxWidth: '140px' }}
              className="header-scope-text truncate"
              title={selectedDocName}
            >
              {selectedDocName}
            </span>
            {selectedDocId && (
              <button
                type="button"
                onClick={() => setSelectedDocId(null)}
                style={{ color: 'var(--text-muted)', fontSize: '11px', padding: '0 3px', flexShrink: 0 }}
                title="Reset to All Documents"
              >
                (reset)
              </button>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', flexShrink: 0 }}>
            <span className="chat-input-shortcut" style={{ fontSize: '10.5px', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '3px' }}>
              <kbd style={{ padding: '1px 5px', borderRadius: '3px', backgroundColor: 'rgba(255,255,255,0.08)', fontFamily: 'var(--font-mono)' }}>Enter</kbd>
              <span>to send</span>
            </span>

            <button
              onClick={handleSend}
              disabled={!input.trim() || loading}
              style={{
                width: '32px',
                height: '32px',
                borderRadius: 'var(--radius-md)',
                backgroundColor: input.trim() && !loading ? 'var(--primary)' : 'rgba(255, 255, 255, 0.08)',
                color: '#fff',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                cursor: input.trim() && !loading ? 'pointer' : 'not-allowed',
                boxShadow: input.trim() && !loading ? 'var(--shadow-glow)' : 'none',
                transition: 'all var(--transition-fast)',
              }}
              title="Submit query"
            >
              <ArrowUp size={17} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
