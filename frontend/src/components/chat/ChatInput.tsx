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
  const { selectedDocId, selectedDocName } = useApp();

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
      style={{
        padding: '1rem 1.5rem',
        backgroundColor: 'var(--bg-app)',
        borderTop: '1px solid var(--border-subtle)',
      }}
    >
      <div
        style={{
          position: 'relative',
          backgroundColor: 'var(--bg-input)',
          border: '1px solid var(--border-medium)',
          borderRadius: 'var(--radius-lg)',
          padding: '0.75rem 1rem',
          boxShadow: 'var(--shadow-md)',
          display: 'flex',
          flexDirection: 'column',
          gap: '0.5rem',
        }}
      >
        <textarea
          ref={textareaRef}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask a question or enter a command (e.g. 'What are the key findings in quarterly_report.pdf?')..."
          disabled={loading}
          rows={1}
          style={{
            width: '100%',
            backgroundColor: 'transparent',
            border: 'none',
            outline: 'none',
            color: 'var(--text-primary)',
            fontSize: '0.95rem',
            lineHeight: 1.5,
            resize: 'none',
            padding: 0,
          }}
        />

        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', paddingTop: '0.25rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px', color: 'var(--text-muted)' }}>
            <Layers size={12} style={{ color: selectedDocId ? 'var(--primary)' : 'var(--text-muted)' }} />
            <span>Target:</span>
            <span style={{ fontWeight: 600, color: selectedDocId ? '#a5b4fc' : 'var(--text-secondary)' }}>
              {selectedDocName}
            </span>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
              <kbd style={{ padding: '2px 4px', borderRadius: '4px', backgroundColor: 'rgba(255,255,255,0.06)' }}>Enter</kbd> to send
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
                transition: 'all var(--transition-fast)',
              }}
              title="Send message"
            >
              <ArrowUp size={18} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
