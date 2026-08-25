import React, { useState, useRef } from 'react';
import { UploadCloud, CheckCircle2, AlertCircle, Loader2 } from 'lucide-react';
import { indexDocument } from '../../api/client';
import { useApp } from '../../context/AppContext';
import { Button } from '../common/Button';

export const UploadDropzone: React.FC = () => {
  const { refreshDocuments, backendStatus } = useApp();
  const [isDragging, setIsDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progressMessage, setProgressMessage] = useState('');
  const [successMessage, setSuccessMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];

    // Client-side guardrails
    if (file.size === 0) {
      setErrorMessage('Cannot upload empty (0 byte) file.');
      return;
    }

    const maxBytes = 50 * 1024 * 1024;
    if (file.size > maxBytes) {
      setErrorMessage('File size exceeds the maximum 50MB limit.');
      return;
    }

    const ext = file.name.split('.').pop()?.toLowerCase();
    if (!ext || !['pdf', 'pptx', 'txt'].includes(ext)) {
      setErrorMessage(`Unsupported format .${ext}. Only .pdf, .pptx, and .txt files are supported.`);
      return;
    }

    setUploading(true);
    setErrorMessage(null);
    setSuccessMessage(null);
    setProgressMessage(`Extracting text, chunking, and computing Qdrant embeddings for "${file.name}"...`);

  try {
      const res = await indexDocument(file);
      setSuccessMessage(
        `Successfully indexed "${res.filename}" into ${res.number_of_chunks} chunks (${res.number_of_vectors_stored} vector points stored in Qdrant).`
      );
      await refreshDocuments();
    } catch (err: any) {
      setErrorMessage(err.detail || err.message || 'Failed to index document.');
    } finally {
      setUploading(false);
      setProgressMessage('');
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    handleFiles(e.dataTransfer.files);
  };

  return (
    <div style={{ marginBottom: '1.75rem' }}>
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => {
          if (!uploading && backendStatus !== 'offline') {
            fileInputRef.current?.click();
          }
        }}
        style={{
          border: isDragging ? '2px dashed var(--primary)' : '2px dashed var(--border-medium)',
          backgroundColor: isDragging ? 'var(--primary-light)' : 'var(--bg-card)',
          borderRadius: 'var(--radius-lg)',
          padding: '2rem 1.5rem',
          textAlign: 'center',
          cursor: uploading || backendStatus === 'offline' ? 'not-allowed' : 'pointer',
          transition: 'all var(--transition-normal)',
          boxShadow: isDragging ? 'var(--shadow-glow)' : 'none',
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.pptx,.txt"
          style={{ display: 'none' }}
          disabled={uploading || backendStatus === 'offline'}
          onChange={(e) => handleFiles(e.target.files)}
        />

        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.75rem' }}>
          <div
            style={{
              width: '48px',
              height: '48px',
              borderRadius: 'var(--radius-md)',
              backgroundColor: 'rgba(99, 102, 241, 0.15)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--primary)',
            }}
          >
            {uploading ? (
              <Loader2 size={24} className="animate-spin" />
            ) : (
              <UploadCloud size={24} />
            )}
          </div>

          <div>
            <h4 style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)', marginBottom: '0.25rem' }}>
              {uploading ? 'Processing & Indexing Document...' : 'Drag & drop knowledge documents to index'}
            </h4>
            <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
              Supports <strong style={{ color: '#ffffff' }}>PDF, PPTX, TXT</strong> files up to 50MB
            </p>
          </div>

          {progressMessage && (
            <div style={{ fontSize: '0.85rem', color: 'var(--primary)', fontWeight: 500 }} className="animate-pulse">
              {progressMessage}
            </div>
          )}

          {!uploading && (
            <Button
              variant="secondary"
              size="sm"
              disabled={backendStatus === 'offline'}
              onClick={(e) => {
                e.stopPropagation();
                fileInputRef.current?.click();
              }}
            >
              Browse Files
            </Button>
          )}
        </div>
      </div>

      {/* Success Notification */}
      {successMessage && (
        <div
          style={{
            marginTop: '0.75rem',
            backgroundColor: 'var(--accent-emerald-light)',
            border: '1px solid rgba(16, 185, 129, 0.3)',
            borderRadius: 'var(--radius-md)',
            padding: '0.75rem 1rem',
            display: 'flex',
            alignItems: 'center',
            gap: '0.65rem',
            color: '#a7f3d0',
            fontSize: '0.85rem',
          }}
          className="animate-fade-in"
        >
          <CheckCircle2 size={16} style={{ color: 'var(--accent-emerald)', flexShrink: 0 }} />
          <span>{successMessage}</span>
        </div>
      )}

      {/* Error Notification */}
      {errorMessage && (
        <div
          style={{
            marginTop: '0.75rem',
            backgroundColor: 'var(--accent-rose-light)',
            border: '1px solid rgba(244, 63, 94, 0.3)',
            borderRadius: 'var(--radius-md)',
            padding: '0.75rem 1rem',
            display: 'flex',
            alignItems: 'center',
            gap: '0.65rem',
            color: '#fecdd3',
            fontSize: '0.85rem',
          }}
          className="animate-fade-in"
        >
          <AlertCircle size={16} style={{ color: 'var(--accent-rose)', flexShrink: 0 }} />
          <span>{errorMessage}</span>
        </div>
      )}
    </div>
  );
};
