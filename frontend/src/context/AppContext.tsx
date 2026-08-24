import React, { createContext, useContext, useState, useEffect, useCallback } from 'react';
import { getHealth, getDocuments } from '../api/client';
import type { DocumentSummary } from '../types/api';

export type TabType = 'chat' | 'documents' | 'search';
export type BackendStatus = 'online' | 'offline' | 'checking';

interface AppContextType {
  activeTab: TabType;
  setActiveTab: (tab: TabType) => void;
  backendStatus: BackendStatus;
  checkBackendHealth: () => Promise<void>;
  documents: DocumentSummary[];
  loadingDocuments: boolean;
  documentsError: string | null;
  refreshDocuments: () => Promise<void>;
  selectedDocId: string | null;
  setSelectedDocId: (docId: string | null) => void;
  selectedDocName: string;
}

const AppContext = createContext<AppContextType | undefined>(undefined);

export const AppProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [activeTab, setActiveTab] = useState<TabType>('chat');
  const [backendStatus, setBackendStatus] = useState<BackendStatus>('checking');
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [loadingDocuments, setLoadingDocuments] = useState<boolean>(false);
  const [documentsError, setDocumentsError] = useState<string | null>(null);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);

  const checkBackendHealth = useCallback(async () => {
    try {
      const res = await getHealth();
      setBackendStatus(res.status === 'ok' ? 'online' : 'offline');
    } catch {
      setBackendStatus('offline');
    }
  }, []);

  const refreshDocuments = useCallback(async () => {
    setLoadingDocuments(true);
    setDocumentsError(null);
    try {
      const res = await getDocuments();
      setDocuments(res.documents || []);
    } catch (err: any) {
      setDocumentsError(err.message || 'Failed to load documents');
    } finally {
      setLoadingDocuments(false);
    }
  }, []);

  // Initial health check and document fetch
  useEffect(() => {
    checkBackendHealth();
    refreshDocuments();

    const interval = setInterval(checkBackendHealth, 15000);
    return () => clearInterval(interval);
  }, [checkBackendHealth, refreshDocuments]);

  // Derived selected document name
  const selectedDocName = selectedDocId
    ? documents.find((d) => d.doc_id === selectedDocId)?.filename || selectedDocId
    : 'All Indexed Documents';

  return (
    <AppContext.Provider
      value={{
        activeTab,
        setActiveTab,
        backendStatus,
        checkBackendHealth,
        documents,
        loadingDocuments,
        documentsError,
        refreshDocuments,
        selectedDocId,
        setSelectedDocId,
        selectedDocName,
      }}
    >
      {children}
    </AppContext.Provider>
  );
};

export const useApp = (): AppContextType => {
  const context = useContext(AppContext);
  if (!context) {
    throw new Error('useApp must be used within an AppProvider');
  }
  return context;
};
