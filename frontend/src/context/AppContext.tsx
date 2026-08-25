/* oxlint-disable react/only-export-components */
import React, { createContext, useContext, useState, useEffect, useCallback } from 'react';
import { getHealth, getDocuments } from '../api/client';
import type { DocumentSummary, RAGSource } from '../types/api';

export type TabType = 'ask' | 'library' | 'graph' | 'quizzes' | 'tools';
export type BackendStatus = 'online' | 'offline' | 'checking';

export interface AppContextType {
  // Navigation
  activeTab: TabType;
  setActiveTab: (tab: TabType) => void;
  mobileMenuOpen: boolean;
  setMobileMenuOpen: (open: boolean) => void;

  // Settings Modal
  isSettingsOpen: boolean;
  setIsSettingsOpen: (open: boolean) => void;

  // Backend health
  backendStatus: BackendStatus;
  checkBackendHealth: () => Promise<void>;

  // Documents
  documents: DocumentSummary[];
  loadingDocuments: boolean;
  documentsError: string | null;
  refreshDocuments: () => Promise<void>;

  // Document scope
  selectedDocId: string | null;
  setSelectedDocId: (docId: string | null) => void;
  selectedDocName: string;

  // Evidence panel — active citation for ask tab
  activeSources: RAGSource[];
  setActiveSources: (sources: RAGSource[]) => void;
  activeCitationIndex: number | null;
  setActiveCitationIndex: (index: number | null) => void;

  // Graph navigation helper
  navigateToGraphDoc: (docId: string) => void;
  graphFocusDocId: string | null;
}

const AppContext = createContext<AppContextType | undefined>(undefined);

export const AppProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [activeTab, setActiveTab] = useState<TabType>('ask');
  const [mobileMenuOpen, setMobileMenuOpen] = useState<boolean>(false);
  const [isSettingsOpen, setIsSettingsOpen] = useState<boolean>(false);
  const [backendStatus, setBackendStatus] = useState<BackendStatus>('checking');
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [loadingDocuments, setLoadingDocuments] = useState<boolean>(false);
  const [documentsError, setDocumentsError] = useState<string | null>(null);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);

  // Evidence panel state
  const [activeSources, setActiveSources] = useState<RAGSource[]>([]);
  const [activeCitationIndex, setActiveCitationIndex] = useState<number | null>(null);

  // Graph navigation
  const [graphFocusDocId, setGraphFocusDocId] = useState<string | null>(null);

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

  const navigateToGraphDoc = useCallback((docId: string) => {
    setGraphFocusDocId(docId);
    setActiveTab('graph');
  }, []);

  // Initial boot
  useEffect(() => {
    checkBackendHealth();
    refreshDocuments();
    const interval = setInterval(checkBackendHealth, 15000);
    return () => clearInterval(interval);
  }, [checkBackendHealth, refreshDocuments]);

  // Clear citation highlight on tab change
  useEffect(() => {
    setActiveCitationIndex(null);
    setMobileMenuOpen(false);
  }, [activeTab]);

  const selectedDocName = selectedDocId
    ? documents.find((d) => d.doc_id === selectedDocId)?.filename || selectedDocId
    : 'All Documents';

  return (
    <AppContext.Provider
      value={{
        activeTab,
        setActiveTab,
        mobileMenuOpen,
        setMobileMenuOpen,
        isSettingsOpen,
        setIsSettingsOpen,
        backendStatus,
        checkBackendHealth,
        documents,
        loadingDocuments,
        documentsError,
        refreshDocuments,
        selectedDocId,
        setSelectedDocId,
        selectedDocName,
        activeSources,
        setActiveSources,
        activeCitationIndex,
        setActiveCitationIndex,
        navigateToGraphDoc,
        graphFocusDocId,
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
