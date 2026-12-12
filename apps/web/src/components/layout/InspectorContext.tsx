"use client";

import * as React from "react";

interface InspectorContextValue {
  inspectorNode: React.ReactNode | null;
  setInspectorNode: (node: React.ReactNode | null) => void;
}

const InspectorContext = React.createContext<InspectorContextValue>({
  inspectorNode: null,
  setInspectorNode: () => {},
});

export function InspectorProvider({ children }: { children: React.ReactNode }) {
  const [inspectorNode, setInspectorNode] = React.useState<React.ReactNode | null>(null);
  return (
    <InspectorContext.Provider value={{ inspectorNode, setInspectorNode }}>
      {children}
    </InspectorContext.Provider>
  );
}

export function useEvidenceInspector(): InspectorContextValue {
  return React.useContext(InspectorContext);
}
