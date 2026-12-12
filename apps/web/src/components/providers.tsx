"use client";

import * as React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { InspectorProvider } from "@/components/layout/InspectorContext";
import { ToastProvider } from "@/components/ui/toast";

type Theme = "light" | "dark";

interface ThemeContextValue {
  theme: Theme;
  toggleTheme: () => void;
}

const ThemeContext = React.createContext<ThemeContextValue>({
  theme: "light",
  toggleTheme: () => {},
});

export function useTheme(): ThemeContextValue {
  return React.useContext(ThemeContext);
}

export function Providers({ children }: { children: React.ReactNode }) {
  const [queryClient] = React.useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            staleTime: 10_000,
            retry: false,
            refetchOnWindowFocus: false,
          },
        },
      })
  );

  const [theme, setTheme] = React.useState<Theme>("light");

  React.useEffect(() => {
    const saved = window.localStorage.getItem("ed_theme");
    const initial: Theme =
      saved === "dark" || saved === "light"
        ? saved
        : typeof window.matchMedia === "function" &&
            window.matchMedia("(prefers-color-scheme: dark)").matches
          ? "dark"
          : "light";
    setTheme(initial);
    document.documentElement.classList.toggle("dark", initial === "dark");
  }, []);

  const toggleTheme = React.useCallback(() => {
    setTheme((prev) => {
      const next: Theme = prev === "dark" ? "light" : "dark";
      document.documentElement.classList.toggle("dark", next === "dark");
      window.localStorage.setItem("ed_theme", next);
      return next;
    });
  }, []);

  return (
    <QueryClientProvider client={queryClient}>
      <ThemeContext.Provider value={{ theme, toggleTheme }}>
        <InspectorProvider>
          <ToastProvider>{children}</ToastProvider>
        </InspectorProvider>
      </ThemeContext.Provider>
    </QueryClientProvider>
  );
}
