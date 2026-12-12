import * as React from "react";
import { cn } from "@/lib/utils";

export interface InputProps extends React.InputHTMLAttributes<HTMLInputElement> {
  hasError?: boolean;
}

export const Input = React.forwardRef<HTMLInputElement, InputProps>(
  ({ className, hasError = false, ...props }, ref) => (
    <input
      ref={ref}
      className={cn(
        "flex h-9 w-full rounded-md border bg-white px-3 py-1.5 text-sm text-slate-900 shadow-xs transition-colors",
        "placeholder:text-slate-400 dark:bg-slate-950 dark:text-slate-100 dark:placeholder:text-slate-500",
        "focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#1e3a5f] dark:focus-visible:outline-blue-400",
        "disabled:cursor-not-allowed disabled:opacity-50",
        hasError
          ? "border-red-500 dark:border-red-500"
          : "border-slate-300 dark:border-slate-700",
        className
      )}
      {...props}
    />
  )
);
Input.displayName = "Input";
