import { dirname } from "path";
import { fileURLToPath } from "url";
import { FlatCompat } from "@eslint/eslintrc";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const compat = new FlatCompat({
  baseDirectory: __dirname,
});

const eslintConfig = [
  ...compat.extends("next/core-web-vitals", "next/typescript"),
  {
    files: ["src/components/**/*.{ts,tsx}", "src/features/**/*.{ts,tsx}"],
    rules: {
      "no-restricted-imports": [
        "error",
        {
          paths: [
            {
              name: "@/lib/auth/session",
              message: "Credential-bearing session module is server-only.",
            },
            {
              name: "@/lib/api/backend-client",
              message: "Credential-bearing backend client is server-only.",
            },
            {
              name: "@/lib/api/admin-bff",
              message: "Admin BFF helper is server-only.",
            },
            {
              name: "@/lib/config/env",
              message: "Server environment config is server-only.",
            },
          ],
        },
      ],
    },
  },
  {
    ignores: [".next/**", "out/**", "build/**", "next-env.d.ts"],
  },
];

export default eslintConfig;
